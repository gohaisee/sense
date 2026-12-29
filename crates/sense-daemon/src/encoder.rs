//! Dual-Mode Native Rust Encoder (`byo-vector` + `onnx` zero-Python RU+EN `multilingual-e5-small`).
//!
//! Strictly `#![deny(unsafe_code)]`, zero `.unwrap()`/`.expect()`/`panic!()`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sense_core::sproj::{Projector, l2_normalize_inplace};
use sense_core::wal::fnv1a_64;

use crate::json::{JsonVal, parse_json};
use crate::ort_ffi::{MmapFile, OrtSessionWrapper};
use crate::tokenizer::SpTokenizer;

pub struct OnnxEncoderState {
    tokenizer: SpTokenizer,
    emb_mmap: MmapFile,
    vocab_size: usize,
    raw_dim: usize,
    scale: f32,
    zero_point: f32,
    max_length: usize,
    session: OrtSessionWrapper,
    projector: Option<Projector>,
    d_k: usize,
}

pub type EncodedOutput = (Vec<f32>, Option<Vec<f32>>, f64);
pub type DebugEncodedOutput = (Vec<i64>, Vec<f32>, Vec<f32>, Vec<f32>);

pub enum NativeEncoder {
    /// Zero-ML mode (< 15 MB RSS, < 5 ms startup): accepts client-provided vectors or uses
    /// deterministic lexical feature-hashing fallback when no vector is provided.
    Byo { d_k: usize },
    /// Full native RU+EN `multilingual-e5-small` ONNX + read-only mmap + `SPRJ v1` projector (ZERO Python!).
    Onnx(Box<OnnxEncoderState>),
}

impl NativeEncoder {
    pub fn byo(d_k: usize) -> Self {
        Self::Byo { d_k }
    }

    pub fn load_onnx(
        model_dir: &Path,
        sproj_path: Option<&Path>,
        ort_lib_override: Option<&Path>,
        d_k: usize,
        intra_threads: i32,
    ) -> Result<Self, String> {
        let meta_path = model_dir.join("word_emb_meta.json");
        let meta_txt = fs::read_to_string(&meta_path)
            .map_err(|e| format!("failed to read {}: {e}", meta_path.display()))?;
        let meta = parse_json(&meta_txt)?;
        let vocab_size = meta
            .obj_get("vocab_size")
            .and_then(JsonVal::as_i64)
            .ok_or("word_emb_meta.json missing vocab_size")? as usize;
        let raw_dim = meta
            .obj_get("dim")
            .and_then(JsonVal::as_i64)
            .ok_or("word_emb_meta.json missing dim")? as usize;
        let scale = meta
            .obj_get("scale")
            .and_then(JsonVal::as_f64)
            .ok_or("word_emb_meta.json missing scale")? as f32;
        let zero_point = meta
            .obj_get("zero_point")
            .and_then(JsonVal::as_f64)
            .ok_or("word_emb_meta.json missing zero_point")? as f32;

        let emb_path = model_dir.join("word_emb_u8.bin");
        let emb_mmap = MmapFile::open_readonly(&emb_path)?;
        let expected_bytes = vocab_size
            .checked_mul(raw_dim)
            .ok_or("word_emb size overflow")?;
        if emb_mmap.as_slice().len() < expected_bytes {
            return Err(format!(
                "word_emb_u8.bin too small: {} < {expected_bytes}",
                emb_mmap.as_slice().len()
            ));
        }

        let sp_path = model_dir.join("sentencepiece.bpe.model");
        let tokenizer = SpTokenizer::load_file(&sp_path)?;

        let ort_lib = resolve_ort_lib(ort_lib_override, model_dir)?;
        let onnx_path = model_dir.join("transformer_int8.onnx");
        let session = OrtSessionWrapper::load(&ort_lib, &onnx_path, intra_threads)?;

        let projector = if let Some(p) = sproj_path
            && p.exists()
        {
            Some(Projector::load_file(p)?)
        } else {
            None
        };

        Ok(Self::Onnx(Box::new(OnnxEncoderState {
            tokenizer,
            emb_mmap,
            vocab_size,
            raw_dim,
            scale,
            zero_point,
            max_length: 256,
            session,
            projector,
            d_k,
        })))
    }

    pub fn mode_name(&self) -> &'static str {
        match self {
            Self::Byo { .. } => "byo",
            Self::Onnx(_) => "onnx",
        }
    }

    pub fn d_k(&self) -> usize {
        match self {
            Self::Byo { d_k } => *d_k,
            Self::Onnx(st) => st.d_k,
        }
    }

    /// Encode text (or use pre-supplied vector in `byo` mode).
    /// Returns `(key_vec_dk, optional_sem64, encode_ms)`.
    pub fn encode_or_byo(
        &self,
        text: &str,
        is_query: bool,
        supplied_vec: Option<&[f32]>,
    ) -> Result<EncodedOutput, String> {
        if let Some(v) = supplied_vec {
            if v.len() != self.d_k() {
                return Err(format!(
                    "vector dim mismatch: got {}, expected {}",
                    v.len(),
                    self.d_k()
                ));
            }
            return Ok((v.to_vec(), None, 0.0));
        }
        match self {
            Self::Byo { d_k } => {
                let t0 = Instant::now();
                let k = lexical_hash_vec(text, *d_k);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                Ok((k, None, ms))
            }
            Self::Onnx(st) => {
                let t0 = Instant::now();
                let raw = st.encode_raw(text, is_query)?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let k = if let Some(ref proj) = st.projector {
                    if st.d_k == proj.d_k {
                        proj.project_key(&raw)
                    } else if st.d_k == proj.raw_dim {
                        proj.center_raw_key(&raw)
                    } else {
                        let mut out = raw[..st.d_k.min(raw.len())].to_vec();
                        out.resize(st.d_k, 0.0);
                        l2_normalize_inplace(&mut out);
                        out
                    }
                } else {
                    let mut out = raw[..st.d_k.min(raw.len())].to_vec();
                    out.resize(st.d_k, 0.0);
                    l2_normalize_inplace(&mut out);
                    out
                };
                if is_query {
                    return Ok((k, None, ms));
                }
                let s64 = if let Some(ref proj) = st.projector {
                    proj.project_ctrl(&raw)
                } else {
                    let mut out = raw[..64.min(raw.len())].to_vec();
                    out.resize(64, 0.0);
                    out
                };
                Ok((k, Some(s64), ms))
            }
        }
    }

    /// Debug helper exposing exact token IDs, raw 384d, key 128d, and ctrl 64d vectors for parity tests.
    pub fn debug_encode(&self, text: &str, is_query: bool) -> Result<DebugEncodedOutput, String> {
        match self {
            Self::Byo { d_k } => {
                let k = lexical_hash_vec(text, *d_k);
                Ok((Vec::new(), Vec::new(), k, vec![0.0; 64]))
            }
            Self::Onnx(st) => {
                let prefixed = make_prefixed(text, is_query);
                let ids = st.tokenizer.encode_xlmr(&prefixed, st.max_length);
                let raw = st.encode_raw_ids(&ids)?;
                let k = if let Some(ref proj) = st.projector {
                    if st.d_k == proj.d_k {
                        proj.project_key(&raw)
                    } else if st.d_k == proj.raw_dim {
                        proj.center_raw_key(&raw)
                    } else {
                        let mut out = raw[..st.d_k.min(raw.len())].to_vec();
                        out.resize(st.d_k, 0.0);
                        l2_normalize_inplace(&mut out);
                        out
                    }
                } else {
                    raw[..st.d_k.min(raw.len())].to_vec()
                };
                let s64 = if let Some(ref proj) = st.projector {
                    proj.project_ctrl(&raw)
                } else {
                    raw[..64.min(raw.len())].to_vec()
                };
                Ok((ids, raw, k, s64))
            }
        }
    }
}

impl OnnxEncoderState {
    fn encode_raw(&self, text: &str, is_query: bool) -> Result<Vec<f32>, String> {
        let prefixed = make_prefixed(text, is_query);
        let ids = self.tokenizer.encode_xlmr(&prefixed, self.max_length);
        self.encode_raw_ids(&ids)
    }

    fn encode_raw_ids(&self, ids: &[i64]) -> Result<Vec<f32>, String> {
        let seq_len = ids.len();
        let mask = vec![1i64; seq_len];
        let type_ids = vec![0i64; seq_len];

        let table = self.emb_mmap.as_slice();
        let mut word_emb = vec![0.0f32; seq_len * self.raw_dim];
        for (t, &tok_id) in ids.iter().enumerate() {
            let row_idx = if tok_id >= 0 && (tok_id as usize) < self.vocab_size {
                tok_id as usize
            } else {
                3 // <unk>
            };
            let src_off = row_idx * self.raw_dim;
            let dst_off = t * self.raw_dim;
            if let Some(src_row) = table.get(src_off..src_off + self.raw_dim) {
                let dst_row = &mut word_emb[dst_off..dst_off + self.raw_dim];
                for (dst, &u) in dst_row.iter_mut().zip(src_row.iter()) {
                    *dst = (f32::from(u) - self.zero_point) * self.scale;
                }
            }
        }

        self.session
            .run_single(ids, &mask, &type_ids, &word_emb, seq_len, self.raw_dim)
    }
}

fn make_prefixed(text: &str, is_query: bool) -> String {
    let pref = if is_query { "query: " } else { "passage: " };
    let truncated = match text.char_indices().nth(4096) {
        Some((idx, _)) => &text[..idx],
        None => text,
    };
    let mut s = String::with_capacity(pref.len() + truncated.len());
    s.push_str(pref);
    s.push_str(truncated);
    s
}

/// Deterministic zero-ML signed feature-hash vector for `byo` mode when caller passes text without a vector.
pub fn lexical_hash_vec(text: &str, d_k: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; d_k];
    if d_k == 0 {
        return v;
    }
    let low = text.to_lowercase();
    for tok in low.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        if tok.is_empty() {
            continue;
        }
        let h = fnv1a_64(tok.as_bytes());
        let idx = (h as usize) % d_k;
        let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += sign;
    }
    l2_normalize_inplace(&mut v);
    v
}

pub fn resolve_ort_lib(override_path: Option<&Path>, model_dir: &Path) -> Result<PathBuf, String> {
    if let Some(p) = override_path
        && p.exists()
    {
        return Ok(p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("SENSE_ORT_LIB") {
        let p = PathBuf::from(env_p);
        if p.exists() {
            return Ok(p);
        }
    }

    // Search relative to model_dir and current_exe for bundled `libonnxruntime*.dylib` / `.so`
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut cur: Option<&Path> = Some(model_dir);
    while let Some(d) = cur {
        roots.push(d.to_path_buf());
        cur = d.parent();
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut ec: Option<&Path> = exe.parent();
        while let Some(d) = ec {
            roots.push(d.to_path_buf());
            ec = d.parent();
        }
    }

    for r in &roots {
        // Direct sibling `libonnxruntime.dylib`
        for name in ["libonnxruntime.dylib", "libonnxruntime.so"] {
            let cand = r.join(name);
            if cand.exists() {
                return Ok(cand);
            }
        }
        // Check `.venv/lib/python3.*/site-packages/onnxruntime/capi/libonnxruntime*.dylib`
        let venv_lib = r.join(".venv/lib");
        if let Ok(py_dirs) = fs::read_dir(&venv_lib) {
            for py in py_dirs.flatten() {
                let capi = py.path().join("site-packages/onnxruntime/capi");
                if let Ok(files) = fs::read_dir(&capi) {
                    for f in files.flatten() {
                        let p = f.path();
                        if let Some(fname) = p.file_name().and_then(|s| s.to_str())
                            && fname.starts_with("libonnxruntime.")
                            && (fname.ends_with(".dylib") || fname.contains(".so"))
                        {
                            return Ok(p);
                        }
                    }
                }
            }
        }
    }

    // Fallback to OS dynamic linker search path
    #[cfg(target_os = "macos")]
    {
        Ok(PathBuf::from("libonnxruntime.dylib"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Ok(PathBuf::from("libonnxruntime.so"))
    }
}
