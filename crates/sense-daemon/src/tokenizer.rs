//! Pure-Rust SentencePiece Unigram Viterbi Tokenizer with `precompiled_charsmap` Darts Normalizer.
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//! Reads `sentencepiece.bpe.model` protobuf directly, runs exact `nmt_nfkc` Double-Array Trie
//! normalization + Viterbi Unigram DP + Fairseq/XLM-R ID remapping (`sp 0->3, 1->0, 2->2, >=3->+1`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

const SPIECE_UNDERLINE: &str = "\u{2581}"; // '▁'

/// Double-Array Trie normalizer matching Google SentencePiece `precompiled_charsmap`.
struct PrecompiledNormalizer {
    trie: Vec<u32>,
    normalized: Vec<u8>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
}

impl PrecompiledNormalizer {
    fn from_bytes(blob: &[u8], add_dummy_prefix: bool, remove_extra_whitespaces: bool) -> Result<Self, String> {
        if blob.is_empty() {
            return Ok(Self {
                trie: Vec::new(),
                normalized: Vec::new(),
                add_dummy_prefix,
                remove_extra_whitespaces,
            });
        }
        if blob.len() < 4 {
            return Err("precompiled_charsmap too short".into());
        }
        let trie_bytes = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        if !trie_bytes.is_multiple_of(4) || 4 + trie_bytes > blob.len() {
            return Err("invalid precompiled_charsmap trie_blob_size".into());
        }
        let mut trie = Vec::with_capacity(trie_bytes / 4);
        let (chunks, _) = blob[4..4 + trie_bytes].as_chunks::<4>();
        for &chunk in chunks {
            trie.push(u32::from_le_bytes(chunk));
        }
        let normalized = blob[4 + trie_bytes..].to_vec();
        Ok(Self {
            trie,
            normalized,
            add_dummy_prefix,
            remove_extra_whitespaces,
        })
    }

    /// Longest prefix match in Darts-clone Double-Array Trie.
    /// Returns `Some((consumed_bytes, replacement_str))`.
    fn match_prefix<'a>(&'a self, input: &[u8]) -> Option<(usize, &'a str)> {
        if self.trie.is_empty() || input.is_empty() {
            return None;
        }
        let mut node_pos = 0usize;
        let mut unit = *self.trie.first()?;
        node_pos ^= darts_offset(unit);

        let mut best: Option<(usize, &'a str)> = None;
        for (i, &b) in input.iter().enumerate() {
            node_pos ^= usize::from(b);
            unit = *self.trie.get(node_pos)?;
            if darts_label(unit) != u32::from(b) {
                break;
            }
            node_pos ^= darts_offset(unit);
            if darts_has_leaf(unit) {
                let leaf = *self.trie.get(node_pos)?;
                let val_off = (leaf & 0x7FFF_FFFF) as usize;
                if let Some(tail) = self.normalized.get(val_off..) {
                    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
                    if let Ok(s) = std::str::from_utf8(&tail[..end]) {
                        best = Some((i + 1, s));
                    }
                }
            }
        }
        best
    }

    /// Normalize UTF-8 text identically to SentencePiece `Normalizer::Normalize`.
    fn normalize(&self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let mut buf = String::with_capacity(input.len() + 16);
        let mut is_prev_space = self.remove_extra_whitespaces;

        let mut pos = 0usize;
        let bytes = input.as_bytes();
        while pos < bytes.len() {
            let (consumed, repl_opt) = if let Some((c, r)) = self.match_prefix(&bytes[pos..]) {
                (c, Some(r))
            } else {
                let ch = input[pos..].chars().next();
                let clen = ch.map_or(1, char::len_utf8);
                (clen, None)
            };

            let piece_str = repl_opt.unwrap_or_else(|| &input[pos..pos + consumed]);
            for ch in piece_str.chars() {
                if ch == ' ' {
                    if self.remove_extra_whitespaces {
                        if !is_prev_space {
                            buf.push(' ');
                            is_prev_space = true;
                        }
                    } else {
                        buf.push(' ');
                    }
                } else {
                    buf.push(ch);
                    is_prev_space = false;
                }
            }
            pos += consumed;
        }

        if self.remove_extra_whitespaces {
            while buf.ends_with(' ') {
                buf.pop();
            }
        }
        if buf.is_empty() {
            return buf;
        }

        let mut out = String::with_capacity(buf.len() + 16);
        if self.add_dummy_prefix && !buf.starts_with(' ') {
            out.push_str(SPIECE_UNDERLINE);
        }
        for ch in buf.chars() {
            if ch == ' ' {
                out.push_str(SPIECE_UNDERLINE);
            } else {
                out.push(ch);
            }
        }
        out
    }
}

#[inline]
fn darts_offset(unit: u32) -> usize {
    let shift = (unit & (1 << 9)) >> 6; // 0 or 8
    ((unit >> 10) as usize) << shift
}

#[inline]
fn darts_label(unit: u32) -> u32 {
    unit & ((1u32 << 31) | 0xFF)
}

#[inline]
fn darts_has_leaf(unit: u32) -> bool {
    (unit & (1 << 8)) != 0
}

pub struct SpTokenizer {
    normalizer: PrecompiledNormalizer,
    /// Exact piece -> `(sp_id, score)` for NORMAL and USER_DEFINED pieces.
    vocab: HashMap<Box<str>, (u32, f32)>,
    max_piece_bytes: usize,
    unk_id: u32,
    unk_penalty: f32,
}

impl SpTokenizer {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("failed to read sp model {}: {e}", path.display()))?;
        Self::from_proto_bytes(&data)
    }

    pub fn from_proto_bytes(data: &[u8]) -> Result<Self, String> {
        let mut vocab: HashMap<Box<str>, (u32, f32)> = HashMap::with_capacity(262_144);
        let mut piece_idx = 0u32;
        let mut unk_id = 0u32;
        let mut min_score = 0.0f32;
        let mut max_piece_bytes = 1usize;

        let mut precompiled_blob: &[u8] = &[];
        let mut add_dummy_prefix = true;
        let mut remove_extra_whitespaces = true;

        let mut pos = 0usize;
        while pos < data.len() {
            let tag = read_varint(data, &mut pos)?;
            let fnum = tag >> 3;
            let wt = tag & 7;
            match (fnum, wt) {
                (1, 2) => {
                    let sub = read_len_delim(data, &mut pos)?;
                    let (piece, score, ptype) = parse_sentence_piece(sub)?;
                    if ptype == 2 {
                        unk_id = piece_idx;
                    }
                    // Types: 1=NORMAL, 4=USER_DEFINED (also allow default 1)
                    if (ptype == 1 || ptype == 4) && !piece.is_empty() {
                        if score < min_score {
                            min_score = score;
                        }
                        if piece.len() > max_piece_bytes {
                            max_piece_bytes = piece.len();
                        }
                        vocab.insert(piece.into_boxed_str(), (piece_idx, score));
                    }
                    piece_idx = piece_idx.saturating_add(1);
                }
                (3, 2) => {
                    let sub = read_len_delim(data, &mut pos)?;
                    parse_normalizer_spec(
                        sub,
                        &mut precompiled_blob,
                        &mut add_dummy_prefix,
                        &mut remove_extra_whitespaces,
                    )?;
                }
                (_, wt) => skip_wire_field(data, &mut pos, wt)?,
            }
        }

        if vocab.is_empty() {
            return Err("sentencepiece model contained 0 vocab pieces".into());
        }

        let normalizer = PrecompiledNormalizer::from_bytes(
            precompiled_blob,
            add_dummy_prefix,
            remove_extra_whitespaces,
        )?;
        // SentencePiece `kUnkPenalty = 10.0`
        let unk_penalty = min_score - 10.0;

        Ok(Self {
            normalizer,
            vocab,
            max_piece_bytes,
            unk_id,
            unk_penalty,
        })
    }

    /// Encode raw text into SentencePiece internal IDs via Viterbi Unigram DP.
    pub fn encode_sp(&self, text: &str) -> Vec<u32> {
        let norm = self.normalizer.normalize(text);
        if norm.is_empty() {
            return Vec::new();
        }
        let n = norm.len();
        // Forward Viterbi DP over UTF-8 byte offsets
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut best_prev = vec![0usize; n + 1];
        let mut best_id = vec![self.unk_id; n + 1];
        best_score[0] = 0.0;

        let mut i = 0usize;
        while i < n {
            if !best_score[i].is_finite() {
                if let Some(ch) = norm[i..].chars().next() {
                    i += ch.len_utf8();
                } else {
                    break;
                }
                continue;
            }
            let base = best_score[i];
            let mut matched_any = false;

            // Enumerate valid UTF-8 endings up to `max_piece_bytes`
            let mut end = i;
            for ch in norm[i..].chars() {
                end += ch.len_utf8();
                if end - i > self.max_piece_bytes {
                    break;
                }
                if let Some(&(id, sc)) = self.vocab.get(&norm[i..end]) {
                    matched_any = true;
                    let cand = base + sc;
                    if cand > best_score[end] {
                        best_score[end] = cand;
                        best_prev[end] = i;
                        best_id[end] = id;
                    }
                }
            }

            // Single-character UNK fallback if no piece matched at position `i`
            if !matched_any && let Some(ch) = norm[i..].chars().next() {
                let end1 = i + ch.len_utf8();
                let cand = base + self.unk_penalty;
                if cand > best_score[end1] {
                    best_score[end1] = cand;
                    best_prev[end1] = i;
                    best_id[end1] = self.unk_id;
                }
            }

            if let Some(ch) = norm[i..].chars().next() {
                i += ch.len_utf8();
            } else {
                break;
            }
        }

        // Backtrack
        let mut rev_ids = Vec::new();
        let mut cur = n;
        while cur > 0 {
            rev_ids.push(best_id[cur]);
            let prev = best_prev[cur];
            if prev >= cur {
                break;
            }
            cur = prev;
        }
        rev_ids.reverse();

        // Merge consecutive `<unk>` tokens (exact SentencePiece behavior)
        let mut merged = Vec::with_capacity(rev_ids.len());
        let mut prev_unk = false;
        for id in rev_ids {
            if id == self.unk_id {
                if !prev_unk {
                    merged.push(id);
                    prev_unk = true;
                }
            } else {
                merged.push(id);
                prev_unk = false;
            }
        }
        merged
    }

    /// Encode text into exact Fairseq / HuggingFace XLM-R token IDs (`<s>=0 ... </s>=2`).
    pub fn encode_xlmr(&self, text: &str, max_length: usize) -> Vec<i64> {
        let sp_ids = self.encode_sp(text);
        let cap = max_length.saturating_sub(2);
        let n_take = sp_ids.len().min(cap);
        let mut out = Vec::with_capacity(n_take + 2);
        out.push(0i64); // <s>
        for &p in sp_ids.iter().take(n_take) {
            let mapped = if p >= 3 {
                i64::from(p) + 1
            } else if p == 0 {
                3
            } else if p == 1 {
                0
            } else {
                2
            };
            out.push(mapped);
        }
        out.push(2i64); // </s>
        out
    }
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut res = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let Some(&b) = data.get(*pos) else {
            return Err("protobuf unexpected EOF in varint".into());
        };
        *pos += 1;
        res |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(res);
        }
        shift += 7;
    }
    Err("protobuf varint too long".into())
}

fn read_len_delim<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    let len = read_varint(data, pos)? as usize;
    let end = pos.checked_add(len).ok_or("protobuf len overflow")?;
    let sl = data.get(*pos..end).ok_or("protobuf len_delim EOF")?;
    *pos = end;
    Ok(sl)
}

fn skip_wire_field(data: &[u8], pos: &mut usize, wt: u64) -> Result<(), String> {
    match wt {
        0 => {
            let _ = read_varint(data, pos)?;
            Ok(())
        }
        1 => {
            *pos = pos.checked_add(8).filter(|&p| p <= data.len()).ok_or("skip64 EOF")?;
            Ok(())
        }
        2 => {
            let _ = read_len_delim(data, pos)?;
            Ok(())
        }
        5 => {
            *pos = pos.checked_add(4).filter(|&p| p <= data.len()).ok_or("skip32 EOF")?;
            Ok(())
        }
        _ => Err(format!("unsupported protobuf wire type: {wt}")),
    }
}

fn parse_sentence_piece(sub: &[u8]) -> Result<(String, f32, u64), String> {
    let mut pos = 0usize;
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut ptype = 1u64; // default NORMAL
    while pos < sub.len() {
        let tag = read_varint(sub, &mut pos)?;
        let fnum = tag >> 3;
        let wt = tag & 7;
        match (fnum, wt) {
            (1, 2) => {
                let b = read_len_delim(sub, &mut pos)?;
                piece = String::from_utf8_lossy(b).into_owned();
            }
            (2, 5) => {
                let sl = sub.get(pos..pos + 4).ok_or("piece score EOF")?;
                score = f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]);
                pos += 4;
            }
            (3, 0) => {
                ptype = read_varint(sub, &mut pos)?;
            }
            (_, wt) => skip_wire_field(sub, &mut pos, wt)?,
        }
    }
    Ok((piece, score, ptype))
}

fn parse_normalizer_spec<'a>(
    sub: &'a [u8],
    precompiled: &mut &'a [u8],
    add_dummy_prefix: &mut bool,
    remove_extra_ws: &mut bool,
) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < sub.len() {
        let tag = read_varint(sub, &mut pos)?;
        let fnum = tag >> 3;
        let wt = tag & 7;
        match (fnum, wt) {
            (2, 2) => {
                *precompiled = read_len_delim(sub, &mut pos)?;
            }
            (3, 0) => {
                *add_dummy_prefix = read_varint(sub, &mut pos)? != 0;
            }
            (4, 0) => {
                *remove_extra_ws = read_varint(sub, &mut pos)? != 0;
            }
            (_, wt) => skip_wire_field(sub, &mut pos, wt)?,
        }
    }
    Ok(())
}
