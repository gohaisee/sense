//! `SPRJ v1` - Checksummed Binary Linear Projector (`384 -> 128` retrieval + `384 -> 64` controller).
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//! Eliminates Python/NumPy `.npz` loading at runtime.

use std::fs;
use std::path::Path;

use crate::wal::fnv1a_32;

const SPRJ_MAGIC: [u8; 4] = *b"SPRJ";
const SPRJ_VERSION: u16 = 1;

#[derive(Debug, Clone)]
pub struct Projector {
    pub raw_dim: usize,
    pub d_k: usize,
    pub ctrl_dim: usize,
    pub mu_key: Vec<f32>,  // len = raw_dim
    pub w_key: Vec<f32>,   // row-major (raw_dim, d_k)
    pub w_ctrl: Vec<f32>,  // row-major (raw_dim, ctrl_dim)
    pub mu_ctrl: Vec<f32>, // len = ctrl_dim
}

impl Projector {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed to read sproj {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 16 {
            return Err("sproj buffer too small".into());
        }
        if data.get(0..4) != Some(&SPRJ_MAGIC) {
            return Err("invalid SPRJ magic".into());
        }
        let ver = u16::from_le_bytes([data[4], data[5]]);
        if ver != SPRJ_VERSION {
            return Err(format!("unsupported SPRJ version: {ver}"));
        }
        let raw_dim = usize::from(u16::from_le_bytes([data[6], data[7]]));
        let d_k = usize::from(u16::from_le_bytes([data[8], data[9]]));
        let ctrl_dim = usize::from(u16::from_le_bytes([data[10], data[11]]));
        if raw_dim == 0 || d_k == 0 || ctrl_dim == 0 || raw_dim > 4096 || d_k > 1024 || ctrl_dim > 512 {
            return Err("invalid SPRJ dimensions".into());
        }

        let n_floats = raw_dim
            .checked_add(raw_dim.checked_mul(d_k).ok_or("sproj dim overflow")?)
            .and_then(|v| v.checked_add(raw_dim.checked_mul(ctrl_dim)?))
            .and_then(|v| v.checked_add(ctrl_dim))
            .ok_or("sproj size overflow")?;
        let expected_len = 12usize
            .checked_add(n_floats.checked_mul(4).ok_or("sproj bytes overflow")?)
            .and_then(|v| v.checked_add(4))
            .ok_or("sproj total len overflow")?;
        if data.len() != expected_len {
            return Err(format!(
                "sproj byte length mismatch: got {}, expected {expected_len}",
                data.len()
            ));
        }

        let stored_crc = u32::from_le_bytes([
            data[data.len() - 4],
            data[data.len() - 3],
            data[data.len() - 2],
            data[data.len() - 1],
        ]);
        let actual_crc = fnv1a_32(&data[..data.len() - 4]);
        if stored_crc != actual_crc {
            return Err("sproj FNV-1a checksum mismatch".into());
        }

        let mut pos = 12usize;
        let read_vec = |pos: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let sl = data.get(*pos..*pos + 4).ok_or("sproj unexpected EOF")?;
                out.push(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]));
                *pos += 4;
            }
            Ok(out)
        };

        let mu_key = read_vec(&mut pos, raw_dim)?;
        let w_key = read_vec(&mut pos, raw_dim * d_k)?;
        let w_ctrl = read_vec(&mut pos, raw_dim * ctrl_dim)?;
        let mu_ctrl = read_vec(&mut pos, ctrl_dim)?;

        Ok(Self {
            raw_dim,
            d_k,
            ctrl_dim,
            mu_key,
            w_key,
            w_ctrl,
            mu_ctrl,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let n_floats = self.mu_key.len() + self.w_key.len() + self.w_ctrl.len() + self.mu_ctrl.len();
        let mut out = Vec::with_capacity(12 + n_floats * 4 + 4);
        out.extend_from_slice(&SPRJ_MAGIC);
        out.extend_from_slice(&SPRJ_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.raw_dim as u16).to_le_bytes());
        out.extend_from_slice(&(self.d_k as u16).to_le_bytes());
        out.extend_from_slice(&(self.ctrl_dim as u16).to_le_bytes());
        for &v in &self.mu_key {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w_key {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w_ctrl {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.mu_ctrl {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let crc = fnv1a_32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Center a raw `raw_dim` embedding by subtracting `mu_key` and L2-normalizing
    /// (used when `d_k == raw_dim`, e.g. full-dim `384` without re-training projection weights).
    pub fn center_raw_key(&self, raw: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.raw_dim];
        let n = raw.len().min(self.raw_dim);
        for i in 0..n {
            out[i] = raw[i] - self.mu_key[i];
        }
        l2_normalize_inplace(&mut out);
        out
    }

    /// Project raw `raw_dim` embedding -> L2-normalized `d_k` retrieval key: `norm((raw - mu_key) @ W_key)`.
    pub fn project_key(&self, raw: &[f32]) -> Vec<f32> {
        if raw.len() != self.raw_dim {
            let mut out = vec![0.0f32; self.d_k];
            let n = raw.len().min(self.d_k);
            out[..n].copy_from_slice(&raw[..n]);
            l2_normalize_inplace(&mut out);
            return out;
        }
        let mut z = vec![0.0f32; self.d_k];
        for (i, (&rv, &mv)) in raw.iter().zip(self.mu_key.iter()).enumerate() {
            let diff = rv - mv;
            let row = &self.w_key[i * self.d_k..(i + 1) * self.d_k];
            for (acc, &w) in z.iter_mut().zip(row.iter()) {
                *acc += diff * w;
            }
        }
        l2_normalize_inplace(&mut z);
        z
    }

    /// Project raw `raw_dim` embedding -> centered `ctrl_dim` controller semantic vector:
    /// `norm((raw - mu_key) @ W_ctrl) - mu_ctrl`.
    pub fn project_ctrl(&self, raw: &[f32]) -> Vec<f32> {
        if raw.len() != self.raw_dim {
            let mut out = vec![0.0f32; self.ctrl_dim];
            let n = raw.len().min(self.ctrl_dim);
            out[..n].copy_from_slice(&raw[..n]);
            return out;
        }
        let mut z = vec![0.0f32; self.ctrl_dim];
        for (i, (&rv, &mv)) in raw.iter().zip(self.mu_key.iter()).enumerate() {
            let diff = rv - mv;
            let row = &self.w_ctrl[i * self.ctrl_dim..(i + 1) * self.ctrl_dim];
            for (acc, &w) in z.iter_mut().zip(row.iter()) {
                *acc += diff * w;
            }
        }
        l2_normalize_inplace(&mut z);
        for (v, &mc) in z.iter_mut().zip(self.mu_ctrl.iter()) {
            *v -= mc;
        }
        z
    }
}

#[inline]
pub fn l2_normalize_inplace(v: &mut [f32]) {
    let sum_sq: f32 = v.iter().map(|&x| x * x).sum();
    let inv = 1.0f32 / sum_sq.sqrt().max(1e-8);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_sproj_roundtrip_and_checksum() {
        let p = Projector {
            raw_dim: 4,
            d_k: 2,
            ctrl_dim: 2,
            mu_key: vec![0.1, 0.2, 0.3, 0.4],
            w_key: vec![1.0, 0.0, 0.0, 1.0, 0.5, -0.5, -0.5, 0.5],
            w_ctrl: vec![0.5, 0.5, -0.5, 0.5, 0.2, 0.3, 0.1, -0.2],
            mu_ctrl: vec![0.05, -0.05],
        };
        let bytes = p.to_bytes();
        let p2 = Projector::from_bytes(&bytes).unwrap();
        let raw = [0.5, 0.6, -0.2, 0.1];
        assert_eq!(p.project_key(&raw), p2.project_key(&raw));
        assert_eq!(p.project_ctrl(&raw), p2.project_ctrl(&raw));

        let mut bad = bytes.clone();
        bad[14] ^= 0x01;
        assert!(Projector::from_bytes(&bad).is_err());
    }
}
