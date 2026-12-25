//! Pure CPU 1.58-bit Residual BitLinear Controller (`{-1, 0, +1}`) with `.sbit` serialization.
//!
//! Matches `CPUNativeController` (`r2b_controller.py`) and `StandaloneTernaryController`
//! (`sense_memory_engine.py`) with zero floating-point multiplications on ternary weight matrices!

use crate::sbit::{
    SBIT_MAGIC, SBIT_VERSION, f16_to_f32, f32_to_f16, fnv1a_32, pack_trits_base3, unpack_trits_base3,
};
use crate::simd;

#[derive(Debug, Clone)]
pub struct TernaryController {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub ws_t: Vec<i8>, // length: in_dim (strictly in {-1, 0, +1})
    pub gs: f32,
    pub bs: f32,
    pub w1_t: Vec<i8>, // row-major: hidden_dim * in_dim
    pub g1: f32,
    pub b1: Vec<f32>,  // hidden_dim
    pub w2_t: Vec<i8>, // length: hidden_dim
    pub g2: f32,
    pub b2: f32,
    pub ln_w: Vec<f32>, // hidden_dim
    pub ln_b: Vec<f32>, // hidden_dim
    pub mu: Vec<f32>,   // in_dim
    pub sd: Vec<f32>,   // in_dim (clamped >= 0.15)
}

impl TernaryController {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_dim: usize,
        hidden_dim: usize,
        ws_t: Vec<i8>,
        gs: f32,
        bs: f32,
        w1_t: Vec<i8>,
        g1: f32,
        b1: Vec<f32>,
        w2_t: Vec<i8>,
        g2: f32,
        b2: f32,
        ln_w: Vec<f32>,
        ln_b: Vec<f32>,
        mu: Vec<f32>,
        sd: Vec<f32>,
    ) -> Result<Self, String> {
        if in_dim == 0 || in_dim > 256 || hidden_dim == 0 || hidden_dim > 128 {
            return Err(format!("invalid controller dims: in_dim={in_dim}, hidden_dim={hidden_dim}"));
        }
        if ws_t.len() != in_dim || w1_t.len() != hidden_dim * in_dim || w2_t.len() != hidden_dim {
            return Err("ternary weight dimension mismatch".into());
        }
        if b1.len() != hidden_dim || ln_w.len() != hidden_dim || ln_b.len() != hidden_dim {
            return Err("hidden bias/layernorm dimension mismatch".into());
        }
        if mu.len() != in_dim || sd.len() != in_dim {
            return Err("mu/sd dimension mismatch".into());
        }
        for &w in ws_t.iter().chain(w1_t.iter()).chain(w2_t.iter()) {
            if !(-1..=1).contains(&w) {
                return Err(format!("non-ternary weight detected: {w}"));
            }
        }
        for &f in [gs, bs, g1, g2, b2]
            .iter()
            .chain(b1.iter())
            .chain(ln_w.iter())
            .chain(ln_b.iter())
            .chain(mu.iter())
            .chain(sd.iter())
        {
            if !f.is_finite() {
                return Err("non-finite float parameter in controller".into());
            }
        }
        let sd_safe = sd.into_iter().map(|s| s.max(0.15)).collect();
        Ok(Self {
            in_dim,
            hidden_dim,
            ws_t,
            gs,
            bs,
            w1_t,
            g1,
            b1,
            w2_t,
            g2,
            b2,
            ln_w,
            ln_b,
            mu,
            sd: sd_safe,
        })
    }

    /// Safe embedding-agnostic 80->24->1 ternary prior for `--encoder-mode byo` (foreign vectors).
    /// Penalizes obvious log syntax (dim 66) and boosts rules/tickets/irreversible/high-lambda facts,
    /// with small deterministic hidden weights so online STE adapts immediately to foreign vector dims.
    pub fn new_byo_prior() -> Self {
        let in_dim = 80usize;
        let hidden_dim = 24usize;
        let mut ws_t = vec![0i8; in_dim];
        ws_t[66] = -1; // is_log
        ws_t[67] = 1;  // has_date_ticket
        ws_t[72] = 1;  // has_rule
        ws_t[74] = 1;  // is_irrev
        ws_t[75] = 1;  // lam_clamped

        // Deterministic sparse symmetry-breaking seed in w1_t/w2_t (no RNG crate needed)
        let mut w1_t = vec![0i8; hidden_dim * in_dim];
        for r in 0..hidden_dim {
            for c in 0..64 {
                let h = ((r * 131 + c * 37 + 17) % 11) as i8;
                if h == 0 {
                    w1_t[r * in_dim + c] = 1;
                } else if h == 1 {
                    w1_t[r * in_dim + c] = -1;
                }
            }
        }
        let w2_t: Vec<i8> = (0..hidden_dim)
            .map(|r| if r % 2 == 0 { 1 } else { -1 })
            .collect();

        Self {
            in_dim,
            hidden_dim,
            ws_t,
            gs: 0.55,
            bs: 0.30,
            w1_t,
            g1: 0.08,
            b1: vec![0.0; hidden_dim],
            w2_t,
            g2: 0.08,
            b2: 0.0,
            ln_w: vec![1.0; hidden_dim],
            ln_b: vec![0.0; hidden_dim],
            mu: vec![0.0; in_dim],
            sd: vec![1.0; in_dim],
        }
    }

    /// Exact packed model weight bytes (`ceil(n_trits / 5)` + FP16 biases/LN/scales = 559 B for 80->24->1).
    pub fn packed_weight_bytes(&self) -> usize {
        let n_trits = self.ws_t.len() + self.w1_t.len() + self.w2_t.len();
        n_trits.div_ceil(5) + (3 + 1 + self.b1.len() + 1 + self.ln_w.len() + self.ln_b.len()) * 2
    }

    pub fn macs_per_call(&self) -> usize {
        self.in_dim + self.in_dim * self.hidden_dim + self.hidden_dim
    }

    /// Zero-allocation CPU inference (for `in_dim <= 256`, `hidden_dim <= 128`).
    pub fn predict(&self, raw_x: &[f32]) -> f32 {
        self.predict_impl(raw_x, true)
    }

    pub fn predict_scalar(&self, raw_x: &[f32]) -> f32 {
        self.predict_impl(raw_x, false)
    }

    fn predict_impl(&self, raw_x: &[f32], use_simd: bool) -> f32 {
        debug_assert_eq!(raw_x.len(), self.in_dim);
        debug_assert!(self.in_dim <= 256 && self.hidden_dim <= 128);

        let mut x = [0.0f32; 256];
        let mut max_abs_x = 0.0f32;
        for (i, x_slot) in x.iter_mut().enumerate().take(self.in_dim) {
            let rv = raw_x.get(i).copied().unwrap_or(0.0);
            let clean = if rv.is_finite() { rv } else { 0.0 };
            let v = ((clean - self.mu[i]) / self.sd[i]).clamp(-6.0, 6.0);
            *x_slot = v;
            let a = v.abs();
            if a > max_abs_x {
                max_abs_x = a;
            }
        }
        let sx = (max_abs_x as f64) / 127.0 + 1e-8;
        let mut xi = [0i32; 256];
        for i in 0..self.in_dim {
            xi[i] = ((x[i] as f64) / sx).round_ties_even().clamp(-127.0, 127.0) as i32;
        }
        let xi_s = &xi[..self.in_dim];

        // Residual skip path: multiplication-free ternary add/sub!
        let dot_s = if use_simd {
            simd::ternary_dot_addsub(&self.ws_t, xi_s)
        } else {
            simd::scalar_ternary_dot_addsub(&self.ws_t, xi_s)
        };
        let z_lin = ((dot_s as f64) * ((self.gs as f64) * sx) + (self.bs as f64)) as f32;

        // Hidden BitLinear layer
        let mut h = [0.0f32; 128];
        let scale1 = ((self.g1 as f64) * sx) as f32;
        let mut mean_h = 0.0f32;
        for (r, h_slot) in h.iter_mut().enumerate().take(self.hidden_dim) {
            let row = &self.w1_t[r * self.in_dim..(r + 1) * self.in_dim];
            let acc = if use_simd {
                simd::ternary_dot_addsub(row, xi_s)
            } else {
                simd::scalar_ternary_dot_addsub(row, xi_s)
            };
            let val = (acc as f32) * scale1 + self.b1[r];
            *h_slot = val;
            mean_h += val;
        }
        let hd = self.hidden_dim as f32;
        mean_h /= hd;

        let mut var_h = 0.0f32;
        for &hv in h.iter().take(self.hidden_dim) {
            let d = hv - mean_h;
            var_h += d * d;
        }
        let inv_std = 1.0 / (var_h / hd + 1e-5).sqrt();

        let mut max_abs_h = 0.0f32;
        for (r, h_slot) in h.iter_mut().enumerate().take(self.hidden_dim) {
            let v = ((*h_slot - mean_h) * inv_std * self.ln_w[r] + self.ln_b[r]).max(0.0);
            *h_slot = v;
            if v > max_abs_h {
                max_abs_h = v;
            }
        }

        let sh = (max_abs_h as f64) / 127.0 + 1e-8;
        let mut hi = [0i32; 128];
        for r in 0..self.hidden_dim {
            hi[r] = ((h[r] as f64) / sh).round_ties_even().clamp(-127.0, 127.0) as i32;
        }
        let dot_2 = if use_simd {
            simd::ternary_dot_addsub(&self.w2_t, &hi[..self.hidden_dim])
        } else {
            simd::scalar_ternary_dot_addsub(&self.w2_t, &hi[..self.hidden_dim])
        };
        let z_nl = ((dot_2 as f64) * ((self.g2 as f64) * sh) + (self.b2 as f64)) as f32;
        let z = (z_lin + 0.5 * z_nl).clamp(-20.0, 20.0);
        let prob = 1.0 / (1.0 + (-z).exp());
        if prob.is_finite() { prob } else { 0.0 }
    }

    /// Serialize to compact binary `.sbit` bytes (5-trit packed + FP16 aux + FNV-1a checksum).
    pub fn to_sbit_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.packed_weight_bytes() + self.in_dim * 8 + 32);
        buf.extend_from_slice(&SBIT_MAGIC);
        buf.push(SBIT_VERSION);
        buf.push(0u8);
        buf.extend_from_slice(&(self.in_dim as u16).to_le_bytes());
        buf.extend_from_slice(&(self.hidden_dim as u16).to_le_bytes());

        buf.extend_from_slice(&pack_trits_base3(&self.ws_t));
        buf.extend_from_slice(&pack_trits_base3(&self.w1_t));
        buf.extend_from_slice(&pack_trits_base3(&self.w2_t));

        for &v in &[self.gs, self.g1, self.g2, self.bs, self.b2] {
            buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        for &v in self.b1.iter().chain(self.ln_w.iter()).chain(self.ln_b.iter()) {
            buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        for &v in self.mu.iter().chain(self.sd.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let csum = fnv1a_32(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Deserialize from `.sbit` binary bytes with strict magic/version/checksum verification.
    pub fn from_sbit_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 14 {
            return Err("sbit: file too small".into());
        }
        if data[0..4] != SBIT_MAGIC {
            return Err("sbit: invalid magic header".into());
        }
        if data[4] != SBIT_VERSION {
            return Err(format!("sbit: unsupported version {}", data[4]));
        }
        let body_len = data.len() - 4;
        let expected_csum = u32::from_le_bytes([
            data[body_len],
            data[body_len + 1],
            data[body_len + 2],
            data[body_len + 3],
        ]);
        let got_csum = fnv1a_32(&data[..body_len]);
        if got_csum != expected_csum {
            return Err(format!("sbit: checksum mismatch ({got_csum:#x} != {expected_csum:#x})"));
        }

        let in_dim = u16::from_le_bytes([data[6], data[7]]) as usize;
        let hidden_dim = u16::from_le_bytes([data[8], data[9]]) as usize;
        if in_dim == 0 || in_dim > 256 || hidden_dim == 0 || hidden_dim > 128 {
            return Err(format!("sbit: invalid dims in_dim={in_dim}, hidden_dim={hidden_dim}"));
        }
        let mut pos = 10usize;

        let read_trits = |pos: &mut usize, count: usize| -> Result<Vec<i8>, String> {
            let nb = count.div_ceil(5);
            if *pos + nb > body_len {
                return Err("sbit: truncated ternary weights".into());
            }
            let v = unpack_trits_base3(&data[*pos..*pos + nb], count)?;
            *pos += nb;
            Ok(v)
        };
        let ws_t = read_trits(&mut pos, in_dim)?;
        let w1_t = read_trits(&mut pos, hidden_dim * in_dim)?;
        let w2_t = read_trits(&mut pos, hidden_dim)?;

        let read_f16s = |pos: &mut usize, count: usize| -> Result<Vec<f32>, String> {
            if *pos + count * 2 > body_len {
                return Err("sbit: truncated f16 params".into());
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let u = u16::from_le_bytes([data[*pos], data[*pos + 1]]);
                *pos += 2;
                out.push(f16_to_f32(u));
            }
            Ok(out)
        };
        let scalars = read_f16s(&mut pos, 5)?;
        let (gs, g1, g2, bs, b2) = (scalars[0], scalars[1], scalars[2], scalars[3], scalars[4]);
        let b1 = read_f16s(&mut pos, hidden_dim)?;
        let ln_w = read_f16s(&mut pos, hidden_dim)?;
        let ln_b = read_f16s(&mut pos, hidden_dim)?;

        let read_f32s = |pos: &mut usize, count: usize| -> Result<Vec<f32>, String> {
            if *pos + count * 4 > body_len {
                return Err("sbit: truncated f32 stats".into());
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let v = f32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
                *pos += 4;
                out.push(v);
            }
            Ok(out)
        };
        let mu = read_f32s(&mut pos, in_dim)?;
        let sd = read_f32s(&mut pos, in_dim)?;
        if pos != body_len {
            return Err(format!("sbit: trailing garbage bytes ({pos} != {body_len})"));
        }

        Self::new(in_dim, hidden_dim, ws_t, gs, bs, w1_t, g1, b1, w2_t, g2, b2, ln_w, ln_b, mu, sd)
    }
}
