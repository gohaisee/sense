//! Ultra-compact searchable bit-key & INT8 codecs matching `r2b_bitpointer.py` bit-for-bit.

use crate::simd;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    SimHash1Bit,
    Ternary158Bit,
    Asym2Bit,
}

impl Codec {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "simhash_1bit" => Ok(Self::SimHash1Bit),
            "ternary_158bit" => Ok(Self::Ternary158Bit),
            "asym_2bit" => Ok(Self::Asym2Bit),
            _ => Err(format!("unknown codec: {name}")),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SimHash1Bit => "simhash_1bit",
            Self::Ternary158Bit => "ternary_158bit",
            Self::Asym2Bit => "asym_2bit",
        }
    }

    /// Exact serialized POINTER key bytes (excluding 4B external ptr + 4B meta).
    #[inline]
    pub fn ptr_key_bytes(&self, d_k: usize) -> usize {
        debug_assert!(d_k.is_multiple_of(8));
        match self {
            Self::SimHash1Bit => d_k / 8,
            Self::Ternary158Bit | Self::Asym2Bit => 2 * (d_k / 8),
        }
    }

    /// Exact serialized POINTER slot bytes (searchable bit-key + 4B ptr + 4B meta).
    #[inline]
    pub fn ptr_slot_bytes(&self, d_k: usize) -> usize {
        self.ptr_key_bytes(d_k) + 8
    }
}

/// Exact serialized LOCK slot bytes: INT8 key (`d_k` B) + compact payload (`56` B) + meta (`8` B).
#[inline]
pub fn lock_slot_bytes(d_k: usize) -> usize {
    d_k + 64
}

/// Round-half-to-even matching `numpy.rint`.
#[inline]
pub fn rint_f32(x: f32) -> f32 {
    x.round_ties_even()
}

/// Exact linear-interpolated percentile matching `numpy.percentile(vals, q)` for `q in [0, 100]`.
pub fn percentile_f32(vals: &[f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n == 1 {
        return s[0];
    }
    let pos = (q / 100.0) * ((n - 1) as f32);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let frac = pos - (lo as f32);
    s[lo] + frac * (s[hi] - s[lo])
}

/// Pack MSB-first bits into bytes, matching `numpy.packbits` bit-for-bit!
#[inline]
fn packbits_msb(bits: &[u8], out: &mut [u8]) {
    debug_assert_eq!(bits.len(), out.len() * 8);
    for (byte_idx, out_b) in out.iter_mut().enumerate() {
        let base = byte_idx * 8;
        let mut b = 0u8;
        for bit in 0..8 {
            if bits[base + bit] != 0 {
                b |= 1u8 << (7 - bit);
            }
        }
        *out_b = b;
    }
}

/// Sanitize NaN / ±Inf to 0.0 (zero cost on finite values, prevents UB/NaN propagation).
#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Encode unit vector into INT8 `[-127, 127]` (`d_k` bytes) matching `encode_lock_key_int8`.
pub fn encode_lock_key_int8(vec: &[f32], out: &mut [i8]) {
    debug_assert_eq!(vec.len(), out.len());
    let mut mx = 0.0f32;
    for &raw in vec {
        let a = sanitize_f32(raw).abs();
        if a > mx {
            mx = a;
        }
    }
    if mx == 0.0 {
        out.fill(0);
        return;
    }
    let denom = mx + 1e-8f32;
    for (dst, &raw) in out.iter_mut().zip(vec.iter()) {
        let v = sanitize_f32(raw);
        let q = rint_f32((v / denom) * 127.0).clamp(-127.0, 127.0);
        *dst = q as i8;
    }
}

/// Encode unit vector into compact uint8 byte buffer matching `encode_ptr_key`.
pub fn encode_ptr_key(vec: &[f32], codec: Codec, out: &mut [u8]) {
    let d_k = vec.len();
    debug_assert_eq!(out.len(), codec.ptr_key_bytes(d_k));
    match codec {
        Codec::SimHash1Bit => {
            let mut bits = [0u8; 512];
            let bslice = &mut bits[..d_k];
            for (dst, &raw) in bslice.iter_mut().zip(vec.iter()) {
                *dst = u8::from(sanitize_f32(raw) >= 0.0);
            }
            packbits_msb(bslice, out);
        }
        Codec::Ternary158Bit => {
            let nb = d_k / 8;
            let mut abs_v = [0.0f32; 512];
            for (dst, &raw) in abs_v[..d_k].iter_mut().zip(vec.iter()) {
                *dst = sanitize_f32(raw).abs();
            }
            let thr = percentile_f32(&abs_v[..d_k], 33.3);
            let mut pos = [0u8; 512];
            let mut neg = [0u8; 512];
            for i in 0..d_k {
                let v = sanitize_f32(vec[i]);
                pos[i] = u8::from(v >= thr);
                neg[i] = u8::from(v <= -thr);
            }
            packbits_msb(&pos[..d_k], &mut out[..nb]);
            packbits_msb(&neg[..d_k], &mut out[nb..2 * nb]);
        }
        Codec::Asym2Bit => {
            let n = d_k as f64;
            let mean: f64 = vec.iter().map(|&raw| sanitize_f32(raw) as f64).sum::<f64>() / n;
            let var: f64 = vec
                .iter()
                .map(|&raw| {
                    let d = (sanitize_f32(raw) as f64) - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let sd = var.sqrt() + 1e-8f64;
            for (bi, out_b) in out.iter_mut().enumerate() {
                let base = bi * 4;
                let mut packed = 0u8;
                for k in 0..4 {
                    let vn = (sanitize_f32(vec[base + k]) as f64) / sd;
                    let code: u8 = if vn >= 0.98 {
                        3
                    } else if vn >= 0.0 {
                        2
                    } else if vn >= -0.98 {
                        1
                    } else {
                        0
                    };
                    packed |= code << (2 * k);
                }
                *out_b = packed;
            }
        }
    }
}

/// Precomputed stack-friendly query representation (ZERO heap allocation for d_k <= 512!).
pub struct QueryRepr {
    pub d_k: usize,
    pub codec: Codec,
    pub q_int8: [i8; 512],
    pub q_norm_i8: f32,
    pub q_bits: [u8; 64],
    pub q_pos: [u8; 64],
    pub q_neg: [u8; 64],
    pub q_nnz: i32,
}

impl QueryRepr {
    pub fn prepare(query_vec: &[f32], codec: Codec) -> Self {
        let d_k = (query_vec.len().min(512) / 8) * 8;
        let mut qr = Self {
            d_k,
            codec,
            q_int8: [0i8; 512],
            q_norm_i8: 1.0,
            q_bits: [0u8; 64],
            q_pos: [0u8; 64],
            q_neg: [0u8; 64],
            q_nnz: 0,
        };
        if d_k == 0 {
            return qr;
        }
        let q_slice = &query_vec[..d_k];
        encode_lock_key_int8(q_slice, &mut qr.q_int8[..d_k]);
        let nsq = simd::int8_norm_sq_i32(&qr.q_int8[..d_k]);
        qr.q_norm_i8 = (nsq as f32).sqrt() + 1e-8;

        let nb = d_k / 8;
        match codec {
            Codec::SimHash1Bit => {
                encode_ptr_key(q_slice, Codec::SimHash1Bit, &mut qr.q_bits[..nb]);
            }
            Codec::Ternary158Bit => {
                let mut tmp = [0u8; 128];
                encode_ptr_key(q_slice, Codec::Ternary158Bit, &mut tmp[..2 * nb]);
                qr.q_pos[..nb].copy_from_slice(&tmp[..nb]);
                qr.q_neg[..nb].copy_from_slice(&tmp[nb..2 * nb]);
                let mut nnz = 0u32;
                for i in 0..nb {
                    nnz += qr.q_pos[i].count_ones() + qr.q_neg[i].count_ones();
                }
                qr.q_nnz = nnz as i32;
            }
            Codec::Asym2Bit => {}
        }
        qr
    }

    #[inline]
    pub fn score_lock_key(&self, k_i8: &[i8], k_norm_i8: f32) -> f32 {
        let dot = simd::int8_dot_i32(k_i8, &self.q_int8[..self.d_k]) as f32;
        dot / (k_norm_i8 * self.q_norm_i8)
    }

    #[inline]
    pub fn score_ptr_key(&self, k_u8: &[u8]) -> f32 {
        let nb = self.d_k / 8;
        match self.codec {
            Codec::SimHash1Bit => {
                let ham = simd::simhash_hamming_u8(k_u8, &self.q_bits[..nb]) as f32;
                (core::f32::consts::PI * ham / (self.d_k as f32)).cos()
            }
            Codec::Ternary158Bit => {
                let (same, opp, k_nnz) = simd::ternary_counts_u8(
                    &k_u8[..nb],
                    &k_u8[nb..2 * nb],
                    &self.q_pos[..nb],
                    &self.q_neg[..nb],
                );
                let denom = ((k_nnz.max(1) as f32) * (self.q_nnz.max(1) as f32)).sqrt();
                ((same - opp) as f32) / denom
            }
            Codec::Asym2Bit => {
                let (dot, kn2) = simd::asym2b_dot_i32(k_u8, &self.q_int8[..self.d_k]);
                let knorm = (kn2 as f32).sqrt() + 1e-8;
                (dot as f32) / (knorm * self.q_norm_i8)
            }
        }
    }

    #[inline]
    pub fn score_ptr_key_scalar(&self, k_u8: &[u8]) -> f32 {
        let nb = self.d_k / 8;
        match self.codec {
            Codec::SimHash1Bit => {
                let ham = simd::scalar_simhash_hamming_u8(k_u8, &self.q_bits[..nb]) as f32;
                (core::f32::consts::PI * ham / (self.d_k as f32)).cos()
            }
            Codec::Ternary158Bit => {
                let (same, opp, k_nnz) = simd::scalar_ternary_counts_u8(
                    &k_u8[..nb],
                    &k_u8[nb..2 * nb],
                    &self.q_pos[..nb],
                    &self.q_neg[..nb],
                );
                let denom = ((k_nnz.max(1) as f32) * (self.q_nnz.max(1) as f32)).sqrt();
                ((same - opp) as f32) / denom
            }
            Codec::Asym2Bit => {
                let (dot, kn2) = simd::scalar_asym2b_dot_i32(k_u8, &self.q_int8[..self.d_k]);
                let knorm = (kn2 as f32).sqrt() + 1e-8;
                (dot as f32) / (knorm * self.q_norm_i8)
            }
        }
    }
}
