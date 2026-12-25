//! Compact `.sbit` binary format for 5-trit packed 1.58-bit Residual BitLinear weights (~559 B).
//!
//! Layout (all little-endian):
//!   - magic: `[u8; 4]` = `b"SBIT"`
//!   - version: `u8` = `1`
//!   - flags: `u8` = `0`
//!   - in_dim: `u16`
//!   - hidden_dim: `u16`
//!   - packed base-3 ternary weights (`ceil(N / 5)` bytes each for `ws`, `w1`, `w2`)
//!   - IEEE-754 `f16` (u16) scales `[gs, g1, g2]`, `bs[1]`, `b1[hid]`, `b2[1]`, `ln_w[hid]`, `ln_b[hid]`
//!   - `f32` normalization stats `mu[in_dim]`, `sd[in_dim]`
//!   - trailing FNV-1a 32-bit checksum over all preceding bytes.

pub const SBIT_MAGIC: [u8; 4] = *b"SBIT";
pub const SBIT_VERSION: u8 = 1;

/// Pack int8 ternary array in `{-1, 0, +1}` into exact 5-trits-per-byte base-3 buffer.
pub fn pack_trits_base3(trits: &[i8]) -> Vec<u8> {
    let n_bytes = trits.len().div_ceil(5);
    let mut out = Vec::with_capacity(n_bytes);
    for chunk in trits.chunks(5) {
        let mut p = 0u16;
        let mut mul = 1u16;
        for idx in 0..5 {
            let t = if idx < chunk.len() { chunk[idx] } else { 0 };
            debug_assert!((-1..=1).contains(&t), "ternary weight out of {{-1,0,+1}}: {t}");
            p += ((t + 1) as u16) * mul;
            mul *= 3;
        }
        out.push(p as u8);
    }
    out
}

/// Unpack 5-trits-per-byte base-3 buffer back to `len` int8 values in `{-1, 0, +1}`.
pub fn unpack_trits_base3(packed: &[u8], len: usize) -> Result<Vec<i8>, String> {
    let need = len.div_ceil(5);
    if packed.len() < need {
        return Err(format!("sbit: packed buffer too short ({} < {need})", packed.len()));
    }
    let mut out = Vec::with_capacity(len);
    for &byte in &packed[..need] {
        let mut p = byte as u16;
        for _ in 0..5 {
            if out.len() == len {
                break;
            }
            let d = (p % 3) as i8 - 1;
            p /= 3;
            out.push(d);
        }
    }
    Ok(out)
}

/// Portable IEEE-754 binary16 -> f32 conversion (zero external deps, safe Rust).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let m_norm = m & 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m_norm << 13));
    }
    if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f_exp | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Portable f32 -> IEEE-754 binary16 conversion (round-to-nearest-even).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;

    if exp == 128 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    if exp > 15 {
        return sign | 0x7C00; // overflow -> inf
    }
    if exp < -24 {
        return sign; // underflow -> 0
    }
    if exp < -14 {
        // Subnormal
        let shift = (-14 - exp) as u32;
        let m = (mant | 0x0080_0000) >> (shift + 13);
        return sign | (m as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0FFF) != 0);
    let mut h_mant = (mant >> 13) as u16;
    if round_bit == 1 && (sticky == 1 || (h_mant & 1) == 1) {
        h_mant += 1;
    }
    sign | h_exp.wrapping_add(h_mant)
}

pub fn fnv1a_32(data: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_trit_packing_and_f16_roundtrip() {
        let trits: Vec<i8> = (0..1999).map(|i| ((i * 7 + 3) % 3) as i8 - 1).collect();
        let p = pack_trits_base3(&trits);
        assert_eq!(p.len(), trits.len().div_ceil(5));
        let u = unpack_trits_base3(&p, trits.len()).unwrap();
        assert_eq!(trits, u);

        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.125, -3.5, 0.001953125, 42.25] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= 0.02, "f16 mismatch for {v}: got {back}");
        }
    }
}
