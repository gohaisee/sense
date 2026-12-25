//! Hardware SIMD kernels (ARM64 NEON, x86_64 AVX2, and portable scalar fallback).
//!
//! This is the ONLY module in `sense-core` permitted to use `unsafe` intrinsics.
//! Every SIMD kernel is strictly verified against its scalar reference in unit & property tests.

#![allow(unsafe_code)]

// ---------------------------------------------------------------------------
// Portable Scalar Reference Kernels (exact ground truth for all platforms & WASM)
// ---------------------------------------------------------------------------

#[inline]
pub fn scalar_simhash_hamming_u8(a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let mut dist = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dist += (x ^ y).count_ones();
    }
    dist
}

/// Returns `(same_bits, opp_bits, k_nnz)` for dual-bitmask 1.58-bit ternary keys.
#[inline]
pub fn scalar_ternary_counts_u8(
    k_pos: &[u8],
    k_neg: &[u8],
    q_pos: &[u8],
    q_neg: &[u8],
) -> (i32, i32, i32) {
    let n = k_pos.len().min(k_neg.len()).min(q_pos.len()).min(q_neg.len());
    let mut same = 0u32;
    let mut opp = 0u32;
    let mut nnz = 0u32;
    for i in 0..n {
        let kp = k_pos[i];
        let kn = k_neg[i];
        let qp = q_pos[i];
        let qn = q_neg[i];
        same += (kp & qp).count_ones() + (kn & qn).count_ones();
        opp += (kp & qn).count_ones() + (kn & qp).count_ones();
        nnz += kp.count_ones() + kn.count_ones();
    }
    (same as i32, opp as i32, nnz as i32)
}

#[inline]
pub fn scalar_int8_dot_i32(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i32) * (y as i32);
    }
    acc
}

#[inline]
pub fn scalar_int8_norm_sq_i32(a: &[i8]) -> i32 {
    let mut acc = 0i32;
    for &x in a {
        let v = x as i32;
        acc += v * v;
    }
    acc
}

/// Unpack 2-bit asymmetric codes (`{0,1,2,3} -> {-3,-1,+1,+3}`) and compute dot with INT8 query.
/// Returns `(dot_i32, k_norm_sq_i32)`.
#[inline]
pub fn scalar_asym2b_dot_i32(k_packed: &[u8], q_i8: &[i8]) -> (i32, i32) {
    const LUT: [i32; 4] = [-3, -1, 1, 3];
    let n_bytes = k_packed.len().min(q_i8.len() / 4);
    let mut dot = 0i32;
    let mut kn2 = 0i32;
    for (bi, &byte) in k_packed[..n_bytes].iter().enumerate() {
        let base = bi * 4;
        let v0 = LUT[(byte & 0x03) as usize];
        let v1 = LUT[((byte >> 2) & 0x03) as usize];
        let v2 = LUT[((byte >> 4) & 0x03) as usize];
        let v3 = LUT[((byte >> 6) & 0x03) as usize];
        dot += v0 * (q_i8[base] as i32)
            + v1 * (q_i8[base + 1] as i32)
            + v2 * (q_i8[base + 2] as i32)
            + v3 * (q_i8[base + 3] as i32);
        kn2 += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    (dot, kn2)
}

/// Multiplication-free ternary matrix-vector product: `w_row in {-1, 0, +1}`, `x in i32`.
#[inline]
pub fn scalar_ternary_dot_addsub(w_row: &[i8], x_i32: &[i32]) -> i32 {
    debug_assert_eq!(w_row.len(), x_i32.len());
    let mut acc = 0i32;
    for (&w, &x) in w_row.iter().zip(x_i32.iter()) {
        if w > 0 {
            acc += x;
        } else if w < 0 {
            acc -= x;
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// ARM64 NEON Hardware SIMD Kernels (Native on Apple M4 Pro!)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[inline]
    pub fn simhash_hamming_u8(a: &[u8], b: &[u8]) -> u32 {
        let n = a.len().min(b.len());
        if n == 16 {
            return unsafe {
                let va = vld1q_u8(a.as_ptr());
                let vb = vld1q_u8(b.as_ptr());
                vaddvq_u8(vcntq_u8(veorq_u8(va, vb))) as u32
            };
        }
        let mut i = 0usize;
        let mut total = 0u32;
        unsafe {
            let mut acc_u16 = vdupq_n_u16(0);
            while i + 16 <= n {
                let va = vld1q_u8(a.as_ptr().add(i));
                let vb = vld1q_u8(b.as_ptr().add(i));
                let cnt = vcntq_u8(veorq_u8(va, vb));
                acc_u16 = vpadalq_u8(acc_u16, cnt);
                i += 16;
            }
            total += vaddlvq_u16(acc_u16);
        }
        while i < n {
            total += (a[i] ^ b[i]).count_ones();
            i += 1;
        }
        total
    }

    #[inline]
    pub fn ternary_counts_u8(
        k_pos: &[u8],
        k_neg: &[u8],
        q_pos: &[u8],
        q_neg: &[u8],
    ) -> (i32, i32, i32) {
        let n = k_pos.len().min(k_neg.len()).min(q_pos.len()).min(q_neg.len());
        // Fast path for d_k=128 (nb=16 bytes = 1 NEON register, max sum per lane = 16, total <= 128 < 255!)
        if n == 16 {
            return unsafe {
                let kp = vld1q_u8(k_pos.as_ptr());
                let kn = vld1q_u8(k_neg.as_ptr());
                let qp = vld1q_u8(q_pos.as_ptr());
                let qn = vld1q_u8(q_neg.as_ptr());
                let same = vaddvq_u8(vaddq_u8(
                    vcntq_u8(vandq_u8(kp, qp)),
                    vcntq_u8(vandq_u8(kn, qn)),
                )) as i32;
                let opp = vaddvq_u8(vaddq_u8(
                    vcntq_u8(vandq_u8(kp, qn)),
                    vcntq_u8(vandq_u8(kn, qp)),
                )) as i32;
                let nnz = vaddvq_u8(vaddq_u8(vcntq_u8(kp), vcntq_u8(kn))) as i32;
                (same, opp, nnz)
            };
        }
        let mut i = 0usize;
        let mut same = 0u32;
        let mut opp = 0u32;
        let mut nnz = 0u32;
        unsafe {
            let mut acc_same = vdupq_n_u16(0);
            let mut acc_opp = vdupq_n_u16(0);
            let mut acc_nnz = vdupq_n_u16(0);
            while i + 16 <= n {
                let kp = vld1q_u8(k_pos.as_ptr().add(i));
                let kn = vld1q_u8(k_neg.as_ptr().add(i));
                let qp = vld1q_u8(q_pos.as_ptr().add(i));
                let qn = vld1q_u8(q_neg.as_ptr().add(i));

                let s1 = vcntq_u8(vandq_u8(kp, qp));
                let s2 = vcntq_u8(vandq_u8(kn, qn));
                let o1 = vcntq_u8(vandq_u8(kp, qn));
                let o2 = vcntq_u8(vandq_u8(kn, qp));
                let n1 = vcntq_u8(kp);
                let n2 = vcntq_u8(kn);

                acc_same = vpadalq_u8(acc_same, vaddq_u8(s1, s2));
                acc_opp = vpadalq_u8(acc_opp, vaddq_u8(o1, o2));
                acc_nnz = vpadalq_u8(acc_nnz, vaddq_u8(n1, n2));
                i += 16;
            }
            same += vaddlvq_u16(acc_same);
            opp += vaddlvq_u16(acc_opp);
            nnz += vaddlvq_u16(acc_nnz);
        }
        while i < n {
            let kp = k_pos[i];
            let kn = k_neg[i];
            let qp = q_pos[i];
            let qn = q_neg[i];
            same += (kp & qp).count_ones() + (kn & qn).count_ones();
            opp += (kp & qn).count_ones() + (kn & qp).count_ones();
            nnz += kp.count_ones() + kn.count_ones();
            i += 1;
        }
        (same as i32, opp as i32, nnz as i32)
    }

    #[inline]
    pub fn int8_dot_i32(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut total = 0i32;
        unsafe {
            let mut acc = vdupq_n_s32(0);
            while i + 16 <= n {
                let va = vld1q_s8(a.as_ptr().add(i));
                let vb = vld1q_s8(b.as_ptr().add(i));
                let lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
                let hi = vmull_high_s8(va, vb);
                acc = vpadalq_s16(acc, lo);
                acc = vpadalq_s16(acc, hi);
                i += 16;
            }
            total += vaddvq_s32(acc);
        }
        while i < n {
            total += (a[i] as i32) * (b[i] as i32);
            i += 1;
        }
        total
    }

    #[inline]
    pub fn int8_norm_sq_i32(a: &[i8]) -> i32 {
        int8_dot_i32(a, a)
    }

    /// Branchless NEON ternary dot product using sign-masked add/sub (ZERO float ops!).
    #[inline]
    pub fn ternary_dot_addsub(w_row: &[i8], x_i32: &[i32]) -> i32 {
        let n = w_row.len().min(x_i32.len());
        let mut i = 0usize;
        let mut total = 0i32;
        unsafe {
            let mut acc = vdupq_n_s32(0);
            let zero_s32 = vdupq_n_s32(0);
            while i + 4 <= n {
                // Load 4 ternary weights {-1, 0, +1} -> widen to i32x4
                let w_arr = [
                    w_row[i] as i32,
                    w_row[i + 1] as i32,
                    w_row[i + 2] as i32,
                    w_row[i + 3] as i32,
                ];
                let vw = vld1q_s32(w_arr.as_ptr());
                let vx = vld1q_s32(x_i32.as_ptr().add(i));
                let pos_mask = vcgtq_s32(vw, zero_s32);
                let neg_mask = vcltq_s32(vw, zero_s32);
                let pos_x = vandq_s32(vx, vreinterpretq_s32_u32(pos_mask));
                let neg_x = vandq_s32(vx, vreinterpretq_s32_u32(neg_mask));
                acc = vaddq_s32(acc, pos_x);
                acc = vsubq_s32(acc, neg_x);
                i += 4;
            }
            total += vaddvq_s32(acc);
        }
        while i < n {
            let w = w_row[i];
            if w > 0 {
                total += x_i32[i];
            } else if w < 0 {
                total -= x_i32[i];
            }
            i += 1;
        }
        total
    }
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 Runtime-Dispatched SIMD Kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn popcnt256_avx2(v: __m256i) -> u32 {
        // Harley-Seal / nibble-LUT 256-bit popcount in AVX2
        let lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0f);
        let lo = _mm256_and_si256(v, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
        let cnt = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, lo),
            _mm256_shuffle_epi8(lut, hi),
        );
        let sad = _mm256_sad_epu8(cnt, _mm256_setzero_si256());
        let hi128 = _mm256_extracti128_si256(sad, 1);
        let lo128 = _mm256_castsi256_si128(sad);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        _mm_cvtsi128_si64(_mm_add_epi64(sum128, hi64)) as u32
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn simhash_hamming_u8(a: &[u8], b: &[u8]) -> u32 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut total = 0u32;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n <= a.len(), b.len()` and AVX2 is enabled by `target_feature`.
            unsafe {
                let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
                let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
                total += popcnt256_avx2(_mm256_xor_si256(va, vb));
            }
            i += 32;
        }
        while i < n {
            total += (a[i] ^ b[i]).count_ones();
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn ternary_counts_u8(
        k_pos: &[u8],
        k_neg: &[u8],
        q_pos: &[u8],
        q_neg: &[u8],
    ) -> (i32, i32, i32) {
        let n = k_pos.len().min(k_neg.len()).min(q_pos.len()).min(q_neg.len());
        let mut i = 0usize;
        let mut same = 0u32;
        let mut opp = 0u32;
        let mut nnz = 0u32;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` for all four slices and AVX2 is enabled by `target_feature`.
            unsafe {
                let kp = _mm256_loadu_si256(k_pos.as_ptr().add(i) as *const __m256i);
                let kn = _mm256_loadu_si256(k_neg.as_ptr().add(i) as *const __m256i);
                let qp = _mm256_loadu_si256(q_pos.as_ptr().add(i) as *const __m256i);
                let qn = _mm256_loadu_si256(q_neg.as_ptr().add(i) as *const __m256i);
                same += popcnt256_avx2(_mm256_and_si256(kp, qp))
                    + popcnt256_avx2(_mm256_and_si256(kn, qn));
                opp += popcnt256_avx2(_mm256_and_si256(kp, qn))
                    + popcnt256_avx2(_mm256_and_si256(kn, qp));
                nnz += popcnt256_avx2(kp) + popcnt256_avx2(kn);
            }
            i += 32;
        }
        while i < n {
            same += (k_pos[i] & q_pos[i]).count_ones() + (k_neg[i] & q_neg[i]).count_ones();
            opp += (k_pos[i] & q_neg[i]).count_ones() + (k_neg[i] & q_pos[i]).count_ones();
            nnz += k_pos[i].count_ones() + k_neg[i].count_ones();
            i += 1;
        }
        (same as i32, opp as i32, nnz as i32)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn int8_dot_i32(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let mut i = 0usize;
        let mut acc = _mm256_setzero_si256();
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= a.len(), b.len()` and AVX2 is enabled by `target_feature`.
            unsafe {
                let va16 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i));
                let vb16 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().add(i) as *const __m128i));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va16, vb16));
            }
            i += 16;
        }
        let mut buf = [0i32; 8];
        // SAFETY: `buf` is 32 bytes (8 x i32), valid for unaligned 256-bit store.
        unsafe {
            _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
        }
        let mut total: i32 = buf.iter().sum();
        while i < n {
            total += (a[i] as i32) * (b[i] as i32);
            i += 1;
        }
        total
    }
}

// ---------------------------------------------------------------------------
// Public Auto-Dispatched SIMD API
// ---------------------------------------------------------------------------

pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "arm64_neon"
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            "x86_64_avx2"
        } else {
            "scalar"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

#[inline]
pub fn simhash_hamming_u8(a: &[u8], b: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::simhash_hamming_u8(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { avx2::simhash_hamming_u8(a, b) };
        }
        scalar_simhash_hamming_u8(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar_simhash_hamming_u8(a, b)
    }
}

#[inline]
pub fn ternary_counts_u8(
    k_pos: &[u8],
    k_neg: &[u8],
    q_pos: &[u8],
    q_neg: &[u8],
) -> (i32, i32, i32) {
    #[cfg(target_arch = "aarch64")]
    {
        neon::ternary_counts_u8(k_pos, k_neg, q_pos, q_neg)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { avx2::ternary_counts_u8(k_pos, k_neg, q_pos, q_neg) };
        }
        scalar_ternary_counts_u8(k_pos, k_neg, q_pos, q_neg)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar_ternary_counts_u8(k_pos, k_neg, q_pos, q_neg)
    }
}

#[inline]
pub fn int8_dot_i32(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::int8_dot_i32(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { avx2::int8_dot_i32(a, b) };
        }
        scalar_int8_dot_i32(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar_int8_dot_i32(a, b)
    }
}

#[inline]
pub fn int8_norm_sq_i32(a: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::int8_norm_sq_i32(a)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        int8_dot_i32(a, a)
    }
}

#[inline]
pub fn asym2b_dot_i32(k_packed: &[u8], q_i8: &[i8]) -> (i32, i32) {
    scalar_asym2b_dot_i32(k_packed, q_i8)
}

#[inline]
pub fn ternary_dot_addsub(w_row: &[i8], x_i32: &[i32]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::ternary_dot_addsub(w_row, x_i32)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar_ternary_dot_addsub(w_row, x_i32)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn next_u8(&mut self) -> u8 {
            self.next_u32() as u8
        }
        fn next_i8(&mut self) -> i8 {
            ((self.next_u32() % 255) as i32 - 127) as i8
        }
    }

    #[test]
    fn test_simd_equals_scalar_all_sizes_and_fuzz() {
        let mut rng = Lcg(0xDEAD_BEEF_CAFE_1234);
        for &n_bytes in &[1usize, 7, 8, 15, 16, 17, 32, 48, 64, 128] {
            for _ in 0..40 {
                let a: Vec<u8> = (0..n_bytes).map(|_| rng.next_u8()).collect();
                let b: Vec<u8> = (0..n_bytes).map(|_| rng.next_u8()).collect();
                assert_eq!(simhash_hamming_u8(&a, &b), scalar_simhash_hamming_u8(&a, &b));

                let kp: Vec<u8> = (0..n_bytes).map(|_| rng.next_u8()).collect();
                let kn: Vec<u8> = (0..n_bytes).map(|i| rng.next_u8() & !kp[i]).collect();
                let qp: Vec<u8> = (0..n_bytes).map(|_| rng.next_u8()).collect();
                let qn: Vec<u8> = (0..n_bytes).map(|i| rng.next_u8() & !qp[i]).collect();
                assert_eq!(
                    ternary_counts_u8(&kp, &kn, &qp, &qn),
                    scalar_ternary_counts_u8(&kp, &kn, &qp, &qn)
                );
            }
        }
        for &d_k in &[1usize, 5, 16, 32, 64, 80, 128, 256, 384] {
            for _ in 0..40 {
                let a: Vec<i8> = (0..d_k).map(|_| rng.next_i8()).collect();
                let b: Vec<i8> = (0..d_k).map(|_| rng.next_i8()).collect();
                assert_eq!(int8_dot_i32(&a, &b), scalar_int8_dot_i32(&a, &b));
                assert_eq!(int8_norm_sq_i32(&a), scalar_int8_norm_sq_i32(&a));

                let w: Vec<i8> = (0..d_k).map(|_| (rng.next_u32() % 3) as i8 - 1).collect();
                let x: Vec<i32> = (0..d_k).map(|_| (rng.next_i8() as i32) * 3).collect();
                assert_eq!(ternary_dot_addsub(&w, &x), scalar_ternary_dot_addsub(&w, &x));
            }
        }
    }
}
