//! Native Rust SIMD vs Scalar & Engine Latency Benchmark on Apple M4 Pro (JSON output).

use std::hint::black_box;
use std::time::Instant;

use sense_core::codec::{Codec, QueryRepr, encode_ptr_key};
use sense_core::simd;
use sense_core::{SenseConfig, SenseCoreEngine, SourceType, TernaryController};

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0) as f32
    }
    fn unit_vec(&mut self, d: usize) -> Vec<f32> {
        let mut v: Vec<f32> = (0..d).map(|_| self.next_f32()).collect();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        for x in &mut v {
            *x /= n;
        }
        v
    }
}

fn pct_ns(samples: &mut [u128], p: f64) -> f64 {
    samples.sort_unstable();
    let idx = (((samples.len() - 1) as f64) * p).round() as usize;
    samples[idx.min(samples.len() - 1)] as f64
}

fn main() {
    let backend = simd::active_simd_backend();
    let mut rng = Lcg(0x2026_0003);
    let d_k = 128usize;
    let codec = Codec::Ternary158Bit;
    let kb = codec.ptr_key_bytes(d_k); // 32 bytes for d_k=128 ternary

    println!("=== Rust Native Engine Benchmark (backend={backend}, d_k={d_k}, codec=ternary_158bit) ===");

    // 1. Bit-scan stress benchmark: 1,000 / 10,000 / 100,000 ternary pointers (NEON vs Scalar)
    println!("\n[1] Ternary BitPointer Scan (SIMD vs Scalar):");
    let q_vec = rng.unit_vec(d_k);
    let qr = QueryRepr::prepare(&q_vec, codec);
    let mut scan_json = Vec::new();
    for &n_ptrs in &[1_000usize, 10_000, 100_000] {
        let mut buf = vec![0u8; n_ptrs * kb];
        for i in 0..n_ptrs {
            let v = rng.unit_vec(d_k);
            encode_ptr_key(&v, codec, &mut buf[i * kb..(i + 1) * kb]);
        }
        let iters = if n_ptrs >= 100_000 { 40 } else { 200 };
        let mut simd_ns = Vec::with_capacity(iters);
        let mut scal_ns = Vec::with_capacity(iters);

        // Warmup
        for _ in 0..5 {
            let mut acc = 0.0f32;
            for i in 0..n_ptrs {
                acc += qr.score_ptr_key(&buf[i * kb..(i + 1) * kb]);
            }
            black_box(acc);
        }

        for _ in 0..iters {
            let t0 = Instant::now();
            let mut best = -2.0f32;
            for i in 0..n_ptrs {
                let s = qr.score_ptr_key(&buf[i * kb..(i + 1) * kb]);
                if s > best {
                    best = s;
                }
            }
            black_box(best);
            simd_ns.push(t0.elapsed().as_nanos());

            let t1 = Instant::now();
            let mut best_s = -2.0f32;
            for i in 0..n_ptrs {
                let s = qr.score_ptr_key_scalar(&buf[i * kb..(i + 1) * kb]);
                if s > best_s {
                    best_s = s;
                }
            }
            black_box(best_s);
            scal_ns.push(t1.elapsed().as_nanos());
        }
        let simd_p50_us = pct_ns(&mut simd_ns, 0.50) / 1000.0;
        let simd_p95_us = pct_ns(&mut simd_ns, 0.95) / 1000.0;
        let scal_p50_us = pct_ns(&mut scal_ns, 0.50) / 1000.0;
        let scal_p95_us = pct_ns(&mut scal_ns, 0.95) / 1000.0;
        println!(
            "  N={n_ptrs:6} | SIMD({backend}) p50={simd_p50_us:7.2}us p95={simd_p95_us:7.2}us | Scalar p50={scal_p50_us:7.2}us p95={scal_p95_us:7.2}us | speedup={:.2}x",
            scal_p50_us / simd_p50_us.max(1e-9)
        );
        scan_json.push(format!(
            "    \"{n_ptrs}\": {{\"simd_p50_us\": {simd_p50_us:.3}, \"simd_p95_us\": {simd_p95_us:.3}, \"scalar_p50_us\": {scal_p50_us:.3}, \"scalar_p95_us\": {scal_p95_us:.3}}}"
        ));
    }

    // 2. Full Engine write() & query() latency at 8 KB / 16 KB / 32 KB
    println!("\n[2] SenseCoreEngine write() & query() latency (8 KB / 16 KB / 32 KB):");
    let ws: Vec<i8> = (0..80).map(|i| ((i % 3) as i8) - 1).collect();
    let w1: Vec<i8> = (0..24 * 80).map(|i| (((i * 7 + 1) % 3) as i8) - 1).collect();
    let w2: Vec<i8> = (0..24).map(|i| (((i * 3 + 2) % 3) as i8) - 1).collect();
    let ctrl = match TernaryController::new(
        80, 24, ws, 0.25, 0.2, w1, 0.2, vec![0.05; 24], w2, 0.3, 0.1,
        vec![1.0; 24], vec![0.0; 24], vec![0.0; 80], vec![1.0; 80],
    ) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("failed to build benchmark controller: {e}");
            std::process::exit(1);
        }
    };

    let n_stream = 600usize;
    let keys: Vec<Vec<f32>> = (0..n_stream).map(|_| rng.unit_vec(d_k)).collect();
    let feats: Vec<Vec<f32>> = (0..n_stream).map(|_| rng.unit_vec(76)).collect();
    let qvecs: Vec<Vec<f32>> = (0..300).map(|_| rng.unit_vec(d_k)).collect();

    let mut eng_json = Vec::new();
    for &budget in &[8192usize, 16384, 32768] {
        let cfg = SenseConfig {
            budget_bytes: budget,
            d_k,
            codec,
            ..Default::default()
        };
        let mut eng = SenseCoreEngine::new(cfg, Some(ctrl.clone()));

        let mut w_ns = Vec::with_capacity(n_stream);
        for i in 0..n_stream {
            let src = match i % 3 {
                0 => SourceType::Cheap,
                1 => SourceType::Tool,
                _ => SourceType::Irreversible,
            };
            let lam = match src {
                SourceType::Cheap => 0.08,
                SourceType::Tool => 0.45,
                SourceType::Irreversible => f32::INFINITY,
            };
            let t0 = Instant::now();
            black_box(eng.write(
                format!("f_{i}"),
                i as u64,
                src,
                lam,
                &keys[i],
                &feats[i],
                "sample fact text".into(),
                format!("src://{i}"),
            ));
            w_ns.push(t0.elapsed().as_nanos());
        }

        let mut q_ns = Vec::with_capacity(qvecs.len());
        for (qi, qv) in qvecs.iter().enumerate() {
            let t0 = Instant::now();
            eng.rank_l1_l2_indices(qv, 3);
            black_box(qi);
            q_ns.push(t0.elapsed().as_nanos());
        }

        let wp50 = pct_ns(&mut w_ns, 0.50) / 1000.0;
        let wp95 = pct_ns(&mut w_ns, 0.95) / 1000.0;
        let qp50 = pct_ns(&mut q_ns, 0.50) / 1000.0;
        let qp95 = pct_ns(&mut q_ns, 0.95) / 1000.0;
        let st = eng.stats();
        println!(
            "  B={budget:5}B (L={:3}, P={:3}, used={:5}B) | write p50={wp50:6.2}us p95={wp95:6.2}us | query p50={qp50:6.2}us p95={qp95:6.2}us",
            st.lock_count, st.ptr_count, st.used_bytes
        );
        eng_json.push(format!(
            "    \"{budget}\": {{\"locks\": {}, \"ptrs\": {}, \"used_bytes\": {}, \"write_p50_us\": {wp50:.3}, \"write_p95_us\": {wp95:.3}, \"query_p50_us\": {qp50:.3}, \"query_p95_us\": {qp95:.3}}}",
            st.lock_count, st.ptr_count, st.used_bytes
        ));
    }

    println!(
        "\nJSON_BEGIN\n{{\n  \"backend\": \"{backend}\",\n  \"bit_scan\": {{\n{}\n  }},\n  \"engine\": {{\n{}\n  }}\n}}\nJSON_END",
        scan_json.join(",\n"),
        eng_json.join(",\n")
    );
}
