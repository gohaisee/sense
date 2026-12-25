//! ARM64 NEON / x86_64 AVX2 scaling benchmark up to 1,000,000 ternary pointers.
//! (10K / 100K / 500K / 1M pointers x 1 / 4 / 8 threads via `std::thread::scope`, zero unsafe!).
//!
//! Measures p50 / p95 / p99 latency, throughput (M ptrs/sec, GB/sec), and real process RSS (MB).

use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use sense_core::codec::{Codec, QueryRepr, encode_ptr_key};
use sense_core::simd;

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

fn current_rss_mb() -> f64 {
    let pid = std::process::id().to_string();
    let out = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output();
    if let Ok(o) = out
        && let Ok(s) = String::from_utf8(o.stdout)
        && let Ok(kb) = s.trim().parse::<f64>()
    {
        return kb / 1024.0;
    }
    0.0
}

fn scan_chunk_topk(buf: &[u8], kb: usize, qr: &QueryRepr, use_simd: bool) -> (usize, f32) {
    let n = buf.len() / kb;
    let mut best_idx = 0usize;
    let mut best_sc = -2.0f32;
    for i in 0..n {
        let slice = &buf[i * kb..(i + 1) * kb];
        let s = if use_simd {
            qr.score_ptr_key(slice)
        } else {
            qr.score_ptr_key_scalar(slice)
        };
        if s > best_sc {
            best_sc = s;
            best_idx = i;
        }
    }
    (best_idx, best_sc)
}

fn run_scan_threads(buf: &[u8], kb: usize, qr: &QueryRepr, n_threads: usize, use_simd: bool) -> (usize, f32) {
    if n_threads <= 1 {
        return scan_chunk_topk(buf, kb, qr, use_simd);
    }
    let total_ptrs = buf.len() / kb;
    let chunk_ptrs = total_ptrs.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk_ptrs;
            if start >= total_ptrs {
                break;
            }
            let end = ((t + 1) * chunk_ptrs).min(total_ptrs);
            let sub = &buf[start * kb..end * kb];
            handles.push(scope.spawn(move || {
                let (local_idx, sc) = scan_chunk_topk(sub, kb, qr, use_simd);
                (start + local_idx, sc)
            }));
        }
        let mut best = (0usize, -2.0f32);
        for h in handles {
            if let Ok(cand) = h.join()
                && cand.1 > best.1
            {
                best = cand;
            }
        }
        best
    })
}

fn main() {
    let backend = simd::active_simd_backend();
    let d_k = 128usize;
    let codec = Codec::Ternary158Bit;
    let kb = codec.ptr_key_bytes(d_k); // 32 bytes per ternary pointer
    let mut rng = Lcg(0x2026_0004);

    let q_vec = rng.unit_vec(d_k);
    let qr = QueryRepr::prepare(&q_vec, codec);

    // Pre-generate 1,024 diverse encoded keys and tile/mix deterministically to 1,000,000 in < 50ms!
    let mut template_keys = vec![0u8; 1024 * kb];
    for i in 0..1024 {
        let v = rng.unit_vec(d_k);
        encode_ptr_key(&v, codec, &mut template_keys[i * kb..(i + 1) * kb]);
    }

    println!("=== 1M Pointer SIMD Scaling Benchmark (backend={backend}, d_k={d_k}, key_bytes={kb}B) ===");

    let mut entries_json = Vec::new();
    for &n_ptrs in &[10_000usize, 100_000, 500_000, 1_000_000] {
        let total_bytes = n_ptrs * kb;
        let mut buf = vec![0u8; total_bytes];
        for i in 0..n_ptrs {
            let src = ((i * 7919) & 1023) * kb;
            buf[i * kb..(i + 1) * kb].copy_from_slice(&template_keys[src..src + kb]);
        }
        // Touch memory and read real OS RSS
        let rss_mb = current_rss_mb();
        let raw_buf_mb = (total_bytes as f64) / (1024.0 * 1024.0);
        let iters = if n_ptrs >= 500_000 { 40 } else if n_ptrs >= 100_000 { 80 } else { 200 };

        // Verify 1T, 4T, 8T all produce the exact same best score
        let ref_ans = run_scan_threads(&buf, kb, &qr, 1, true);
        let a4 = run_scan_threads(&buf, kb, &qr, 4, true);
        let a8 = run_scan_threads(&buf, kb, &qr, 8, true);
        if (ref_ans.1 - a4.1).abs() >= 1e-6 || (ref_ans.1 - a8.1).abs() >= 1e-6 {
            eprintln!("Thread score mismatch: 1T={} 4T={} 8T={}", ref_ans.1, a4.1, a8.1);
            std::process::exit(1);
        }

        let mut thread_json = Vec::new();
        for &n_threads in &[1usize, 4, 8] {
            // Warmup
            for _ in 0..5 {
                black_box(run_scan_threads(&buf, kb, &qr, n_threads, true));
            }
            let mut ns = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                black_box(run_scan_threads(&buf, kb, &qr, n_threads, true));
                ns.push(t0.elapsed().as_nanos());
            }
            let p50_us = pct_ns(&mut ns, 0.50) / 1000.0;
            let p95_us = pct_ns(&mut ns, 0.95) / 1000.0;
            let p99_us = pct_ns(&mut ns, 0.99) / 1000.0;
            let m_ptrs_s = (n_ptrs as f64) / p50_us; // ptrs / us = M ptrs / sec
            let gb_s = ((total_bytes as f64) / 1e9) / (p50_us / 1e6);
            println!(
                "  N={n_ptrs:7} ({raw_buf_mb:5.2} MB buf, RSS={rss_mb:5.1} MB) | {n_threads}T | p50={p50_us:7.1}us p95={p95_us:7.1}us p99={p99_us:7.1}us | {m_ptrs_s:6.1} Mptrs/s | {gb_s:5.2} GB/s"
            );
            thread_json.push(format!(
                "      \"{n_threads}T\": {{\"p50_us\": {p50_us:.2}, \"p95_us\": {p95_us:.2}, \"p99_us\": {p99_us:.2}, \"m_ptrs_per_sec\": {m_ptrs_s:.2}, \"gb_per_sec\": {gb_s:.2}}}"
            ));
        }

        // Also 1T scalar baseline for speedup reference at this N
        let mut s_ns = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            black_box(run_scan_threads(&buf, kb, &qr, 1, false));
            s_ns.push(t0.elapsed().as_nanos());
        }
        let scal_p50_us = pct_ns(&mut s_ns, 0.50) / 1000.0;
        thread_json.push(format!(
            "      \"1T_scalar\": {{\"p50_us\": {scal_p50_us:.2}, \"m_ptrs_per_sec\": {:.2}, \"gb_per_sec\": {:.2}}}",
            (n_ptrs as f64) / scal_p50_us,
            ((total_bytes as f64) / 1e9) / (scal_p50_us / 1e6)
        ));

        entries_json.push(format!(
            "    \"{n_ptrs}\": {{\n      \"key_buffer_mb\": {raw_buf_mb:.3},\n      \"process_rss_mb\": {rss_mb:.2},\n{}\n    }}",
            thread_json.join(",\n")
        ));
    }

    println!(
        "\nJSON_BEGIN\n{{\n  \"backend\": \"{backend}\",\n  \"d_k\": {d_k},\n  \"key_bytes\": {kb},\n  \"scales\": {{\n{}\n  }}\n}}\nJSON_END",
        entries_json.join(",\n")
    );
}
