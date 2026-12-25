//! Three-mode (LOCK / BitPointer / EVICT) CPU memory engine.
//! Hardware SIMD kernels are isolated in `simd.rs`.

#![deny(unsafe_code)]

pub mod codec;
pub mod controller;
pub mod engine;
pub mod sbit;
pub mod simd;

pub use codec::{Codec, QueryRepr, encode_lock_key_int8, encode_ptr_key, lock_slot_bytes};
pub use controller::TernaryController;
pub use engine::{
    AdaptivePressureConfig, EngineStats, QueryHit, SenseConfig, SenseCoreEngine, SlotMode,
    SourceType, WriteDecision,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dummy_controller(in_dim: usize, hidden_dim: usize) -> TernaryController {
        let ws: Vec<i8> = (0..in_dim).map(|i| ((i % 3) as i8) - 1).collect();
        let w1: Vec<i8> = (0..hidden_dim * in_dim).map(|i| (((i * 5 + 1) % 3) as i8) - 1).collect();
        let w2: Vec<i8> = (0..hidden_dim).map(|i| (((i * 3 + 2) % 3) as i8) - 1).collect();
        TernaryController::new(
            in_dim,
            hidden_dim,
            ws,
            0.25,
            0.1,
            w1,
            0.20,
            vec![0.05; hidden_dim],
            w2,
            0.30,
            -0.05,
            vec![1.0; hidden_dim],
            vec![0.0; hidden_dim],
            vec![0.0; in_dim],
            vec![1.0; in_dim],
        )
        .unwrap()
    }

    #[test]
    fn test_controller_simd_vs_scalar_and_sbit_roundtrip() {
        let ctrl = make_dummy_controller(80, 24);
        assert_eq!(ctrl.packed_weight_bytes(), 559);
        let x: Vec<f32> = (0..80).map(|i| ((i as f32) * 0.13).sin()).collect();
        let p_simd = ctrl.predict(&x);
        let p_scalar = ctrl.predict_scalar(&x);
        assert!((p_simd - p_scalar).abs() < 1e-6, "SIMD={p_simd} vs Scalar={p_scalar}");

        let bytes = ctrl.to_sbit_bytes();
        let ctrl2 = TernaryController::from_sbit_bytes(&bytes).unwrap();
        let p2 = ctrl2.predict(&x);
        assert!((p_simd - p2).abs() < 5e-3, "sbit roundtrip diff: {p_simd} vs {p2}");
    }

    #[test]
    fn test_engine_strict_budget_and_snapshot_roundtrip() {
        let ctrl = make_dummy_controller(80, 24);
        let cfg = SenseConfig {
            budget_bytes: 4096,
            d_k: 128,
            gate: AdaptivePressureConfig {
                tau_noise_floor: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut eng = SenseCoreEngine::new(cfg.clone(), Some(ctrl.clone()));

        let mut vec_a = vec![0.0f32; 128];
        for (i, v) in vec_a.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).cos();
        }
        let norm: f32 = vec_a.iter().map(|x| x * x).sum::<f32>().sqrt();
        for v in &mut vec_a {
            *v /= norm;
        }
        let base_f = vec![0.2f32; 76];

        for step in 0..80u64 {
            let mut k = vec_a.clone();
            k[(step as usize) % 128] += 0.5;
            let n: f32 = k.iter().map(|x| x * x).sum::<f32>().sqrt();
            for v in &mut k { *v /= n; }
            let src = match step % 3 {
                0 => SourceType::Cheap,
                1 => SourceType::Tool,
                _ => SourceType::Irreversible,
            };
            let lam = match src {
                SourceType::Cheap => 0.08,
                SourceType::Tool => 0.45,
                SourceType::Irreversible => f32::INFINITY,
            };
            eng.write(
                format!("f_{step}"),
                step,
                src,
                lam,
                &k,
                &base_f,
                format!("payload_{step}"),
                format!("ref://{step}"),
            );
            assert!(eng.used_bytes() <= cfg.budget_bytes);
        }

        let snap = eng.save_snapshot_bytes();
        let mut eng2 = SenseCoreEngine::new(cfg, Some(ctrl));
        eng2.load_snapshot_bytes(&snap).unwrap();
        assert_eq!(eng.used_bytes(), eng2.used_bytes());
        assert_eq!(eng.stats().lock_count, eng2.stats().lock_count);
        assert_eq!(eng.stats().ptr_count, eng2.stats().ptr_count);

        let h1 = eng.query(&vec_a, 100, Some(3));
        let h2 = eng2.query(&vec_a, 100, Some(3));
        assert_eq!(h1.len(), h2.len());
        if !h1.is_empty() {
            assert_eq!(h1[0].fact_id, h2[0].fact_id);
        }
    }

    #[test]
    fn test_hostile_inputs_budgets_and_snapshot_corruption() {
        let ctrl = make_dummy_controller(80, 24);
        for &budget in &[0usize, 64, 192, 4096] {
            let cfg = SenseConfig { budget_bytes: budget, d_k: 128, ..Default::default() };
            let mut eng = SenseCoreEngine::new(cfg, Some(ctrl.clone()));
            assert!(eng.used_bytes() <= budget);
            let hostile_vecs: [&[f32]; 5] = [
                &[0.0f32; 128],
                &[f32::NAN; 128],
                &[f32::INFINITY; 128],
                &[f32::NEG_INFINITY; 128],
                &[1e38f32; 128],
            ];
            let base_f = [f32::NAN; 76];
            for (i, kv) in hostile_vecs.iter().enumerate() {
                let (_, sc) = eng.write(
                    format!("bad_{i}"),
                    i as u64 + 1,
                    SourceType::Irreversible,
                    f32::NAN,
                    kv,
                    &base_f,
                    "".to_string(),
                    "".to_string(),
                );
                assert!(sc.is_finite());
                assert!(eng.used_bytes() <= budget);
                let hits = eng.query(kv, 50 + i as u64, Some(3));
                for h in hits {
                    assert!(h.score.is_finite());
                }
            }
        }

        // Snapshot bit-flip & truncation safety + state preservation
        let cfg = SenseConfig { budget_bytes: 4096, d_k: 128, ..Default::default() };
        let mut eng = SenseCoreEngine::new(cfg, Some(ctrl));
        let v: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.21).sin()).collect();
        for i in 0..30u64 {
            eng.write(format!("f_{i}"), i + 1, SourceType::Cheap, 0.08, &v, &[0.1; 76], "p".into(), "r".into());
        }
        let snap = eng.save_snapshot_bytes();
        let orig_used = eng.used_bytes();
        for cut in 0..snap.len() {
            assert!(eng.load_snapshot_bytes(&snap[..cut]).is_err());
        }
        for bit_pos in (0..snap.len()).step_by(13) {
            let mut bad = snap.clone();
            bad[bit_pos] ^= 0x04;
            assert!(eng.load_snapshot_bytes(&bad).is_err());
        }
        assert_eq!(eng.used_bytes(), orig_used);
    }

    #[test]
    fn test_fuzz_100k_ops_and_multithreaded_rwlock() {
        use std::sync::{Arc, RwLock};
        let cfg = SenseConfig { budget_bytes: 8192, d_k: 128, ..Default::default() };
        let mut eng = SenseCoreEngine::new(cfg, None);
        let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };
        let mut pool = vec![vec![0.0f32; 128]; 64];
        for vec in &mut pool {
            let mut n2 = 0.0f32;
            for x in vec.iter_mut() {
                let r = (((next_u64() >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
                *x = r;
                n2 += r * r;
            }
            let inv = 1.0 / (n2.sqrt() + 1e-8);
            for x in vec.iter_mut() {
                *x *= inv;
            }
        }

        // 100,000 randomized operations
        for op in 1..=100_000u64 {
            let r = next_u64();
            let vi = (r as usize) & 63;
            if (r >> 8) % 10 < 7 {
                let fid = format!("k_{}", (r >> 16) % 250);
                let src = match (r >> 24) % 3 {
                    0 => SourceType::Cheap,
                    1 => SourceType::Tool,
                    _ => SourceType::Irreversible,
                };
                let lam = match src {
                    SourceType::Cheap => 0.08,
                    SourceType::Tool => 0.45,
                    SourceType::Irreversible => f32::INFINITY,
                };
                eng.write(fid, op, src, lam, &pool[vi], &[0.0; 76], format!("p_{op}"), "r".into());
            } else {
                let _ = eng.query(&pool[vi], op, Some(3));
            }
            assert!(eng.used_bytes() <= 8192);
        }
        let st = eng.stats();
        assert_eq!(st.used_bytes, 8 + st.lock_count * 192 + st.ptr_count * 40);

        // Concurrent 8-thread read-only stress check.
        let expected: Vec<Vec<String>> = pool[..16]
            .iter()
            .map(|q| eng.query_readonly(q, Some(3)).into_iter().map(|h| h.fact_id).collect())
            .collect();
        let shared = Arc::new(RwLock::new(eng));
        let queries = Arc::new(pool[..16].to_vec());
        let expected_arc = Arc::new(expected);
        std::thread::scope(|s| {
            for t in 0..8 {
                let sh = Arc::clone(&shared);
                let qs = Arc::clone(&queries);
                let exp = Arc::clone(&expected_arc);
                s.spawn(move || {
                    for iter in 0..500 {
                        let qi = (t + iter) & 15;
                        let guard = sh.read().unwrap();
                        let got: Vec<String> = guard
                            .query_readonly(&qs[qi], Some(3))
                            .into_iter()
                            .map(|h| h.fact_id)
                            .collect();
                        assert_eq!(got, exp[qi], "Concurrent query mismatch on thread {t} iter {iter}");
                    }
                });
            }
        });
    }

    #[test]
    fn test_elastic_ptr_overflow_and_budgets() {
        let ctrl = TernaryController::new(
            80, 24, vec![0; 80], 0.1, 2.5, vec![0; 24 * 80], 0.1, vec![0.0; 24],
            vec![0; 24], 0.1, 0.0, vec![1.0; 24], vec![0.0; 24], vec![0.0; 80], vec![1.0; 80],
        )
        .unwrap();
        let mut v = vec![0.0f32; 128];
        for (i, x) in v.iter_mut().enumerate() {
            *x = ((i as f32) * 0.19).sin();
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }

        for &budget in &[0usize, 128, 4096, 8192, 32768] {
            let cfg = SenseConfig { budget_bytes: budget, d_k: 128, ..Default::default() };
            let mut eng = SenseCoreEngine::new(cfg, Some(ctrl.clone()));
            assert!(eng.used_bytes() <= budget);
            for i in 0..85u64 {
                let src = if i < 20 {
                    SourceType::Irreversible
                } else if i < 65 {
                    SourceType::Cheap
                } else {
                    SourceType::Tool
                };
                let lam = match src {
                    SourceType::Irreversible => f32::INFINITY,
                    SourceType::Cheap => 0.08,
                    SourceType::Tool => 0.45,
                };
                eng.write(
                    format!("fact_{i}"),
                    i + 1,
                    src,
                    lam,
                    &v,
                    &[0.1; 76],
                    format!("payload_{i}"),
                    format!("ref://{i}"),
                );
                assert!(eng.used_bytes() <= budget);
            }
            if budget == 8192 {
                let st = eng.stats();
                assert!(st.ptr_count > 15, "expected elastic ptr_count > 15 at 8 KB, got {}", st.ptr_count);
                assert!(eng.top_locks(5).len() <= 5);
            }
        }
    }
}
