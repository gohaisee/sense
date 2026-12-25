//! `sense-core`: Safe Rust CPU-native 3-mode (LOCK / BitPointer / EVICT) memory engine
//! with isolated hardware SIMD kernels (`simd.rs` is the sole `#[allow(unsafe_code)]` module).

#![deny(unsafe_code)]

pub mod codec;
pub mod compactor;
pub mod controller;
pub mod engine;
pub mod features;
pub mod graph;
pub mod lexical;
pub mod online;
pub mod sbit;
pub mod simd;
pub mod sproj;
pub mod storage;
pub mod wal;

pub use codec::{Codec, QueryRepr, encode_lock_key_int8, encode_ptr_key, lock_slot_bytes};
pub use compactor::{
    CompactAction, CompactConfig, CompactResult, CompactTurn, CompactedTurn, TurnKind, TurnRole,
    sense_compact,
};
pub use controller::TernaryController;
pub use engine::{
    AdaptivePressureConfig, EngineStats, QueryHit, SenseConfig, SenseCoreEngine, SlotMode,
    SourceType, WriteDecision,
};
pub use features::CausalFeatureBuilder;
pub use graph::MicroGraph;
pub use lexical::{LexicalIndex, SupersedeRelation, check_zero_llm_supersede};
pub use online::{OnlineConfig, OnlineStats, OnlineSteState};
pub use sproj::Projector;
pub use storage::{
    DeleteOutcome, ManagerStats, ResolvedHit, SnapshotInfo, TenantManager, TenantManagerConfig,
    TenantMeta, WriteOutcome, normalize_namespace,
};
pub use wal::{JournalOp, PayloadWal, WalRecord, WalStats, fnv1a_32, fnv1a_64};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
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
    fn test_r4_hostile_inputs_budgets_and_snapshot_corruption() {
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
    fn test_r4_fuzz_100k_ops_and_multithreaded_rwlock() {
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

        // Concurrent 8-thread Arc<RwLock<SenseCoreEngine>> read-only stress test!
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
    fn test_r5_elastic_ptr_overflow_and_budgets() {
        // 1. Strict budget invariant across extreme budgets with Elastic PTR Overflow active
        let ctrl = TernaryController::new(
            80, 24, vec![0; 80], 0.1, 2.5, vec![0; 24 * 80], 0.1, vec![0.0; 24],
            vec![0; 24], 0.1, 0.0, vec![1.0; 24], vec![0.0; 24], vec![0.0; 80], vec![1.0; 80],
        )
        .unwrap(); // predicts sigmoid(2.5) ~= 0.924 >= elastic_min_p (0.85)
        let mut v = vec![0.0f32; 128];
        for (i, x) in v.iter_mut().enumerate() {
            *x = ((i as f32) * 0.19).sin();
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v { *x /= norm; }

        for &budget in &[0usize, 128, 4096, 8192, 32768] {
            let cfg = SenseConfig { budget_bytes: budget, d_k: 128, ..Default::default() };
            let mut eng = SenseCoreEngine::new(cfg, Some(ctrl.clone()));
            assert!(eng.used_bytes() <= budget);
            for i in 0..85u64 {
                let src = if i < 20 { SourceType::Irreversible } else if i < 65 { SourceType::Cheap } else { SourceType::Tool };
                let lam = match src {
                    SourceType::Irreversible => f32::INFINITY,
                    SourceType::Cheap => 0.08,
                    SourceType::Tool => 0.45,
                };
                eng.write(format!("item_{i}"), i + 1, src, lam, &v, &[0.1; 76], format!("p_{i}"), format!("r://{i}"));
                assert!(eng.used_bytes() <= budget);
            }
            if budget == 8192 {
                // Elastic PTR Overflow MUST break the old v0.3 10-PTR ceiling!
                let st = eng.stats();
                assert!(st.ptr_count > 15, "Expected Elastic PTR > 15 at 8 KB overload-85, got {}", st.ptr_count);
                assert!(eng.top_locks(5).len() <= 5);
            }
        }
    }

    #[test]
    fn test_r6_fuzz_200k_ops_16_threads_bitemporal_and_ssnp_v2_v3() {
        use std::sync::{Arc, RwLock};
        let cfg = SenseConfig {
            budget_bytes: 16384,
            d_k: 128,
            codec: Codec::Ternary158Bit,
            sim_thresh: 0.15,
            lock_thresh: 0.15,
            ..Default::default()
        };
        let ctrl = make_dummy_controller(80, 24);
        let mut eng = SenseCoreEngine::new(cfg.clone(), Some(ctrl.clone()));

        // 1. Bi-Temporal supersede + 152 B reclamation + as_of historical recall + SSNP v3 roundtrip
        let mut v1 = vec![0.0f32; 128];
        for (i, x) in v1.iter_mut().enumerate() {
            *x = ((i as f32) * 0.13 + 0.2).sin();
        }
        let n1 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v1 { *x /= n1; }

        let (d1, _, _, _) = eng.write_bitemporal(
            "cfg_v1".into(), 10, SourceType::Irreversible, f32::INFINITY,
            &v1, &[0.0; 76],
            "PgBouncer max_client_conn is configured to 200 connections.".into(),
            "doc://v1".into(), true, None,
        );
        assert_eq!(d1, WriteDecision::Lock);
        let bytes_after_v1 = eng.used_bytes();

        // Write updated version with DIFFERENT fact_id -> auto_supersede archives cfg_v1 LOCK (192B) -> PTR (40B)!
        let (d2, _, sup, _con) = eng.write_bitemporal(
            "cfg_v2".into(), 20, SourceType::Irreversible, f32::INFINITY,
            &v1, &[0.0; 76],
            "PgBouncer max_client_conn updated to 500 connections instead of 200.".into(),
            "doc://v2".into(), true, None,
        );
        assert_eq!(d2, WriteDecision::Lock);
        assert_eq!(sup, vec!["cfg_v1".to_string()]);
        // Active query returns ONLY cfg_v2 (zero stale cfg_v1!)
        let active = eng.query_bitemporal(&v1, "PgBouncer max_client_conn", 25, Some(3), 10.0, 0.8, None, false);
        assert_eq!(active.first().map(|h| h.fact_id.as_str()), Some("cfg_v2"));
        assert!(active.iter().all(|h| h.fact_id != "cfg_v1"));
        // Historical as_of=15 recovers archived cfg_v1!
        let hist = eng.query_bitemporal(&v1, "PgBouncer", 26, Some(3), 10.0, 0.8, Some(15), false);
        assert_eq!(hist.first().map(|h| h.fact_id.as_str()), Some("cfg_v1"));
        assert_eq!(hist.first().map(|h| h.valid_to), Some(20));
        // Reclaimed 152 B relative to keeping two LOCKs!
        assert_eq!(eng.used_bytes(), bytes_after_v1 + 40);

        // SSNP v3 roundtrip preserves bi-temporal valid_from / valid_to / superseded_by
        let snap_v3 = eng.save_snapshot_bytes();
        assert_eq!(snap_v3[4], 3u8);
        let mut eng_restored = SenseCoreEngine::new(cfg.clone(), Some(ctrl.clone()));
        eng_restored.load_snapshot_bytes(&snap_v3).unwrap();
        let hist2 = eng_restored.query_bitemporal(&v1, "PgBouncer", 30, Some(3), 10.0, 0.8, Some(15), false);
        assert_eq!(hist2.first().map(|h| h.fact_id.as_str()), Some("cfg_v1"));
        assert_eq!(hist2.first().and_then(|h| h.superseded_by.as_deref()), Some("cfg_v2"));

        // 2. Construct a valid legacy SSNP v2 snapshot and verify backward-compatible migration!
        let mut v2_body = Vec::new();
        v2_body.extend_from_slice(b"SSNP");
        v2_body.push(2u8);
        v2_body.extend_from_slice(&(16384u32).to_le_bytes());
        v2_body.extend_from_slice(&(128u16).to_le_bytes());
        v2_body.push(1u8); // Ternary158Bit
        v2_body.extend_from_slice(&0.0f64.to_le_bytes());
        v2_body.extend_from_slice(&5u64.to_le_bytes());
        v2_body.extend_from_slice(&0.0f32.to_le_bytes());
        v2_body.extend_from_slice(&1u64.to_le_bytes());
        v2_body.extend_from_slice(&0u64.to_le_bytes());
        v2_body.extend_from_slice(&0u64.to_le_bytes());
        v2_body.extend_from_slice(&0u32.to_le_bytes()); // 0 locks
        v2_body.extend_from_slice(&0u32.to_le_bytes()); // 0 ptrs
        let v2_csum = crate::sbit::fnv1a_32(&v2_body);
        v2_body.extend_from_slice(&v2_csum.to_le_bytes());
        let mut eng_v2 = SenseCoreEngine::new(cfg.clone(), Some(ctrl.clone()));
        eng_v2.load_snapshot_bytes(&v2_body).unwrap();
        assert_eq!(eng_v2.stats().used_bytes, 8);

        // 3. 200,000 randomized operations fuzz + budget invariant
        let mut rng_state = 0xCAFE_BABE_2026_0006u64;
        let mut next_u64 = || -> u64 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng_state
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
            for x in vec.iter_mut() { *x *= inv; }
        }
        for op in 1..=200_000u64 {
            let r = next_u64();
            let vi = (r as usize) & 63;
            let action = (r >> 8) % 20;
            if action < 13 {
                let fid = format!("k_{}", (r >> 16) % 300);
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
                eng.write(fid, op, src, lam, &pool[vi], &[0.0; 76], format!("ERR_{} rule {}", op % 50, op), "r".into());
            } else if action < 18 {
                let _ = eng.query_hybrid(&pool[vi], "ERR_12", op, Some(3), 10.0, 0.8);
            } else {
                let old_fid = format!("k_{}", (r >> 16) % 300);
                let _ = eng.supersede_slot(&old_fid, &format!("new_{op}"), op);
            }
            assert!(eng.used_bytes() <= 16384);
        }
        let st = eng.stats();
        assert_eq!(st.used_bytes, 8 + st.lock_count * 192 + st.ptr_count * 40);

        // 4. 16-thread concurrent readers + writers + snapshot stress test under Arc<RwLock<_>>!
        let shared = Arc::new(RwLock::new(eng));
        let pool_arc = Arc::new(pool);
        std::thread::scope(|s| {
            for t in 0..16usize {
                let sh = Arc::clone(&shared);
                let pl = Arc::clone(&pool_arc);
                let cfg_t = cfg.clone();
                let ctrl_t = ctrl.clone();
                s.spawn(move || {
                    for iter in 0..250usize {
                        let vi = (t * 7 + iter) & 63;
                        if t < 12 {
                            // 12 concurrent readers
                            let g = sh.read().unwrap();
                            let _ = g.query_readonly(&pl[vi], Some(3));
                            assert!(g.used_bytes() <= 16384);
                        } else if t < 15 {
                            // 3 concurrent writers
                            let mut g = sh.write().unwrap();
                            let step = (200_000 + t * 1000 + iter) as u64;
                            let _ = g.write(
                                format!("mt_{t}_{iter}"),
                                step,
                                if iter % 2 == 0 { SourceType::Irreversible } else { SourceType::Cheap },
                                if iter % 2 == 0 { f32::INFINITY } else { 0.08 },
                                &pl[vi],
                                &[0.0; 76],
                                format!("BE-{} thread {t} iter {iter}", 500 + (iter % 20)),
                                "mt".into(),
                            );
                            assert!(g.used_bytes() <= 16384);
                        } else {
                            // 1 concurrent snapshot verifier
                            let g = sh.read().unwrap();
                            let bytes = g.save_snapshot_bytes();
                            assert_eq!(bytes[4], 3u8);
                            let mut clone_eng = SenseCoreEngine::new(cfg_t.clone(), Some(ctrl_t.clone()));
                            clone_eng.load_snapshot_bytes(&bytes).unwrap();
                            assert_eq!(clone_eng.used_bytes(), g.used_bytes());
                        }
                    }
                });
            }
        });
    }
}
