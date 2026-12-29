//! Regression tests for SENSE v1.1.1 (Blocks 1-4).

#![deny(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use sense_core::codec::Codec;
use sense_core::controller::TernaryController;
use sense_core::engine::{
    AdaptivePressureConfig, SenseConfig, SenseCoreEngine, SourceType, WriteDecision,
};
use sense_core::lexical::tokenize_to_hashes;
use sense_core::online::OnlineConfig;
use sense_core::sproj::Projector;
use sense_core::storage::{TenantManager, TenantManagerConfig};

fn tmp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("sense_v111_{tag}_{nanos}"))
}

fn unit_vec(d_k: usize, seed: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..d_k)
        .map(|i| (((i + 1) as f32) * 0.21 + (seed as f32) * 1.13).sin())
        .collect();
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in &mut v {
        *x /= n;
    }
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[test]
fn test_block1_total_evicts_and_evicted_fact_ids_80_writes_4kb() {
    let dir = tmp_dir("evicts_80");
    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 4096,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, None).unwrap();

    for i in 0..80usize {
        let fid = format!("irrev_{i:02}");
        let v = unit_vec(128, i + 1);
        let out = mgr
            .write(
                Some("b1"),
                fid.clone(),
                SourceType::Irreversible,
                f32::INFINITY,
                &v,
                None,
                None,
                format!("Irreversible rule number {i} token=RULE_{i:04}"),
                "test://b1".into(),
                false,
                None,
            )
            .unwrap();
        assert_eq!(out.decision, WriteDecision::Lock);
        if i < 21 {
            assert!(
                out.evicted_fact_ids.is_empty(),
                "write {i} should not evict yet, got {:?}",
                out.evicted_fact_ids
            );
        } else {
            let expected_victim = format!("irrev_{:02}", i - 21);
            assert_eq!(
                out.evicted_fact_ids,
                vec![expected_victim],
                "write {i} must report exact evicted fact_id"
            );
        }
    }

    let (st, _meta) = mgr.namespace_stats("b1").unwrap();
    assert_eq!(st.lock_count, 21);
    assert_eq!(st.used_bytes, 4040);
    assert_eq!(st.total_evicts, 59);

    // Also verify downgraded_fact_ids when Cheap LOCK slots downgrade to PTR under pressure.
    let mut saw_downgrade = false;
    for i in 0..30usize {
        let out = mgr
            .write(
                Some("b1_dg"),
                format!("cheap_{i:02}"),
                SourceType::Cheap,
                0.08,
                &unit_vec(128, 200 + i),
                None,
                None,
                format!("Recoverable file content {i}"),
                format!("file://f_{i}.rs"),
                false,
                None,
            )
            .unwrap();
        if !out.downgraded_fact_ids.is_empty() {
            saw_downgrade = true;
            assert!(out.downgraded_fact_ids[0].starts_with("cheap_"));
        }
    }
    assert!(saw_downgrade, "expected at least one LOCK->PTR downgrade under 4KB budget");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_block2_honest_dense_score_and_min_score_abstain() {
    let dir = tmp_dir("min_score");
    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 16384,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, None).unwrap();

    let mut e0 = vec![0.0f32; 128];
    e0[0] = 1.0;
    let mut e1 = vec![0.0f32; 128];
    e1[1] = 1.0;

    mgr.write(
        Some("b2"),
        "fact_exact".into(),
        SourceType::Irreversible,
        f32::INFINITY,
        &e0,
        None,
        None,
        "Database error ERR_9942 triggers automatic failover to replica.".into(),
        "test://b2".into(),
        false,
        None,
    )
    .unwrap();

    // Weakly correlated query vector: cosine ~ 0.24 (above default 0.18, below 0.42).
    let mut weak_q = vec![0.0f32; 128];
    weak_q[0] = 0.24;
    weak_q[1] = (1.0f32 - 0.24 * 0.24).sqrt();

    let (hits_unfiltered, _) = mgr
        .query_one(
            "b2",
            &weak_q,
            "completely unrelated weather question",
            5,
            true,
            None,
            false,
            true,
            None,
        )
        .unwrap();
    assert_eq!(hits_unfiltered.len(), 1);
    assert!(
        hits_unfiltered[0].dense_score > 0.18 && hits_unfiltered[0].dense_score < 0.35,
        "expected honest dense_score ~0.24, got {} (unified score={})",
        hits_unfiltered[0].dense_score,
        hits_unfiltered[0].score
    );

    let (hits_abstain, _) = mgr
        .query_one(
            "b2",
            &weak_q,
            "completely unrelated weather question",
            5,
            true,
            None,
            false,
            true,
            Some(0.42),
        )
        .unwrap();
    assert!(
        hits_abstain.is_empty(),
        "expected ABSTAIN with min_score=0.42, got {:?}",
        hits_abstain
    );

    let (hits_relevant, _) = mgr
        .query_one(
            "b2",
            &e0,
            "replica failover question",
            5,
            true,
            None,
            false,
            true,
            Some(0.42),
        )
        .unwrap();
    assert_eq!(hits_relevant.len(), 1);
    assert!(hits_relevant[0].dense_score >= 0.95);

    for i in 0..8usize {
        let mut ei = vec![0.0f32; 128];
        ei[i + 2] = 1.0;
        mgr.write(
            Some("b2"),
            format!("filler_{i}"),
            SourceType::Irreversible,
            f32::INFINITY,
            &ei,
            None,
            None,
            format!("Routine telemetry checkpoint number {i} completed normally."),
            "test://b2".into(),
            false,
            None,
        )
        .unwrap();
    }
    let (hits_exact, _) = mgr
        .query_one("b2", &e1, "ERR_9942", 5, true, None, false, true, Some(0.42))
        .unwrap();
    assert!(
        hits_exact.iter().any(|h| h.fact_id == "fact_exact" && h.lexical_score >= 4.0),
        "exact ID query must survive min_score=0.42, got {:?}",
        hits_exact
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_block3_center_raw_key_384_and_online_ghost_hit_384() {
    let raw_dim = 384usize;
    let mut mu_key = vec![0.0f32; raw_dim];
    mu_key[0] = 0.90;
    let proj = Projector {
        raw_dim,
        d_k: 128,
        ctrl_dim: 64,
        mu_key: mu_key.clone(),
        w_key: vec![0.0f32; raw_dim * 128],
        w_ctrl: vec![0.0f32; raw_dim * 64],
        mu_ctrl: vec![0.0f32; 64],
    };

    let mut raw_a = mu_key.clone();
    raw_a[1] = 0.435;
    let mut raw_b = mu_key.clone();
    raw_b[2] = 0.435;

    let na = dot(&raw_a, &raw_a).sqrt();
    let nb = dot(&raw_b, &raw_b).sqrt();
    for x in &mut raw_a {
        *x /= na;
    }
    for x in &mut raw_b {
        *x /= nb;
    }
    assert!(
        dot(&raw_a, &raw_b) > 0.75,
        "raw uncentered E5-like vectors must have inflated cosine"
    );

    let ca = proj.center_raw_key(&raw_a);
    let cb = proj.center_raw_key(&raw_b);
    assert_eq!(ca.len(), 384);
    assert_eq!(cb.len(), 384);
    assert!((dot(&ca, &ca) - 1.0).abs() < 1e-4);
    assert!(
        dot(&ca, &cb).abs() < 0.05,
        "centered vectors must be nearly orthogonal, got cos={}",
        dot(&ca, &cb)
    );

    // Online STE Ghost buffer must work at d_k = 384 (ptr_key_bytes = 96 <= 128).
    let mut eng = SenseCoreEngine::new(
        SenseConfig {
            budget_bytes: 8192,
            d_k: 384,
            codec: Codec::Ternary158Bit,
            sim_thresh: 0.18,
            lock_thresh: 0.18,
            max_refetch_budget: 0.55,
            top_k: 5,
            irrev_weight: 3.0,
            gate: AdaptivePressureConfig {
                tau_irrev_full: 0.99,
                tau_rec_full: 0.99,
                tau_noise_floor: 0.99,
                ..AdaptivePressureConfig::default()
            },
        },
        Some(TernaryController::new_byo_prior()),
    );
    eng.configure_online(OnlineConfig {
        enabled: true,
        ..OnlineConfig::default()
    });
    assert_eq!(eng.ptr_key_bytes, 96);

    let k384 = unit_vec(384, 7);
    let ctrl_feat = vec![0.0f32; 76];
    let (dec, _) = eng.write(
        "ghost_384".into(),
        1,
        SourceType::Cheap,
        0.08,
        &k384,
        &ctrl_feat,
        "Important 384d recoverable item".into(),
        "test://384".into(),
    );
    assert_eq!(dec, WriteDecision::Evict);
    assert_eq!(eng.online_stats().ghost_occupied, 1);

    let _ = eng.query(&k384, 2, Some(5));
    assert!(
        eng.online_stats().ghost_query_hits >= 1,
        "expected ghost_query_hits >= 1 at d_k=384, got {:?}",
        eng.online_stats()
    );

    let k384_b = unit_vec(384, 19);
    let (dec2, _) = eng.write(
        "ghost_384_b1".into(),
        3,
        SourceType::Cheap,
        0.08,
        &k384_b,
        &ctrl_feat,
        "Second 384d recoverable item".into(),
        "test://384".into(),
    );
    assert_eq!(dec2, WriteDecision::Evict);
    let _ = eng.write(
        "ghost_384_b2".into(),
        4,
        SourceType::Cheap,
        0.08,
        &k384_b,
        &ctrl_feat,
        "Second 384d recoverable item repeated".into(),
        "test://384".into(),
    );
    assert!(
        eng.online_stats().ghost_write_hits >= 1,
        "expected ghost_write_hits >= 1 at d_k=384 by vector match, got {:?}",
        eng.online_stats()
    );
}

#[test]
fn test_block4_russian_stopwords_char_len_and_adaptive_prose_bm25() {
    let mut toks = Vec::new();
    tokenize_to_hashes(
        "в и с к у о а на по не ни из за от до но же ли бы да то во со об ко",
        &mut toks,
        64,
    );
    assert!(
        toks.is_empty(),
        "1-2 char Russian function words must not enter lexical index, got {:?}",
        toks
    );

    tokenize_to_hashes("в таблице транзакций BE-512 и кворум", &mut toks, 64);
    assert!(toks.len() >= 4, "content words and exact IDs must be indexed");

    let mut eng = SenseCoreEngine::new(
        SenseConfig {
            budget_bytes: 32768,
            d_k: 128,
            codec: Codec::Ternary158Bit,
            sim_thresh: 0.18,
            lock_thresh: 0.18,
            max_refetch_budget: 0.55,
            top_k: 5,
            irrev_weight: 3.0,
            gate: AdaptivePressureConfig::default(),
        },
        None,
    );

    let russian_facts = [
        "Сервер авторизации использует короткие токены доступа.",
        "Очередь сообщений настроена с политикой повторной доставки.",
        "Резервное копирование базы выполняется каждую ночь.",
        "Кэш профилей инвалидируется через брокер событий.",
        "Мониторинг собирает метрики задержки каждые десять секунд.",
        "Балансировщик распределяет трафик между тремя зонами.",
        "Политика хранения логов ограничивает архив тридцатью днями.",
        "Шлюз отклоняет запросы без заголовка идемпотентности.",
        "Планировщик запускает переиндексацию каталога по воскресеньям.",
        "Миграции схемы применяются строго в транзакции.",
        "Реплика чтения обслуживает аналитические выборки.",
        "Сжатие снимков уменьшает объем диска вчетверо.",
        "Лимит соединений пула равен шестидесяти четырем.",
        "Таймаут внешнего платежного шлюза составляет пять секунд.",
        "Контроллер бюджета сохраняет необратимые инварианты.",
        "Проверка контрольной суммы защищает журнал от битых байтов.",
        "Канареечный релиз получает пять процентов входящего трафика.",
        "Калибровка гироскопа квадрокоптера выполняется магнитометром на стартовой площадке.",
        "Уведомления о сбоях отправляются дежурному инженеру.",
        "Бинарный протокол сериализует заголовки в фиксированный буфер.",
        "Фоновый воркер очищает просроченные сессии раз в час.",
        "Сегментация тенантов изолирует данные разных команд.",
        "Фильтр спама отбрасывает повторяющиеся системные предупреждения.",
        "Реестр сервисов хранит актуальные версии контрактов.",
        "Тестовый стенд разворачивается автоматически на каждый коммит.",
    ];

    let mut q_vec = vec![0.0f32; 128];
    q_vec[0] = 1.0;

    for (i, text) in russian_facts.iter().enumerate() {
        let mut v = vec![0.0f32; 128];
        if i == 0 {
            v[0] = 0.42;
            v[1] = (1.0f32 - 0.42 * 0.42).sqrt();
        } else if i == 17 {
            v[0] = 0.38;
            v[2] = (1.0f32 - 0.38 * 0.38).sqrt();
        } else {
            v[3 + (i % 120)] = 1.0;
        }
        eng.write(
            format!("ru_{i:02}"),
            (i + 1) as u64,
            SourceType::Irreversible,
            f32::INFINITY,
            &v,
            &[],
            (*text).to_string(),
            "test://ru".into(),
        );
    }

    // 3 exact rare Russian words on 25 docs -> BM25 ~ 8.0 (< old fixed 10.0, >= adaptive prose_thresh ~ 6.27).
    let hits = eng.query_hybrid(
        &q_vec,
        "гироскопа квадрокоптера магнитометром",
        30,
        Some(5),
        10.0,
        0.8,
    );
    assert!(!hits.is_empty());
    let target = hits.iter().find(|h| h.fact_id == "ru_17").unwrap();
    assert!(
        target.lexical_score >= 6.0 && target.lexical_score < 10.0,
        "expected adaptive prose BM25 in [6.0, 10.0) on 25 Russian facts, got {}",
        target.lexical_score
    );
    assert_eq!(
        hits[0].fact_id,
        "ru_17",
        "exact rare Russian prose terms should promote ru_17 to rank #1, got {:?}",
        hits.iter()
            .map(|h| (&h.fact_id, h.score, h.dense_score, h.lexical_score))
            .collect::<Vec<_>>()
    );

    // Cross-lingual protection: strong dense match must not be hijacked by stopword/1-word noise.
    let mut xling_q = vec![0.0f32; 128];
    xling_q[4] = 1.0; // exact dense match for ru_01
    let xhits = eng.query_hybrid(
        &xling_q,
        "message queue retry delivery policy на стартовой",
        31,
        Some(3),
        10.0,
        0.8,
    );
    assert_eq!(xhits[0].fact_id, "ru_01");
}

#[test]
fn test_v112_explicit_irreversible_never_evicted_on_free_budget_while_cheap_noise_evicted() {
    let dir = tmp_dir("irrev_free_budget");
    // Build a low-scoring controller (p_reuse < 0.15 < tau_noise_floor=0.20) to simulate an
    // out-of-distribution rule that previously got silently EVICTed on empty memory.
    let mut low_ctrl = TernaryController::new_byo_prior();
    low_ctrl.b2 = -4.0; // forces p_reuse < 0.10 < tau_noise_floor (0.20)
    let p_check = low_ctrl.predict(&[0.0f32; 80]);
    assert!(p_check < 0.20, "expected low prior p_reuse < 0.20, got {p_check}");

    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 8192,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, Some(low_ctrl)).unwrap();

    let irrev_rules = [
        ("ir_1", "Лимит возврата без апрува 100 USD."),
        ("ir_2", "Политика счета: удалять записи физически запрещено, только purged_at."),
        ("ir_3", "Always require Idempotency-Key on POST /v1/charge."),
        ("ir_4", "Релиз в пятницу после 16:00 запрещен."),
        ("ir_5", "Keep P99 latency below 40 ms on checkout."),
        ("ir_6", "Максимальный размер батча очередей 64 сообщения."),
        ("ir_7", "Never expose internal stack traces in public API JSON."),
        ("ir_8", "Квота токенов на одного тенанта равна 32 KB строго."),
    ];

    for (i, (fid, txt)) in irrev_rules.iter().enumerate() {
        let v = unit_vec(128, 10 + i);
        let out = mgr
            .write(
                Some("v112_ns"),
                (*fid).to_string(),
                SourceType::Irreversible,
                f32::INFINITY,
                &v,
                None,
                None,
                (*txt).to_string(),
                "rule://policy".into(),
                false,
                None,
            )
            .unwrap();
        assert_eq!(
            out.decision,
            WriteDecision::Lock,
            "explicit Irreversible rule {fid} must LOCK on free budget even when p_reuse={:.3}",
            out.controller_score
        );
    }

    // 20 low-score Cheap noisy logs must STILL be evicted by tau_noise_floor=0.20!
    let mut cheap_evicted = 0usize;
    for i in 0..20usize {
        let out = mgr
            .write(
                Some("v112_ns"),
                format!("noise_{i:02}"),
                SourceType::Cheap,
                0.08,
                &unit_vec(128, 100 + i),
                None,
                None,
                format!("DEBUG heartbeat ok worker={i} status=200"),
                "log://ci".into(),
                false,
                None,
            )
            .unwrap();
        if out.decision == WriteDecision::Evict {
            cheap_evicted += 1;
        }
    }
    assert_eq!(cheap_evicted, 20, "all 20 low-score Cheap logs must still be evicted");

    // Verify 8/8 Irreversible rules are 100% retrievable!
    for (i, (fid, txt)) in irrev_rules.iter().enumerate() {
        let v = unit_vec(128, 10 + i);
        let (hits, _) = mgr
            .query_one("v112_ns", &v, txt, 5, true, None, false, false, None)
            .unwrap();
        assert!(
            hits.iter().any(|h| h.fact_id == *fid),
            "Irreversible rule {fid} missing from query hits"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v113_p0_8_irreversible_survives_cheap_and_tool_flood_under_8kb() {
    let dir = tmp_dir("p0_8_flood");
    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 8192,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, None).unwrap();

    // Case A: 10 Irreversible + 40 Cheap noise in 8 KB -> 10/10 Irreversible survive!
    for i in 0..10usize {
        let out = mgr
            .write(
                Some("ns_a"),
                format!("irrev_a_{i:02}"),
                SourceType::Irreversible,
                f32::INFINITY,
                &unit_vec(128, 10 + i),
                None,
                None,
                format!("Critical invariant A{i}: never drop audit table row_{i}."),
                "policy://a".into(),
                false,
                None,
            )
            .unwrap();
        assert_eq!(out.decision, WriteDecision::Lock);
    }
    for i in 0..40usize {
        let lam = 0.05 + (i % 4) as f32 * 0.01;
        let _ = mgr
            .write(
                Some("ns_a"),
                format!("cheap_a_{i:02}"),
                SourceType::Cheap,
                lam,
                &unit_vec(128, 100 + i),
                None,
                None,
                format!("DEBUG transient request log seq={i} latency=12ms"),
                format!("log://a_{i}"),
                false,
                None,
            )
            .unwrap();
    }
    for i in 0..10usize {
        let fid = format!("irrev_a_{i:02}");
        let (hits, _) = mgr
            .query_one(
                "ns_a",
                &unit_vec(128, 10 + i),
                &format!("row_{i}"),
                5,
                true,
                None,
                false,
                false,
                None,
            )
            .unwrap();
        assert!(
            hits.iter().any(|h| h.fact_id == fid && h.mode == "LOCK"),
            "Irreversible fact {fid} was evicted by Cheap noise!"
        );
    }

    // Case B: 8 Irreversible + 100 Tool (lam=0.45) + 100 Cheap (lam=0.08) in 8 KB -> 8/8 survive!
    for i in 0..8usize {
        let out = mgr
            .write(
                Some("ns_b"),
                format!("irrev_b_{i:02}"),
                SourceType::Irreversible,
                f32::INFINITY,
                &unit_vec(128, 500 + i),
                None,
                None,
                format!("Permanent rule B{i}: settlement token KEY_B_{i:02} required."),
                "policy://b".into(),
                false,
                None,
            )
            .unwrap();
        assert_eq!(out.decision, WriteDecision::Lock);
    }
    for i in 0..100usize {
        let _ = mgr
            .write(
                Some("ns_b"),
                format!("tool_b_{i:03}"),
                SourceType::Tool,
                0.45,
                &unit_vec(128, 600 + i),
                None,
                None,
                format!("Tool API output batch={i} status=ok items=42"),
                format!("tool://b_{i}"),
                false,
                None,
            )
            .unwrap();
        let _ = mgr
            .write(
                Some("ns_b"),
                format!("cheap_b_{i:03}"),
                SourceType::Cheap,
                0.08,
                &unit_vec(128, 800 + i),
                None,
                None,
                format!("TRACE poll tick={i} queue_depth=0"),
                format!("log://b_{i}"),
                false,
                None,
            )
            .unwrap();
    }
    for i in 0..8usize {
        let fid = format!("irrev_b_{i:02}");
        let (hits, _) = mgr
            .query_one(
                "ns_b",
                &unit_vec(128, 500 + i),
                &format!("KEY_B_{i:02}"),
                5,
                true,
                None,
                false,
                false,
                None,
            )
            .unwrap();
        assert!(
            hits.iter().any(|h| h.fact_id == fid && h.mode == "LOCK"),
            "Irreversible fact {fid} was evicted by 100 Tool + 100 Cheap flood!"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v113_p1_9_two_hop_survives_min_score_while_unrelated_abstains() {
    let dir = tmp_dir("p1_9_2hop_min_score");
    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 16384,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, None).unwrap();

    let mut e0 = vec![0.0f32; 128];
    e0[0] = 1.0;
    let mut e1 = vec![0.0f32; 128];
    e1[1] = 1.0;

    mgr.write(
        Some("g_ns"),
        "hop1".into(),
        SourceType::Irreversible,
        f32::INFINITY,
        &e0,
        None,
        None,
        "Service svc-orders publishes checkout jobs to queue rmq_settle_v4.".into(),
        "doc://hop1".into(),
        false,
        None,
    )
    .unwrap();
    mgr.write(
        Some("g_ns"),
        "hop2".into(),
        SourceType::Irreversible,
        f32::INFINITY,
        &e1,
        None,
        None,
        "Queue rmq_settle_v4 retries SQLSTATE 40001 with exponential backoff.".into(),
        "doc://hop2".into(),
        false,
        None,
    )
    .unwrap();
    for i in 0..8usize {
        let mut ei = vec![0.0f32; 128];
        ei[i + 2] = 1.0;
        mgr.write(
            Some("g_ns"),
            format!("dist_{i}"),
            SourceType::Irreversible,
            f32::INFINITY,
            &ei,
            None,
            None,
            format!("Unrelated telemetry rule number {i} for metrics dashboard."),
            "doc://dist".into(),
            false,
            None,
        )
        .unwrap();
    }

    // Query with min_score = 0.25: hop1 passes directly (dense ~1.0), hop2 passes via_2hop!
    let (hits, _) = mgr
        .query_one(
            "g_ns",
            &e0,
            "What retry policy applies to svc-orders?",
            5,
            true,
            None,
            false,
            true,
            Some(0.25),
        )
        .unwrap();
    let h1 = hits.iter().find(|h| h.fact_id == "hop1");
    let h2 = hits.iter().find(|h| h.fact_id == "hop2");
    assert!(
        h1.is_some_and(|h| !h.via_2hop),
        "expected direct hop1 with via_2hop=false, got {hits:?}"
    );
    assert!(
        h2.is_some_and(|h| h.via_2hop),
        "expected 2-hop bridge hop2 with via_2hop=true to survive min_score=0.25, got {hits:?}"
    );

    // Unrelated Russian query with orthogonal vector must still ABSTAIN cleanly!
    let mut e20 = vec![0.0f32; 128];
    e20[20] = 1.0;
    let (abstain_hits, _) = mgr
        .query_one(
            "g_ns",
            &e20,
            "Как приготовить классический красный борщ?",
            5,
            true,
            None,
            false,
            true,
            Some(0.25),
        )
        .unwrap();
    assert!(
        abstain_hits.is_empty(),
        "expected ABSTAIN on unrelated question, got {abstain_hits:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v113_p2_10_twin_rules_zero_false_supersede_in_engine_and_compactor() {
    use sense_core::compactor::{CompactConfig, CompactTurn, TurnKind, TurnRole, sense_compact};

    let twin_pairs: [(&str, &str); 8] = [
        (
            "RULE 01: Plan 'plus' costs 49000 RUB per year.",
            "UPDATE RULE 02: Plan 'family' costs 79000 RUB per year.",
        ),
        (
            "Tier 'free' allows 100 requests per minute.",
            "Updated tier 'pro' allows 5000 requests per minute.",
        ),
        (
            "Service auth-svc listens on port 8081.",
            "Changed service billing-svc listens on port 8082.",
        ),
        (
            "Topic payments_v1 uses 12 partitions.",
            "Now topic refunds_v1 uses 6 partitions.",
        ),
        (
            "Cluster prod-ru uses replica count 3.",
            "Updated cluster prod-kz uses replica count 2.",
        ),
        (
            "Key otp_code expires after 300 seconds.",
            "Instead key session_token expires after 86400 seconds.",
        ),
        (
            "Code ERR_NO_HEADER maps to HTTP 400.",
            "Updated code ERR_TOKEN_EXP maps to HTTP 401.",
        ),
        (
            "Bucket media-avatars retention is 30 days.",
            "New bucket media-exports retention is 7 days.",
        ),
    ];

    let mut eng = SenseCoreEngine::new(
        SenseConfig {
            budget_bytes: 16384,
            d_k: 128,
            ..SenseConfig::default()
        },
        None,
    );
    let shared_vec = unit_vec(128, 77);
    let zero_ctrl = [0.0f32; 76];

    // 1. Engine write_bitemporal(auto_supersede=true): 0/8 false positives!
    for (idx, (old_txt, new_txt)) in twin_pairs.iter().enumerate() {
        let step_a = (idx as u64) * 2 + 1;
        let step_b = step_a + 1;
        let _ = eng.write_bitemporal(
            format!("twin_a_{idx}"),
            step_a,
            SourceType::Irreversible,
            f32::INFINITY,
            &shared_vec,
            &zero_ctrl,
            (*old_txt).to_string(),
            format!("ref://twin_a_{idx}"),
            true,
            None,
        );
        let (_, _, sup_ids, _) = eng.write_bitemporal(
            format!("twin_b_{idx}"),
            step_b,
            SourceType::Irreversible,
            f32::INFINITY,
            &shared_vec,
            &zero_ctrl,
            (*new_txt).to_string(),
            format!("ref://twin_b_{idx}"),
            true,
            None,
        );
        assert!(
            sup_ids.is_empty(),
            "twin pair #{idx} falsely superseded in engine: {sup_ids:?} | old={old_txt} | new={new_txt}"
        );
    }

    // 2. Compactor sense_compact(enable_change_guard=true): 0/8 false positives!
    for (idx, (old_txt, new_txt)) in twin_pairs.iter().enumerate() {
        let turns = vec![
            CompactTurn {
                turn_id: format!("t_old_{idx}"),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: (*old_txt).to_string(),
                token_count: 16,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
            CompactTurn {
                turn_id: format!("t_new_{idx}"),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: (*new_txt).to_string(),
                token_count: 16,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
        ];
        let res = sense_compact(
            &turns,
            CompactConfig {
                target_token_budget: 512,
                keep_recent_turns: 1,
                enable_change_guard: true,
                enable_pointerize: true,
            },
            None,
        );
        assert_eq!(
            res.superseded_count, 0,
            "twin pair #{idx} falsely superseded in compactor: old={old_txt} | new={new_txt}"
        );
    }

    // 3. True update on the SAME entity ('plus' 49000 -> 59000) MUST supersede 100%!
    let real_old = "RULE 01: Plan 'plus' costs 49000 RUB per year.";
    let real_new = "UPDATE RULE 01: Plan 'plus' costs 59000 RUB per year.";
    let mut eng_real = SenseCoreEngine::new(
        SenseConfig {
            budget_bytes: 16384,
            d_k: 128,
            ..SenseConfig::default()
        },
        None,
    );
    let _ = eng_real.write_bitemporal(
        "r_plus_old".into(),
        1,
        SourceType::Irreversible,
        f32::INFINITY,
        &shared_vec,
        &zero_ctrl,
        real_old.to_string(),
        "ref://plus1".into(),
        true,
        None,
    );
    let (_, _, real_sup, _) = eng_real.write_bitemporal(
        "r_plus_new".into(),
        2,
        SourceType::Irreversible,
        f32::INFINITY,
        &shared_vec,
        &zero_ctrl,
        real_new.to_string(),
        "ref://plus2".into(),
        true,
        None,
    );
    assert_eq!(
        real_sup,
        vec!["r_plus_old".to_string()],
        "real update of same entity 'plus' must supersede old fact"
    );

    let real_compact = sense_compact(
        &[
            CompactTurn {
                turn_id: "c1".into(),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: real_old.to_string(),
                token_count: 16,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
            CompactTurn {
                turn_id: "c2".into(),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: real_new.to_string(),
                token_count: 16,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
        ],
        CompactConfig {
            target_token_budget: 512,
            keep_recent_turns: 1,
            enable_change_guard: true,
            enable_pointerize: true,
        },
        None,
    );
    assert_eq!(
        real_compact.superseded_count, 1,
        "real update of same entity 'plus' must supersede in compactor"
    );
}

#[test]
fn test_v114_two_hop_existing_low_dense_hit_survives_min_score() {
    let dir = tmp_dir("v114_2hop_existing");
    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 16384,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, None).unwrap();

    // 14-fact corpus: hop2 has weak cosine (~0.21 < 0.25) so it ALREADY enters primary 1-hop top_k=5
    // at rank #4 (behind hop1 + 2 mid-scoring distractors), with lexical_score == 0.0.
    // 2-hop graph boost promotes it to #2 and MUST mark via_2hop=true so min_score=0.25 preserves it!
    let mut e0 = vec![0.0f32; 128];
    e0[0] = 1.0;

    let make_corr = |c: f32, axis: usize| -> Vec<f32> {
        let mut v = vec![0.0f32; 128];
        v[0] = c;
        v[axis] = (1.0f32 - c * c).sqrt();
        v
    };

    mgr.write(
        Some("ns14"),
        "hop1".into(),
        SourceType::Irreversible,
        f32::INFINITY,
        &e0,
        None,
        None,
        "Service svc-orders publishes checkout jobs to queue rmq_settle_v4.".into(),
        "doc://hop1".into(),
        false,
        None,
    )
    .unwrap();
    // 2 distractors with slightly higher weak cosine (0.23, 0.22) so hop2 (0.21) starts at rank #4
    for (idx, cos) in [(0usize, 0.23f32), (1usize, 0.22f32)] {
        let v = make_corr(cos, 2 + idx);
        mgr.write(
            Some("ns14"),
            format!("weak_dist_{idx}"),
            SourceType::Irreversible,
            f32::INFINITY,
            &v,
            None,
            None,
            format!("Unrelated telemetry dashboard layout note alpha_{idx}."),
            "doc://dist".into(),
            false,
            None,
        )
        .unwrap();
    }
    let hop2_vec = make_corr(0.21, 5);
    mgr.write(
        Some("ns14"),
        "hop2".into(),
        SourceType::Irreversible,
        f32::INFINITY,
        &hop2_vec,
        None,
        None,
        "Queue rmq_settle_v4 retries SQLSTATE 40001 with exponential backoff.".into(),
        "doc://hop2".into(),
        false,
        None,
    )
    .unwrap();
    // 10 orthogonal distractors (total = 14 facts)
    for i in 0..10usize {
        let mut vi = vec![0.0f32; 128];
        vi[10 + i] = 1.0;
        mgr.write(
            Some("ns14"),
            format!("orth_{i}"),
            SourceType::Irreversible,
            f32::INFINITY,
            &vi,
            None,
            None,
            format!("Routine deployment note beta_{i} for cluster monitoring."),
            "doc://orth".into(),
            false,
            None,
        )
        .unwrap();
    }

    // Verify hop2 really enters primary 1-hop top_k=5 without graph hop (at rank #4, dense < 0.25)
    let (hits_no_graph, _) = mgr
        .query_one(
            "ns14",
            &e0,
            "What retry policy applies to svc-orders?",
            5,
            true,
            None,
            false,
            false,
            None,
        )
        .unwrap();
    let hop2_no_graph = hits_no_graph
        .iter()
        .position(|h| h.fact_id == "hop2")
        .expect("hop2 must enter primary 1-hop top_k=5 to reproduce existing-hit branch");
    assert!(hop2_no_graph >= 2, "expected hop2 at rank #3-#5, got #{}", hop2_no_graph + 1);
    assert!(hits_no_graph[hop2_no_graph].dense_score < 0.25);

    // With 2-hop enabled AND min_score=0.25: BOTH hop1 (#1, via_2hop=false) and hop2 (#2, via_2hop=true) return!
    let (hits, _) = mgr
        .query_one(
            "ns14",
            &e0,
            "What retry policy applies to svc-orders?",
            5,
            true,
            None,
            false,
            true,
            Some(0.25),
        )
        .unwrap();
    assert!(hits.len() >= 2, "expected hop1 + hop2, got {hits:?}");
    assert_eq!(hits[0].fact_id, "hop1");
    assert!(!hits[0].via_2hop, "rank #1 anchor must keep via_2hop=false");
    let h2 = hits.iter().find(|h| h.fact_id == "hop2");
    assert!(
        h2.is_some_and(|h| h.via_2hop && h.dense_score < 0.25),
        "existing low-dense 2-hop hit must survive min_score=0.25 with via_2hop=true, got {hits:?}"
    );
    assert_eq!(hits[1].fact_id, "hop2", "2-hop boost must promote hop2 to rank #2");

    // Unrelated query still returns ABSTAIN (empty)
    let mut e40 = vec![0.0f32; 128];
    e40[40] = 1.0;
    let (abstain, _) = mgr
        .query_one(
            "ns14",
            &e40,
            "Как приготовить классический красный борщ?",
            5,
            true,
            None,
            false,
            true,
            Some(0.25),
        )
        .unwrap();
    assert!(abstain.is_empty(), "unrelated query must ABSTAIN, got {abstain:?}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v115_fix1_rejected_update_and_supersede_preserve_old_fact() {
    let dir = tmp_dir("v115_fix1_preserve");
    // Low-scoring controller: rejects Cheap updates when budget is full (pressure > 0).
    let mut low_ctrl = TernaryController::new_byo_prior();
    low_ctrl.b2 = -6.0; // p_reuse < 0.01 < tau_rec_full (0.35) and < tau_noise_floor (0.20)

    let cfg = TenantManagerConfig {
        state_dir: dir.clone(),
        budget_bytes: 4096,
        d_k: 128,
        max_hot_namespaces: 4,
        sync_wal_on_write: false,
        online: OnlineConfig::default(),
        ..TenantManagerConfig::default()
    };
    let mgr = TenantManager::open(cfg, Some(low_ctrl.clone())).unwrap();

    // Fill 4096 B budget with 21 Irreversible LOCK slots (4040 / 4096 B occupied).
    // First fill with controller=None via direct engine or via free-budget writes:
    // Note: on full budget, explicit Irreversible with low_ctrl would also fail pressure gate;
    // so create base state with 21 Irreversible facts, then reopen with low_ctrl.
    drop(mgr);
    {
        let mgr_init = TenantManager::open(
            TenantManagerConfig {
                state_dir: dir.clone(),
                budget_bytes: 4096,
                d_k: 128,
                max_hot_namespaces: 4,
                sync_wal_on_write: false,
                online: OnlineConfig::default(),
                ..TenantManagerConfig::default()
            },
            None,
        )
        .unwrap();
        for i in 0..21usize {
            let out = mgr_init
                .write(
                    Some("f1"),
                    format!("rule_{i:02}"),
                    SourceType::Irreversible,
                    f32::INFINITY,
                    &unit_vec(128, 10 + i),
                    None,
                    None,
                    format!("CRITICAL_OLD_RULE_{i:02}: refund cap is 100 USD."),
                    "policy://v1".into(),
                    false,
                    None,
                )
                .unwrap();
            assert_eq!(out.decision, WriteDecision::Lock);
        }
        let (st, _) = mgr_init.namespace_stats("f1").unwrap();
        assert_eq!(st.used_bytes, 4040);
        mgr_init.snapshot(Some("f1")).unwrap();
    }

    // Reopen on full 4040/4096 B budget with low-scoring controller.
    let mgr = TenantManager::open(
        TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 4096,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        },
        Some(low_ctrl),
    )
    .unwrap();

    // Case A: Attempt to overwrite existing `rule_05` with a Cheap write that controller rejects.
    let out_a = mgr
        .write(
            Some("f1"),
            "rule_05".into(),
            SourceType::Cheap,
            0.08,
            &unit_vec(128, 15),
            None,
            None,
            "Transient cheap noise overwrite attempt".into(),
            "log://noise".into(),
            false,
            None,
        )
        .unwrap();
    assert_eq!(out_a.decision, WriteDecision::Evict);

    // Case B: Attempt a new Cheap write with `explicit_supersedes = Some("rule_06")` that controller rejects.
    let out_b = mgr
        .write(
            Some("f1"),
            "rule_06_new".into(),
            SourceType::Cheap,
            0.08,
            &unit_vec(128, 16),
            None,
            None,
            "Rejected supersede attempt".into(),
            "log://noise2".into(),
            false,
            Some("rule_06"),
        )
        .unwrap();
    assert_eq!(out_b.decision, WriteDecision::Evict);
    assert!(
        out_b.superseded_fact_ids.is_empty(),
        "rejected write must not supersede rule_06: {:?}",
        out_b.superseded_fact_ids
    );

    // Case C: Even WITHOUT a low-scoring controller (controller=None), a Cheap overwrite of `rule_07`
    // that cannot evict Irreversible slots on full 4040/4096 B budget (when Ptr cap is blocked) or
    // normal query of rule_05 and rule_06 MUST still return the original CRITICAL_OLD_RULE text!
    let (h5, _) = mgr
        .query_one("f1", &unit_vec(128, 15), "CRITICAL_OLD_RULE_05", 5, true, None, false, false, None)
        .unwrap();
    assert!(
        h5.iter().any(|h| h.fact_id == "rule_05"
            && h.text.as_deref().is_some_and(|t| t.contains("CRITICAL_OLD_RULE_05"))),
        "old rule_05 was lost after rejected overwrite! hits={h5:?}"
    );
    let (h6, _) = mgr
        .query_one("f1", &unit_vec(128, 16), "CRITICAL_OLD_RULE_06", 5, true, None, false, false, None)
        .unwrap();
    assert!(
        h6.iter().any(|h| h.fact_id == "rule_06"
            && h.text.as_deref().is_some_and(|t| t.contains("CRITICAL_OLD_RULE_06"))),
        "old rule_06 was archived/lost after rejected supersede! hits={h6:?}"
    );

    // Snapshot & reload: both old rules must still survive restart!
    mgr.snapshot(Some("f1")).unwrap();
    drop(mgr);
    let mgr2 = TenantManager::open(
        TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 4096,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        },
        None,
    )
    .unwrap();
    for (fid, seed, needle) in [
        ("rule_05", 15usize, "CRITICAL_OLD_RULE_05"),
        ("rule_06", 16usize, "CRITICAL_OLD_RULE_06"),
    ] {
        let (hits, _) = mgr2
            .query_one("f1", &unit_vec(128, seed), needle, 5, true, None, false, false, None)
            .unwrap();
        assert!(
            hits.iter().any(|h| h.fact_id == fid && h.text.as_deref().is_some_and(|t| t.contains(needle))),
            "old {fid} lost after snapshot+restart! hits={hits:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v115_fix2_dimension_mismatch_error_on_reopen_different_dk() {
    let dir = tmp_dir("v115_fix2_dk_mismatch");
    {
        let mgr128 = TenantManager::open(
            TenantManagerConfig {
                state_dir: dir.clone(),
                budget_bytes: 16384,
                d_k: 128,
                max_hot_namespaces: 4,
                sync_wal_on_write: false,
                online: OnlineConfig::default(),
                ..TenantManagerConfig::default()
            },
            None,
        )
        .unwrap();
        mgr128
            .write(
                Some("prod_ns"),
                "k1".into(),
                SourceType::Irreversible,
                f32::INFINITY,
                &unit_vec(128, 1),
                None,
                None,
                "Stored with d_k=128 invariant TOKEN_DK_128.".into(),
                "doc://dk".into(),
                false,
                None,
            )
            .unwrap();
        mgr128.snapshot(Some("prod_ns")).unwrap();
    }

    // Reopen same state_dir with d_k=384 -> MUST return explicit dimension mismatch error naming 128 and 384!
    let res384 = TenantManager::open(
        TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 16384,
            d_k: 384,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        },
        None,
    );
    let err = match res384 {
        Err(e) => e,
        Ok(mgr384) => mgr384
            .query_one("prod_ns", &unit_vec(384, 1), "TOKEN_DK_128", 5, true, None, false, false, None)
            .expect_err("expected dimension mismatch error on d_k=384"),
    };
    assert!(
        err.contains("128") && err.contains("384") && err.contains("dimension mismatch"),
        "expected explicit dimension mismatch error mentioning 128 and 384, got: {err}"
    );

    // Reopen back with d_k=128 -> 100% works!
    let mgr_ok = TenantManager::open(
        TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 16384,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        },
        None,
    )
    .unwrap();
    let (hits, _) = mgr_ok
        .query_one("prod_ns", &unit_vec(128, 1), "TOKEN_DK_128", 5, true, None, false, false, None)
        .unwrap();
    assert!(hits.iter().any(|h| h.fact_id == "k1"), "fact k1 missing on d_k=128 reopen: {hits:?}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_v115_fix3_compact_word_boundary_ellipsis_and_truncated_flag() {
    use sense_core::compactor::{CompactConfig, CompactTurn, TurnKind, TurnRole, sense_compact};

    let long_ru = "Обязательное правило биллинга: списание за быструю проверку, сохранение отчета и отправку уведомления клиенту выполняется строго транзакционно через очередь расчетов с обязательным ключом идемпотентности и повторной доставкой не более трех раз при временной ошибке базы данных.";
    let short_ru = "Короткое правило: таймаут 5 секунд.";

    let res = sense_compact(
        &[
            CompactTurn {
                turn_id: "short_rule".into(),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: short_ru.to_string(),
                token_count: 0,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
            CompactTurn {
                turn_id: "long_rule".into(),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: long_ru.to_string(),
                token_count: 0,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
        ],
        CompactConfig {
            target_token_budget: 48,
            keep_recent_turns: 0,
            enable_change_guard: false,
            enable_pointerize: false,
        },
        None,
    );
    assert!(
        res.out_total_tokens <= 48,
        "budget exceeded: {}",
        res.out_total_tokens
    );
    let t_short = res.turns.iter().find(|t| t.turn_id == "short_rule").expect("short_rule kept");
    assert!(!t_short.truncated, "untruncated turn must report truncated=false");
    let t_long = res.turns.iter().find(|t| t.turn_id == "long_rule").expect("long_rule kept");
    assert!(t_long.truncated, "truncated turn must report truncated=true");
    assert!(
        t_long.text.ends_with("..."),
        "truncated text must end with '...': {:?}",
        t_long.text
    );
    // Ensure we did NOT cut mid-word: every word before "..." must match a full word of `long_ru`!
    let prefix = t_long.text.trim_end_matches("...").trim();
    let orig_words: Vec<&str> = long_ru.split_whitespace().collect();
    let cut_words: Vec<&str> = prefix.split_whitespace().collect();
    assert!(!cut_words.is_empty());
    assert_eq!(
        cut_words.as_slice(),
        &orig_words[..cut_words.len()],
        "must truncate cleanly on word boundary, got: {:?}",
        t_long.text
    );
}

#[test]
fn test_v115_fix4_small_corpus_exact_code_survives_min_score() {
    for n_docs in [1usize, 2, 3, 10] {
        let dir = tmp_dir(&format!("v115_fix4_n{n_docs}"));
        let mgr = TenantManager::open(
            TenantManagerConfig {
                state_dir: dir.clone(),
                budget_bytes: 16384,
                d_k: 128,
                max_hot_namespaces: 4,
                sync_wal_on_write: false,
                online: OnlineConfig::default(),
                ..TenantManagerConfig::default()
            },
            None,
        )
        .unwrap();

        let mut e0 = vec![0.0f32; 128];
        e0[0] = 1.0;
        mgr.write(
            Some("sc"),
            "airate_rule".into(),
            SourceType::Irreversible,
            f32::INFINITY,
            &e0,
            None,
            None,
            "Тарифный код AIRATE-9378 активирует приоритетную маршрутизацию.".into(),
            "doc://airate".into(),
            false,
            None,
        )
        .unwrap();

        for i in 1..n_docs {
            let mut ei = vec![0.0f32; 128];
            ei[i] = 1.0;
            mgr.write(
                Some("sc"),
                format!("other_{i}"),
                SourceType::Irreversible,
                f32::INFINITY,
                &ei,
                None,
                None,
                format!("Стандартная заметка мониторинга номер {i} без кодов."),
                format!("doc://o_{i}"),
                false,
                None,
            )
            .unwrap();
        }

        // Zero vector (or orthogonal vector) + min_score=0.40: exact code AIRATE-9378 MUST be found!
        let zero_vec = vec![0.0f32; 128];
        let (hits, _) = mgr
            .query_one("sc", &zero_vec, "AIRATE-9378", 5, true, None, false, false, Some(0.40))
            .unwrap();
        assert!(
            hits.iter().any(|h| h.fact_id == "airate_rule"),
            "n_docs={n_docs}: exact code AIRATE-9378 lost under min_score=0.40! hits={hits:?}"
        );

        // Unrelated query with zero vector + min_score=0.40 MUST ABSTAIN!
        let (abs, _) = mgr
            .query_one("sc", &zero_vec, "погода в токио", 5, true, None, false, false, Some(0.40))
            .unwrap();
        assert!(
            abs.is_empty(),
            "n_docs={n_docs}: unrelated query must ABSTAIN, got {abs:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_v115_fix5a_bitemporal_as_of_without_vector_model_10_pairs() {
    let dir = tmp_dir("v115_fix5a_as_of");
    let mgr = TenantManager::open(
        TenantManagerConfig {
            state_dir: dir.clone(),
            budget_bytes: 32768,
            d_k: 128,
            max_hot_namespaces: 4,
            sync_wal_on_write: false,
            online: OnlineConfig::default(),
            ..TenantManagerConfig::default()
        },
        None,
    )
    .unwrap();

    let zero_vec = vec![0.0f32; 128];
    let mut old_steps = Vec::new();
    for i in 0..10usize {
        let old_out = mgr
            .write(
                Some("bt"),
                format!("cfg_old_{i}"),
                SourceType::Irreversible,
                f32::INFINITY,
                &zero_vec,
                None,
                None,
                format!("Policy ITEM_{i:02}: legacy limit is {} USD.", 100 + i * 10),
                format!("doc://old_{i}"),
                false,
                None,
            )
            .unwrap();
        old_steps.push(old_out.step);
    }
    for i in 0..10usize {
        let old_fid = format!("cfg_old_{i}");
        mgr.write(
            Some("bt"),
            format!("cfg_new_{i}"),
            SourceType::Irreversible,
            f32::INFINITY,
            &zero_vec,
            None,
            None,
            format!("Policy ITEM_{i:02}: updated limit is {} USD.", 500 + i * 10),
            format!("doc://new_{i}"),
            false,
            Some(&old_fid),
        )
        .unwrap();
    }

    // 1. Current query (`as_of = None`): 0/10 old records leaked!
    for i in 0..10usize {
        let q = format!("ITEM_{i:02}");
        let (cur_hits, _) = mgr
            .query_one("bt", &zero_vec, &q, 5, true, None, false, false, None)
            .unwrap();
        assert!(
            !cur_hits.iter().any(|h| h.fact_id == format!("cfg_old_{i}")),
            "as_of=None leaked archived cfg_old_{i}: {cur_hits:?}"
        );
        assert!(
            cur_hits.iter().any(|h| h.fact_id == format!("cfg_new_{i}")),
            "as_of=None missing current cfg_new_{i}: {cur_hits:?}"
        );
    }

    // 2. Point-in-time `as_of = Some(old_step)` with zero vector: 10/10 old records MUST be found!
    let mut found_old = 0usize;
    for (i, &t_old) in old_steps.iter().enumerate() {
        let q = format!("ITEM_{i:02}");
        let (hist_hits, _) = mgr
            .query_one("bt", &zero_vec, &q, 5, true, Some(t_old), false, false, None)
            .unwrap();
        if hist_hits.iter().any(|h| {
            h.fact_id == format!("cfg_old_{i}")
                && h.text
                    .as_deref()
                    .is_some_and(|t| t.contains(&format!("legacy limit is {} USD", 100 + i * 10)))
        }) {
            found_old += 1;
        }
    }
    assert_eq!(
        found_old, 10,
        "expected 10/10 historical old records via as_of without vector model, got {found_old}/10"
    );

    let _ = fs::remove_dir_all(&dir);
}
