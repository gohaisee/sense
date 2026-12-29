//! 1-Millisecond Zero-LLM Context Compactor (`sense_compact()`, `#![deny(unsafe_code)]`).
//!
//! Universal, domain-agnostic turn-level context compaction combining:
//!   1. Bi-temporal deduplication (`source_ref` overwrite + zero-LLM `ChangeGuard` supersede)
//!   2. 3-mode decision (`KEEP_VERBATIM` / `POINTERIZE` / `DROP`) using `.sbit` controller + `lam` + kind
//!   3. Deterministic extractive pointerization preserving `source_ref`, exact IDs, symbols, and anchors
//!   4. Strict value-density packing guaranteeing `out_tokens <= target_token_budget` in 100% of cases!

use std::collections::HashMap;

use crate::controller::TernaryController;
use crate::lexical::{LexicalIndex, SupersedeRelation, check_zero_llm_supersede, is_exact_identifier};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnRole {
    System = 0,
    User = 1,
    Assistant = 2,
    Tool = 3,
}

impl TurnRole {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" => Self::System,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => Self::User,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnKind {
    Constraint = 0,
    Decision = 1,
    Error = 2,
    FileRead = 3,
    Diff = 4,
    Search = 5,
    Log = 6,
    Chat = 7,
}

impl TurnKind {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "constraint" | "rule" | "invariant" => Self::Constraint,
            "decision" | "arch" => Self::Decision,
            "error" | "stacktrace" => Self::Error,
            "file_read" | "file" => Self::FileRead,
            "diff" | "git_diff" => Self::Diff,
            "search" | "db_query" | "api_resp" => Self::Search,
            "log" | "ci_log" | "build_log" => Self::Log,
            _ => Self::Chat,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Constraint => "constraint",
            Self::Decision => "decision",
            Self::Error => "error",
            Self::FileRead => "file_read",
            Self::Diff => "diff",
            Self::Search => "search",
            Self::Log => "log",
            Self::Chat => "chat",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactAction {
    KeepVerbatim,
    Pointerize,
    Drop,
    Superseded,
}

impl CompactAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::KeepVerbatim => "KEEP_VERBATIM",
            Self::Pointerize => "POINTERIZE",
            Self::Drop => "DROP",
            Self::Superseded => "SUPERSEDED",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompactTurn {
    pub turn_id: String,
    pub role: TurnRole,
    pub kind: TurnKind,
    pub text: String,
    pub token_count: usize,
    pub source_ref: String,
    pub lam: f32,
    pub key_vec: Vec<f32>,
    pub ctrl_features: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct CompactConfig {
    pub target_token_budget: usize,
    pub keep_recent_turns: usize,
    pub enable_change_guard: bool,
    pub enable_pointerize: bool,
}

impl Default for CompactConfig {
    fn default() -> Self {
        Self {
            target_token_budget: 4000,
            keep_recent_turns: 6,
            enable_change_guard: true,
            enable_pointerize: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompactedTurn {
    pub turn_id: String,
    pub role: TurnRole,
    pub kind: TurnKind,
    pub action: CompactAction,
    pub text: String,
    pub orig_tokens: usize,
    pub out_tokens: usize,
    pub source_ref: String,
    pub superseded_by: Option<String>,
    pub truncated: bool,
}

#[derive(Debug, Clone)]
pub struct CompactResult {
    pub turns: Vec<CompactedTurn>,
    pub orig_total_tokens: usize,
    pub out_total_tokens: usize,
    pub target_token_budget: usize,
    pub kept_verbatim_count: usize,
    pub pointerized_count: usize,
    pub dropped_count: usize,
    pub superseded_count: usize,
}

#[inline]
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let words = text.split_whitespace().count();
    let by_words = ((words as f32) * 1.33).ceil() as usize;
    let by_chars = text.len().div_ceil(4);
    by_words.max(by_chars.min(words.saturating_mul(3).max(1))).max(1)
}

#[inline]
fn safe_truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        let x = if a[i].is_finite() { a[i] } else { 0.0 };
        let y = if b[i].is_finite() { b[i] } else { 0.0 };
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-8);
    (dot / denom).clamp(-1.0, 1.0)
}

/// Extract up to `max_ids` high-signal exact identifiers (`ERR_*`, `BE-*`, `SQLSTATE`, `snake_case`,
/// `CamelCase`, `v1.2.3`, hex flags, paths) from a turn for zero-LLM extractive pointers.
fn extract_exact_ids_for_ptr(text: &str, max_ids: usize) -> Vec<String> {
    let mut ids: Vec<String> = Vec::with_capacity(max_ids);
    let scan = safe_truncate_utf8(text, 6144);
    for raw in scan.split(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '?' | '!')
    }) {
        if ids.len() >= max_ids {
            break;
        }
        let w = raw.trim_matches(['.', ':', '-', '/', '*', '#', '=']);
        if w.len() < 3 || w.len() > 64 {
            continue;
        }
        let lc = w.to_ascii_lowercase();
        let has_camel = {
            let mut pl = false;
            let mut ok = false;
            for ch in w.chars() {
                if pl && ch.is_uppercase() {
                    ok = true;
                    break;
                }
                pl = ch.is_lowercase();
            }
            ok
        };
        let is_id = is_exact_identifier(&lc) || has_camel;
        if is_id && !ids.iter().any(|x| x.eq_ignore_ascii_case(w)) {
            ids.push(w.to_string());
        }
    }
    ids
}

/// Deterministically compress a recoverable tool output into a compact 1-2 line extractive pointer
/// preserving `source_ref`, exact IDs/symbols, and the highest-signal anchor line (0 LLM calls!).
fn make_extractive_pointer(turn: &CompactTurn, orig_tok: usize) -> (String, usize) {
    let ids = extract_exact_ids_for_ptr(&turn.text, 6);
    let sref = if turn.source_ref.is_empty() {
        format!("turn://{}", turn.turn_id)
    } else {
        turn.source_ref.clone()
    };

    // Pick best informative anchor line (preferring error/signature/heading/diff-header lines!)
    let mut best_line = "";
    let mut best_score = -1i32;
    for raw_ln in turn.text.lines().take(64) {
        let ln = raw_ln.trim();
        if ln.len() < 6 {
            continue;
        }
        let mut sc = 0i32;
        if ln.contains("ERR_") || ln.contains("ERROR") || ln.contains("FATAL") || ln.contains("panic") || ln.contains("SQLSTATE") {
            sc += 5;
        }
        if ln.starts_with("pub fn ") || ln.starts_with("fn ") || ln.starts_with("func ") || ln.starts_with("def ") || ln.starts_with("class ") || ln.starts_with("struct ") || ln.starts_with("+++") || ln.starts_with("@@") {
            sc += 4;
        }
        if ln.contains("BE-") || ln.contains("PROJ-") || ln.contains("SELECT ") || ln.contains("CREATE ") {
            sc += 3;
        }
        if sc == 0 && best_score < 0 {
            sc = 1;
        }
        if sc > best_score {
            best_score = sc;
            best_line = ln;
        }
    }
    let anchor = safe_truncate_utf8(best_line, 140);
    let id_part = if ids.is_empty() {
        String::new()
    } else {
        format!(" | ids={}", ids.join(","))
    };
    let stub = if anchor.is_empty() {
        format!("[PTR ref={sref} | kind={} | orig={orig_tok}t{id_part}]", turn.kind.as_str())
    } else {
        format!("[PTR ref={sref} | kind={} | orig={orig_tok}t{id_part} | {anchor}]", turn.kind.as_str())
    };
    let est = estimate_tokens(&stub);
    (stub, est)
}

/// Truncate a single turn's text cleanly on a word boundary with `"..."` strictly within `max_tokens`.
fn truncate_to_token_cap(text: &str, max_tokens: usize) -> (String, usize) {
    if max_tokens == 0 {
        return (String::new(), 0);
    }
    let cur = estimate_tokens(text);
    if cur <= max_tokens {
        return (text.to_string(), cur);
    }
    // Prefer whole-word boundary with trailing "..." so Cyrillic/Latin words are never split mid-word.
    let mut out = String::new();
    for w in text.split_whitespace() {
        let mut cand = String::with_capacity(out.len() + w.len() + 4);
        if !out.is_empty() {
            cand.push_str(&out);
            cand.push(' ');
        }
        cand.push_str(w);
        cand.push_str("...");
        if estimate_tokens(&cand) <= max_tokens {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(w);
        } else {
            break;
        }
    }
    if !out.is_empty() {
        out.push_str("...");
        let tok = estimate_tokens(&out);
        return (out, tok);
    }

    // Fallback for a single giant token without whitespace: safe UTF-8 byte cut with "..." when it fits.
    let max_bytes = max_tokens.saturating_mul(3).max(4);
    let mut fallback = safe_truncate_utf8(text.trim(), max_bytes).to_string();
    while !fallback.is_empty() {
        let with_el = format!("{fallback}...");
        let tok = estimate_tokens(&with_el);
        if tok <= max_tokens {
            return (with_el, tok);
        }
        let new_len = fallback.len() * 3 / 4;
        if new_len == 0 {
            break;
        }
        fallback = safe_truncate_utf8(&fallback, new_len).to_string();
    }
    let mut bare = safe_truncate_utf8(text.trim(), max_bytes).to_string();
    while estimate_tokens(&bare) > max_tokens && !bare.is_empty() {
        let new_len = bare.len() * 3 / 4;
        if new_len == 0 {
            bare.clear();
            break;
        }
        bare = safe_truncate_utf8(&bare, new_len).to_string();
    }
    let tok = estimate_tokens(&bare);
    (bare, tok)
}

/// Run 1ms Zero-LLM Context Compaction over `turns` strictly within `cfg.target_token_budget`.
pub fn sense_compact(
    turns: &[CompactTurn],
    cfg: CompactConfig,
    controller: Option<&TernaryController>,
) -> CompactResult {
    let n = turns.len();
    let mut orig_toks: Vec<usize> = Vec::with_capacity(n);
    let mut orig_total = 0usize;
    for t in turns {
        let tk = if t.token_count > 0 { t.token_count } else { estimate_tokens(&t.text) };
        orig_toks.push(tk);
        orig_total = orig_total.saturating_add(tk);
    }

    if n == 0 || cfg.target_token_budget == 0 {
        return CompactResult {
            turns: Vec::new(),
            orig_total_tokens: orig_total,
            out_total_tokens: 0,
            target_token_budget: cfg.target_token_budget,
            kept_verbatim_count: 0,
            pointerized_count: 0,
            dropped_count: n,
            superseded_count: 0,
        };
    }

    // --- Stage 1: Bi-Temporal Deduplication (`source_ref` overwrite + `ChangeGuard` supersede) ---
    let mut superseded_by: Vec<Option<String>> = vec![None; n];
    if cfg.enable_change_guard {
        let mut last_by_sref: HashMap<&str, usize> = HashMap::with_capacity(n / 2 + 4);
        let mut active_rules: Vec<usize> = Vec::with_capacity(32);

        for (i, t) in turns.iter().enumerate() {
            // 1a. Exact `source_ref` re-read / overwrite supersedes earlier stale read
            if !t.source_ref.is_empty()
                && matches!(t.kind, TurnKind::FileRead | TurnKind::Diff | TurnKind::Search | TurnKind::Log)
                && let Some(prev_idx) = last_by_sref.insert(t.source_ref.as_str(), i)
            {
                superseded_by[prev_idx] = Some(t.turn_id.clone());
            }

            // 1b. Zero-LLM ChangeGuard supersede on irreversible rules / decisions / user constraints
            let is_rule_like = matches!(t.kind, TurnKind::Constraint | TurnKind::Decision)
                || (t.role == TurnRole::User && !t.lam.is_finite());
            if is_rule_like {
                let mut newly_sup = Vec::new();
                for &old_i in &active_rules {
                    if superseded_by[old_i].is_some() {
                        continue;
                    }
                    let old_t = &turns[old_i];
                    let cos = if !old_t.key_vec.is_empty() && old_t.key_vec.len() == t.key_vec.len() {
                        cosine_f32(&old_t.key_vec, &t.key_vec)
                    } else {
                        // Standalone zero-encoder lexical cosine proxy
                        let (jac, _) = LexicalIndex::token_jaccard(&old_t.text, &t.text);
                        (jac * 2.2).min(1.0)
                    };
                    let rel = check_zero_llm_supersede(&old_t.text, &t.text, cos);
                    if matches!(rel, SupersedeRelation::Supersede | SupersedeRelation::Contradict) {
                        newly_sup.push(old_i);
                    }
                }
                for old_i in newly_sup {
                    superseded_by[old_i] = Some(t.turn_id.clone());
                }
                active_rules.push(i);
            }
        }
    }

    // --- Stage 2: Score every active turn & prepare Verbatim vs Pointerize candidates ---
    let tail_start = n.saturating_sub(cfg.keep_recent_turns);

    #[derive(Clone)]
    struct Cand {
        idx: usize,
        priority_tier: u8, // 0 = Mandatory Rule/System, 1 = Recent Tail, 2 = Tool Pointer, 3 = Other Chat
        preferred: CompactAction,
        value: f32,
        verb_tok: usize,
        ptr_text: Option<String>,
        ptr_tok: usize,
    }

    let mut cands: Vec<Cand> = Vec::with_capacity(n);
    for (i, t) in turns.iter().enumerate() {
        if superseded_by[i].is_some() {
            continue;
        }
        let ot = orig_toks[i];
        let is_tail = i >= tail_start;
        let is_irrev = !t.lam.is_finite() || t.lam >= 1.0 || t.role == TurnRole::System;

        // Optional 559 B ternary controller score
        let ctrl_p = if let Some(ctrl) = controller {
            if t.ctrl_features.len() == ctrl.in_dim {
                ctrl.predict(&t.ctrl_features)
            } else if t.ctrl_features.len() + 4 == ctrl.in_dim {
                let mut feat = [0.0f32; 256];
                let m = t.ctrl_features.len().min(252);
                feat[..m].copy_from_slice(&t.ctrl_features[..m]);
                feat[ctrl.in_dim - 4] = 0.5;
                feat[ctrl.in_dim - 3] = 0.2;
                feat[ctrl.in_dim - 2] = (i as f32) / (n.max(1) as f32);
                feat[ctrl.in_dim - 1] = 0.3;
                ctrl.predict(&feat[..ctrl.in_dim])
            } else {
                0.5
            }
        } else {
            0.5
        };

        let recency_bonus = 1.0 + 0.5 * ((i as f32) / (n.max(1) as f32));
        let has_exact_id = !extract_exact_ids_for_ptr(&t.text, 1).is_empty();
        let id_bonus = if has_exact_id { 1.35 } else { 1.0 };

        // Classify default action & priority tier
        match t.kind {
            TurnKind::Log => {
                // Noisy CI/build logs: drop unless critical tail error
                if is_tail && (t.text.contains("ERROR") || t.text.contains("FAIL") || t.text.contains("panic")) {
                    let (pt, ptk) = make_extractive_pointer(t, ot);
                    cands.push(Cand {
                        idx: i,
                        priority_tier: 2,
                        preferred: if cfg.enable_pointerize && ot > ptk + 15 {
                            CompactAction::Pointerize
                        } else {
                            CompactAction::KeepVerbatim
                        },
                        value: 2.5 * recency_bonus,
                        verb_tok: ot,
                        ptr_text: Some(pt),
                        ptr_tok: ptk,
                    });
                }
                // Otherwise DROP (not pushed to cands -> 0 tokens!)
            }
            TurnKind::Constraint | TurnKind::Decision => {
                let val = (if is_irrev { 20.0 } else { 10.0 }) * (0.5 + ctrl_p) * id_bonus * recency_bonus;
                cands.push(Cand {
                    idx: i,
                    priority_tier: 0,
                    preferred: CompactAction::KeepVerbatim,
                    value: val,
                    verb_tok: ot,
                    ptr_text: None,
                    ptr_tok: 0,
                });
            }
            TurnKind::Error => {
                let (pt, ptk) = make_extractive_pointer(t, ot);
                let use_ptr = cfg.enable_pointerize && ot > 120 && !is_tail;
                cands.push(Cand {
                    idx: i,
                    priority_tier: if is_tail { 1 } else { 2 },
                    preferred: if use_ptr { CompactAction::Pointerize } else { CompactAction::KeepVerbatim },
                    value: 9.0 * (0.5 + ctrl_p) * id_bonus * recency_bonus,
                    verb_tok: ot,
                    ptr_text: Some(pt),
                    ptr_tok: ptk,
                });
            }
            TurnKind::FileRead | TurnKind::Diff | TurnKind::Search => {
                let (pt, ptk) = make_extractive_pointer(t, ot);
                let recoverable = t.lam.is_finite() && t.lam < 1.0;
                // Pointerize heavy recoverable tool outputs (reclaims 90-97% tokens while preserving source_ref + exact IDs!)
                let use_ptr = cfg.enable_pointerize && recoverable && (ot > ptk + 10);
                cands.push(Cand {
                    idx: i,
                    priority_tier: if is_tail && !use_ptr { 1 } else { 2 },
                    preferred: if use_ptr { CompactAction::Pointerize } else { CompactAction::KeepVerbatim },
                    value: (6.0 + 4.0 * ctrl_p) * id_bonus * recency_bonus,
                    verb_tok: ot,
                    ptr_text: Some(pt),
                    ptr_tok: ptk,
                });
            }
            TurnKind::Chat => {
                if t.role == TurnRole::System {
                    cands.push(Cand {
                        idx: i,
                        priority_tier: 0,
                        preferred: CompactAction::KeepVerbatim,
                        value: 25.0,
                        verb_tok: ot,
                        ptr_text: None,
                        ptr_tok: 0,
                    });
                } else if is_tail {
                    let (pt, ptk) = make_extractive_pointer(t, ot);
                    cands.push(Cand {
                        idx: i,
                        priority_tier: 1,
                        preferred: CompactAction::KeepVerbatim,
                        value: 8.0 * recency_bonus,
                        verb_tok: ot,
                        ptr_text: Some(pt),
                        ptr_tok: ptk,
                    });
                } else if is_irrev && (ctrl_p >= 0.35 || has_exact_id) {
                    cands.push(Cand {
                        idx: i,
                        priority_tier: 3,
                        preferred: CompactAction::KeepVerbatim,
                        value: 4.0 * (0.4 + ctrl_p) * id_bonus * recency_bonus,
                        verb_tok: ot,
                        ptr_text: None,
                        ptr_tok: 0,
                    });
                }
                // Low-value old filler chat -> DROP!
            }
        }
    }

    // --- Stage 3: Strict Value-Density Knapsack Packing (`used <= target_token_budget` GUARANTEED!) ---
    cands.sort_by(|a, b| {
        a.priority_tier.cmp(&b.priority_tier).then_with(|| {
            let ca = if a.preferred == CompactAction::Pointerize { a.ptr_tok } else { a.verb_tok }.max(1) as f32;
            let cb = if b.preferred == CompactAction::Pointerize { b.ptr_tok } else { b.verb_tok }.max(1) as f32;
            (b.value / cb).total_cmp(&(a.value / ca)).then_with(|| b.idx.cmp(&a.idx))
        })
    });

    let mut chosen: Vec<(CompactAction, String, usize, bool)> =
        vec![(CompactAction::Drop, String::new(), 0, false); n];
    for (i, sb) in superseded_by.iter().enumerate() {
        if sb.is_some() {
            chosen[i] = (CompactAction::Superseded, String::new(), 0, false);
        }
    }

    let mut used_tokens = 0usize;
    let budget = cfg.target_token_budget;

    for c in &cands {
        if used_tokens >= budget {
            break;
        }
        let rem = budget - used_tokens;
        match c.preferred {
            CompactAction::KeepVerbatim => {
                if c.verb_tok <= rem {
                    chosen[c.idx] = (CompactAction::KeepVerbatim, turns[c.idx].text.clone(), c.verb_tok, false);
                    used_tokens += c.verb_tok;
                } else if cfg.enable_pointerize
                    && let Some(ref pt) = c.ptr_text
                    && c.ptr_tok <= rem
                {
                    // Graceful downgrade from Verbatim to Pointer when tight on budget!
                    chosen[c.idx] = (CompactAction::Pointerize, pt.clone(), c.ptr_tok, false);
                    used_tokens += c.ptr_tok;
                } else if c.priority_tier == 0 && rem >= 12 {
                    // Mandatory rule/system turn that barely exceeded remaining budget: safe UTF-8 truncate
                    let (tr, tr_tok) = truncate_to_token_cap(&turns[c.idx].text, rem);
                    if tr_tok > 0 && tr_tok <= rem {
                        let was_truncated = tr != turns[c.idx].text;
                        chosen[c.idx] = (CompactAction::KeepVerbatim, tr, tr_tok, was_truncated);
                        used_tokens += tr_tok;
                    }
                }
            }
            CompactAction::Pointerize => {
                if let Some(ref pt) = c.ptr_text
                    && c.ptr_tok <= rem
                {
                    chosen[c.idx] = (CompactAction::Pointerize, pt.clone(), c.ptr_tok, false);
                    used_tokens += c.ptr_tok;
                }
            }
            CompactAction::Drop | CompactAction::Superseded => {}
        }
    }

    // Emit final compacted turns in strict original chronological order!
    let mut out_turns = Vec::with_capacity(n);
    let mut kept_v = 0usize;
    let mut ptr_c = 0usize;
    let mut drop_c = 0usize;
    let mut sup_c = 0usize;
    let mut out_total = 0usize;

    for (i, t) in turns.iter().enumerate() {
        let (act, txt, otok, trunc) = &chosen[i];
        match act {
            CompactAction::KeepVerbatim => {
                kept_v += 1;
                out_total += *otok;
                out_turns.push(CompactedTurn {
                    turn_id: t.turn_id.clone(),
                    role: t.role,
                    kind: t.kind,
                    action: *act,
                    text: txt.clone(),
                    orig_tokens: orig_toks[i],
                    out_tokens: *otok,
                    source_ref: t.source_ref.clone(),
                    superseded_by: None,
                    truncated: *trunc,
                });
            }
            CompactAction::Pointerize => {
                ptr_c += 1;
                out_total += *otok;
                out_turns.push(CompactedTurn {
                    turn_id: t.turn_id.clone(),
                    role: t.role,
                    kind: t.kind,
                    action: *act,
                    text: txt.clone(),
                    orig_tokens: orig_toks[i],
                    out_tokens: *otok,
                    source_ref: t.source_ref.clone(),
                    superseded_by: None,
                    truncated: false,
                });
            }
            CompactAction::Drop => drop_c += 1,
            CompactAction::Superseded => sup_c += 1,
        }
    }

    debug_assert!(out_total <= budget);
    CompactResult {
        turns: out_turns,
        orig_total_tokens: orig_total,
        out_total_tokens: out_total,
        target_token_budget: budget,
        kept_verbatim_count: kept_v,
        pointerized_count: ptr_c,
        dropped_count: drop_c,
        superseded_count: sup_c,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_compactor_strict_budget_supersede_and_pointerize() {
        let mut turns = vec![
            CompactTurn {
                turn_id: "t1".into(),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: "PgBouncer max_client_conn for ledger-svc is configured to 200 connections.".into(),
                token_count: 16,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
            CompactTurn {
                turn_id: "t2".into(),
                role: TurnRole::Tool,
                kind: TurnKind::FileRead,
                text: format!(
                    "pub fn handle_err_4012() -> Result<()> {{\n{}\n}}",
                    "    let _line = compute_match_score(a, b);\n".repeat(120)
                ),
                token_count: 900,
                source_ref: "src/gateway.rs:L10-L130".into(),
                lam: 0.08,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
            CompactTurn {
                turn_id: "t3".into(),
                role: TurnRole::User,
                kind: TurnKind::Constraint,
                text: "PgBouncer max_client_conn for ledger-svc updated to 1200 connections instead of 200.".into(),
                token_count: 18,
                source_ref: String::new(),
                lam: f32::INFINITY,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            },
        ];
        // Add 40 noisy CI logs
        for i in 0..40 {
            turns.push(CompactTurn {
                turn_id: format!("log_{i}"),
                role: TurnRole::Tool,
                kind: TurnKind::Log,
                text: format!("CI build step {i}: compiling crate foo-bar-baz layer #{i} CACHED ok"),
                token_count: 250,
                source_ref: String::new(),
                lam: 0.05,
                key_vec: Vec::new(),
                ctrl_features: Vec::new(),
            });
        }

        let res = sense_compact(
            &turns,
            CompactConfig {
                target_token_budget: 200,
                keep_recent_turns: 2,
                enable_change_guard: true,
                enable_pointerize: true,
            },
            None,
        );
        assert!(res.out_total_tokens <= 200);
        assert_eq!(res.superseded_count, 1);
        assert!(res.turns.iter().all(|t| t.turn_id != "t1"), "Stale t1 must be superseded!");
        assert!(res.turns.iter().any(|t| t.turn_id == "t3" && t.action == CompactAction::KeepVerbatim));
        let ptr = res.turns.iter().find(|t| t.turn_id == "t2").unwrap();
        assert_eq!(ptr.action, CompactAction::Pointerize);
        assert!(ptr.text.contains("src/gateway.rs:L10-L130"));
        assert!(ptr.text.contains("handle_err_4012"));
        assert!(ptr.out_tokens < 60);
    }
}
