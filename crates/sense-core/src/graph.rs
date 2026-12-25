//! Pure-Rust 2-Hop CSR Micro-Graph for Zero-LLM Multi-Hop Associative Recall (`#![deny(unsafe_code)]`).
//!
//! Design:
//!   - Extracts up to `MAX_EDGES_PER_SLOT = 16` high-signal entity hashes (exact identifiers,
//!     `snake_case`, `kebab-case`, `CamelCase`, backticked symbols, proper nouns, and rare long terms).
//!   - Stores compact bidirectional links (`doc -> fixed [u32; 16]` + `entity -> Vec<u32>`, ~8 B/edge)
//!     with zero external crates and zero `.unwrap()`/`.expect()`/`panic!()`.
//!   - Strict anti-hub IDF gate (`2 <= df <= max_df`) eliminates "vacuum hub" stop-words/generic terms.
//!   - Zero-allocation 2-hop spreading activation on the hot path using fixed stack/reusable scratch buffers.

use std::collections::HashMap;

use crate::lexical::is_exact_identifier;
use crate::sbit::fnv1a_32;

pub const MAX_EDGES_PER_SLOT: usize = 16;

#[inline]
fn is_graph_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "about" | "after" | "again" | "against" | "allow" | "allowed" | "always" | "among"
            | "because" | "before" | "being" | "below" | "between" | "cannot" | "change"
            | "changed" | "check" | "config" | "configured" | "could" | "current" | "default"
            | "during" | "every" | "exact" | "field" | "first" | "forbidden" | "found"
            | "going" | "great" | "group" | "handler" | "having" | "however" | "important"
            | "instead" | "internal" | "invariant" | "items" | "large" | "later" | "level"
            | "limit" | "local" | "mandatory" | "maybe" | "means" | "memory" | "message"
            | "might" | "migrated" | "never" | "notes" | "other" | "output" | "people"
            | "place" | "please" | "policy" | "point" | "production" | "prohibited" | "query"
            | "really" | "recent" | "recently" | "report" | "request" | "require" | "required"
            | "requires" | "result" | "return" | "right" | "rules" | "second" | "seconds"
            | "service" | "should" | "since" | "small" | "something" | "state" | "still"
            | "store" | "stores" | "strictly" | "switched" | "system" | "table" | "thank"
            | "thanks" | "their" | "there" | "these" | "thing" | "think" | "those" | "three"
            | "through" | "today" | "under" | "until" | "update" | "updated" | "using"
            | "value" | "version" | "where" | "which" | "while" | "would" | "write" | "years"
            | "более" | "будет" | "время" | "всегда" | "всего" | "данные" | "данных" | "делать"
            | "должен" | "должна" | "должно" | "должны" | "задача" | "запрещено" | "именно"
            | "инвариант" | "использовать" | "использует" | "каждый" | "клиент" | "когда"
            | "которая" | "которые" | "который" | "лимит" | "между" | "можно" | "надо"
            | "нельзя" | "нужно" | "обязательно" | "ошибка" | "перед" | "после" | "потому"
            | "правило" | "проверка" | "работает" | "разрешено" | "режим" | "секунд"
            | "сервис" | "сервиса" | "система" | "системы" | "случае" | "строго" | "также"
            | "таблица" | "таблицы" | "теперь" | "только" | "требование" | "требует"
            | "уровень" | "формат" | "хранит" | "через" | "чтобы" | "этого" | "этой"
    )
}

#[inline]
fn is_camel_case(tok: &str) -> bool {
    let mut prev_lower = false;
    for ch in tok.chars() {
        if prev_lower && ch.is_uppercase() {
            return true;
        }
        prev_lower = ch.is_lowercase();
    }
    false
}

/// Extract up to `MAX_EDGES_PER_SLOT` prioritized `(entity_hash, priority)` pairs into a stack array.
/// Priority 3: backticked symbols / code identifiers (`snake_case`, `kebab-case`, `CamelCase`, `BE-512`, `ERR_4012`, paths/topics).
/// Priority 2: mid-sentence Proper Nouns (people, places, named systems).
/// Priority 1: rare content words (`len >= 5` chars, non-stopword).
pub fn extract_graph_entities(text: &str) -> ([u32; MAX_EDGES_PER_SLOT], usize) {
    let mut cands: [(u32, u8); 48] = [(0, 0); 48];
    let mut n_cands = 0usize;

    let mut push_cand = |h: u32, prio: u8| {
        for item in cands.iter_mut().take(n_cands) {
            if item.0 == h {
                if prio > item.1 {
                    item.1 = prio;
                }
                return;
            }
        }
        if n_cands < cands.len() {
            cands[n_cands] = (h, prio);
            n_cands += 1;
        } else if let Some((min_pos, min_item)) =
            cands.iter().enumerate().min_by_key(|&(_, &(_, p))| p)
            && prio > min_item.1
        {
            cands[min_pos] = (h, prio);
        }
    };

    let scan = if text.len() > 4096 {
        let mut end = 4096;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        &text[..end]
    } else {
        text
    };

    // 1. Backticked symbols (highest precision entity anchors!)
    let mut rest = scan;
    while let Some(s) = rest.find('`') {
        let after = &rest[s + 1..];
        if let Some(e) = after.find('`') {
            let inner = after[..e].trim();
            if inner.len() >= 2 && inner.len() <= 80 {
                let lc = inner.to_lowercase();
                if !is_graph_stopword(&lc) {
                    push_cand(fnv1a_32(lc.as_bytes()), 3);
                }
            }
            rest = &after[e + 1..];
        } else {
            break;
        }
    }

    // 2. Scan whitespace/punctuation-delimited tokens
    let mut lc_buf = String::with_capacity(48);
    for (idx, raw) in scan
        .split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '?' | '!' | '«' | '»' | '\u{2014}' | '\u{2013}'
                )
        })
        .enumerate()
    {
        let w = raw.trim_matches(['.', ':', '-', '/', '*', '#', '=']);
        if w.len() < 2 || w.len() > 80 {
            continue;
        }
        let has_camel = is_camel_case(w);
        lc_buf.clear();
        for ch in w.chars() {
            for lc in ch.to_lowercase() {
                lc_buf.push(lc);
            }
        }
        if lc_buf.len() < 2 || is_graph_stopword(&lc_buf) {
            continue;
        }

        // Skip pure short numbers (e.g. "20", "100") so unrelated facts sharing a number don't falsely link
        let all_digit = lc_buf.bytes().all(|b| b.is_ascii_digit());
        if all_digit && lc_buf.len() < 4 {
            continue;
        }

        let has_code_id = is_exact_identifier(&lc_buf)
            || has_camel
            || (lc_buf.contains('-') && lc_buf.is_ascii() && lc_buf.len() >= 4)
            || (lc_buf.contains('.') && lc_buf.is_ascii() && lc_buf.chars().any(|c| c.is_ascii_alphabetic()));

        if has_code_id {
            push_cand(fnv1a_32(lc_buf.as_bytes()), 3);
            continue;
        }

        let first_upper = w.chars().next().is_some_and(|c| c.is_uppercase());
        let all_upper = w.chars().all(|c| !c.is_lowercase());
        if idx > 0 && first_upper && !all_upper && w.chars().count() >= 3 {
            push_cand(fnv1a_32(lc_buf.as_bytes()), 2);
            continue;
        }

        // Rare content word (char len >= 5) - IDF hub gate filters common words automatically!
        if lc_buf.chars().count() >= 5 {
            push_cand(fnv1a_32(lc_buf.as_bytes()), 1);
        }
    }

    // Sort descending by priority, then hash for determinism, keep top MAX_EDGES_PER_SLOT
    cands[..n_cands].sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let keep = n_cands.min(MAX_EDGES_PER_SLOT);
    let mut out = [0u32; MAX_EDGES_PER_SLOT];
    for i in 0..keep {
        out[i] = cands[i].0;
    }
    (out, keep)
}

#[derive(Debug, Clone, Copy)]
struct DocEdgeList {
    ents: [u32; MAX_EDGES_PER_SLOT],
    len: u8,
}

/// Compact 2-hop associative micro-graph over resident `doc_id`s.
#[derive(Debug, Clone, Default)]
pub struct MicroGraph {
    doc_edges: HashMap<u32, DocEdgeList>,
    ent_postings: HashMap<u32, Vec<u32>>,
    total_edges: usize,
    // Reusable scratch buffer for zero-alloc hot-path 2-hop activation
    scratch_act: Vec<(u32, f32)>,
}

impl MicroGraph {
    pub fn new() -> Self {
        Self {
            doc_edges: HashMap::with_capacity(64),
            ent_postings: HashMap::with_capacity(256),
            total_edges: 0,
            scratch_act: Vec::with_capacity(64),
        }
    }

    pub fn clear(&mut self) {
        self.doc_edges.clear();
        self.ent_postings.clear();
        self.total_edges = 0;
        self.scratch_act.clear();
    }

    pub fn edge_count(&self) -> usize {
        self.total_edges
    }

    pub fn doc_count(&self) -> usize {
        self.doc_edges.len()
    }

    /// Honest RAM byte count of associative graph storage (`<= 8 B / edge` payload + small table overhead).
    pub fn approx_bytes(&self) -> usize {
        let forward_b = self.doc_edges.len() * (4 + 4 + MAX_EDGES_PER_SLOT * 4);
        let reverse_b: usize = self.ent_postings.values().map(|v| 8 + v.len() * 4).sum();
        forward_b + reverse_b
    }

    /// Logical CSR edge bytes (`8 B` per edge: 4 B forward + 4 B reverse).
    pub fn csr_edge_bytes(&self) -> usize {
        self.total_edges * 8
    }

    pub fn remove(&mut self, doc_id: u32) {
        if let Some(el) = self.doc_edges.remove(&doc_id) {
            let n = (el.len as usize).min(MAX_EDGES_PER_SLOT);
            self.total_edges = self.total_edges.saturating_sub(n);
            for &eh in &el.ents[..n] {
                let empty = if let Some(plist) = self.ent_postings.get_mut(&eh) {
                    if let Some(pos) = plist.iter().position(|&id| id == doc_id) {
                        plist.swap_remove(pos);
                    }
                    plist.is_empty()
                } else {
                    false
                };
                if empty {
                    self.ent_postings.remove(&eh);
                }
            }
        }
    }

    pub fn upsert(&mut self, doc_id: u32, text: &str) {
        self.remove(doc_id);
        if text.is_empty() {
            return;
        }
        let (ents, n) = extract_graph_entities(text);
        if n == 0 {
            return;
        }
        for &eh in &ents[..n] {
            self.ent_postings.entry(eh).or_default().push(doc_id);
        }
        self.doc_edges.insert(
            doc_id,
            DocEdgeList {
                ents,
                len: n as u8,
            },
        );
        self.total_edges = self.total_edges.saturating_add(n);
    }

    /// Zero-allocation 2-hop spreading activation from active 1-hop anchor `(doc_id, anchor_score)` pairs.
    /// Strict anti-hub IDF gate (`2 <= df <= max_df`) prevents common-word hub explosion.
    /// Writes descending `(neighbor_doc_id, hop_score)` into `out`.
    pub fn expand_2hop(
        &mut self,
        anchors: &[(u32, f32)],
        max_df_ratio: f32,
        top_out: usize,
        out: &mut Vec<(u32, f32)>,
    ) {
        out.clear();
        if top_out == 0 || anchors.is_empty() || self.doc_edges.len() < 2 {
            return;
        }
        let n_docs = self.doc_edges.len() as f32;
        let max_df = ((n_docs * max_df_ratio.clamp(0.01, 0.25)).floor() as usize).clamp(3, 10);
        self.scratch_act.clear();

        for &(a_doc, a_score) in anchors {
            if a_score <= 0.0 || !a_score.is_finite() {
                continue;
            }
            let Some(el) = self.doc_edges.get(&a_doc) else {
                continue;
            };
            let n = (el.len as usize).min(MAX_EDGES_PER_SLOT);
            for &eh in &el.ents[..n] {
                let Some(plist) = self.ent_postings.get(&eh) else {
                    continue;
                };
                let df = plist.len();
                if df < 2 || df > max_df {
                    continue;
                }
                let df_f = df as f32;
                let idf = ((n_docs + 1.0) / (df_f + 0.5)).ln().max(0.1);
                // Prefer tight 2-doc bridges (`df == 2`) over noisier hubs (`df == 6`)
                let contrib = a_score * idf / df_f;
                for &nb_doc in plist {
                    if nb_doc == a_doc {
                        continue;
                    }
                    // Skip docs already in the anchor set
                    if anchors.iter().any(|&(ad, _)| ad == nb_doc) {
                        continue;
                    }
                    if let Some(entry) = self.scratch_act.iter_mut().find(|e| e.0 == nb_doc) {
                        entry.1 += contrib;
                    } else if self.scratch_act.len() < 64 {
                        self.scratch_act.push((nb_doc, contrib));
                    }
                }
            }
        }

        if self.scratch_act.is_empty() {
            return;
        }
        self.scratch_act
            .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let keep = self.scratch_act.len().min(top_out);
        out.extend_from_slice(&self.scratch_act[..keep]);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_micro_graph_2hop_bridge_and_hub_suppression() {
        let mut g = MicroGraph::new();
        g.upsert(1, "Service `korpu-billing` publishes events to RabbitMQ queue `billing.settlement.v2`.");
        g.upsert(2, "Queue `billing.settlement.v2` enforces strict max payload 256KB and DLQ TTL 72h.");
        // Add 12 distractors all sharing common hub words (`service`, `queue`, `timeout`)
        for d in 3..=14u32 {
            g.upsert(d, &format!("Service `unrelated-{d}` uses standard timeout 5s on generic queue."));
        }
        let mut out = Vec::new();
        g.expand_2hop(&[(1, 1.0)], 0.08, 3, &mut out);
        assert_eq!(out.first().map(|x| x.0), Some(2), "Expected 2-hop bridge doc 2 via billing.settlement.v2");

        // Removal cleanly drops archived doc from graph
        g.remove(2);
        g.expand_2hop(&[(1, 1.0)], 0.08, 3, &mut out);
        assert!(out.iter().all(|&(id, _)| id != 2));
    }
}
