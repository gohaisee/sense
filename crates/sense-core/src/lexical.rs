//! Zero-dependency Pure-Rust Multilingual Lexical BM25 + Identifier Index (`#![deny(unsafe_code)]`).
//!
//! Designed for microsecond CPU hybrid retrieval alongside SENSE's L1 INT8 and L2 1.58-bit SIMD tiers:
//!   - Preserves exact code/system identifiers verbatim: `ERR_4012`, `BE-512`, `PROJ-1890`,
//!     `0xFF0A`, `v2.4.1`, `23505`, `purged_at`, `ComputeMatchScore`, `10.24.0.18:6432`, file paths.
//!   - Also emits split sub-tokens (`snake_case`, `kebab-case`, `CamelCase`, dot/slash segments)
//!     and Unicode Cyrillic/Latin lowercase words.
//!   - Stores compact 32-bit FNV-1a token hashes (`HashMap<u32, Vec<(u32, u16)>>`) with strict per-doc
//!     token budget (`MAX_TOKENS_PER_DOC = 64`) and fast removal on slot eviction/overwrite.
//!   - Zero `.unwrap()`, zero `.expect()`, zero `panic!()`, zero external crates.

use std::collections::HashMap;

use crate::sbit::fnv1a_32;

const MAX_TOKENS_PER_DOC: usize = 64;
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;

/// Common low-information RU+EN stop-words excluded from lexical postings to avoid cross-lingual noise.
#[inline]
fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the" | "and" | "for" | "with" | "that" | "this" | "from" | "are" | "was" | "were"
            | "have" | "has" | "not" | "but" | "you" | "all" | "can" | "her" | "one" | "our"
            | "out" | "what" | "when" | "where" | "which" | "who" | "how" | "why" | "does"
            | "must" | "use" | "used" | "using" | "into" | "onto" | "than" | "then" | "also"
            | "что" | "как" | "где" | "для" | "при" | "или" | "это" | "его" | "она" | "они"
            | "все" | "под" | "над" | "без" | "про" | "после" | "перед" | "какой" | "какая"
            | "какие" | "сколько" | "почему" | "откуда" | "куда" | "нужно" | "можно"
            | "в" | "и" | "с" | "к" | "у" | "о" | "а" | "на" | "по" | "не" | "ни" | "из"
            | "за" | "от" | "до" | "но" | "же" | "ли" | "бы" | "да" | "то" | "во" | "со"
            | "об" | "ко"
    )
}

/// Detect code / ticket / numeric / hex / version identifiers that merit exact-ID lexical weight.
/// Excludes natural-language hyphenated words without digits (e.g. `soft-delete`, `воркер-нод`).
#[inline]
pub fn is_exact_identifier(tok: &str) -> bool {
    let mut has_digit = false;
    let mut has_code_punct = false;
    let mut has_dot_or_hyphen = false;
    for b in tok.bytes() {
        if b.is_ascii_digit() {
            has_digit = true;
        } else if matches!(b, b'_' | b':' | b'/') {
            has_code_punct = true;
        } else if matches!(b, b'-' | b'.') {
            has_dot_or_hyphen = true;
        }
    }
    has_code_punct || (has_digit && (tok.len() >= 3 || has_dot_or_hyphen))
}

/// Emit deterministic FNV-1a 32-bit token hashes `(hash, weight_u16)` into caller-owned buffer.
/// Preserves exact identifiers (`BE-512`, `ERR_4012`, `v2.4.1`, `purged_at`, `0xFF`, `ComputeMatchScore`)
/// AND emits sub-tokens for compound code symbols.
pub fn tokenize_to_hashes(text: &str, out: &mut Vec<(u32, u16)>, max_tokens: usize) {
    out.clear();
    let scan = if text.len() > 4096 {
        // Safe UTF-8 boundary slice without panic
        let mut end = 4096;
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        &text[..end]
    } else {
        text
    };

    let mut scratch = String::with_capacity(64);
    for raw_piece in scan.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '`' | '?' | '!' | '«' | '»' | '\u{2014}' | '\u{2013}')) {
        if out.len() >= max_tokens {
            break;
        }
        let trimmed = raw_piece.trim_matches(['.', ':', '-', '/', '*', '#', '=']);
        if trimmed.chars().count() < 2 {
            continue;
        }

        // 1. Whole token lowercased (preserves exact IDs like `be-512`, `err_4012`, `v2.4.1`, `purged_at`, `10.0.1.5:6432`)
        let mut has_camel_whole = false;
        {
            let mut pl = false;
            for ch in trimmed.chars() {
                if pl && ch.is_uppercase() {
                    has_camel_whole = true;
                    break;
                }
                pl = ch.is_lowercase();
            }
        }
        scratch.clear();
        for ch in trimmed.chars() {
            for lc in ch.to_lowercase() {
                scratch.push(lc);
            }
        }
        if scratch.chars().count() >= 2 && !is_stopword(&scratch) {
            let exact = is_exact_identifier(&scratch) || has_camel_whole;
            let w: u16 = if exact { 3 } else { 1 };
            out.push((fnv1a_32(scratch.as_bytes()), w));
            if out.len() >= max_tokens {
                break;
            }
        }

        // 2. Compound sub-tokens split on `_`, `-`, `.`, `/`, `:` (e.g. `BE-512` -> `512`, `purged_at` -> `purged`)
        if trimmed.bytes().any(|b| matches!(b, b'_' | b'-' | b'.' | b'/' | b':')) {
            for sub in trimmed.split(['_', '-', '.', '/', ':']) {
                if out.len() >= max_tokens {
                    break;
                }
                if sub.chars().count() < 2 {
                    continue;
                }
                scratch.clear();
                for ch in sub.chars() {
                    for lc in ch.to_lowercase() {
                        scratch.push(lc);
                    }
                }
                if scratch.chars().count() >= 2 && !is_stopword(&scratch) {
                    out.push((fnv1a_32(scratch.as_bytes()), 1));
                }
            }
        }

        // 3. CamelCase sub-tokens (e.g. `ComputeMatchScore` -> `compute`, `match`, `score`)
        let mut has_camel = false;
        let mut prev_lower = false;
        for ch in trimmed.chars() {
            if prev_lower && ch.is_uppercase() {
                has_camel = true;
                break;
            }
            prev_lower = ch.is_lowercase();
        }
        if has_camel {
            scratch.clear();
            let mut prev_is_lower = false;
            for ch in trimmed.chars() {
                if prev_is_lower && ch.is_uppercase() && scratch.chars().count() >= 2 {
                    if !is_stopword(&scratch) && out.len() < max_tokens {
                        out.push((fnv1a_32(scratch.as_bytes()), 1));
                    }
                    scratch.clear();
                }
                if ch.is_alphanumeric() {
                    for lc in ch.to_lowercase() {
                        scratch.push(lc);
                    }
                }
                prev_is_lower = ch.is_lowercase();
            }
            if scratch.chars().count() >= 2 && !is_stopword(&scratch) && out.len() < max_tokens {
                out.push((fnv1a_32(scratch.as_bytes()), 1));
            }
        }
    }
}

/// Compact in-memory BM25 inverted index keyed by `doc_id: u32`.
#[derive(Debug, Clone, Default)]
pub struct LexicalIndex {
    postings: HashMap<u32, Vec<(u32, u16)>>,
    doc_tokens: HashMap<u32, Vec<u32>>,
    doc_lens: HashMap<u32, u16>,
    total_doc_len: u64,
    // Reusable scratch buffers to avoid hot-path allocations
    scratch_toks: Vec<(u32, u16)>,
    scratch_tf: Vec<(u32, u16)>,
    scratch_scores: HashMap<u32, (f32, f32)>,
}

impl LexicalIndex {
    pub fn new() -> Self {
        Self {
            postings: HashMap::with_capacity(256),
            doc_tokens: HashMap::with_capacity(64),
            doc_lens: HashMap::with_capacity(64),
            total_doc_len: 0,
            scratch_toks: Vec::with_capacity(MAX_TOKENS_PER_DOC),
            scratch_tf: Vec::with_capacity(MAX_TOKENS_PER_DOC),
            scratch_scores: HashMap::with_capacity(64),
        }
    }

    pub fn clear(&mut self) {
        self.postings.clear();
        self.doc_tokens.clear();
        self.doc_lens.clear();
        self.total_doc_len = 0;
        self.scratch_scores.clear();
    }

    pub fn doc_count(&self) -> usize {
        self.doc_lens.len()
    }

    /// Return the sorted unique token hashes currently indexed for `doc_id`.
    pub fn get_doc_tokens(&self, doc_id: u32) -> Option<&[u32]> {
        self.doc_tokens.get(&doc_id).map(Vec::as_slice)
    }

    /// Estimate exact RAM bytes of the inverted index tables.
    pub fn approx_bytes(&self) -> usize {
        let post_b: usize = self.postings.values().map(|v| 16 + v.len() * 6).sum();
        let doc_b: usize = self.doc_tokens.values().map(|v| 16 + v.len() * 4).sum();
        post_b + doc_b + self.doc_lens.len() * 12
    }

    pub fn remove(&mut self, doc_id: u32) {
        if let Some(dlen) = self.doc_lens.remove(&doc_id) {
            self.total_doc_len = self.total_doc_len.saturating_sub(dlen as u64);
        }
        if let Some(toks) = self.doc_tokens.remove(&doc_id) {
            for h in toks {
                let empty = if let Some(plist) = self.postings.get_mut(&h) {
                    if let Some(pos) = plist.iter().position(|&(id, _)| id == doc_id) {
                        plist.swap_remove(pos);
                    }
                    plist.is_empty()
                } else {
                    false
                };
                if empty {
                    self.postings.remove(&h);
                }
            }
        }
    }

    pub fn upsert(&mut self, doc_id: u32, text: &str) {
        self.remove(doc_id);
        if text.is_empty() {
            return;
        }
        tokenize_to_hashes(text, &mut self.scratch_toks, MAX_TOKENS_PER_DOC);
        if self.scratch_toks.is_empty() {
            return;
        }

        // Collapse duplicate token hashes in-place into `(hash, weighted_tf)`
        self.scratch_toks.sort_unstable_by_key(|&(h, _)| h);
        self.scratch_tf.clear();
        let mut total_w: u16 = 0;
        for &(h, w) in &self.scratch_toks {
            total_w = total_w.saturating_add(w);
            if let Some(last) = self.scratch_tf.last_mut()
                && last.0 == h
            {
                last.1 = last.1.saturating_add(w);
            } else {
                self.scratch_tf.push((h, w));
            }
        }

        let mut uniq_hashes = Vec::with_capacity(self.scratch_tf.len());
        for &(h, tf) in &self.scratch_tf {
            self.postings.entry(h).or_default().push((doc_id, tf));
            uniq_hashes.push(h);
        }
        self.doc_tokens.insert(doc_id, uniq_hashes);
        self.doc_lens.insert(doc_id, total_w);
        self.total_doc_len = self.total_doc_len.saturating_add(total_w as u64);
    }

    /// Score all indexed documents with BM25 (`k1=1.2, b=0.75`) and write top-k
    /// `(doc_id, total_bm25, exact_id_bm25)` into `out`.
    pub fn search_bm25(&mut self, query_text: &str, top_k: usize, out: &mut Vec<(u32, f32, f32)>) {
        out.clear();
        if top_k == 0 || self.doc_lens.is_empty() || query_text.is_empty() {
            return;
        }
        tokenize_to_hashes(query_text, &mut self.scratch_toks, MAX_TOKENS_PER_DOC);
        if self.scratch_toks.is_empty() {
            return;
        }

        // Deduplicate query hashes, keeping max weight per hash
        self.scratch_toks.sort_unstable_by_key(|&(h, _)| h);
        self.scratch_tf.clear();
        for &(h, w) in &self.scratch_toks {
            if let Some(last) = self.scratch_tf.last_mut()
                && last.0 == h
            {
                if w > last.1 {
                    last.1 = w;
                }
            } else {
                self.scratch_tf.push((h, w));
            }
        }

        let n_docs = self.doc_lens.len() as f32;
        let avgdl = ((self.total_doc_len as f32) / n_docs).max(1.0);
        self.scratch_scores.clear();

        for &(h, qw) in &self.scratch_tf {
            let Some(plist) = self.postings.get(&h) else {
                continue;
            };
            let df = plist.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
            let q_boost = qw as f32;
            let is_exact = qw >= 3 && df <= 3.0;
            for &(doc_id, tf_u16) in plist {
                let dlen = self.doc_lens.get(&doc_id).copied().unwrap_or(1) as f32;
                let tf = tf_u16 as f32;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dlen / avgdl));
                let contrib = q_boost * idf * (tf * (BM25_K1 + 1.0)) / denom.max(1e-6);
                let entry = self.scratch_scores.entry(doc_id).or_insert((0.0, 0.0));
                entry.0 += contrib;
                if is_exact {
                    entry.1 += contrib;
                }
            }
        }

        for (&doc_id, &(sc, ex_sc)) in &self.scratch_scores {
            if sc <= 0.0 || !sc.is_finite() {
                continue;
            }
            if out.len() < top_k {
                out.push((doc_id, sc, ex_sc));
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            } else if let Some(last) = out.last()
                && (sc > last.1 || (sc == last.1 && doc_id < last.0))
            {
                let _ = out.pop();
                out.push((doc_id, sc, ex_sc));
                out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        }
    }

    /// Read-only BM25 search (`&self`, safe under `Arc<RwLock<_>>` concurrent readers!).
    pub fn search_bm25_readonly(&self, query_text: &str, top_k: usize) -> Vec<(u32, f32, f32)> {
        if top_k == 0 || self.doc_lens.is_empty() || query_text.is_empty() {
            return Vec::new();
        }
        let mut qtoks = Vec::with_capacity(32);
        tokenize_to_hashes(query_text, &mut qtoks, MAX_TOKENS_PER_DOC);
        if qtoks.is_empty() {
            return Vec::new();
        }
        qtoks.sort_unstable_by_key(|&(h, _)| h);
        let mut uniq: Vec<(u32, u16)> = Vec::with_capacity(qtoks.len());
        for &(h, w) in &qtoks {
            if let Some(last) = uniq.last_mut()
                && last.0 == h
            {
                if w > last.1 {
                    last.1 = w;
                }
            } else {
                uniq.push((h, w));
            }
        }

        let n_docs = self.doc_lens.len() as f32;
        let avgdl = ((self.total_doc_len as f32) / n_docs).max(1.0);
        let mut scores: HashMap<u32, (f32, f32)> = HashMap::with_capacity(32);

        for &(h, qw) in &uniq {
            let Some(plist) = self.postings.get(&h) else {
                continue;
            };
            let df = plist.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);
            let q_boost = qw as f32;
            let is_exact = qw >= 3 && df <= 3.0;
            for &(doc_id, tf_u16) in plist {
                let dlen = self.doc_lens.get(&doc_id).copied().unwrap_or(1) as f32;
                let tf = tf_u16 as f32;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dlen / avgdl));
                let contrib = q_boost * idf * (tf * (BM25_K1 + 1.0)) / denom.max(1e-6);
                let entry = scores.entry(doc_id).or_insert((0.0, 0.0));
                entry.0 += contrib;
                if is_exact {
                    entry.1 += contrib;
                }
            }
        }

        let mut out: Vec<(u32, f32, f32)> = scores
            .into_iter()
            .filter(|&(_, (sc, _))| sc > 0.0 && sc.is_finite())
            .map(|(id, (sc, ex))| (id, sc, ex))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(top_k);
        out
    }

    /// Compute Jaccard overlap of exact/word token hashes between two texts (used by Alchemy B!).
    pub fn token_jaccard(a: &str, b: &str) -> (f32, f32) {
        let mut ha = Vec::with_capacity(32);
        let mut hb = Vec::with_capacity(32);
        tokenize_to_hashes(a, &mut ha, MAX_TOKENS_PER_DOC);
        tokenize_to_hashes(b, &mut hb, MAX_TOKENS_PER_DOC);
        if ha.is_empty() || hb.is_empty() {
            return (0.0, 0.0);
        }
        ha.sort_unstable_by_key(|&(h, _)| h);
        ha.dedup_by_key(|x| x.0);
        hb.sort_unstable_by_key(|&(h, _)| h);
        hb.dedup_by_key(|x| x.0);

        let mut inter_all = 0usize;
        let mut inter_exact = 0usize;
        let mut exact_a = 0usize;
        let mut exact_b = 0usize;
        for &(_, w) in &ha {
            if w >= 2 { exact_a += 1; }
        }
        for &(_, w) in &hb {
            if w >= 2 { exact_b += 1; }
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < ha.len() && j < hb.len() {
            match ha[i].0.cmp(&hb[j].0) {
                std::cmp::Ordering::Equal => {
                    inter_all += 1;
                    if ha[i].1 >= 2 || hb[j].1 >= 2 {
                        inter_exact += 1;
                    }
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        let union_all = ha.len() + hb.len() - inter_all;
        let union_exact = exact_a + exact_b - inter_exact;
        let jac_all = if union_all > 0 { (inter_all as f32) / (union_all as f32) } else { 0.0 };
        let jac_exact = if union_exact > 0 { (inter_exact as f32) / (union_exact as f32) } else { 0.0 };
        (jac_all, jac_exact)
    }
}

/// Zero-LLM bi-temporal relation classification (VAL-calibrated zero-weight ChangeGuard).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupersedeRelation {
    Distinct,
    Supersede,
    Contradict,
}

const UPDATE_MARKERS: &[&str] = &[
    "переехали", "теперь", "вместо", "заменили", "обновили", "сменили",
    "увеличили", "уменьшили", "больше не", "отменили", "устарел", "перешли",
    "подняли", "снизили", "переключили", "перенесли", "новый лимит", "новая версия",
    "migrated", "switched", "replaced", "instead", "now uses", "now ", "updated",
    "changed", "deprecated", "no longer", "moved to", "upgraded", "actually",
    "anymore", "used to", "new limit", "new version", "bumped", "raised",
    "lowered", "superseded", "reassigned",
];

const NEG_MARKERS: &[&str] = &[
    "запрещено", "нельзя", "не использовать", "отключено", "выключено", "не допускается",
    "forbidden", "never", "do not", "don't", "must not", "prohibited", "disabled",
    "disallow", "banned",
];

const POS_MARKERS: &[&str] = &[
    "разрешено", "обязательно", "включено", "должен", "требуется", "активно",
    "mandatory", "allowed", "enabled", "must ", "required", "always",
];

fn extract_named_entities_and_nums(text: &str) -> (Vec<u32>, Vec<u32>) {
    let mut ents = Vec::with_capacity(16);
    let mut nums = Vec::with_capacity(8);

    // 1. Quoted identifiers: backticks (`places`, `purged_at`), single quotes ('plus', 'family'),
    // and double quotes ("USD", "pro") with 2..=32 non-whitespace chars (avoiding apostrophes).
    for quote in ['`', '\'', '"'] {
        let mut rest = text;
        let mut prev_alnum = false;
        while let Some(s) = rest.find(quote) {
            let prefix = &rest[..s];
            let preceded_by_alnum = prefix
                .chars()
                .next_back()
                .map_or(prev_alnum, char::is_alphanumeric);
            let after = &rest[s + quote.len_utf8()..];
            if quote == '\'' && preceded_by_alnum {
                rest = after;
                prev_alnum = false;
                continue;
            }
            if let Some(e) = after.find(quote) {
                let inner = after[..e].trim();
                let tail = &after[e + quote.len_utf8()..];
                let followed_by_alnum = tail.chars().next().is_some_and(char::is_alphanumeric);
                let char_cnt = inner.chars().count();
                let valid_span = (2..=32).contains(&char_cnt)
                    && !inner.chars().any(char::is_whitespace)
                    && !(quote == '\'' && followed_by_alnum);
                if valid_span {
                    let lc = inner.to_lowercase();
                    if !is_stopword(&lc) {
                        ents.push(fnv1a_32(lc.as_bytes()));
                    }
                }
                rest = tail;
                prev_alnum = false;
            } else {
                break;
            }
        }
    }

    // 2. Code IDs, mid-sentence Proper Nouns, and numeric/version values
    for (idx, raw) in text
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'' | '`' | '?' | '!'))
        .enumerate()
    {
        let w = raw.trim_matches(['.', ':', '-', '/', '*', '#', '=']);
        if w.chars().count() < 2 {
            continue;
        }
        let lc = w.to_lowercase();
        let has_digit = lc.bytes().any(|b| b.is_ascii_digit());
        let has_alpha = lc.chars().any(|c| c.is_alphabetic());
        if has_digit {
            let is_ver = lc.starts_with('v') && lc[1..].bytes().all(|b| b.is_ascii_digit() || b == b'.');
            if !has_alpha || is_ver || lc.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
                nums.push(fnv1a_32(lc.as_bytes()));
            } else if is_exact_identifier(&lc) {
                ents.push(fnv1a_32(lc.as_bytes()));
            }
        } else if is_exact_identifier(&lc) || (lc.contains('-') && lc.is_ascii()) {
            ents.push(fnv1a_32(lc.as_bytes()));
        } else if idx > 0 {
            let first_upper = w.chars().next().is_some_and(|c| c.is_uppercase());
            let all_upper = w.chars().all(|c| !c.is_lowercase());
            if first_upper && !all_upper && !is_stopword(&lc) {
                ents.push(fnv1a_32(lc.as_bytes()));
            }
        }
    }
    ents.sort_unstable();
    ents.dedup();
    nums.sort_unstable();
    nums.dedup();
    (ents, nums)
}

/// Zero-weight deterministic ChangeGuard (VAL-calibrated `cos >= 0.62`, `jac >= 0.25`,
/// zero entity swap without update marker, and explicit change/polarity signal).
pub fn check_zero_llm_supersede(old_text: &str, new_text: &str, cos: f32) -> SupersedeRelation {
    if cos < 0.62 || old_text.is_empty() || new_text.is_empty() {
        return SupersedeRelation::Distinct;
    }
    let (jac_all, _) = LexicalIndex::token_jaccard(old_text, new_text);
    if jac_all < 0.25 {
        return SupersedeRelation::Distinct;
    }

    let ol = old_text.to_lowercase();
    let nl = new_text.to_lowercase();
    let upd_mark = UPDATE_MARKERS.iter().any(|m| nl.contains(m));
    let neg_old = NEG_MARKERS.iter().any(|m| ol.contains(m));
    let neg_new = NEG_MARKERS.iter().any(|m| nl.contains(m));
    let pos_old = POS_MARKERS.iter().any(|m| ol.contains(m));
    let pos_new = POS_MARKERS.iter().any(|m| nl.contains(m));
    let hard_contradict = (pos_old && neg_new) || (neg_old && pos_new);

    let (e_old, n_old) = extract_named_entities_and_nums(old_text);
    let (e_new, n_new) = extract_named_entities_and_nums(new_text);

    // Guard against twin distinct facts (`places` vs `calls`, `BE-501` vs `BE-502`, `TenantA` vs `TenantB`)
    if !e_old.is_empty() && !e_new.is_empty() {
        let shared = e_old.iter().filter(|h| e_new.binary_search(h).is_ok()).count();
        if shared == 0 {
            return SupersedeRelation::Distinct;
        }
        let has_excl_old = e_old.len() > shared;
        let has_excl_new = e_new.len() > shared;
        if has_excl_old && has_excl_new {
            return SupersedeRelation::Distinct;
        }
    }

    let num_changed = !n_old.is_empty() && !n_new.is_empty() && n_old != n_new;
    if hard_contradict {
        return SupersedeRelation::Contradict;
    }
    if upd_mark || (num_changed && jac_all >= 0.45) {
        return SupersedeRelation::Supersede;
    }
    SupersedeRelation::Distinct
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_lexical_bm25_exact_identifiers_and_cyrillic() {
        let mut idx = LexicalIndex::new();
        idx.upsert(1, "Инвариант BE-512: ошибка SQLSTATE 23505 в колонке purged_at для ComputeMatchScore v2.4.1");
        idx.upsert(2, "Инвариант BE-513: ошибка SQLSTATE 40001 в колонке deleted_at для ComputeMatchScore v2.4.2");
        idx.upsert(3, "Mandatory rule ERR_4012: reject hex header 0xFF0A on port 10.24.0.18:6432");
        idx.upsert(4, "Mandatory rule ERR_4019: reject hex header 0xAA01 on port 10.24.0.18:6433");

        let mut out = Vec::new();
        idx.search_bm25("Какая ошибка 23505 в BE-512?", 3, &mut out);
        assert_eq!(out.first().map(|x| x.0), Some(1));

        idx.search_bm25("What does ERR_4012 reject on 0xFF0A?", 3, &mut out);
        assert_eq!(out.first().map(|x| x.0), Some(3));

        // Removal cleanly drops deleted doc
        idx.remove(3);
        idx.search_bm25("ERR_4012 0xFF0A", 3, &mut out);
        assert!(out.iter().all(|&(id, _, _)| id != 3));
    }
}
