//! Exact Pure-Rust port of `mcp/features.py` `CausalFeatureBuilder` (76D RU+EN causal features).
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies (zero `regex` crate!), zero `.unwrap()`.
//! Guarantees `< 1e-6` floating-point parity with Python `CausalFeatureBuilder` so the frozen 559 B
//! `senior_multilingual_559b.sbit` ternary controller behaves identically in Pure-Rust `sense daemon`.

use std::collections::{HashMap, HashSet};

/// Stateful bounded-LRU (default 4096 entities) RU+EN causal feature extractor outputting 76D `f32`.
#[derive(Debug, Clone)]
pub struct CausalFeatureBuilder {
    max_seen: usize,
    clock: u64,
    seen: HashMap<String, (u32, u64)>,
}

impl Default for CausalFeatureBuilder {
    fn default() -> Self {
        Self::new(4096)
    }
}

impl CausalFeatureBuilder {
    pub fn new(max_seen: usize) -> Self {
        Self {
            max_seen: max_seen.max(16),
            clock: 0,
            seen: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.seen.clear();
        self.clock = 0;
    }

    /// Build 76D base feature vector (`64` semantic + `12` causal structural features).
    pub fn build(&mut self, s_sem64: &[f32], text: &str, src: u8, lam: f32) -> [f32; 76] {
        let scan = slice_first_chars(text, 8192);
        let n_chars = text.chars().count();
        let n_words = scan.split_whitespace().count().max(1);

        let ents = extract_entities(scan);
        let uniq: HashSet<&str> = ents.iter().copied().collect();
        let rep: f64 = if uniq.is_empty() {
            0.0
        } else {
            let sum: u64 = uniq
                .iter()
                .map(|&e| u64::from(self.seen.get(e).map_or(0, |v| v.0)))
                .sum();
            sum as f64 / uniq.len() as f64
        };

        // Update bounded-LRU entity counts (matching Python OrderedDict move_to_end / popitem)
        for &e in &uniq {
            self.clock = self.clock.saturating_add(1);
            let ts = self.clock;
            if let Some(entry) = self.seen.get_mut(e) {
                entry.0 = entry.0.saturating_add(1);
                entry.1 = ts;
            } else {
                if self.seen.len() >= self.max_seen
                    && let Some(oldest_key) = self
                        .seen
                        .iter()
                        .min_by_key(|(_, (_, t))| *t)
                        .map(|(k, _)| k.clone())
                {
                    self.seen.remove(&oldest_key);
                }
                self.seen.insert(e.to_string(), (1, ts));
            }
        }

        let scan_lower = scan.to_lowercase();
        let has_log = matches_log_syntax(&scan_lower);
        let has_date_ticket = matches_date_or_ticket(scan);
        let has_num = matches_number(scan);
        let has_qmark = scan.contains('?');
        let has_rule = matches_rule_marker(&scan_lower);

        let mut out = [0.0f32; 76];
        let copy_n = s_sem64.len().min(64);
        out[..copy_n].copy_from_slice(&s_sem64[..copy_n]);

        out[64] = (((n_chars as f64).ln_1p() / 6.0).min(1.5)) as f32;
        out[65] = (((n_words as f64) / 40.0).min(1.5)) as f32;
        out[66] = if has_log { 1.0 } else { 0.0 };
        out[67] = if has_date_ticket { 1.0 } else { 0.0 };
        out[68] = if has_num { 1.0 } else { 0.0 };
        out[69] = if has_qmark { 1.0 } else { 0.0 };
        out[70] = ((ents.len() as f64 / n_words as f64).min(1.0)) as f32;
        out[71] = (rep.min(3.0) / 3.0) as f32;
        out[72] = if has_rule { 1.0 } else { 0.0 };
        out[73] = if src == 0 { 1.0 } else { 0.0 };
        out[74] = if src == 2 { 1.0 } else { 0.0 };
        out[75] = if !lam.is_finite() {
            1.0
        } else {
            lam.clamp(0.0, 1.0)
        };
        out
    }
}

fn slice_first_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

#[inline]
fn is_py_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn is_upper_lat_cyr(c: char) -> bool {
    c.is_ascii_uppercase() || ('А'..='Я').contains(&c) || c == 'Ё'
}

#[inline]
fn is_lower_lat_cyr(c: char) -> bool {
    c.is_ascii_lowercase() || ('а'..='я').contains(&c) || c == 'ё'
}

/// Exact match for Python `_ENT_RE`:
/// `\b(?:[A-ZА-ЯЁ][a-zа-яё]{2,}|[a-z]+_[a-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b`
fn extract_entities(scan: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in scan.char_indices() {
        if is_py_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            let tok = &scan[s..idx];
            if is_entity_token(tok) {
                out.push(tok);
            }
        }
    }
    if let Some(s) = start {
        let tok = &scan[s..];
        if is_entity_token(tok) {
            out.push(tok);
        }
    }
    out
}

fn is_entity_token(tok: &str) -> bool {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };

    // Branch 1: `[A-ZА-ЯЁ][a-zа-яё]{2,}`
    if is_upper_lat_cyr(first) {
        let mut lower_cnt = 0usize;
        let mut all_lower = true;
        for c in chars.clone() {
            if is_lower_lat_cyr(c) {
                lower_cnt += 1;
            } else {
                all_lower = false;
                break;
            }
        }
        if all_lower && lower_cnt >= 2 {
            return true;
        }
    }

    // Branch 2: `[a-z]+_[a-z0-9_]+`
    if first.is_ascii_lowercase()
        && let Some(us_pos) = tok.find('_')
    {
        let left = &tok[..us_pos];
        let right = &tok[us_pos + 1..];
        if !left.is_empty()
            && !right.is_empty()
            && left.bytes().all(|b| b.is_ascii_lowercase())
            && right
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return true;
        }
    }

    // Branch 3: `[A-Z][a-z]+[A-Z][A-Za-z0-9]*`
    if first.is_ascii_uppercase() {
        let bytes = tok.as_bytes();
        let mut i = 1usize;
        while i < bytes.len() && bytes[i].is_ascii_lowercase() {
            i += 1;
        }
        if i > 1
            && i < bytes.len()
            && bytes[i].is_ascii_uppercase()
            && bytes[i + 1..].iter().all(|b| b.is_ascii_alphanumeric())
        {
            return true;
        }
    }

    false
}

/// Exact match for Python `_DATE_TICKET_RE`:
/// `\b(?:19|20)\d{2}\b|\b[A-Z]{2,10}-\d+\b`
fn matches_date_or_ticket(scan: &str) -> bool {
    // Collect maximal word spans `(start, end, slice)`
    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in scan.char_indices() {
        if is_py_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            spans.push((s, idx, &scan[s..idx]));
        }
    }
    if let Some(s) = start {
        spans.push((s, scan.len(), &scan[s..]));
    }

    for i in 0..spans.len() {
        let (_, end, tok) = spans[i];
        let b = tok.as_bytes();
        if b.len() == 4
            && b.iter().all(|c| c.is_ascii_digit())
            && ((b[0] == b'1' && b[1] == b'9') || (b[0] == b'2' && b[1] == b'0'))
        {
            return true;
        }
        if i + 1 < spans.len()
            && spans[i + 1].0 == end + 1
            && scan.as_bytes().get(end) == Some(&b'-')
            && (2..=10).contains(&b.len())
            && b.iter().all(|c| c.is_ascii_uppercase())
            && spans[i + 1].2.bytes().all(|c| c.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

/// Exact match for Python `_NUM_RE`: `\b\d+(?:\.\d+)?\b` (Unicode decimal digits, incl. full-width)
fn is_unicode_decimal_digit(c: char) -> bool {
    c.is_ascii_digit() || ('\u{FF10}'..='\u{FF19}').contains(&c)
}

fn matches_number(scan: &str) -> bool {
    let mut start: Option<usize> = None;
    for (idx, ch) in scan.char_indices() {
        if is_py_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            let tok = &scan[s..idx];
            if !tok.is_empty() && tok.chars().all(is_unicode_decimal_digit) {
                return true;
            }
        }
    }
    if let Some(s) = start {
        let tok = &scan[s..];
        if !tok.is_empty() && tok.chars().all(is_unicode_decimal_digit) {
            return true;
        }
    }
    false
}

/// Exact match for Python `_LOG_SYNTAX_RE` on lowercased `scan_lower`.
fn matches_log_syntax(low: &str) -> bool {
    const LITERALS: &[&str] = &[
        "traceback (most recent",
        "cached [",
        "run go ",
        "cargo build",
        "cargo test",
        "docker build",
        "level=info",
        "level=debug",
        "level=warn",
        "[info]",
        "[debug]",
        "[warn]",
        "[ci]",
        "[runner]",
        "ruff check",
        "uploading coverage",
        "retrying pipeline",
    ];
    for &lit in LITERALS {
        if low.contains(lit) {
            return true;
        }
    }
    if has_prefix_then_digits(low, "goroutine ")
        || has_prefix_then_digits(low, "exit status ")
        || has_prefix_then_hex(low, "sha256:")
        || has_passed_n_packages(low)
    {
        return true;
    }

    // `^\s*(?:ok|ок|ага|ладно|ясно|спс|спасибо|круто|норм|хорошо|понял|yeah|yep|sure|cool|thanks|haha|lgtm|ping|pong|bump|done|waiting)\b`
    let trimmed = low.trim_start();
    const CHAT_HEADS: &[&str] = &[
        "ok", "ок", "ага", "ладно", "ясно", "спс", "спасибо", "круто", "норм", "хорошо",
        "понял", "yeah", "yep", "sure", "cool", "thanks", "haha", "lgtm", "ping", "pong",
        "bump", "done", "waiting",
    ];
    for &w in CHAT_HEADS {
        if let Some(rest) = trimmed.strip_prefix(w) {
            match rest.chars().next() {
                None => return true,
                Some(c) if !is_py_word_char(c) => return true,
                _ => {}
            }
        }
    }
    false
}

fn has_prefix_then_digits(s: &str, prefix: &str) -> bool {
    let mut rest = s;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        if after.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            return true;
        }
        rest = after;
    }
    false
}

fn has_prefix_then_hex(s: &str, prefix: &str) -> bool {
    let mut rest = s;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        if after.as_bytes().first().is_some_and(u8::is_ascii_hexdigit) {
            return true;
        }
        rest = after;
    }
    false
}

fn has_passed_n_packages(s: &str) -> bool {
    let mut rest = s;
    let prefix = "passed ";
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        let mut d = 0usize;
        while d < after.len() && after.as_bytes()[d].is_ascii_digit() {
            d += 1;
        }
        if d > 0 && after[d..].starts_with(" packages") {
            return true;
        }
        rest = after;
    }
    false
}

/// Exact match for Python `_RULE_MARKER_RE` on lowercased `scan_lower`.
fn matches_rule_marker(low: &str) -> bool {
    const MARKERS: &[&str] = &[
        "запрещ",
        "обязательн",
        "нельзя",
        "никогда",
        "инвариант",
        "правил",
        "всегда",
        "строго",
        "не трога",
        "не лома",
        "mandatory",
        "forbid",
        "never",
        "must",
        "invariant",
        "strictly",
        "always",
        "do not",
        "never merge",
        "fail-closed",
        "constraint",
        "decision",
        "rule:",
    ];
    MARKERS.iter().any(|&m| low.contains(m))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_causal_feature_builder_ru_en_basics() {
        let mut fb = CausalFeatureBuilder::new(64);
        let sem = [0.25f32; 64];
        let f1 = fb.build(
            &sem,
            "Инвариант BE-512: таблица tbl_chat_messages обязательна к soft delete через purged_at.",
            2,
            f32::INFINITY,
        );
        assert_eq!(f1[66], 0.0); // not log
        assert_eq!(f1[67], 1.0); // ticket BE-512
        assert_eq!(f1[68], 1.0); // number 512
        assert_eq!(f1[69], 0.0); // no ?
        assert!(f1[70] > 0.0);   // entities found
        assert_eq!(f1[71], 0.0); // first seen
        assert_eq!(f1[72], 1.0); // rule marker
        assert_eq!(f1[73], 0.0); // not cheap
        assert_eq!(f1[74], 1.0); // irrev
        assert_eq!(f1[75], 1.0); // inf lam

        let f2 = fb.build(&sem, "ok thanks, CI [INFO] RUN go test exit status 0", 0, 0.08);
        assert_eq!(f2[66], 1.0); // log syntax + ok
        assert_eq!(f2[73], 1.0); // cheap
        assert!((f2[75] - 0.08).abs() < 1e-6);
    }
}
