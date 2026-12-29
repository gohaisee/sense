//! `SWAL v1` - Self-Contained Crash-Safe Append-Only Payload & Mutation Journal WAL.
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//!
//! Record types (backward compatible with v1.0.0 `SWAL v1` files):
//! - `OP_PUT (1)`: Recoverable payload record (`ns`, `fid`, `sref`, `src`, `lam`, `step`, `payload`).
//! - `OP_DELETE (2)`: Deletion tombstone (`ns`, `fid`, `step`) replayed over stale snapshots.
//! - `OP_JOURNAL_WRITE (3)`: Full mutation journal record for `Irreversible` (`LOCK`), superseding,
//!   and tagged writes (payload + `auto_supersede` + `explicit_supersedes` + `tags` + `key_vec` +
//!   `ctrl_features`). Eliminates the 500 ms data-loss window on `SIGKILL`!
//!
//! Features:
//! - Single shared WAL file (`<state_dir>/payloads.swal`) across all namespaces -> O(1) open FDs.
//! - Per-record FNV-1a 32-bit checksum; corrupt/truncated tail cleanly truncated on `open()`.
//! - O(1) zero-RAM payload reads via `FileExt::read_at` (`pread`).
//! - Automatic/manual atomic compaction (`.tmp + sync_all + rename`) keeping live payloads and
//!   all un-snapshotted mutation journal entries.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

const WAL_MAGIC: [u8; 4] = *b"SWAL";
const WAL_VERSION: u16 = 1;
const WAL_HEADER_LEN: u64 = 16;

const OP_PUT: u8 = 1;
const OP_DELETE: u8 = 2;
const OP_JOURNAL_WRITE: u8 = 3;

const MAX_NS_LEN: usize = 128;
const MAX_FID_LEN: usize = 256;
const MAX_SREF_LEN: usize = 1024;
const MAX_PAYLOAD_LEN: usize = 1_048_576;
const MAX_JOURNAL_EXTRA_LEN: usize = 65_536;
const MAX_RECORD_BODY_LEN: usize =
    24 + MAX_NS_LEN + MAX_FID_LEN + MAX_SREF_LEN + MAX_PAYLOAD_LEN + MAX_JOURNAL_EXTRA_LEN;

const AUTO_COMPACT_MIN_RECORDS: u64 = 1000;
const AUTO_COMPACT_MIN_BYTES: u64 = 128 * 1024;

#[inline]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WalLoc {
    offset: u64,
    total_len: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WalRecord {
    pub namespace: String,
    pub fact_id: String,
    pub source_ref: String,
    pub source_type: u8,
    pub lam: f32,
    pub step: u64,
    pub payload: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum JournalOp {
    Write {
        fact_id: String,
        source_type: u8,
        lam: f32,
        step: u64,
        source_ref: String,
        payload: String,
        auto_supersede: bool,
        explicit_supersedes: Option<String>,
        tags: Vec<String>,
        key_vec: Vec<f32>,
        ctrl_features: Vec<f32>,
    },
    Delete {
        fact_id: String,
        step: u64,
    },
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WalStats {
    pub live_entries: usize,
    pub total_records: u64,
    pub file_bytes: u64,
    pub truncated_tail_bytes: u64,
    pub epoch: u64,
}

/// Crash-safe append-only payload + mutation journal WAL with O(1) `pread` lookup.
pub struct PayloadWal {
    path: PathBuf,
    file: Option<File>,
    write_pos: u64,
    epoch: u64,
    total_records: u64,
    truncated_tail_bytes: u64,
    /// Primary compact index: `(ns_hash64, fid_hash64)` -> latest payload `WalLoc`.
    index: HashMap<(u64, u64), WalLoc>,
    /// Rare 128-bit hash collision fallback chain.
    collisions: HashMap<(u64, u64), Vec<WalLoc>>,
    /// Per-namespace un-snapshotted mutation journal entries `(step, loc)` for crash replay.
    ns_journal: HashMap<String, Vec<(u64, WalLoc)>>,
    /// Last durable snapshot step per namespace (for safe pruning during compaction).
    snapshot_steps: HashMap<String, u64>,
    /// Compact side index of non-empty tags for live facts (zero overhead for untagged facts).
    tags_index: HashMap<(u64, u64), Vec<String>>,
}

impl PayloadWal {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("swal mkdir failed: {e}"))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|e| format!("swal open failed: {e}"))?;

        let file_len = file
            .metadata()
            .map_err(|e| format!("swal metadata failed: {e}"))?
            .len();

        let mut wal = Self {
            path: path.to_path_buf(),
            file: Some(file),
            write_pos: WAL_HEADER_LEN,
            epoch: 1,
            total_records: 0,
            truncated_tail_bytes: 0,
            index: HashMap::new(),
            collisions: HashMap::new(),
            ns_journal: HashMap::new(),
            snapshot_steps: HashMap::new(),
            tags_index: HashMap::new(),
        };

        if file_len < WAL_HEADER_LEN {
            wal.truncated_tail_bytes = file_len;
            wal.write_header(1)?;
            return Ok(wal);
        }

        let mut hdr = [0u8; 16];
        read_exact_at(wal.file_ref()?, &mut hdr, 0)
            .map_err(|e| format!("swal read header failed: {e}"))?;
        let version = u16::from_le_bytes([hdr[4], hdr[5]]);
        if hdr[0..4] != WAL_MAGIC || version != WAL_VERSION {
            return Err(format!(
                "invalid SWAL header magic={:?} version={version}",
                &hdr[0..4]
            ));
        }
        wal.epoch = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);

        // Sequential crash-recovery scan
        let mut pos = WAL_HEADER_LEN;
        let mut raw_buf = Vec::new();
        while pos + 8 <= file_len {
            let mut len_bytes = [0u8; 4];
            let Ok(f_ref) = wal.file_ref() else {
                break;
            };
            if read_exact_at(f_ref, &mut len_bytes, pos).is_err() {
                break;
            }
            let body_len = u32::from_le_bytes(len_bytes) as usize;
            if !(24..=MAX_RECORD_BODY_LEN).contains(&body_len) {
                break;
            }
            let total_len = match 4usize.checked_add(body_len).and_then(|v| v.checked_add(4)) {
                Some(v) => v,
                None => break,
            };
            let end_pos = match pos.checked_add(total_len as u64) {
                Some(v) if v <= file_len => v,
                _ => break,
            };
            raw_buf.resize(total_len, 0u8);
            if read_exact_at(f_ref, &mut raw_buf, pos).is_err() {
                break;
            }
            let expected_crc = u32::from_le_bytes([
                raw_buf[total_len - 4],
                raw_buf[total_len - 3],
                raw_buf[total_len - 2],
                raw_buf[total_len - 1],
            ]);
            let actual_crc = fnv1a_32(&raw_buf[..total_len - 4]);
            if actual_crc != expected_crc {
                break;
            }
            let Ok((op, ns, fid, step, tags)) = parse_record_meta(&raw_buf[4..total_len - 4]) else {
                break;
            };
            let loc = WalLoc {
                offset: pos,
                total_len: total_len as u32,
            };
            let ns_owned = ns.to_string();
            let fid_owned = fid.to_string();
            wal.apply_index_entry(op, &ns_owned, &fid_owned, step, loc, tags);
            wal.total_records += 1;
            pos = end_pos;
        }

        if pos < file_len {
            wal.truncated_tail_bytes = file_len - pos;
            let f = wal.file_mut()?;
            f.set_len(pos)
                .map_err(|e| format!("swal truncate tail failed: {e}"))?;
            let _ = f.sync_data();
        }
        wal.write_pos = pos;
        wal.file_mut()?
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("swal seek failed: {e}"))?;
        Ok(wal)
    }

    #[inline]
    fn file_ref(&self) -> Result<&File, String> {
        self.file
            .as_ref()
            .ok_or_else(|| "swal file handle unavailable".to_string())
    }

    #[inline]
    fn file_mut(&mut self) -> Result<&mut File, String> {
        self.file
            .as_mut()
            .ok_or_else(|| "swal file handle unavailable".to_string())
    }

    fn write_header(&mut self, epoch: u64) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&WAL_MAGIC);
        hdr[4..6].copy_from_slice(&WAL_VERSION.to_le_bytes());
        hdr[6..8].copy_from_slice(&0u16.to_le_bytes());
        hdr[8..16].copy_from_slice(&epoch.to_le_bytes());
        let f = self.file_mut()?;
        f.set_len(0)
            .map_err(|e| format!("swal set_len(0) failed: {e}"))?;
        f.seek(SeekFrom::Start(0))
            .map_err(|e| format!("swal seek(0) failed: {e}"))?;
        f.write_all(&hdr)
            .map_err(|e| format!("swal write header failed: {e}"))?;
        f.sync_data()
            .map_err(|e| format!("swal sync header failed: {e}"))?;
        self.epoch = epoch;
        self.write_pos = WAL_HEADER_LEN;
        Ok(())
    }

    fn apply_index_entry(
        &mut self,
        op: u8,
        ns: &str,
        fid: &str,
        step: u64,
        loc: WalLoc,
        tags: Vec<String>,
    ) {
        let key = (fnv1a_64(ns.as_bytes()), fnv1a_64(fid.as_bytes()));
        match op {
            OP_PUT | OP_JOURNAL_WRITE => {
                if let Some(prev) = self.index.insert(key, loc)
                    && let Some(ref f) = self.file
                    && let Ok(prev_rec) = read_record_at_file(f, prev)
                    && (prev_rec.namespace != ns || prev_rec.fact_id != fid)
                {
                    self.collisions.entry(key).or_default().push(prev);
                }
                if tags.is_empty() {
                    self.tags_index.remove(&key);
                } else {
                    self.tags_index.insert(key, tags);
                }
                if op == OP_JOURNAL_WRITE {
                    self.ns_journal
                        .entry(ns.to_string())
                        .or_default()
                        .push((step, loc));
                }
            }
            OP_DELETE => {
                if let Some(prev) = self.index.get(&key).copied()
                    && let Some(ref f) = self.file
                    && let Ok(prev_rec) = read_record_at_file(f, prev)
                    && prev_rec.namespace == ns
                    && prev_rec.fact_id == fid
                {
                    self.index.remove(&key);
                }
                self.tags_index.remove(&key);
                if let Some(mut chain) = self.collisions.remove(&key) {
                    if let Some(ref f) = self.file {
                        chain.retain(|&c| {
                            read_record_at_file(f, c)
                                .map(|r| r.namespace != ns || r.fact_id != fid)
                                .unwrap_or(false)
                        });
                    }
                    if !chain.is_empty() {
                        self.collisions.insert(key, chain);
                    }
                }
                self.ns_journal
                    .entry(ns.to_string())
                    .or_default()
                    .push((step, loc));
            }
            _ => {}
        }
    }

    /// Append a compact recoverable payload `OP_PUT` record.
    #[allow(clippy::too_many_arguments)]
    pub fn put(
        &mut self,
        namespace: &str,
        fact_id: &str,
        source_type: u8,
        lam: f32,
        step: u64,
        source_ref: &str,
        payload: &str,
        sync: bool,
    ) -> Result<(), String> {
        let ns_b = truncate_utf8_bytes(namespace, MAX_NS_LEN);
        let fid_b = truncate_utf8_bytes(fact_id, MAX_FID_LEN);
        let sref_b = truncate_utf8_bytes(source_ref, MAX_SREF_LEN);
        let pay_b = truncate_utf8_bytes(payload, MAX_PAYLOAD_LEN);

        let frame = encode_put_or_delete_frame(OP_PUT, ns_b, fid_b, sref_b, source_type, lam, step, pay_b);
        let loc = self.append_frame(&frame, sync)?;
        let ns_str = std::str::from_utf8(ns_b).unwrap_or("").to_string();
        let fid_str = std::str::from_utf8(fid_b).unwrap_or("").to_string();
        self.apply_index_entry(OP_PUT, &ns_str, &fid_str, step, loc, Vec::new());
        Ok(())
    }

    /// Append a full crash-safe mutation journal `OP_JOURNAL_WRITE` record (for `Irreversible` /
    /// superseding / tagged writes) so `SIGKILL` at any moment loses 0 facts!
    #[allow(clippy::too_many_arguments)]
    pub fn put_journal(
        &mut self,
        namespace: &str,
        fact_id: &str,
        source_type: u8,
        lam: f32,
        step: u64,
        source_ref: &str,
        payload: &str,
        auto_supersede: bool,
        explicit_supersedes: Option<&str>,
        tags: &[String],
        key_vec: &[f32],
        ctrl_features: &[f32],
        sync: bool,
    ) -> Result<(), String> {
        let ns_b = truncate_utf8_bytes(namespace, MAX_NS_LEN);
        let fid_b = truncate_utf8_bytes(fact_id, MAX_FID_LEN);
        let sref_b = truncate_utf8_bytes(source_ref, MAX_SREF_LEN);
        let pay_b = truncate_utf8_bytes(payload, MAX_PAYLOAD_LEN);

        let frame = encode_journal_frame(
            ns_b,
            fid_b,
            sref_b,
            source_type,
            lam,
            step,
            pay_b,
            auto_supersede,
            explicit_supersedes,
            tags,
            key_vec,
            ctrl_features,
        );
        let loc = self.append_frame(&frame, sync)?;
        let ns_str = std::str::from_utf8(ns_b).unwrap_or("").to_string();
        let fid_str = std::str::from_utf8(fid_b).unwrap_or("").to_string();
        let clean_tags: Vec<String> = tags
            .iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .take(16)
            .collect();
        self.apply_index_entry(OP_JOURNAL_WRITE, &ns_str, &fid_str, step, loc, clean_tags);
        Ok(())
    }

    /// Append a DELETE tombstone at `step` (also recorded in `ns_journal` for crash replay).
    pub fn delete_at_step(
        &mut self,
        namespace: &str,
        fact_id: &str,
        step: u64,
        sync: bool,
    ) -> Result<(), String> {
        let ns_b = truncate_utf8_bytes(namespace, MAX_NS_LEN);
        let fid_b = truncate_utf8_bytes(fact_id, MAX_FID_LEN);
        let frame = encode_put_or_delete_frame(OP_DELETE, ns_b, fid_b, &[], 0, 0.0, step, &[]);
        let loc = self.append_frame(&frame, sync)?;
        let ns_str = std::str::from_utf8(ns_b).unwrap_or("").to_string();
        let fid_str = std::str::from_utf8(fid_b).unwrap_or("").to_string();
        self.apply_index_entry(OP_DELETE, &ns_str, &fid_str, step, loc, Vec::new());
        Ok(())
    }

    /// Convenience delete wrapper (step = 0).
    pub fn delete(&mut self, namespace: &str, fact_id: &str, sync: bool) -> Result<(), String> {
        self.delete_at_step(namespace, fact_id, 0, sync)
    }

    fn append_frame(&mut self, frame: &[u8], sync: bool) -> Result<WalLoc, String> {
        let offset = self.write_pos;
        let total_len = frame.len() as u32;
        let f = self.file_mut()?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("swal seek append failed: {e}"))?;
        f.write_all(frame)
            .map_err(|e| format!("swal write failed: {e}"))?;
        if sync {
            f.sync_data()
                .map_err(|e| format!("swal sync failed: {e}"))?;
        }
        self.write_pos = offset + u64::from(total_len);
        self.total_records += 1;
        Ok(WalLoc { offset, total_len })
    }

    /// Return all namespaces that have un-snapshotted journal entries in this WAL.
    pub fn journal_namespaces(&self) -> Vec<String> {
        self.ns_journal.keys().cloned().collect()
    }

    /// Read all journal mutations for `namespace` with `entry_step > after_step` in commit order.
    pub fn journal_entries_after(&self, namespace: &str, after_step: u64) -> Vec<JournalOp> {
        let Some(locs) = self.ns_journal.get(namespace) else {
            return Vec::new();
        };
        let Some(ref f) = self.file else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for &(step, loc) in locs {
            if step <= after_step && step != 0 {
                continue;
            }
            if let Ok(op) = read_journal_op_at_file(f, loc) {
                out.push(op);
            }
        }
        out
    }

    /// Mark that `namespace` has been durably snapshotted through `snap_step`, allowing
    /// older journal entries to be pruned from memory and reclaimed on next WAL compaction.
    pub fn mark_snapshot_step(&mut self, namespace: &str, snap_step: u64) {
        let prev = self.snapshot_steps.entry(namespace.to_string()).or_insert(0);
        if snap_step > *prev {
            *prev = snap_step;
        }
        let cutoff = *prev;
        if let Some(entries) = self.ns_journal.get_mut(namespace) {
            entries.retain(|&(st, _)| st > cutoff);
            if entries.is_empty() {
                self.ns_journal.remove(namespace);
            }
        }
    }

    /// O(1) lookup of live tags for `(namespace, fact_id)` without disk I/O.
    pub fn get_tags(&self, namespace: &str, fact_id: &str) -> Vec<String> {
        let key = (fnv1a_64(namespace.as_bytes()), fnv1a_64(fact_id.as_bytes()));
        self.tags_index.get(&key).cloned().unwrap_or_default()
    }

    /// O(1) zero-RAM payload fetch via `FileExt::read_at` (`pread`) with checksum verification.
    pub fn get(&self, namespace: &str, fact_id: &str) -> Option<String> {
        self.get_record(namespace, fact_id).map(|r| r.payload)
    }

    /// O(1) full record fetch via cross-platform positional read (`pread` / `seek_read`).
    pub fn get_record(&self, namespace: &str, fact_id: &str) -> Option<WalRecord> {
        let f = self.file.as_ref()?;
        let key = (fnv1a_64(namespace.as_bytes()), fnv1a_64(fact_id.as_bytes()));
        if let Some(&loc) = self.index.get(&key)
            && let Ok(rec) = read_record_at_file(f, loc)
            && rec.namespace == namespace
            && rec.fact_id == fact_id
        {
            return Some(rec);
        }
        if let Some(chain) = self.collisions.get(&key) {
            for &loc in chain.iter().rev() {
                if let Ok(rec) = read_record_at_file(f, loc)
                    && rec.namespace == namespace
                    && rec.fact_id == fact_id
                {
                    return Some(rec);
                }
            }
        }
        None
    }

    pub fn sync(&self) -> Result<(), String> {
        self.file_ref()?
            .sync_data()
            .map_err(|e| format!("swal sync_data failed: {e}"))
    }

    /// True when dead/overwritten records justify automatic WAL compaction.
    pub fn should_compact(&self) -> bool {
        let live = self.stats().live_entries as u64;
        let threshold = live.saturating_mul(2).max(AUTO_COMPACT_MIN_RECORDS);
        self.total_records > threshold && self.write_pos >= AUTO_COMPACT_MIN_BYTES
    }

    /// Atomically compact the WAL (keeping latest live entries + un-snapshotted journal entries)
    /// via `.tmp + sync_all + rename`.
    pub fn compact(&mut self) -> Result<WalStats, String> {
        let tmp_path = self.path.with_extension("swal.tmp");
        let new_epoch = self.epoch.saturating_add(1);
        let mut tmp_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)
            .map_err(|e| format!("swal compact open tmp failed: {e}"))?;

        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&WAL_MAGIC);
        hdr[4..6].copy_from_slice(&WAL_VERSION.to_le_bytes());
        hdr[6..8].copy_from_slice(&0u16.to_le_bytes());
        hdr[8..16].copy_from_slice(&new_epoch.to_le_bytes());
        tmp_file
            .write_all(&hdr)
            .map_err(|e| format!("swal compact write hdr failed: {e}"))?;

        let mut new_pos = WAL_HEADER_LEN;
        let mut new_index = HashMap::with_capacity(self.index.len());
        let mut new_collisions: HashMap<(u64, u64), Vec<WalLoc>> = HashMap::new();
        let mut offset_remap: HashMap<u64, WalLoc> = HashMap::new();
        let mut written = 0u64;

        let mut raw_buf = Vec::new();
        let src_file = self.file_ref()?;
        for (&key, &loc) in &self.index {
            raw_buf.resize(loc.total_len as usize, 0u8);
            if read_exact_at(src_file, &mut raw_buf, loc.offset).is_ok() {
                tmp_file
                    .write_all(&raw_buf)
                    .map_err(|e| format!("swal compact write rec failed: {e}"))?;
                let new_loc = WalLoc {
                    offset: new_pos,
                    total_len: loc.total_len,
                };
                new_index.insert(key, new_loc);
                offset_remap.insert(loc.offset, new_loc);
                new_pos += u64::from(loc.total_len);
                written += 1;
            }
        }
        for (&key, chain) in &self.collisions {
            for &loc in chain {
                raw_buf.resize(loc.total_len as usize, 0u8);
                if read_exact_at(src_file, &mut raw_buf, loc.offset).is_ok() {
                    tmp_file
                        .write_all(&raw_buf)
                        .map_err(|e| format!("swal compact write coll rec failed: {e}"))?;
                    let new_loc = WalLoc {
                        offset: new_pos,
                        total_len: loc.total_len,
                    };
                    new_collisions.entry(key).or_default().push(new_loc);
                    offset_remap.insert(loc.offset, new_loc);
                    new_pos += u64::from(loc.total_len);
                    written += 1;
                }
            }
        }

        // Preserve any un-snapshotted journal entries (e.g., DELETE tombstones or recent writes)
        let mut new_ns_journal: HashMap<String, Vec<(u64, WalLoc)>> = HashMap::new();
        let mut copied_journal_offsets: HashSet<u64> = HashSet::new();
        for (ns, entries) in &self.ns_journal {
            let cutoff = self.snapshot_steps.get(ns).copied().unwrap_or(0);
            let mut kept = Vec::new();
            for &(step, old_loc) in entries {
                if step <= cutoff && step != 0 {
                    continue;
                }
                if let Some(&mapped) = offset_remap.get(&old_loc.offset) {
                    kept.push((step, mapped));
                } else if copied_journal_offsets.insert(old_loc.offset) {
                    raw_buf.resize(old_loc.total_len as usize, 0u8);
                    if read_exact_at(src_file, &mut raw_buf, old_loc.offset).is_ok() {
                        tmp_file
                            .write_all(&raw_buf)
                            .map_err(|e| format!("swal compact write journal rec failed: {e}"))?;
                        let new_loc = WalLoc {
                            offset: new_pos,
                            total_len: old_loc.total_len,
                        };
                        offset_remap.insert(old_loc.offset, new_loc);
                        kept.push((step, new_loc));
                        new_pos += u64::from(old_loc.total_len);
                        written += 1;
                    }
                }
            }
            if !kept.is_empty() {
                new_ns_journal.insert(ns.clone(), kept);
            }
        }

        tmp_file
            .sync_all()
            .map_err(|e| format!("swal compact sync_all failed: {e}"))?;
        drop(tmp_file);

        // On Windows, release open handle to target file before replacing it on disk.
        #[cfg(windows)]
        {
            self.file.take();
            if self.path.exists() {
                let _ = fs::remove_file(&self.path);
            }
        }

        if let Err(e) = fs::rename(&tmp_path, &self.path) {
            #[cfg(windows)]
            {
                self.file = OpenOptions::new().read(true).write(true).open(&self.path).ok();
            }
            return Err(format!("swal compact rename failed: {e}"));
        }

        let reopened = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.path)
            .map_err(|e| format!("swal compact reopen failed: {e}"))?;
        self.file = Some(reopened);
        self.write_pos = new_pos;
        self.epoch = new_epoch;
        self.total_records = written;
        self.truncated_tail_bytes = 0;
        self.index = new_index;
        self.collisions = new_collisions;
        self.ns_journal = new_ns_journal;
        Ok(self.stats())
    }

    pub fn stats(&self) -> WalStats {
        let coll_cnt: usize = self.collisions.values().map(Vec::len).sum();
        WalStats {
            live_entries: self.index.len() + coll_cnt,
            total_records: self.total_records,
            file_bytes: self.write_pos,
            truncated_tail_bytes: self.truncated_tail_bytes,
            epoch: self.epoch,
        }
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &[u8] {
    if s.len() <= max_bytes {
        return s.as_bytes();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

#[allow(clippy::too_many_arguments)]
fn encode_put_or_delete_frame(
    op_type: u8,
    ns_b: &[u8],
    fid_b: &[u8],
    sref_b: &[u8],
    source_type: u8,
    lam: f32,
    step: u64,
    pay_b: &[u8],
) -> Vec<u8> {
    let body_len = 24 + ns_b.len() + fid_b.len() + sref_b.len() + pay_b.len();
    let mut buf = Vec::with_capacity(4 + body_len + 4);
    buf.extend_from_slice(&(body_len as u32).to_le_bytes());
    buf.push(op_type);
    buf.extend_from_slice(&(ns_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(fid_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(sref_b.len() as u16).to_le_bytes());
    buf.push(source_type);
    buf.extend_from_slice(&lam.to_bits().to_le_bytes());
    buf.extend_from_slice(&step.to_le_bytes());
    buf.extend_from_slice(&(pay_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(ns_b);
    buf.extend_from_slice(fid_b);
    buf.extend_from_slice(sref_b);
    buf.extend_from_slice(pay_b);
    let crc = fnv1a_32(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

#[allow(clippy::too_many_arguments)]
fn encode_journal_frame(
    ns_b: &[u8],
    fid_b: &[u8],
    sref_b: &[u8],
    source_type: u8,
    lam: f32,
    step: u64,
    pay_b: &[u8],
    auto_supersede: bool,
    explicit_supersedes: Option<&str>,
    tags: &[String],
    key_vec: &[f32],
    ctrl_features: &[f32],
) -> Vec<u8> {
    let sup_b = explicit_supersedes
        .map(|s| truncate_utf8_bytes(s, MAX_FID_LEN))
        .unwrap_or(&[]);
    let mut tags_joined = String::new();
    for (i, t) in tags.iter().take(16).enumerate() {
        let tr = t.trim();
        if tr.is_empty() {
            continue;
        }
        if i > 0 && !tags_joined.is_empty() {
            tags_joined.push('\x1f');
        }
        tags_joined.push_str(tr);
    }
    let tags_b = truncate_utf8_bytes(&tags_joined, 2048);
    let kv_len = key_vec.len().min(512);
    let cf_len = ctrl_features.len().min(256);

    let extra_len = 1 + 2 + sup_b.len() + 2 + tags_b.len() + 2 + kv_len * 4 + 2 + cf_len * 4;
    let body_len = 24 + ns_b.len() + fid_b.len() + sref_b.len() + pay_b.len() + extra_len;

    let mut buf = Vec::with_capacity(4 + body_len + 4);
    buf.extend_from_slice(&(body_len as u32).to_le_bytes());
    buf.push(OP_JOURNAL_WRITE);
    buf.extend_from_slice(&(ns_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(fid_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(sref_b.len() as u16).to_le_bytes());
    buf.push(source_type);
    buf.extend_from_slice(&lam.to_bits().to_le_bytes());
    buf.extend_from_slice(&step.to_le_bytes());
    buf.extend_from_slice(&(pay_b.len() as u32).to_le_bytes());
    buf.extend_from_slice(ns_b);
    buf.extend_from_slice(fid_b);
    buf.extend_from_slice(sref_b);
    buf.extend_from_slice(pay_b);

    // Extended journal tail
    buf.push(if auto_supersede { 1 } else { 0 });
    buf.extend_from_slice(&(sup_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(sup_b);
    buf.extend_from_slice(&(tags_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(tags_b);
    buf.extend_from_slice(&(kv_len as u16).to_le_bytes());
    for &v in key_vec.iter().take(kv_len) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(cf_len as u16).to_le_bytes());
    for &v in ctrl_features.iter().take(cf_len) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    let crc = fnv1a_32(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

type ParsedMeta<'a> = (u8, &'a str, &'a str, u64, Vec<String>);

fn parse_record_meta(body: &[u8]) -> Result<ParsedMeta<'_>, String> {
    if body.len() < 24 {
        return Err("body too short".into());
    }
    let op = body[0];
    if op != OP_PUT && op != OP_DELETE && op != OP_JOURNAL_WRITE {
        return Err("invalid op".into());
    }
    let ns_len = u16::from_le_bytes([body[1], body[2]]) as usize;
    let fid_len = u16::from_le_bytes([body[3], body[4]]) as usize;
    let sref_len = u16::from_le_bytes([body[5], body[6]]) as usize;
    let step = u64::from_le_bytes([
        body[12], body[13], body[14], body[15], body[16], body[17], body[18], body[19],
    ]);
    let pay_len = u32::from_le_bytes([body[20], body[21], body[22], body[23]]) as usize;
    let base_end = 24usize
        .saturating_add(ns_len)
        .saturating_add(fid_len)
        .saturating_add(sref_len)
        .saturating_add(pay_len);
    if op == OP_JOURNAL_WRITE {
        if base_end > body.len() {
            return Err("journal base length overflow".into());
        }
    } else if base_end != body.len() {
        return Err("body length mismatch".into());
    }

    let ns_start = 24;
    let fid_start = ns_start + ns_len;
    let ns = std::str::from_utf8(body.get(ns_start..fid_start).ok_or("ns oob")?)
        .map_err(|_| "bad ns utf8")?;
    let fid = std::str::from_utf8(body.get(fid_start..fid_start + fid_len).ok_or("fid oob")?)
        .map_err(|_| "bad fid utf8")?;

    let mut tags = Vec::new();
    if op == OP_JOURNAL_WRITE {
        let mut p = base_end;
        if p + 3 <= body.len() {
            p += 1; // flags
            let sup_len = u16::from_le_bytes([body[p], body[p + 1]]) as usize;
            p += 2 + sup_len;
            if p + 2 <= body.len() {
                let tags_len = u16::from_le_bytes([body[p], body[p + 1]]) as usize;
                p += 2;
                if let Some(tb) = body.get(p..p + tags_len)
                    && let Ok(ts) = std::str::from_utf8(tb)
                {
                    for part in ts.split('\x1f') {
                        if !part.is_empty() {
                            tags.push(part.to_string());
                        }
                    }
                }
            }
        }
    }

    Ok((op, ns, fid, step, tags))
}

fn decode_record_body(body: &[u8]) -> Result<WalRecord, String> {
    if body.len() < 24 {
        return Err("body too short".into());
    }
    let op = body[0];
    let ns_len = u16::from_le_bytes([body[1], body[2]]) as usize;
    let fid_len = u16::from_le_bytes([body[3], body[4]]) as usize;
    let sref_len = u16::from_le_bytes([body[5], body[6]]) as usize;
    let source_type = body[7];
    let lam = f32::from_bits(u32::from_le_bytes([body[8], body[9], body[10], body[11]]));
    let step = u64::from_le_bytes([
        body[12], body[13], body[14], body[15], body[16], body[17], body[18], body[19],
    ]);
    let pay_len = u32::from_le_bytes([body[20], body[21], body[22], body[23]]) as usize;
    let p0 = 24;
    let p1 = p0 + ns_len;
    let p2 = p1 + fid_len;
    let p3 = p2 + sref_len;
    let p4 = p3 + pay_len;
    if p4 > body.len() || (op != OP_JOURNAL_WRITE && p4 != body.len()) {
        return Err("record size mismatch".into());
    }
    let namespace = std::str::from_utf8(body.get(p0..p1).ok_or("ns oob")?)
        .map_err(|_| "ns utf8")?
        .to_string();
    let fact_id = std::str::from_utf8(body.get(p1..p2).ok_or("fid oob")?)
        .map_err(|_| "fid utf8")?
        .to_string();
    let source_ref = std::str::from_utf8(body.get(p2..p3).ok_or("sref oob")?)
        .map_err(|_| "sref utf8")?
        .to_string();
    let payload = std::str::from_utf8(body.get(p3..p4).ok_or("pay oob")?)
        .map_err(|_| "pay utf8")?
        .to_string();

    let mut tags = Vec::new();
    if op == OP_JOURNAL_WRITE && p4 + 3 <= body.len() {
        let mut p = p4 + 1; // skip flags
        let sup_len = u16::from_le_bytes([body[p], body[p + 1]]) as usize;
        p += 2 + sup_len;
        if p + 2 <= body.len() {
            let tags_len = u16::from_le_bytes([body[p], body[p + 1]]) as usize;
            p += 2;
            if let Some(tb) = body.get(p..p + tags_len)
                && let Ok(ts) = std::str::from_utf8(tb)
            {
                for part in ts.split('\x1f') {
                    if !part.is_empty() {
                        tags.push(part.to_string());
                    }
                }
            }
        }
    }

    Ok(WalRecord {
        namespace,
        fact_id,
        source_ref,
        source_type,
        lam,
        step,
        payload,
        tags,
    })
}

fn read_verified_frame(file: &File, loc: WalLoc) -> Result<Vec<u8>, String> {
    let len = loc.total_len as usize;
    if len < 32 {
        return Err("wal record too short".into());
    }
    let mut buf = vec![0u8; len];
    read_exact_at(file, &mut buf, loc.offset)
        .map_err(|e| format!("swal pread failed: {e}"))?;
    let expected_crc = u32::from_le_bytes([
        buf[len - 4],
        buf[len - 3],
        buf[len - 2],
        buf[len - 1],
    ]);
    let actual_crc = fnv1a_32(&buf[..len - 4]);
    if actual_crc != expected_crc {
        return Err("swal record checksum mismatch".into());
    }
    Ok(buf)
}

fn read_record_at_file(file: &File, loc: WalLoc) -> Result<WalRecord, String> {
    let buf = read_verified_frame(file, loc)?;
    decode_record_body(&buf[4..buf.len() - 4])
}

fn read_journal_op_at_file(file: &File, loc: WalLoc) -> Result<JournalOp, String> {
    let buf = read_verified_frame(file, loc)?;
    let body = &buf[4..buf.len() - 4];
    if body.len() < 24 {
        return Err("journal body too short".into());
    }
    let op = body[0];
    let ns_len = u16::from_le_bytes([body[1], body[2]]) as usize;
    let fid_len = u16::from_le_bytes([body[3], body[4]]) as usize;
    let sref_len = u16::from_le_bytes([body[5], body[6]]) as usize;
    let source_type = body[7];
    let lam = f32::from_bits(u32::from_le_bytes([body[8], body[9], body[10], body[11]]));
    let step = u64::from_le_bytes([
        body[12], body[13], body[14], body[15], body[16], body[17], body[18], body[19],
    ]);
    let pay_len = u32::from_le_bytes([body[20], body[21], body[22], body[23]]) as usize;
    let p0 = 24;
    let p1 = p0 + ns_len;
    let p2 = p1 + fid_len;
    let p3 = p2 + sref_len;
    let p4 = p3 + pay_len;

    let fact_id = std::str::from_utf8(body.get(p1..p2).ok_or("fid oob")?)
        .map_err(|_| "fid utf8")?
        .to_string();

    if op == OP_DELETE {
        return Ok(JournalOp::Delete { fact_id, step });
    }
    if op != OP_JOURNAL_WRITE || p4 >= body.len() {
        return Err("not a journal write record".into());
    }

    let source_ref = std::str::from_utf8(body.get(p2..p3).ok_or("sref oob")?)
        .map_err(|_| "sref utf8")?
        .to_string();
    let payload = std::str::from_utf8(body.get(p3..p4).ok_or("pay oob")?)
        .map_err(|_| "pay utf8")?
        .to_string();

    let mut p = p4;
    let flags = *body.get(p).ok_or("journal flags oob")?;
    p += 1;
    let auto_supersede = (flags & 1) != 0;

    let sup_len = read_u16(body, &mut p)?;
    let sup_bytes = body.get(p..p + sup_len).ok_or("sup oob")?;
    p += sup_len;
    let explicit_supersedes = if sup_len > 0 {
        Some(
            std::str::from_utf8(sup_bytes)
                .map_err(|_| "sup utf8")?
                .to_string(),
        )
    } else {
        None
    };

    let tags_len = read_u16(body, &mut p)?;
    let tags_bytes = body.get(p..p + tags_len).ok_or("tags oob")?;
    p += tags_len;
    let mut tags = Vec::new();
    if tags_len > 0 {
        let ts = std::str::from_utf8(tags_bytes).map_err(|_| "tags utf8")?;
        for part in ts.split('\x1f') {
            if !part.is_empty() {
                tags.push(part.to_string());
            }
        }
    }

    let kv_len = read_u16(body, &mut p)?;
    let mut key_vec = Vec::with_capacity(kv_len);
    for _ in 0..kv_len {
        key_vec.push(read_f32(body, &mut p)?);
    }

    let cf_len = read_u16(body, &mut p)?;
    let mut ctrl_features = Vec::with_capacity(cf_len);
    for _ in 0..cf_len {
        ctrl_features.push(read_f32(body, &mut p)?);
    }

    Ok(JournalOp::Write {
        fact_id,
        source_type,
        lam,
        step,
        source_ref,
        payload,
        auto_supersede,
        explicit_supersedes,
        tags,
        key_vec,
        ctrl_features,
    })
}

fn read_u16(body: &[u8], p: &mut usize) -> Result<usize, String> {
    let sl = body.get(*p..*p + 2).ok_or("journal u16 oob")?;
    *p += 2;
    Ok(usize::from(u16::from_le_bytes([sl[0], sl[1]])))
}

fn read_f32(body: &[u8], p: &mut usize) -> Result<f32, String> {
    let sl = body.get(*p..*p + 4).ok_or("journal f32 oob")?;
    *p += 4;
    Ok(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_wal_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("sense_wal_test_{tag}_{nanos}.swal"))
    }

    #[test]
    fn test_swal_10k_facts_crash_truncation_bitflip_and_compact() {
        let path = tmp_wal_path("torture_10k");
        {
            let mut wal = PayloadWal::open(&path).unwrap();
            for i in 0..10_000usize {
                let ns = format!("tenant_{:03}", i % 100);
                let fid = format!("f_{i}");
                let txt = format!("Инвариант BE-{i}: payload for {ns} value={}", i * 7);
                wal.put(&ns, &fid, 0, 0.08, i as u64 + 1, "file://a.go", &txt, false)
                    .unwrap();
            }
            for i in 0..500usize {
                let ns = format!("tenant_{:03}", i % 100);
                let fid = format!("f_{i}");
                wal.put(&ns, &fid, 0, 0.08, 99999, "file://b.go", &format!("UPDATED_{i}"), false)
                    .unwrap();
            }
            for i in 500..600usize {
                let ns = format!("tenant_{:03}", i % 100);
                let fid = format!("f_{i}");
                wal.delete(&ns, &fid, false).unwrap();
            }
            wal.sync().unwrap();
            assert_eq!(wal.stats().live_entries, 9_900);
        }

        let valid_len = fs::metadata(&path).unwrap().len();
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            let mut junk = encode_put_or_delete_frame(
                OP_PUT,
                b"ns_x",
                b"f_corrupt",
                b"ref",
                0,
                0.1,
                1,
                b"half written payload",
            );
            junk[10] ^= 0xFF;
            junk.truncate(junk.len() - 5);
            f.write_all(&junk).unwrap();
            f.sync_data().unwrap();
        }

        let wal2 = PayloadWal::open(&path).unwrap();
        assert_eq!(wal2.stats().live_entries, 9_900);
        assert_eq!(wal2.stats().file_bytes, valid_len);
        assert!(wal2.stats().truncated_tail_bytes > 0);
        assert_eq!(wal2.get("tenant_000", "f_0").as_deref(), Some("UPDATED_0"));
        assert_eq!(wal2.get("tenant_000", "f_500"), None);
        assert_eq!(
            wal2.get("tenant_099", "f_9999").as_deref(),
            Some("Инвариант BE-9999: payload for tenant_099 value=69993")
        );

        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            let mut bad = encode_put_or_delete_frame(
                OP_PUT,
                b"ns_bad",
                b"f_bad",
                b"ref",
                0,
                0.1,
                1,
                b"bitflipped payload",
            );
            let idx = bad.len() - 6;
            bad[idx] ^= 0x01;
            f.write_all(&bad).unwrap();
            f.sync_data().unwrap();
        }
        drop(wal2);

        let mut wal3 = PayloadWal::open(&path).unwrap();
        assert_eq!(wal3.stats().live_entries, 9_900);
        assert_eq!(wal3.get("ns_bad", "f_bad"), None);

        let pre_bytes = wal3.stats().file_bytes;
        let post = wal3.compact().unwrap();
        assert_eq!(post.live_entries, 9_900);
        assert!(post.file_bytes < pre_bytes);
        assert_eq!(wal3.get("tenant_000", "f_0").as_deref(), Some("UPDATED_0"));
        assert!(wal3.get("tenant_099", "f_9999").is_some());

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_swal_journal_replay_and_auto_compact_2x_shrink() {
        let path = tmp_wal_path("journal_compact");
        {
            let mut wal = PayloadWal::open(&path).unwrap();
            let kv = vec![0.25f32; 128];
            let tags = vec!["security".to_string(), "db-rule".to_string()];
            // Write 2500 overwrites of 10 facts -> triggers should_compact()
            for step in 1..=2500u64 {
                let fid = format!("f_{}", step % 10);
                wal.put_journal(
                    "ns_j",
                    &fid,
                    2,
                    f32::INFINITY,
                    step,
                    "swal://j",
                    &format!("Rule step {step} with extra payload text for size growth"),
                    false,
                    None,
                    &tags,
                    &kv,
                    &[],
                    false,
                )
                .unwrap();
            }
            assert!(wal.should_compact());
            let before_bytes = wal.stats().file_bytes;
            wal.mark_snapshot_step("ns_j", 2490);
            let after = wal.compact().unwrap();
            assert!(
                after.file_bytes * 2 < before_bytes,
                "expected >= 2x shrink: before={before_bytes}, after={}",
                after.file_bytes
            );
            assert_eq!(after.live_entries, 10);
            let tail = wal.journal_entries_after("ns_j", 2490);
            assert_eq!(tail.len(), 10);
        }
        let _ = fs::remove_file(&path);
    }
}
