//! `SWAL v1` - Self-Contained Crash-Safe Append-Only Payload WAL + O(1) `pread` Index.
//!
//! Strictly `#![deny(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`/`panic!()`.
//!
//! Design:
//! - Single shared WAL file (`<state_dir>/payloads.swal`) across all namespaces -> strictly O(1) open FDs
//!   even at 10,000+ isolated tenants!
//! - Every record is framed with `[record_len: u32][body...][fnv1a_32: u32]` and validated on recovery.
//! - On `open()`, any partially written or bit-flipped tail (e.g., `SIGKILL` mid-write) is cleanly
//!   truncated to the last valid checksummed record boundary (`file.set_len(valid_end)` + `sync_data()`).
//! - Low-RAM index maps `(fnv1a_64(ns), fnv1a_64(fid))` -> `(offset, total_len)` (~32 B/record -> ~6.4 MB
//!   for 200,000 facts!) with exact `(ns, fid)` verification on `FileExt::read_at` (`pread`) and a
//!   collision overflow list so there are zero false reads.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

const WAL_MAGIC: [u8; 4] = *b"SWAL";
const WAL_VERSION: u16 = 1;
const WAL_HEADER_LEN: u64 = 16;

const OP_PUT: u8 = 1;
const OP_DELETE: u8 = 2;

const MAX_NS_LEN: usize = 128;
const MAX_FID_LEN: usize = 256;
const MAX_SREF_LEN: usize = 1024;
const MAX_PAYLOAD_LEN: usize = 1_048_576; // 1 MiB safety cap per record
const MAX_RECORD_BODY_LEN: usize = 1 + 2 + 2 + 2 + 1 + 4 + 8 + 4 + MAX_NS_LEN + MAX_FID_LEN + MAX_SREF_LEN + MAX_PAYLOAD_LEN;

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
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WalStats {
    pub live_entries: usize,
    pub total_records: u64,
    pub file_bytes: u64,
    pub truncated_tail_bytes: u64,
    pub epoch: u64,
}

/// Crash-safe append-only payload WAL with O(1) `pread` lookup.
pub struct PayloadWal {
    path: PathBuf,
    file: File,
    write_pos: u64,
    epoch: u64,
    total_records: u64,
    truncated_tail_bytes: u64,
    /// Primary compact index: `(ns_hash64, fid_hash64)` -> latest `WalLoc`.
    index: HashMap<(u64, u64), WalLoc>,
    /// Rare 128-bit hash collision fallback chain (almost always empty).
    collisions: HashMap<(u64, u64), Vec<WalLoc>>,
}

impl PayloadWal {
    /// Open or create a `SWAL v1` file, recovering all valid committed records and
    /// safely truncating any corrupt/incomplete tail from a prior crash (`SIGKILL`).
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
            file,
            write_pos: WAL_HEADER_LEN,
            epoch: 1,
            total_records: 0,
            truncated_tail_bytes: 0,
            index: HashMap::new(),
            collisions: HashMap::new(),
        };

        if file_len < WAL_HEADER_LEN {
            // Fresh or truncated header -> initialize clean SWAL v1 header
            wal.truncated_tail_bytes = file_len;
            wal.write_header(1)?;
            return Ok(wal);
        }

        let mut hdr = [0u8; 16];
        wal.file
            .read_exact_at(&mut hdr, 0)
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
            if wal.file.read_exact_at(&mut len_bytes, pos).is_err() {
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
            if wal.file.read_exact_at(&mut raw_buf, pos).is_err() {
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
            let Ok((op, ns, fid)) = parse_record_keys(&raw_buf[4..total_len - 4]) else {
                break;
            };
            let loc = WalLoc {
                offset: pos,
                total_len: total_len as u32,
            };
            wal.apply_index_entry(op, ns, fid, loc);
            wal.total_records += 1;
            pos = end_pos;
        }

        if pos < file_len {
            wal.truncated_tail_bytes = file_len - pos;
            wal.file
                .set_len(pos)
                .map_err(|e| format!("swal truncate tail failed: {e}"))?;
            let _ = wal.file.sync_data();
        }
        wal.write_pos = pos;
        wal.file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("swal seek failed: {e}"))?;
        Ok(wal)
    }

    fn write_header(&mut self, epoch: u64) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&WAL_MAGIC);
        hdr[4..6].copy_from_slice(&WAL_VERSION.to_le_bytes());
        hdr[6..8].copy_from_slice(&0u16.to_le_bytes());
        hdr[8..16].copy_from_slice(&epoch.to_le_bytes());
        self.file
            .set_len(0)
            .map_err(|e| format!("swal set_len(0) failed: {e}"))?;
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("swal seek(0) failed: {e}"))?;
        self.file
            .write_all(&hdr)
            .map_err(|e| format!("swal write header failed: {e}"))?;
        self.file
            .sync_data()
            .map_err(|e| format!("swal sync header failed: {e}"))?;
        self.epoch = epoch;
        self.write_pos = WAL_HEADER_LEN;
        Ok(())
    }

    fn apply_index_entry(&mut self, op: u8, ns: &str, fid: &str, loc: WalLoc) {
        let key = (fnv1a_64(ns.as_bytes()), fnv1a_64(fid.as_bytes()));
        match op {
            OP_PUT => {
                if let Some(prev) = self.index.insert(key, loc) {
                    // Check whether prev belonged to a different (ns, fid) (astronomically rare 128-bit collision)
                    if let Ok(prev_rec) = self.read_record_at(prev)
                        && (prev_rec.namespace != ns || prev_rec.fact_id != fid)
                    {
                        self.collisions.entry(key).or_default().push(prev);
                    }
                }
            }
            OP_DELETE => {
                if let Some(prev) = self.index.get(&key).copied()
                    && let Ok(prev_rec) = self.read_record_at(prev)
                    && prev_rec.namespace == ns
                    && prev_rec.fact_id == fid
                {
                    self.index.remove(&key);
                }
                if let Some(mut chain) = self.collisions.remove(&key) {
                    chain.retain(|&c| {
                        read_record_at_file(&self.file, c)
                            .map(|r| r.namespace != ns || r.fact_id != fid)
                            .unwrap_or(false)
                    });
                    if !chain.is_empty() {
                        self.collisions.insert(key, chain);
                    }
                }
            }
            _ => {}
        }
    }

    /// Append a PUT record to the WAL and update the O(1) index.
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

        let frame = encode_frame(OP_PUT, ns_b, fid_b, sref_b, source_type, lam, step, pay_b);
        let offset = self.write_pos;
        let total_len = frame.len() as u32;

        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("swal seek append failed: {e}"))?;
        self.file
            .write_all(&frame)
            .map_err(|e| format!("swal write failed: {e}"))?;
        if sync {
            self.file
                .sync_data()
                .map_err(|e| format!("swal sync failed: {e}"))?;
        }
        self.write_pos = offset + u64::from(total_len);
        self.total_records += 1;

        let loc = WalLoc { offset, total_len };
        let ns_str = std::str::from_utf8(ns_b).unwrap_or("");
        let fid_str = std::str::from_utf8(fid_b).unwrap_or("");
        self.apply_index_entry(OP_PUT, ns_str, fid_str, loc);
        Ok(())
    }

    /// Append a DELETE tombstone to the WAL and remove from the O(1) index.
    pub fn delete(&mut self, namespace: &str, fact_id: &str, sync: bool) -> Result<(), String> {
        let ns_b = truncate_utf8_bytes(namespace, MAX_NS_LEN);
        let fid_b = truncate_utf8_bytes(fact_id, MAX_FID_LEN);
        let frame = encode_frame(OP_DELETE, ns_b, fid_b, &[], 0, 0.0, 0, &[]);
        let offset = self.write_pos;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("swal seek delete failed: {e}"))?;
        self.file
            .write_all(&frame)
            .map_err(|e| format!("swal write delete failed: {e}"))?;
        if sync {
            self.file
                .sync_data()
                .map_err(|e| format!("swal sync delete failed: {e}"))?;
        }
        self.write_pos = offset + frame.len() as u64;
        self.total_records += 1;

        let ns_str = std::str::from_utf8(ns_b).unwrap_or("");
        let fid_str = std::str::from_utf8(fid_b).unwrap_or("");
        self.apply_index_entry(
            OP_DELETE,
            ns_str,
            fid_str,
            WalLoc {
                offset,
                total_len: frame.len() as u32,
            },
        );
        Ok(())
    }

    /// O(1) zero-RAM payload fetch via `FileExt::read_at` (`pread`) with checksum & exact-key verification.
    pub fn get(&self, namespace: &str, fact_id: &str) -> Option<String> {
        self.get_record(namespace, fact_id).map(|r| r.payload)
    }

    /// O(1) full record fetch via `FileExt::read_at` (`pread`).
    pub fn get_record(&self, namespace: &str, fact_id: &str) -> Option<WalRecord> {
        let key = (fnv1a_64(namespace.as_bytes()), fnv1a_64(fact_id.as_bytes()));
        if let Some(&loc) = self.index.get(&key)
            && let Ok(rec) = self.read_record_at(loc)
            && rec.namespace == namespace
            && rec.fact_id == fact_id
        {
            return Some(rec);
        }
        if let Some(chain) = self.collisions.get(&key) {
            for &loc in chain.iter().rev() {
                if let Ok(rec) = self.read_record_at(loc)
                    && rec.namespace == namespace
                    && rec.fact_id == fact_id
                {
                    return Some(rec);
                }
            }
        }
        None
    }

    /// Flush kernel dirty pages for the WAL file.
    pub fn sync(&self) -> Result<(), String> {
        self.file
            .sync_data()
            .map_err(|e| format!("swal sync_data failed: {e}"))
    }

    /// Atomically compact the WAL (keeping only latest live entries) via `.tmp + sync_all + rename`.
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
        let mut written = 0u64;

        let mut raw_buf = Vec::new();
        for (&key, &loc) in &self.index {
            raw_buf.resize(loc.total_len as usize, 0u8);
            if self.file.read_exact_at(&mut raw_buf, loc.offset).is_ok() {
                tmp_file
                    .write_all(&raw_buf)
                    .map_err(|e| format!("swal compact write rec failed: {e}"))?;
                new_index.insert(
                    key,
                    WalLoc {
                        offset: new_pos,
                        total_len: loc.total_len,
                    },
                );
                new_pos += u64::from(loc.total_len);
                written += 1;
            }
        }
        for (&key, chain) in &self.collisions {
            for &loc in chain {
                raw_buf.resize(loc.total_len as usize, 0u8);
                if self.file.read_exact_at(&mut raw_buf, loc.offset).is_ok() {
                    tmp_file
                        .write_all(&raw_buf)
                        .map_err(|e| format!("swal compact write coll rec failed: {e}"))?;
                    new_collisions.entry(key).or_default().push(WalLoc {
                        offset: new_pos,
                        total_len: loc.total_len,
                    });
                    new_pos += u64::from(loc.total_len);
                    written += 1;
                }
            }
        }

        tmp_file
            .sync_all()
            .map_err(|e| format!("swal compact sync_all failed: {e}"))?;
        drop(tmp_file);

        fs::rename(&tmp_path, &self.path).map_err(|e| format!("swal compact rename failed: {e}"))?;

        let reopened = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&self.path)
            .map_err(|e| format!("swal compact reopen failed: {e}"))?;
        self.file = reopened;
        self.write_pos = new_pos;
        self.epoch = new_epoch;
        self.total_records = written;
        self.truncated_tail_bytes = 0;
        self.index = new_index;
        self.collisions = new_collisions;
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

    fn read_record_at(&self, loc: WalLoc) -> Result<WalRecord, String> {
        read_record_at_file(&self.file, loc)
    }
}

fn read_record_at_file(file: &File, loc: WalLoc) -> Result<WalRecord, String> {
    let len = loc.total_len as usize;
    if len < 32 {
        return Err("wal record too short".into());
    }
    let mut buf = vec![0u8; len];
    file.read_exact_at(&mut buf, loc.offset)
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
    decode_record_body(&buf[4..len - 4])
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
fn encode_frame(
    op_type: u8,
    ns_b: &[u8],
    fid_b: &[u8],
    sref_b: &[u8],
    source_type: u8,
    lam: f32,
    step: u64,
    pay_b: &[u8],
) -> Vec<u8> {
    let body_len = 1 + 2 + 2 + 2 + 1 + 4 + 8 + 4 + ns_b.len() + fid_b.len() + sref_b.len() + pay_b.len();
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

fn parse_record_keys(body: &[u8]) -> Result<(u8, &str, &str), String> {
    if body.len() < 24 {
        return Err("body too short".into());
    }
    let op = body[0];
    if op != OP_PUT && op != OP_DELETE {
        return Err("invalid op".into());
    }
    let ns_len = u16::from_le_bytes([body[1], body[2]]) as usize;
    let fid_len = u16::from_le_bytes([body[3], body[4]]) as usize;
    let sref_len = u16::from_le_bytes([body[5], body[6]]) as usize;
    let pay_len = u32::from_le_bytes([body[20], body[21], body[22], body[23]]) as usize;
    let expected = 24usize
        .saturating_add(ns_len)
        .saturating_add(fid_len)
        .saturating_add(sref_len)
        .saturating_add(pay_len);
    if expected != body.len() {
        return Err("body length mismatch".into());
    }
    let ns_start = 24;
    let fid_start = ns_start + ns_len;
    let ns = std::str::from_utf8(body.get(ns_start..fid_start).ok_or("ns oob")?)
        .map_err(|_| "bad ns utf8")?;
    let fid = std::str::from_utf8(body.get(fid_start..fid_start + fid_len).ok_or("fid oob")?)
        .map_err(|_| "bad fid utf8")?;
    Ok((op, ns, fid))
}

fn decode_record_body(body: &[u8]) -> Result<WalRecord, String> {
    if body.len() < 24 {
        return Err("body too short".into());
    }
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
    if p4 != body.len() {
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
    Ok(WalRecord {
        namespace,
        fact_id,
        source_ref,
        source_type,
        lam,
        step,
        payload,
    })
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
            // Overwrite 500 records & delete 100 records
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

        // Simulate SIGKILL mid-write by appending a partial corrupt record to the tail!
        let valid_len = fs::metadata(&path).unwrap().len();
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            let mut junk = encode_frame(OP_PUT, b"ns_x", b"f_corrupt", b"ref", 0, 0.1, 1, b"half written payload");
            // Flip a byte AND truncate 5 bytes
            junk[10] ^= 0xFF;
            junk.truncate(junk.len() - 5);
            f.write_all(&junk).unwrap();
            f.sync_data().unwrap();
        }

        // Reopen -> MUST truncate corrupt tail and recover 100% of 9,900 committed facts!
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

        // Append bit-flipped complete-length record at tail -> checksum must catch & truncate!
        {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            let mut bad = encode_frame(OP_PUT, b"ns_bad", b"f_bad", b"ref", 0, 0.1, 1, b"bitflipped payload");
            let idx = bad.len() - 6;
            bad[idx] ^= 0x01;
            f.write_all(&bad).unwrap();
            f.sync_data().unwrap();
        }
        drop(wal2);

        let mut wal3 = PayloadWal::open(&path).unwrap();
        assert_eq!(wal3.stats().live_entries, 9_900);
        assert_eq!(wal3.get("ns_bad", "f_bad"), None);

        // Compact WAL -> file shrinks, live entries preserved 100%
        let pre_bytes = wal3.stats().file_bytes;
        let post = wal3.compact().unwrap();
        assert_eq!(post.live_entries, 9_900);
        assert!(post.file_bytes < pre_bytes);
        assert_eq!(wal3.get("tenant_000", "f_0").as_deref(), Some("UPDATED_0"));
        assert!(wal3.get("tenant_099", "f_9999").is_some());

        let _ = fs::remove_file(&path);
    }
}
