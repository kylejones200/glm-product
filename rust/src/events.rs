//! Streaming event load: partition CSV onto disk shards so the full corpus
//! is never held in RAM.

use crate::config::{ColumnConfig, GlmProductConfig};
use chrono::{Datelike, TimeZone, Timelike, Utc};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use thiserror::Error;

const DEFAULT_SHARDS: usize = 128;
const SESSION_GAP_MS: i64 = 30 * 60 * 1000;
const MS_PER_DAY: f64 = 86_400_000.0;
const MS_PER_HOUR: f64 = 3_600_000.0;

pub const EVENT_VIEW: u8 = 0;
pub const EVENT_CART: u8 = 1;
pub const EVENT_TXN: u8 = 2;
pub const EVENT_OTHER: u8 = 255;

#[derive(Debug, Error)]
pub enum EventError {
    #[error("events file missing columns: {0:?}")]
    MissingColumns(Vec<String>),
    #[error("failed to read events: {0}")]
    Io(#[from] std::io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("{0}")]
    Message(String),
}

/// Compact on-disk / in-shard event record (no heap Strings).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct CompactEvent {
    pub visitorid: i64,
    pub timestamp: i64,
    pub itemid: i64,
    pub category_id: i32,
    pub session_id: i32,
    pub event: u8,
    pub handoff: u8,
    pub after_hours: u8,
    pub weekend: u8,
    pub response_time_hours: f64,
    pub days_since_first: f64,
}

impl CompactEvent {
    const BYTES: usize = 8 + 8 + 8 + 4 + 4 + 1 + 1 + 1 + 1 + 8 + 8; // 52

    fn write_raw(w: &mut impl Write, visitorid: i64, timestamp: i64, itemid: i64, category_id: i32, event: u8) -> std::io::Result<()> {
        w.write_all(&visitorid.to_le_bytes())?;
        w.write_all(&timestamp.to_le_bytes())?;
        w.write_all(&itemid.to_le_bytes())?;
        w.write_all(&category_id.to_le_bytes())?;
        w.write_all(&0i32.to_le_bytes())?; // session placeholder
        w.write_all(&[event, 0, 0, 0])?;
        w.write_all(&0f64.to_le_bytes())?;
        w.write_all(&0f64.to_le_bytes())?;
        Ok(())
    }

    fn read_from(r: &mut impl Read) -> std::io::Result<Option<Self>> {
        let mut buf = [0u8; Self::BYTES];
        match r.read_exact(&mut buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let mut o = 0usize;
        let mut take = |n: usize| {
            let s = &buf[o..o + n];
            o += n;
            s
        };
        let visitorid = i64::from_le_bytes(take(8).try_into().unwrap());
        let timestamp = i64::from_le_bytes(take(8).try_into().unwrap());
        let itemid = i64::from_le_bytes(take(8).try_into().unwrap());
        let category_id = i32::from_le_bytes(take(4).try_into().unwrap());
        let session_id = i32::from_le_bytes(take(4).try_into().unwrap());
        let flags = take(4);
        let response_time_hours = f64::from_le_bytes(take(8).try_into().unwrap());
        let days_since_first = f64::from_le_bytes(take(8).try_into().unwrap());
        Ok(Some(Self {
            visitorid,
            timestamp,
            itemid,
            category_id,
            session_id,
            event: flags[0],
            handoff: flags[1],
            after_hours: flags[2],
            weekend: flags[3],
            response_time_hours,
            days_since_first,
        }))
    }

}

fn encode_event(raw: &str) -> u8 {
    match raw {
        "view" => EVENT_VIEW,
        "addtocart" => EVENT_CART,
        "transaction" => EVENT_TXN,
        _ => EVENT_OTHER,
    }
}

fn shard_index(visitorid: i64, n_shards: usize) -> usize {
    // Mix bits so consecutive ids spread across shards.
    let mut x = visitorid as u64;
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x as usize) % n_shards.max(1)
}

/// Disk-backed partition of the events CSV.
pub struct EventShardStore {
    pub dir: PathBuf,
    pub n_shards: usize,
    pub n_events: usize,
}

impl Drop for EventShardStore {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl EventShardStore {
    pub fn shard_path(&self, i: usize) -> PathBuf {
        self.dir.join(format!("shard_{i:04}.bin"))
    }

    /// Read one shard into memory (compact records only).
    pub fn load_shard(&self, i: usize) -> Result<Vec<CompactEvent>, EventError> {
        let path = self.shard_path(i);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let meta = fs::metadata(&path)?;
        let approx = (meta.len() as usize) / CompactEvent::BYTES;
        let file = File::open(&path)?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut out = Vec::with_capacity(approx);
        while let Some(ev) = CompactEvent::read_from(&mut reader)? {
            out.push(ev);
        }
        Ok(out)
    }
}

/// Stream `events.csv` into visitor-hash shards on disk. Peak RAM ≈ one CSV record + buffers.
pub fn partition_events_csv(
    path: &Path,
    columns: &ColumnConfig,
    max_rows: Option<usize>,
    n_shards: usize,
) -> Result<EventShardStore, EventError> {
    let mut reader = csv::Reader::from_path(path)?;
    let headers = reader.headers()?.clone();
    let required = [
        columns.visitor_id.as_str(),
        columns.event_time.as_str(),
        columns.event_type.as_str(),
        columns.item_id.as_str(),
    ];
    let missing: Vec<String> = required
        .iter()
        .filter(|c| headers.iter().all(|h| h != **c))
        .map(|s| (*s).to_string())
        .collect();
    if !missing.is_empty() {
        return Err(EventError::MissingColumns(missing));
    }

    let idx = |name: &str| -> Option<usize> { headers.iter().position(|h| h == name) };
    let visitor_i = idx(&columns.visitor_id).unwrap();
    let time_i = idx(&columns.event_time).unwrap();
    let type_i = idx(&columns.event_type).unwrap();
    let item_i = idx(&columns.item_id).unwrap();
    let cat_i = idx(&columns.category_id);

    let dir = std::env::temp_dir().join(format!(
        "glm_product_shards_{}_{}",
        std::process::id(),
        chrono_like_stamp()
    ));
    fs::create_dir_all(&dir)?;

    let n_shards = n_shards.max(1);
    let mut writers: Vec<BufWriter<File>> = (0..n_shards)
        .map(|i| {
            let f = File::create(dir.join(format!("shard_{i:04}.bin")))?;
            Ok(BufWriter::with_capacity(1 << 20, f))
        })
        .collect::<Result<_, EventError>>()?;

    let mut n_events = 0usize;
    for (n, record) in reader.records().enumerate() {
        if let Some(limit) = max_rows {
            if n >= limit {
                break;
            }
        }
        let record = record?;
        let visitorid: i64 = record
            .get(visitor_i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(-1);
        let timestamp: i64 = record
            .get(time_i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let event = encode_event(record.get(type_i).unwrap_or(""));
        let itemid: i64 = record
            .get(item_i)
            .and_then(|s| s.parse().ok())
            .unwrap_or(-1);
        let category_id: i32 = cat_i
            .and_then(|i| record.get(i))
            .and_then(|s| s.parse().ok())
            .unwrap_or(-1);

        let shard = shard_index(visitorid, n_shards);
        CompactEvent::write_raw(&mut writers[shard], visitorid, timestamp, itemid, category_id, event)?;
        n_events += 1;
    }

    for mut w in writers {
        w.flush()?;
    }

    Ok(EventShardStore {
        dir,
        n_shards,
        n_events,
    })
}

fn chrono_like_stamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Sort a shard by visitor + timestamp, then fill session / handoff / timing fields in place.
pub fn enrich_shard(events: &mut [CompactEvent]) {
    events.sort_by(|a, b| {
        a.visitorid
            .cmp(&b.visitorid)
            .then(a.timestamp.cmp(&b.timestamp))
    });

    if events.is_empty() {
        return;
    }

    let mut i = 0;
    while i < events.len() {
        let visitor = events[i].visitorid;
        let mut j = i + 1;
        while j < events.len() && events[j].visitorid == visitor {
            j += 1;
        }

        let first_ts = events[i].timestamp;
        let mut session_id = 1i32;
        let mut prev_ts = first_ts;
        let mut prev_cat = events[i].category_id;

        for k in i..j {
            let ts = events[k].timestamp;
            let cat = events[k].category_id;
            if k == i {
                events[k].session_id = 1;
                events[k].handoff = 0;
                events[k].response_time_hours = 0.0;
            } else {
                if ts - prev_ts > SESSION_GAP_MS {
                    session_id += 1;
                }
                events[k].session_id = session_id;
                events[k].handoff = u8::from(cat != prev_cat);
                events[k].response_time_hours = ((ts - prev_ts) as f64 / MS_PER_HOUR).max(0.0);
                prev_ts = ts;
                prev_cat = cat;
            }
            events[k].days_since_first = (ts - first_ts) as f64 / MS_PER_DAY;

            let secs = ts.div_euclid(1000);
            let days = secs.div_euclid(86_400);
            // 1970-01-01 Thursday → Mon=0 weekday offset +3
            let weekday = ((days + 3).rem_euclid(7)) as u32;
            let hour = (secs.rem_euclid(86_400) / 3600) as u32;
            // Prefer chrono for correctness when available.
            if let Some(dt) = Utc.timestamp_millis_opt(ts).single() {
                let hour = dt.hour();
                let weekday = dt.weekday().num_days_from_monday();
                events[k].after_hours = u8::from(hour < 9 || hour >= 18);
                events[k].weekend = u8::from(weekday >= 5);
            } else {
                events[k].after_hours = u8::from(hour < 9 || hour >= 18);
                events[k].weekend = u8::from(weekday >= 5);
            }
        }
        i = j;
    }
}

/// Partition events for a config. Uses compact disk shards.
pub fn partition_events_from_config(
    config: &GlmProductConfig,
) -> Result<EventShardStore, EventError> {
    let events_path = config
        .resolved_events_path()
        .map_err(|e| EventError::Message(e.to_string()))?;
    partition_events_csv(
        &events_path,
        &config.columns,
        config.input.max_rows,
        DEFAULT_SHARDS,
    )
}
