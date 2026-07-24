//! Leakage-safe visitor cohort construction from streaming event shards.

use crate::config::{GlmProductConfig, PredictionWindowType};
use crate::events::{
    enrich_shard, partition_events_from_config, CompactEvent, EventError, EVENT_CART, EVENT_TXN,
    EVENT_VIEW,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CohortError {
    #[error(transparent)]
    Events(#[from] EventError),
    #[error("{0}")]
    Message(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortRow {
    pub visitorid: String,
    pub first_seen: f64,
    pub pred_max_timestamp: f64,
    pub outcome_min_timestamp: Option<f64>,

    pub pred_n_events: f64,
    pub pred_n_views: f64,
    pub pred_n_carts: f64,
    pub pred_n_txn: f64,
    pub pred_category_switches: f64,
    pub pred_n_sessions: f64,
    pub pred_n_categories: f64,
    pub pred_n_items: f64,
    pub pred_after_hours_pct: f64,
    pub pred_weekend_pct: f64,
    pub pred_mean_return_gap_hrs: f64,
    pub pred_converted: f64,
    pub pred_activated: f64,
    pub pred_top_category: String,

    #[serde(default)]
    pub pred_log_views: f64,
    #[serde(default)]
    pub pred_log_items: f64,
    #[serde(default)]
    pub pred_log_category_switches: f64,
    #[serde(default)]
    pub pred_multi_category: f64,
    #[serde(default)]
    pub pred_return_visitor: f64,

    pub converted_future: f64,
    pub activated_future: f64,
    pub future_sessions: f64,
    pub future_category_switches: f64,
    pub future_mean_return_gap_hrs: f64,
}

impl CohortRow {
    pub fn get_f64(&self, name: &str) -> Option<f64> {
        Some(match name {
            "pred_n_events" => self.pred_n_events,
            "pred_n_views" => self.pred_n_views,
            "pred_n_carts" => self.pred_n_carts,
            "pred_n_txn" => self.pred_n_txn,
            "pred_category_switches" => self.pred_category_switches,
            "pred_n_sessions" => self.pred_n_sessions,
            "pred_n_categories" => self.pred_n_categories,
            "pred_n_items" => self.pred_n_items,
            "pred_after_hours_pct" => self.pred_after_hours_pct,
            "pred_weekend_pct" => self.pred_weekend_pct,
            "pred_mean_return_gap_hrs" => self.pred_mean_return_gap_hrs,
            "pred_converted" => self.pred_converted,
            "pred_activated" => self.pred_activated,
            "pred_log_views" => self.pred_log_views,
            "pred_log_items" => self.pred_log_items,
            "pred_log_category_switches" => self.pred_log_category_switches,
            "pred_multi_category" => self.pred_multi_category,
            "pred_return_visitor" => self.pred_return_visitor,
            "converted_future" => self.converted_future,
            "activated_future" => self.activated_future,
            "future_sessions" => self.future_sessions,
            "future_category_switches" => self.future_category_switches,
            "future_mean_return_gap_hrs" => self.future_mean_return_gap_hrs,
            "first_seen" => self.first_seen,
            "pred_max_timestamp" => self.pred_max_timestamp,
            _ => return None,
        })
    }

    pub fn get_str(&self, name: &str) -> Option<&str> {
        match name {
            "pred_top_category" => Some(&self.pred_top_category),
            "visitorid" => Some(&self.visitorid),
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
struct SliceAgg {
    n_events: i32,
    n_views: i32,
    n_carts: i32,
    n_txn: i32,
    category_switches: i32,
    sessions: HashSet<i32>,
    categories: HashSet<i32>,
    items: HashSet<i64>,
    after_hours_sum: i32,
    weekend_sum: i32,
    gap_sum: f64,
    gap_count: i32,
    converted: bool,
    activated: bool,
    category_counts: HashMap<i32, i32>,
    max_timestamp: Option<i64>,
}

fn observe_pred(agg: &mut SliceAgg, e: &CompactEvent) {
    agg.n_events += 1;
    match e.event {
        EVENT_VIEW => agg.n_views += 1,
        EVENT_CART => {
            agg.n_carts += 1;
            agg.activated = true;
        }
        EVENT_TXN => {
            agg.n_txn += 1;
            agg.converted = true;
        }
        _ => {}
    }
    agg.category_switches += i32::from(e.handoff);
    agg.sessions.insert(e.session_id);
    agg.categories.insert(e.category_id);
    agg.items.insert(e.itemid);
    agg.after_hours_sum += i32::from(e.after_hours);
    agg.weekend_sum += i32::from(e.weekend);
    if e.response_time_hours > 0.0 {
        agg.gap_sum += e.response_time_hours;
        agg.gap_count += 1;
    }
    *agg.category_counts.entry(e.category_id).or_insert(0) += 1;
    agg.max_timestamp = Some(
        agg.max_timestamp
            .map_or(e.timestamp, |m| m.max(e.timestamp)),
    );
}

fn prediction_end_idx(
    group: &[CompactEvent],
    mode: PredictionWindowType,
    first_n_events: usize,
) -> usize {
    if group.is_empty() {
        return 0;
    }
    match mode {
        PredictionWindowType::FirstNEvents => group.len().min(first_n_events),
        PredictionWindowType::FirstDay => {
            let mut end = 0;
            for (i, e) in group.iter().enumerate() {
                if e.days_since_first <= 1.0 {
                    end = i + 1;
                } else {
                    break;
                }
            }
            end
        }
        PredictionWindowType::FirstSession => {
            let first = group[0].session_id;
            let mut end = 0;
            for (i, e) in group.iter().enumerate() {
                if e.session_id == first {
                    end = i + 1;
                } else {
                    break;
                }
            }
            end
        }
    }
}

fn row_from_visitor(
    visitorid: i64,
    group: &[CompactEvent],
    mode: PredictionWindowType,
    window_days: f64,
    first_n_events: usize,
    min_events: usize,
) -> Option<CohortRow> {
    // group is already timestamp-sorted; take the leading window by days_since_first.
    let mut win_end = 0usize;
    for (i, e) in group.iter().enumerate() {
        if e.days_since_first <= window_days {
            win_end = i + 1;
        } else {
            break;
        }
    }
    let windowed = &group[..win_end];
    let pred_end_idx = prediction_end_idx(windowed, mode, first_n_events);
    let pred_slice = &windowed[..pred_end_idx];
    if pred_slice.len() < min_events {
        return None;
    }

    let mut pred = SliceAgg::default();
    for e in pred_slice {
        observe_pred(&mut pred, e);
    }

    let pred_end_ts = pred_slice
        .iter()
        .map(|e| e.timestamp)
        .max()
        .unwrap_or(windowed[0].timestamp);

    let mut converted_future = 0.0;
    let mut activated_future = 0.0;
    let mut future_switches = 0.0;
    let mut gap_sum = 0.0;
    let mut gap_count = 0i32;
    let mut sessions: HashSet<i32> = HashSet::new();
    let mut outcome_min: Option<f64> = None;

    for e in &windowed[pred_end_idx..] {
        if e.timestamp <= pred_end_ts {
            continue;
        }
        if e.event == EVENT_TXN {
            converted_future = 1.0;
        }
        if e.event == EVENT_CART {
            activated_future = 1.0;
        }
        future_switches += f64::from(e.handoff);
        if e.response_time_hours > 0.0 {
            gap_sum += e.response_time_hours;
            gap_count += 1;
        }
        sessions.insert(e.session_id);
        let ts = e.timestamp as f64;
        outcome_min = Some(outcome_min.map_or(ts, |m| m.min(ts)));
    }

    let n = pred.n_events.max(1) as f64;
    let top_category = pred
        .category_counts
        .iter()
        .max_by(|(ka, ca), (kb, cb)| ca.cmp(cb).then(ka.cmp(kb)))
        .map(|(k, _)| k.to_string())
        .unwrap_or_else(|| "-1".into());

    let mean_gap = if pred.gap_count == 0 {
        0.0
    } else {
        pred.gap_sum / f64::from(pred.gap_count)
    };
    let future_mean_gap = if gap_count == 0 {
        0.0
    } else {
        gap_sum / f64::from(gap_count)
    };

    Some(CohortRow {
        visitorid: visitorid.to_string(),
        first_seen: windowed[0].timestamp as f64,
        pred_max_timestamp: pred.max_timestamp.unwrap_or(0) as f64,
        outcome_min_timestamp: outcome_min,
        pred_n_events: pred.n_events as f64,
        pred_n_views: pred.n_views as f64,
        pred_n_carts: pred.n_carts as f64,
        pred_n_txn: pred.n_txn as f64,
        pred_category_switches: pred.category_switches as f64,
        pred_n_sessions: pred.sessions.len() as f64,
        pred_n_categories: pred.categories.len() as f64,
        pred_n_items: pred.items.len() as f64,
        pred_after_hours_pct: f64::from(pred.after_hours_sum) / n,
        pred_weekend_pct: f64::from(pred.weekend_sum) / n,
        pred_mean_return_gap_hrs: mean_gap,
        pred_converted: if pred.converted { 1.0 } else { 0.0 },
        pred_activated: if pred.activated { 1.0 } else { 0.0 },
        pred_top_category: top_category,
        pred_log_views: 0.0,
        pred_log_items: 0.0,
        pred_log_category_switches: 0.0,
        pred_multi_category: 0.0,
        pred_return_visitor: 0.0,
        converted_future,
        activated_future,
        future_sessions: sessions.len() as f64,
        future_category_switches: future_switches,
        future_mean_return_gap_hrs: future_mean_gap,
    })
}

fn append_cohort_from_shard(
    events: &mut [CompactEvent],
    window_days: f64,
    prediction_mode: PredictionWindowType,
    first_n_events: usize,
    min_events: usize,
    rows: &mut Vec<CohortRow>,
) {
    enrich_shard(events);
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
        if let Some(row) = row_from_visitor(
            visitor,
            &events[i..j],
            prediction_mode,
            window_days,
            first_n_events,
            min_events,
        ) {
            rows.push(row);
        }
        i = j;
    }
}

pub fn verify_no_leakage(cohort: &[CohortRow]) -> HashMap<String, serde_json::Value> {
    let with_outcome: Vec<&CohortRow> = cohort
        .iter()
        .filter(|r| r.outcome_min_timestamp.is_some())
        .collect();
    if with_outcome.is_empty() {
        return HashMap::from([
            ("checked".into(), serde_json::json!(true)),
            ("visitors_with_outcome_events".into(), serde_json::json!(0)),
            ("leakage_violations".into(), serde_json::json!(0)),
        ]);
    }
    let violations = with_outcome
        .iter()
        .filter(|r| r.pred_max_timestamp >= r.outcome_min_timestamp.unwrap_or(f64::INFINITY))
        .count();
    HashMap::from([
        ("checked".into(), serde_json::json!(true)),
        (
            "visitors_with_outcome_events".into(),
            serde_json::json!(with_outcome.len()),
        ),
        ("leakage_violations".into(), serde_json::json!(violations)),
    ])
}

/// Build cohort by streaming the CSV into disk shards, then processing one shard at a time.
pub fn build_cohort_from_config(config: &GlmProductConfig) -> Result<Vec<CohortRow>, CohortError> {
    let store = partition_events_from_config(config)?;
    let window_days = config.windows.outcome_window.days as f64;
    let mode = config.windows.prediction_window.r#type;
    let first_n = config.windows.prediction_window.n_events;
    let min_events = config.min_events;

    let mut rows = Vec::new();
    for shard_i in 0..store.n_shards {
        let mut events = store.load_shard(shard_i)?;
        append_cohort_from_shard(
            &mut events,
            window_days,
            mode,
            first_n,
            min_events,
            &mut rows,
        );
        // shard events dropped here before loading the next
    }
    Ok(rows)
}
