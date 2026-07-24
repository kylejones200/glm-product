//! Fast per-visitor cohort builder for leakage-safe product telemetry.
//!
//! Mirrors `glm_product.dataset._build_cohort_from_events` for the three
//! prediction-window modes used by the Python pipeline.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;

const MS_PER_DAY: f64 = 86_400_000.0;
const MS_PER_HOUR: f64 = 3_600_000.0;
const SESSION_GAP_MS: i64 = 30 * 60 * 1000;

const EVENT_VIEW: u8 = 0;
const EVENT_CART: u8 = 1;
const EVENT_TXN: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PredictionMode {
    FirstNEvents,
    FirstDay,
    FirstSession,
}

impl PredictionMode {
    fn parse(raw: &str) -> PyResult<Self> {
        match raw {
            "first_n_events" => Ok(Self::FirstNEvents),
            "first_day" => Ok(Self::FirstDay),
            "first_session" => Ok(Self::FirstSession),
            other => Err(PyValueError::new_err(format!(
                "Unknown prediction window mode {other:?}"
            ))),
        }
    }
}

#[derive(Default)]
struct PredAgg {
    n_events: i64,
    n_views: i64,
    n_carts: i64,
    n_txn: i64,
    category_switches: i64,
    after_hours_sum: i64,
    weekend_sum: i64,
    gap_sum: f64,
    gap_count: i64,
    converted: i64,
    activated: i64,
    max_timestamp: i64,
    has_max_ts: bool,
    items: FxHashSet<i64>,
    categories: FxHashSet<u32>,
    sessions: FxHashSet<i32>,
    category_counts: FxHashMap<u32, usize>,
}

impl PredAgg {
    fn observe(
        &mut self,
        event_code: u8,
        itemid: i64,
        category_code: u32,
        session_id: i32,
        handoff: u8,
        response_time_hours: f64,
        after_hours: u8,
        weekend: u8,
        timestamp: i64,
    ) {
        self.n_events += 1;
        if event_code == EVENT_VIEW {
            self.n_views += 1;
        } else if event_code == EVENT_CART {
            self.n_carts += 1;
            self.activated = 1;
        } else if event_code == EVENT_TXN {
            self.n_txn += 1;
            self.converted = 1;
        }
        self.category_switches += i64::from(handoff);
        self.after_hours_sum += i64::from(after_hours);
        self.weekend_sum += i64::from(weekend);
        if response_time_hours > 0.0 {
            self.gap_sum += response_time_hours;
            self.gap_count += 1;
        }
        if !self.has_max_ts || timestamp > self.max_timestamp {
            self.max_timestamp = timestamp;
            self.has_max_ts = true;
        }
        self.items.insert(itemid);
        self.categories.insert(category_code);
        self.sessions.insert(session_id);
        *self.category_counts.entry(category_code).or_insert(0) += 1;
    }

    fn top_category_code(&self) -> u32 {
        if self.category_counts.is_empty() {
            return 0;
        }
        // Match pandas Series.mode(): among max-frequency categories, pick the
        // lexicographically smallest label (handled via code->label mapping in Python).
        // Here we break ties by smallest category_code, which matches sorted string
        // order only if codes are assigned in sorted label order — Python assigns
        // codes in first-seen order. To match pandas mode exactly, Python pre-sorts
        // unique labels and codes are stable sorted indices.
        let mut best_code = 0u32;
        let mut best_count = 0usize;
        let mut first = true;
        for (&code, &count) in &self.category_counts {
            if first || count > best_count || (count == best_count && code < best_code) {
                best_code = code;
                best_count = count;
                first = false;
            }
        }
        best_code
    }
}

#[derive(Default)]
struct OutcomeAgg {
    converted: i64,
    activated: i64,
    switches: i64,
    gap_sum: f64,
    gap_count: i64,
    sessions: FxHashSet<i32>,
    min_timestamp: i64,
    has_min_ts: bool,
}

impl OutcomeAgg {
    fn observe(
        &mut self,
        event_code: u8,
        session_id: i32,
        handoff: u8,
        response_time_hours: f64,
        timestamp: i64,
    ) {
        if event_code == EVENT_TXN {
            self.converted = 1;
        }
        if event_code == EVENT_CART {
            self.activated = 1;
        }
        self.switches += i64::from(handoff);
        if response_time_hours > 0.0 {
            self.gap_sum += response_time_hours;
            self.gap_count += 1;
        }
        self.sessions.insert(session_id);
        if !self.has_min_ts || timestamp < self.min_timestamp {
            self.min_timestamp = timestamp;
            self.has_min_ts = true;
        }
    }
}

struct EventArrays<'a> {
    visitorid: &'a [i64],
    timestamp: &'a [i64],
    event_code: &'a [u8],
    itemid: &'a [i64],
    category_code: &'a [u32],
    session_id: &'a [i32],
    handoff: &'a [u8],
    response_time_hours: &'a [f64],
    after_hours: &'a [u8],
    weekend: &'a [u8],
}

impl EventArrays<'_> {
    fn len(&self) -> usize {
        self.visitorid.len()
    }
}

fn argsort_visitor_ts(visitorid: &[i64], timestamp: &[i64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..visitorid.len()).collect();
    idx.sort_by(|&a, &b| match visitorid[a].cmp(&visitorid[b]) {
        Ordering::Equal => timestamp[a].cmp(&timestamp[b]),
        other => other,
    });
    idx
}

fn visitor_ranges(sorted_visitor: &[i64], order: &[usize]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    if order.is_empty() {
        return ranges;
    }
    let mut start = 0usize;
    let mut current = sorted_visitor[order[0]];
    for i in 1..order.len() {
        let v = sorted_visitor[order[i]];
        if v != current {
            ranges.push((start, i));
            start = i;
            current = v;
        }
    }
    ranges.push((start, order.len()));
    ranges
}

fn prediction_end(
    mode: PredictionMode,
    first_n_events: usize,
    window_days: f64,
    events: &EventArrays<'_>,
    order: &[usize],
    lo: usize,
    hi: usize,
    first_ts: i64,
) -> (usize, usize, i64) {
    // Returns (pred_lo, pred_hi_exclusive within [lo,hi), pred_end_ts)
    // Pred slice is a contiguous prefix of the visitor's windowed events for all
    // supported modes when events are timestamp-sorted.
    let mut pred_count = 0usize;
    let mut pred_end_ts = first_ts;
    let mut last_pred_pos = lo;

    let first_session = if lo < hi {
        events.session_id[order[lo]]
    } else {
        0
    };

    for pos in lo..hi {
        let i = order[pos];
        let ts = events.timestamp[i];
        let days = (ts - first_ts) as f64 / MS_PER_DAY;
        if days > window_days {
            break;
        }

        let in_pred = match mode {
            PredictionMode::FirstNEvents => pred_count < first_n_events,
            PredictionMode::FirstDay => days <= 1.0,
            PredictionMode::FirstSession => events.session_id[i] == first_session,
        };
        if in_pred {
            pred_count += 1;
            pred_end_ts = ts;
            last_pred_pos = pos + 1;
        } else if mode == PredictionMode::FirstNEvents && pred_count >= first_n_events {
            // still within window; prediction closed
            break;
        } else if matches!(mode, PredictionMode::FirstDay | PredictionMode::FirstSession) && !in_pred
        {
            // prediction window closed once condition fails for sorted streams
            break;
        }
    }

    (lo, last_pred_pos, pred_end_ts)
}

fn build_cohort_inner(
    events: &EventArrays<'_>,
    mode: PredictionMode,
    window_days: f64,
    first_n_events: usize,
    min_events: i64,
) -> PyResult<CohortColumns> {
    let n = events.len();
    if n == 0 {
        return Ok(CohortColumns::empty());
    }
    for (name, len) in [
        ("timestamp", events.timestamp.len()),
        ("event_code", events.event_code.len()),
        ("itemid", events.itemid.len()),
        ("category_code", events.category_code.len()),
        ("session_id", events.session_id.len()),
        ("handoff", events.handoff.len()),
        ("response_time_hours", events.response_time_hours.len()),
        ("after_hours", events.after_hours.len()),
        ("weekend", events.weekend.len()),
    ] {
        if len != n {
            return Err(PyValueError::new_err(format!(
                "Array length mismatch for {name}: {len} vs {n}"
            )));
        }
    }

    let order = argsort_visitor_ts(events.visitorid, events.timestamp);
    let ranges = visitor_ranges(events.visitorid, &order);

    let mut out = CohortColumns::with_capacity(ranges.len());

    for (lo, hi) in ranges {
        let first_idx = order[lo];
        let visitor = events.visitorid[first_idx];
        let first_ts = events.timestamp[first_idx];

        // Find last position still inside outcome window days.
        let mut win_hi = lo;
        for pos in lo..hi {
            let ts = events.timestamp[order[pos]];
            let days = (ts - first_ts) as f64 / MS_PER_DAY;
            if days <= window_days {
                win_hi = pos + 1;
            } else {
                break;
            }
        }
        if win_hi == lo {
            continue;
        }

        let (_pred_lo, pred_hi, pred_end_ts) = prediction_end(
            mode,
            first_n_events,
            window_days,
            events,
            &order,
            lo,
            win_hi,
            first_ts,
        );

        let mut pred = PredAgg::default();
        for pos in lo..pred_hi {
            let i = order[pos];
            pred.observe(
                events.event_code[i],
                events.itemid[i],
                events.category_code[i],
                events.session_id[i],
                events.handoff[i],
                events.response_time_hours[i],
                events.after_hours[i],
                events.weekend[i],
                events.timestamp[i],
            );
        }
        if pred.n_events < min_events {
            continue;
        }

        let mut outcome = OutcomeAgg::default();
        for pos in pred_hi..win_hi {
            let i = order[pos];
            let ts = events.timestamp[i];
            if ts <= pred_end_ts {
                continue;
            }
            outcome.observe(
                events.event_code[i],
                events.session_id[i],
                events.handoff[i],
                events.response_time_hours[i],
                ts,
            );
        }

        out.push(visitor, first_ts, &pred, &outcome);
    }

    Ok(out)
}

struct CohortColumns {
    visitorid: Vec<i64>,
    first_seen: Vec<i64>,
    pred_max_timestamp: Vec<f64>,
    outcome_min_timestamp: Vec<f64>,
    pred_n_events: Vec<i64>,
    pred_n_views: Vec<i64>,
    pred_n_carts: Vec<i64>,
    pred_n_txn: Vec<i64>,
    pred_category_switches: Vec<i64>,
    pred_n_sessions: Vec<i64>,
    pred_n_categories: Vec<i64>,
    pred_n_items: Vec<i64>,
    pred_after_hours_pct: Vec<f64>,
    pred_weekend_pct: Vec<f64>,
    pred_mean_return_gap_hrs: Vec<f64>,
    pred_converted: Vec<i64>,
    pred_activated: Vec<i64>,
    pred_top_category_code: Vec<u32>,
    converted_future: Vec<i64>,
    activated_future: Vec<i64>,
    future_sessions: Vec<i64>,
    future_category_switches: Vec<i64>,
    future_mean_return_gap_hrs: Vec<f64>,
}

impl CohortColumns {
    fn empty() -> Self {
        Self::with_capacity(0)
    }

    fn with_capacity(cap: usize) -> Self {
        Self {
            visitorid: Vec::with_capacity(cap),
            first_seen: Vec::with_capacity(cap),
            pred_max_timestamp: Vec::with_capacity(cap),
            outcome_min_timestamp: Vec::with_capacity(cap),
            pred_n_events: Vec::with_capacity(cap),
            pred_n_views: Vec::with_capacity(cap),
            pred_n_carts: Vec::with_capacity(cap),
            pred_n_txn: Vec::with_capacity(cap),
            pred_category_switches: Vec::with_capacity(cap),
            pred_n_sessions: Vec::with_capacity(cap),
            pred_n_categories: Vec::with_capacity(cap),
            pred_n_items: Vec::with_capacity(cap),
            pred_after_hours_pct: Vec::with_capacity(cap),
            pred_weekend_pct: Vec::with_capacity(cap),
            pred_mean_return_gap_hrs: Vec::with_capacity(cap),
            pred_converted: Vec::with_capacity(cap),
            pred_activated: Vec::with_capacity(cap),
            pred_top_category_code: Vec::with_capacity(cap),
            converted_future: Vec::with_capacity(cap),
            activated_future: Vec::with_capacity(cap),
            future_sessions: Vec::with_capacity(cap),
            future_category_switches: Vec::with_capacity(cap),
            future_mean_return_gap_hrs: Vec::with_capacity(cap),
        }
    }

    fn push(&mut self, visitor: i64, first_ts: i64, pred: &PredAgg, outcome: &OutcomeAgg) {
        self.visitorid.push(visitor);
        self.first_seen.push(first_ts);
        if pred.has_max_ts {
            self.pred_max_timestamp.push(pred.max_timestamp as f64);
        } else {
            self.pred_max_timestamp.push(f64::NAN);
        }
        if outcome.has_min_ts {
            self.outcome_min_timestamp.push(outcome.min_timestamp as f64);
        } else {
            self.outcome_min_timestamp.push(f64::NAN);
        }
        self.pred_n_events.push(pred.n_events);
        self.pred_n_views.push(pred.n_views);
        self.pred_n_carts.push(pred.n_carts);
        self.pred_n_txn.push(pred.n_txn);
        self.pred_category_switches.push(pred.category_switches);
        self.pred_n_sessions.push(pred.sessions.len() as i64);
        self.pred_n_categories.push(pred.categories.len() as i64);
        self.pred_n_items.push(pred.items.len() as i64);
        let n = pred.n_events.max(1) as f64;
        self.pred_after_hours_pct
            .push(if pred.n_events == 0 {
                0.0
            } else {
                pred.after_hours_sum as f64 / n
            });
        self.pred_weekend_pct.push(if pred.n_events == 0 {
            0.0
        } else {
            pred.weekend_sum as f64 / n
        });
        self.pred_mean_return_gap_hrs.push(if pred.gap_count == 0 {
            0.0
        } else {
            pred.gap_sum / pred.gap_count as f64
        });
        self.pred_converted.push(pred.converted);
        self.pred_activated.push(pred.activated);
        self.pred_top_category_code.push(pred.top_category_code());
        self.converted_future.push(outcome.converted);
        self.activated_future.push(outcome.activated);
        self.future_sessions.push(outcome.sessions.len() as i64);
        self.future_category_switches.push(outcome.switches);
        self.future_mean_return_gap_hrs
            .push(if outcome.gap_count == 0 {
                0.0
            } else {
                outcome.gap_sum / outcome.gap_count as f64
            });
    }

    fn into_pydict(self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("visitorid", self.visitorid.into_pyarray_bound(py))?;
        dict.set_item("first_seen", self.first_seen.into_pyarray_bound(py))?;
        dict.set_item(
            "pred_max_timestamp",
            self.pred_max_timestamp.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "outcome_min_timestamp",
            self.outcome_min_timestamp.into_pyarray_bound(py),
        )?;
        dict.set_item("pred_n_events", self.pred_n_events.into_pyarray_bound(py))?;
        dict.set_item("pred_n_views", self.pred_n_views.into_pyarray_bound(py))?;
        dict.set_item("pred_n_carts", self.pred_n_carts.into_pyarray_bound(py))?;
        dict.set_item("pred_n_txn", self.pred_n_txn.into_pyarray_bound(py))?;
        dict.set_item(
            "pred_category_switches",
            self.pred_category_switches.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_n_sessions",
            self.pred_n_sessions.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_n_categories",
            self.pred_n_categories.into_pyarray_bound(py),
        )?;
        dict.set_item("pred_n_items", self.pred_n_items.into_pyarray_bound(py))?;
        dict.set_item(
            "pred_after_hours_pct",
            self.pred_after_hours_pct.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_weekend_pct",
            self.pred_weekend_pct.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_mean_return_gap_hrs",
            self.pred_mean_return_gap_hrs.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_converted",
            self.pred_converted.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_activated",
            self.pred_activated.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "pred_top_category_code",
            self.pred_top_category_code.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "converted_future",
            self.converted_future.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "activated_future",
            self.activated_future.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "future_sessions",
            self.future_sessions.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "future_category_switches",
            self.future_category_switches.into_pyarray_bound(py),
        )?;
        dict.set_item(
            "future_mean_return_gap_hrs",
            self.future_mean_return_gap_hrs.into_pyarray_bound(py),
        )?;
        Ok(dict.unbind())
    }
}

/// Assign session ids (1-based cumsum per visitor) using a 30-minute gap.
#[pyfunction]
fn assign_sessions<'py>(
    py: Python<'py>,
    visitorid: PyReadonlyArray1<'py, i64>,
    timestamp: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let visitorid = visitorid.as_slice()?;
    let timestamp = timestamp.as_slice()?;
    if visitorid.len() != timestamp.len() {
        return Err(PyValueError::new_err("visitorid/timestamp length mismatch"));
    }
    let order = argsort_visitor_ts(visitorid, timestamp);
    let mut session_id = vec![0i32; visitorid.len()];
    if order.is_empty() {
        return Ok(session_id.into_pyarray_bound(py));
    }

    let mut current_visitor = visitorid[order[0]];
    let mut current_session = 1i32;
    let mut prev_ts = timestamp[order[0]];
    session_id[order[0]] = current_session;

    for &idx in order.iter().skip(1) {
        let v = visitorid[idx];
        let ts = timestamp[idx];
        if v != current_visitor {
            current_session = 1;
        } else if ts - prev_ts > SESSION_GAP_MS {
            current_session += 1;
        }
        session_id[idx] = current_session;
        prev_ts = ts;
        current_visitor = v;
    }
    Ok(session_id.into_pyarray_bound(py))
}

/// Build leakage-safe predictive cohort columns from columnar event arrays.
#[pyfunction]
#[pyo3(signature = (
    visitorid,
    timestamp,
    event_code,
    itemid,
    category_code,
    session_id,
    handoff,
    response_time_hours,
    after_hours,
    weekend,
    *,
    prediction_mode,
    window_days,
    first_n_events = 5,
    min_events = 1,
))]
fn build_cohort<'py>(
    py: Python<'py>,
    visitorid: PyReadonlyArray1<'py, i64>,
    timestamp: PyReadonlyArray1<'py, i64>,
    event_code: PyReadonlyArray1<'py, u8>,
    itemid: PyReadonlyArray1<'py, i64>,
    category_code: PyReadonlyArray1<'py, u32>,
    session_id: PyReadonlyArray1<'py, i32>,
    handoff: PyReadonlyArray1<'py, u8>,
    response_time_hours: PyReadonlyArray1<'py, f64>,
    after_hours: PyReadonlyArray1<'py, u8>,
    weekend: PyReadonlyArray1<'py, u8>,
    prediction_mode: &str,
    window_days: f64,
    first_n_events: usize,
    min_events: i64,
) -> PyResult<Py<PyDict>> {
    let mode = PredictionMode::parse(prediction_mode)?;
    let events = EventArrays {
        visitorid: visitorid.as_slice()?,
        timestamp: timestamp.as_slice()?,
        event_code: event_code.as_slice()?,
        itemid: itemid.as_slice()?,
        category_code: category_code.as_slice()?,
        session_id: session_id.as_slice()?,
        handoff: handoff.as_slice()?,
        response_time_hours: response_time_hours.as_slice()?,
        after_hours: after_hours.as_slice()?,
        weekend: weekend.as_slice()?,
    };
    let cols = build_cohort_inner(&events, mode, window_days, first_n_events, min_events)?;
    cols.into_pydict(py)
}

/// Encode Retailrocket event labels to compact codes.
#[pyfunction]
fn encode_events<'py>(
    py: Python<'py>,
    events: Vec<String>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let mut out = Vec::with_capacity(events.len());
    for e in events {
        out.push(match e.as_str() {
            "view" => EVENT_VIEW,
            "addtocart" => EVENT_CART,
            "transaction" => EVENT_TXN,
            _ => 255,
        });
    }
    Ok(out.into_pyarray_bound(py))
}

/// Derive handoff / response-time / after-hours / weekend flags in one pass.
#[pyfunction]
fn enrich_flags<'py>(
    py: Python<'py>,
    visitorid: PyReadonlyArray1<'py, i64>,
    timestamp: PyReadonlyArray1<'py, i64>,
    category_code: PyReadonlyArray1<'py, u32>,
) -> PyResult<(
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let visitorid = visitorid.as_slice()?;
    let timestamp = timestamp.as_slice()?;
    let category_code = category_code.as_slice()?;
    let n = visitorid.len();
    if timestamp.len() != n || category_code.len() != n {
        return Err(PyValueError::new_err("enrich_flags length mismatch"));
    }

    let order = argsort_visitor_ts(visitorid, timestamp);
    let mut handoff = vec![0u8; n];
    let mut response_time_hours = vec![0.0f64; n];
    let mut after_hours = vec![0u8; n];
    let mut weekend = vec![0u8; n];
    let mut session_id = vec![0i32; n];

    if order.is_empty() {
        return Ok((
            handoff.into_pyarray_bound(py),
            response_time_hours.into_pyarray_bound(py),
            after_hours.into_pyarray_bound(py),
            weekend.into_pyarray_bound(py),
            session_id.into_pyarray_bound(py),
        ));
    }

    let mut current_visitor = visitorid[order[0]];
    let mut prev_ts = timestamp[order[0]];
    let mut prev_cat = category_code[order[0]];
    let mut current_session = 1i32;
    session_id[order[0]] = current_session;

    // UTC hour / weekday from unix ms.
    {
        let i = order[0];
        let secs = timestamp[i].div_euclid(1000);
        let days = secs.div_euclid(86_400);
        // 1970-01-01 was Thursday (weekday 3 if Mon=0).
        let weekday = ((days + 3).rem_euclid(7)) as i64;
        let hour = (secs.rem_euclid(86_400) / 3600) as i64;
        after_hours[i] = u8::from(hour < 9 || hour >= 18);
        weekend[i] = u8::from(weekday >= 5);
    }

    for &idx in order.iter().skip(1) {
        let v = visitorid[idx];
        let ts = timestamp[idx];
        let cat = category_code[idx];

        if v != current_visitor {
            current_visitor = v;
            current_session = 1;
            response_time_hours[idx] = 0.0;
            handoff[idx] = 0;
        } else {
            let gap = ts - prev_ts;
            if gap > SESSION_GAP_MS {
                current_session += 1;
            }
            let hours = (gap as f64 / MS_PER_HOUR).max(0.0);
            response_time_hours[idx] = hours;
            handoff[idx] = u8::from(cat != prev_cat);
        }
        session_id[idx] = current_session;

        let secs = ts.div_euclid(1000);
        let days = secs.div_euclid(86_400);
        let weekday = ((days + 3).rem_euclid(7)) as i64;
        let hour = (secs.rem_euclid(86_400) / 3600) as i64;
        after_hours[idx] = u8::from(hour < 9 || hour >= 18);
        weekend[idx] = u8::from(weekday >= 5);

        prev_ts = ts;
        prev_cat = cat;
    }

    Ok((
        handoff.into_pyarray_bound(py),
        response_time_hours.into_pyarray_bound(py),
        after_hours.into_pyarray_bound(py),
        weekend.into_pyarray_bound(py),
        session_id.into_pyarray_bound(py),
    ))
}

#[pymodule]
fn glm_product_cohort(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_cohort, m)?)?;
    m.add_function(wrap_pyfunction!(assign_sessions, m)?)?;
    m.add_function(wrap_pyfunction!(encode_events, m)?)?;
    m.add_function(wrap_pyfunction!(enrich_flags, m)?)?;
    m.add("__version__", "0.1.0")?;
    Ok(())
}
