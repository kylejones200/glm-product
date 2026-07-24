//! Shared evaluation metrics.

use crate::glm::families::Family;
use std::collections::HashMap;

pub fn mean_deviance(y: &[f64], mu: &[f64], family: Family) -> f64 {
    if y.is_empty() {
        return f64::NAN;
    }
    family.deviance(y, mu) / y.len() as f64
}

pub fn decile_table(y: &[f64], mu: &[f64], n_bins: usize) -> Vec<HashMap<String, f64>> {
    if y.is_empty() {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|&a, &b| mu[a].partial_cmp(&mu[b]).unwrap_or(std::cmp::Ordering::Equal));
    let bin_size = (y.len() as f64 / n_bins as f64).ceil() as usize;
    let mut rows = Vec::new();
    for (i, chunk) in order.chunks(bin_size.max(1)).enumerate() {
        if chunk.is_empty() {
            continue;
        }
        let n = chunk.len() as f64;
        let pred: f64 = chunk.iter().map(|&j| mu[j]).sum::<f64>() / n;
        let actual: f64 = chunk.iter().map(|&j| y[j]).sum::<f64>() / n;
        rows.push(HashMap::from([
            ("decile".into(), (i + 1) as f64),
            ("n".into(), n),
            ("predicted_mean".into(), pred),
            ("actual_mean".into(), actual),
        ]));
    }
    rows
}

pub fn lift_at_k(y: &[f64], scores: &[f64], k: f64) -> f64 {
    if y.is_empty() || y.iter().sum::<f64>() == 0.0 {
        return 0.0;
    }
    let n_top = ((y.len() as f64) * k).floor().max(1.0) as usize;
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    let top_mean: f64 = order[..n_top.min(y.len())].iter().map(|&i| y[i]).sum::<f64>()
        / n_top.min(y.len()) as f64;
    let base = y.iter().sum::<f64>() / y.len() as f64;
    if base > 0.0 {
        top_mean / base
    } else {
        0.0
    }
}

pub fn top_decile_capture_rate(y: &[f64], scores: &[f64]) -> f64 {
    let total: f64 = y.iter().sum();
    if y.is_empty() || total == 0.0 {
        return 0.0;
    }
    let n_top = ((y.len() as f64) * 0.10).floor().max(1.0) as usize;
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    order[..n_top.min(y.len())].iter().map(|&i| y[i]).sum::<f64>() / total
}

fn roc_auc(y: &[f64], scores: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, f64)> = y.iter().copied().zip(scores.iter().copied()).collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let pos = y.iter().filter(|v| **v > 0.5).count() as f64;
    let neg = y.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return f64::NAN;
    }
    let mut tp = 0.0;
    let mut fp = 0.0;
    let mut prev_score = f64::NAN;
    let mut auc = 0.0;
    let mut prev_tp = 0.0;
    let mut prev_fp = 0.0;
    for (label, score) in &pairs {
        if *score != prev_score {
            auc += (fp - prev_fp) * (tp + prev_tp) / 2.0;
            prev_tp = tp;
            prev_fp = fp;
            prev_score = *score;
        }
        if *label > 0.5 {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
    }
    auc += (fp - prev_fp) * (tp + prev_tp) / 2.0;
    auc / (pos * neg)
}

fn average_precision(y: &[f64], scores: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, f64)> = y.iter().copied().zip(scores.iter().copied()).collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let total_pos: f64 = y.iter().filter(|v| **v > 0.5).count() as f64;
    if total_pos == 0.0 {
        return f64::NAN;
    }
    let mut tp = 0.0;
    let mut ap = 0.0;
    for (i, (label, _)) in pairs.iter().enumerate() {
        if *label > 0.5 {
            tp += 1.0;
            ap += tp / (i as f64 + 1.0);
        }
    }
    ap / total_pos
}

pub fn evaluate_binary(y: &[f64], prob: &[f64]) -> HashMap<String, f64> {
    let unique: std::collections::HashSet<i32> =
        y.iter().map(|v| if *v > 0.5 { 1 } else { 0 }).collect();
    if unique.len() < 2 {
        return HashMap::from([
            ("auc".into(), f64::NAN),
            ("pr_auc".into(), f64::NAN),
            ("log_loss".into(), f64::NAN),
            ("brier".into(), f64::NAN),
        ]);
    }
    let clipped: Vec<f64> = prob.iter().map(|p| p.clamp(1e-9, 1.0 - 1e-9)).collect();
    let log_loss: f64 = y
        .iter()
        .zip(clipped.iter())
        .map(|(yi, p)| -(yi * p.ln() + (1.0 - yi) * (1.0 - p).ln()))
        .sum::<f64>()
        / y.len() as f64;
    let brier: f64 = y
        .iter()
        .zip(clipped.iter())
        .map(|(yi, p)| (yi - p).powi(2))
        .sum::<f64>()
        / y.len() as f64;
    HashMap::from([
        ("auc".into(), roc_auc(y, &clipped)),
        ("pr_auc".into(), average_precision(y, &clipped)),
        ("log_loss".into(), log_loss),
        ("brier".into(), brier),
    ])
}

pub fn evaluate_regression(y: &[f64], mu: &[f64]) -> HashMap<String, f64> {
    let n = y.len() as f64;
    if n == 0.0 {
        return HashMap::from([("mae".into(), f64::NAN), ("rmse".into(), f64::NAN)]);
    }
    let mae = y
        .iter()
        .zip(mu.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / n;
    let mse = y
        .iter()
        .zip(mu.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / n;
    HashMap::from([("mae".into(), mae), ("rmse".into(), mse.sqrt())])
}
