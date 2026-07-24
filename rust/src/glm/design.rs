//! Design matrix construction with winsorization and category dummies.

use crate::cohort::CohortRow;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct DesignMatrix {
    pub column_names: Vec<String>,
    /// n × p matrix (without intercept), row-major as Vec of row vectors
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    pub row_indices: Vec<usize>,
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (pct / 100.0) * (sorted.len() as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = rank - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
}

fn winsorize_upper_column(x: &mut [Vec<f64>], col: usize, pct: f64) {
    let mut sorted: Vec<f64> = x
        .iter()
        .map(|row| row[col])
        .filter(|v| v.is_finite())
        .collect();
    if sorted.is_empty() {
        return;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let upper = percentile(&sorted, pct);
    if upper.is_finite() {
        for row in x.iter_mut() {
            if row[col] > upper {
                row[col] = upper;
            }
        }
    }
}

/// Build X (predictors + category dummies) and y from cohort rows.
///
/// Memory-conscious: no per-row HashMaps; builds dense f64 rows directly.
pub fn build_design_matrix(
    cohort: &[CohortRow],
    outcome: &str,
    predictors: &[String],
    category_col: &str,
    category_top_k: usize,
    winsorize_pct: f64,
    include_category: bool,
    fixed_columns: Option<&[String]>,
) -> DesignMatrix {
    // Pass 1: collect valid row indices, y, categories, and predictor values.
    let mut row_indices = Vec::new();
    let mut y = Vec::new();
    let mut categories: Vec<&str> = Vec::new();
    let mut pred_vals: Vec<Vec<f64>> = Vec::new();

    for (i, row) in cohort.iter().enumerate() {
        let Some(yi) = row.get_f64(outcome) else {
            continue;
        };
        let mut vals = Vec::with_capacity(predictors.len());
        let mut ok = true;
        for p in predictors {
            match row.get_f64(p) {
                Some(v) if v.is_finite() => vals.push(v),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        categories.push(row.get_str(category_col).unwrap_or("-1"));
        row_indices.push(i);
        y.push(yi);
        pred_vals.push(vals);
    }

    let n = pred_vals.len();
    if n == 0 {
        return DesignMatrix {
            column_names: predictors.to_vec(),
            x: vec![],
            y,
            row_indices,
        };
    }

    // Winsorize predictor columns in place.
    for col in 0..predictors.len() {
        winsorize_upper_column(&mut pred_vals, col, winsorize_pct);
    }

    let (column_names, mut x) = if let Some(fixed) = fixed_columns {
        // Align to a previously fitted column set.
        let name_to_pred: HashMap<&str, usize> = predictors
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();

        // Category dummy levels implied by fixed names starting with "cat_".
        let cat_levels: Vec<&str> = fixed
            .iter()
            .filter_map(|c| c.strip_prefix("cat_"))
            .collect();

        let mut collapsed: Vec<&str> = Vec::new();
        if include_category && !cat_levels.is_empty() {
            let known: HashMap<&str, ()> = cat_levels.iter().map(|s| (*s, ())).collect();
            collapsed = categories
                .iter()
                .map(|c| {
                    if known.contains_key(c) {
                        *c
                    } else if known.contains_key("other") || cat_levels.iter().any(|l| *l == "other")
                    {
                        "other"
                    } else {
                        // unmatched → all-zero dummies
                        ""
                    }
                })
                .collect();
        }

        let x = (0..n)
            .map(|r| {
                fixed
                    .iter()
                    .map(|name| {
                        if let Some(&pi) = name_to_pred.get(name.as_str()) {
                            pred_vals[r][pi]
                        } else if let Some(level) = name.strip_prefix("cat_") {
                            if !collapsed.is_empty() && collapsed[r] == level {
                                1.0
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        (fixed.to_vec(), x)
    } else {
        let mut cols = predictors.to_vec();
        let mut x = pred_vals;

        if include_category {
            let mut counts: HashMap<&str, usize> = HashMap::new();
            for c in &categories {
                *counts.entry(*c).or_insert(0) += 1;
            }
            let mut ranked: Vec<(&str, usize)> = counts.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let top: Vec<&str> = ranked
                .into_iter()
                .take(category_top_k)
                .map(|(k, _)| k)
                .collect();

            let collapsed: Vec<&str> = categories
                .iter()
                .map(|c| if top.contains(c) { *c } else { "other" })
                .collect();

            let mut unique: Vec<&str> = collapsed.clone();
            unique.sort();
            unique.dedup();

            if unique.len() > 1 {
                let dummy_levels: Vec<&str> = unique.iter().skip(1).copied().collect();
                for level in &dummy_levels {
                    cols.push(format!("cat_{level}"));
                }
                for (r, c) in collapsed.iter().enumerate() {
                    for level in &dummy_levels {
                        x[r].push(if *c == *level { 1.0 } else { 0.0 });
                    }
                }
            }
        }
        (cols, x)
    };

    // Silence unused if empty path
    let _ = &mut x;

    DesignMatrix {
        column_names,
        x,
        y,
        row_indices,
    }
}

pub fn quantile(values: &[f64], pct: f64) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    percentile(&sorted, pct)
}
