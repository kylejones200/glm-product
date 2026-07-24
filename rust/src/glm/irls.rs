//! Iteratively reweighted least squares solver for GLMs.
//!
//! Uses a diagonal weight vector — never materializes an n×n matrix.

use super::families::Family;
use nalgebra::{DMatrix, DVector};
use statrs::distribution::{ContinuousCDF, Normal};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GlmError {
    #[error("IRLS failed to converge after {0} iterations")]
    NoConvergence(usize),
    #[error("singular design matrix")]
    Singular,
    #[error("{0}")]
    Message(String),
}

#[derive(Debug, Clone)]
pub struct FitResult {
    pub coefficients: Vec<f64>,
    pub coef_names: Vec<String>,
    pub std_errors: Vec<f64>,
    pub z_values: Vec<f64>,
    pub p_values: Vec<f64>,
    pub fitted: Vec<f64>,
    pub deviance: f64,
    pub null_deviance: f64,
    pub aic: f64,
    pub bic: f64,
    pub loglike: f64,
    pub df_resid: f64,
    pub pearson_chi2: f64,
    pub family_name: String,
}

fn eta_from_mu(family: Family, mu: f64) -> f64 {
    match family {
        Family::Binomial => {
            let m = mu.clamp(1e-9, 1.0 - 1e-9);
            (m / (1.0 - m)).ln()
        }
        _ => mu.max(1e-12).ln(),
    }
}

/// Accumulate X'WX (p×p) and X'Wz (p) with diagonal weights.
fn accumulate_normal_equations(
    design: &DMatrix<f64>,
    w: &[f64],
    z: &[f64],
    p: usize,
) -> (DMatrix<f64>, DVector<f64>) {
    let n = w.len();
    let mut xtwx = DMatrix::<f64>::zeros(p, p);
    let mut xtwz = DVector::<f64>::zeros(p);
    for i in 0..n {
        let wi = w[i];
        if wi == 0.0 || !wi.is_finite() {
            continue;
        }
        let zi = z[i];
        for a in 0..p {
            let xia = design[(i, a)];
            xtwz[a] += wi * xia * zi;
            for b in a..p {
                let v = wi * xia * design[(i, b)];
                xtwx[(a, b)] += v;
                if a != b {
                    xtwx[(b, a)] += v;
                }
            }
        }
    }
    (xtwx, xtwz)
}

fn solve_xtwx(xtwx: &DMatrix<f64>, xtwz: &DVector<f64>, p: usize) -> Result<DVector<f64>, GlmError> {
    xtwx
        .clone()
        .lu()
        .solve(xtwz)
        .or_else(|| {
            let mut xtwx_r = xtwx.clone();
            for i in 0..p {
                xtwx_r[(i, i)] += 1e-6;
            }
            xtwx_r.lu().solve(xtwz)
        })
        .ok_or(GlmError::Singular)
}

/// Fit GLM: y ~ X with intercept via IRLS.
/// `x` is n×p without intercept; intercept is added internally as `const`.
pub fn fit_glm(
    y: &[f64],
    x: &[Vec<f64>],
    column_names: &[String],
    family: Family,
    maxiter: usize,
) -> Result<FitResult, GlmError> {
    let n = y.len();
    if n == 0 {
        return Err(GlmError::Message("empty sample".into()));
    }
    let p = column_names.len() + 1; // + intercept
    let mut design = DMatrix::<f64>::zeros(n, p);
    for i in 0..n {
        design[(i, 0)] = 1.0;
        for j in 0..column_names.len() {
            design[(i, j + 1)] = x[i].get(j).copied().unwrap_or(0.0);
        }
    }

    // Initialize μ
    let mut mu = match family {
        Family::Binomial => y
            .iter()
            .map(|yi| (yi * 0.95 + 0.025).clamp(1e-4, 1.0 - 1e-4))
            .collect::<Vec<_>>(),
        Family::Gamma => y.iter().map(|yi| yi.max(1e-6)).collect::<Vec<_>>(),
        _ => y.iter().map(|yi| (yi + 0.1).max(1e-6)).collect::<Vec<_>>(),
    };

    let mut beta = DVector::zeros(p);
    let mut converged = false;
    let mut w = vec![0.0; n];
    let mut z = vec![0.0; n];

    for _iter in 0..maxiter {
        for i in 0..n {
            let mui = mu[i].max(1e-12);
            let eta_i = eta_from_mu(family, mui);
            let dmu = family.dmu_deta(mui);
            w[i] = family.weight(mui);
            z[i] = eta_i + (y[i] - mui) / dmu.max(1e-12);
        }

        let (xtwx, xtwz) = accumulate_normal_equations(&design, &w, &z, p);
        let beta_new = solve_xtwx(&xtwx, &xtwz, p)?;

        let delta = (&beta_new - &beta).norm();
        beta = beta_new;

        for i in 0..n {
            let mut eta = 0.0;
            for j in 0..p {
                eta += design[(i, j)] * beta[j];
            }
            mu[i] = family.mu_from_eta(eta);
        }

        if delta < 1e-8 {
            converged = true;
            break;
        }
    }

    if !converged && maxiter < 5 {
        return Err(GlmError::NoConvergence(maxiter));
    }

    // Final weights for covariance
    for i in 0..n {
        w[i] = family.weight(mu[i]);
        z[i] = 0.0; // unused
    }
    let (xtwx, _) = accumulate_normal_equations(&design, &w, &z, p);
    let cov = xtwx
        .clone()
        .try_inverse()
        .or_else(|| {
            let mut r = xtwx;
            for i in 0..p {
                r[(i, i)] += 1e-8;
            }
            r.try_inverse()
        })
        .ok_or(GlmError::Singular)?;

    let mut coef_names = vec!["const".to_string()];
    coef_names.extend(column_names.iter().cloned());

    let std_errors: Vec<f64> = (0..p).map(|j| cov[(j, j)].max(0.0).sqrt()).collect();
    let coefficients: Vec<f64> = beta.iter().copied().collect();
    let z_values: Vec<f64> = coefficients
        .iter()
        .zip(std_errors.iter())
        .map(|(c, s)| if *s > 0.0 { c / s } else { 0.0 })
        .collect();

    let normal = Normal::new(0.0, 1.0).unwrap();
    let p_values: Vec<f64> = z_values
        .iter()
        .map(|z| 2.0 * (1.0 - normal.cdf(z.abs())))
        .collect();

    let deviance = family.deviance(y, &mu);
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let null_mu: Vec<f64> = vec![
        match family {
            Family::Binomial => y_mean.clamp(1e-9, 1.0 - 1e-9),
            _ => y_mean.max(1e-12),
        };
        n
    ];
    let null_deviance = family.deviance(y, &null_mu);
    let loglike = family.loglike(y, &mu);
    let k = p as f64;
    let aic = -2.0 * loglike + 2.0 * k;
    let bic = -2.0 * loglike + k * (n as f64).ln();
    let df_resid = (n as f64 - k).max(1.0);
    let pearson_chi2: f64 = y
        .iter()
        .zip(mu.iter())
        .map(|(yi, mi)| {
            let v = family.variance(*mi).max(1e-12);
            (yi - mi).powi(2) / v
        })
        .sum();

    Ok(FitResult {
        coefficients,
        coef_names,
        std_errors,
        z_values,
        p_values,
        fitted: mu,
        deviance,
        null_deviance,
        aic,
        bic,
        loglike,
        df_resid,
        pearson_chi2,
        family_name: family.name().into(),
    })
}

/// Predict means for new design rows (without intercept column).
pub fn predict(result: &FitResult, x: &[Vec<f64>], family: Family) -> Vec<f64> {
    x.iter()
        .map(|row| {
            let mut eta = result.coefficients[0]; // intercept
            for (j, v) in row.iter().enumerate() {
                if j + 1 < result.coefficients.len() {
                    eta += result.coefficients[j + 1] * v;
                }
            }
            family.mu_from_eta(eta)
        })
        .collect()
}
