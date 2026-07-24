//! GLM exponential family definitions for IRLS.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Binomial,
    Poisson,
    NegativeBinomial { alpha: i32 }, // NB2 via parameterization using alpha=1 matching statsmodels default NB
    Gamma,
}

impl Family {
    /// Mean from linear predictor η.
    pub fn mu_from_eta(self, eta: f64) -> f64 {
        match self {
            Family::Binomial => {
                // logistic: 1/(1+exp(-η)), clipped
                let e = eta.clamp(-30.0, 30.0);
                1.0 / (1.0 + (-e).exp())
            }
            Family::Poisson | Family::NegativeBinomial { .. } | Family::Gamma => {
                eta.clamp(-30.0, 30.0).exp()
            }
        }
    }

    /// dμ/dη
    pub fn dmu_deta(self, mu: f64) -> f64 {
        match self {
            Family::Binomial => {
                let m = mu.clamp(1e-9, 1.0 - 1e-9);
                m * (1.0 - m)
            }
            Family::Poisson | Family::NegativeBinomial { .. } | Family::Gamma => mu.max(1e-12),
        }
    }

    /// Variance function V(μ)
    pub fn variance(self, mu: f64) -> f64 {
        match self {
            Family::Binomial => {
                let m = mu.clamp(1e-9, 1.0 - 1e-9);
                m * (1.0 - m)
            }
            Family::Poisson => mu.max(1e-12),
            Family::NegativeBinomial { alpha } => {
                // statsmodels NegativeBinomial with alpha=1: V = μ + μ²/α where α param is 1
                // For NB-P family in statsmodels with parameter 1: V = μ + μ²
                let a = alpha as f64;
                let m = mu.max(1e-12);
                m + m * m / a.max(1e-9)
            }
            Family::Gamma => mu.max(1e-12).powi(2),
        }
    }

    /// Working weight for IRLS: (dμ/dη)² / V(μ)
    pub fn weight(self, mu: f64) -> f64 {
        let d = self.dmu_deta(mu);
        let v = self.variance(mu).max(1e-12);
        (d * d / v).max(1e-12)
    }

    /// Unit deviance contribution
    pub fn unit_deviance(self, y: f64, mu: f64) -> f64 {
        match self {
            Family::Binomial => {
                let m = mu.clamp(1e-9, 1.0 - 1e-9);
                let yy = y.clamp(0.0, 1.0);
                let mut d = 0.0;
                if yy > 0.0 {
                    d += 2.0 * yy * (yy / m).ln();
                }
                if yy < 1.0 {
                    d += 2.0 * (1.0 - yy) * ((1.0 - yy) / (1.0 - m)).ln();
                }
                d.max(0.0)
            }
            Family::Poisson => {
                let m = mu.max(1e-12);
                if y == 0.0 {
                    2.0 * m
                } else {
                    2.0 * (y * (y / m).ln() - (y - m))
                }
            }
            Family::NegativeBinomial { alpha } => {
                // Approximate NB deviance (α=1 style)
                let a = (alpha as f64).max(1e-9);
                let m = mu.max(1e-12);
                if y == 0.0 {
                    2.0 * a * (1.0 + m / a).ln()
                } else {
                    2.0 * (y * (y / m).ln() - (y + a) * ((y + a) / (m + a)).ln()
                        + a * ((y + a) / (m + a)).ln())
                }
            }
            Family::Gamma => {
                let m = mu.max(1e-12);
                let yy = y.max(1e-12);
                2.0 * (-(yy / m).ln() + (yy - m) / m)
            }
        }
    }

    pub fn deviance(self, y: &[f64], mu: &[f64]) -> f64 {
        y.iter()
            .zip(mu.iter())
            .map(|(yi, mi)| self.unit_deviance(*yi, *mi))
            .sum()
    }

    /// Log-likelihood (up to constants irrelevant for AIC comparison within family)
    pub fn loglike(self, y: &[f64], mu: &[f64]) -> f64 {
        match self {
            Family::Binomial => y
                .iter()
                .zip(mu.iter())
                .map(|(yi, mi)| {
                    let m = mi.clamp(1e-9, 1.0 - 1e-9);
                    yi * m.ln() + (1.0 - yi) * (1.0 - m).ln()
                })
                .sum(),
            Family::Poisson => y
                .iter()
                .zip(mu.iter())
                .map(|(yi, mi)| {
                    let m = mi.max(1e-12);
                    yi * m.ln() - m
                })
                .sum(),
            Family::NegativeBinomial { alpha } => {
                let a = (alpha as f64).max(1e-9);
                y.iter()
                    .zip(mu.iter())
                    .map(|(yi, mi)| {
                        let m = mi.max(1e-12);
                        // NB2 loglik simplified
                        let p = a / (a + m);
                        // Rough Sterling-free form for α=1
                        yi * (1.0 - p).ln() + a * p.ln()
                    })
                    .sum()
            }
            Family::Gamma => {
                // Gamma with log link: shape inferred from dispersion later
                y.iter()
                    .zip(mu.iter())
                    .map(|(yi, mi)| {
                        let m = mi.max(1e-12);
                        let yy = yi.max(1e-12);
                        -yy / m - m.ln()
                    })
                    .sum()
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Family::Binomial => "logistic",
            Family::Poisson => "poisson",
            Family::NegativeBinomial { .. } => "negative_binomial",
            Family::Gamma => "gamma",
        }
    }
}
