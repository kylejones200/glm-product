# Generalized Linear Models for Product Decisions

**How to model conversion, activation, usage, switching, and latency from real product telemetry.**

---

## Problem

Product teams often force every outcome into one regression shape. Linear models on counts predict negative values. Linear models on probabilities exceed zero and one. A single model family hides what the telemetry is actually saying.

That creates bad predictions and weak decisions.

## Business Context

This case study uses the Retailrocket archive: real e-commerce behavior from **1.4 million visitors** across 2.7 million events. Each visitor can:

- view products
- add items to cart
- transact
- switch categories
- return across sessions
- wait hours or days between events

That is a product system. The question is not whether GLMs are flexible. The question is whether the model respects the shape of each decision.

## Analytics Problem

Product outcomes are rarely normal.

Users convert or do not convert. They add items to carts. They switch categories. They return after hours or days. They create counts, probabilities, rates, and skewed time gaps.

Each behavior has a different statistical shape. One regression family cannot fit all of them.

| Product question | Outcome | Shape | GLM |
|---|---|---|---|
| Did the visitor buy? | `converted` | binary | logistic |
| Did the visitor add to cart? | `activated` | binary | logistic |
| How many sessions did they create? | `n_sessions` | count | Poisson |
| How much did they switch categories? | `category_switches` | overdispersed count | negative binomial |
| How long between events? | `inter_event_gap_hrs` | positive skewed | Gamma |

This table is the spine of the analysis. Model choice follows the outcome shape.

### Outcome shapes in the data

| Outcome | Mean | Var/Mean |
|---|---:|---:|
| `converted` | 0.8% | 0.99 |
| `activated` | 2.6% | 0.97 |
| `n_sessions` | 1.19 | **0.98** |
| `category_switches` | 0.08 | **92.6** |
| `inter_event_gap_hrs` | 5.3 hrs | **150** |

Session counts are close to equi-dispersed. Category switches are not. Return gaps are positive and heavily skewed.

## Method

Fit the model family to the outcome shape.

- **Logistic regression** for conversion and activation
- **Poisson regression** for session count when variance ≈ mean
- **Negative binomial regression** when count variance exceeds the mean
- **Gamma regression** (log link) for positive skewed time gaps

### Avoiding same-window leakage

For funnel decisions, predictors must come from **before** the outcome window.

This analysis uses:

- **Predictors:** first-day browsing behavior
- **Outcomes:** purchase or add-to-cart on days 2–30

That answers a product question: *Given what we know early, what should the product do next?*

Session volume, category switching, and return gaps use the full 30-day window. Those models are descriptive — they explain behavior shape, not early forecasting.

### Test

1. Inspect the outcome distribution
2. Check dispersion for count outcomes (variance / mean)
3. Compare Poisson and negative binomial with AIC
4. Interpret coefficients on the product scale: odds ratios and incidence rate ratios

## Statistical Result

### The main finding

The strongest result is not any single coefficient.

**Different product behaviors need different statistical shapes.**

- Conversion is rare and probabilistic → logistic
- Activation is rare and probabilistic → logistic
- Session volume behaves like a count with variance near the mean → Poisson
- Category switching has excess variance → negative binomial beats Poisson (AIC 178,232 vs 289,729)
- Return latency is positive and skewed → Gamma, not OLS

### Early → later conversion (logistic, N = 1,407,580)

Predicting purchase after day 1 from first-day behavior. Base rate: **0.14%**.

| Predictor | Odds ratio |
|---|---:|
| Return visitor on day 1 | **4.0×** |
| More distinct items browsed (log scale) | **6.2×** |
| Weekend traffic on day 1 | **0.85×** |

Visitors who return on day one and browse more products are far more likely to buy later. Weekend-first traffic associates with lower later conversion.

### Early → later activation (logistic)

Predicting add-to-cart after day 1. Base rate: **0.32%**.

| Predictor | Odds ratio |
|---|---:|
| More views on day 1 (log scale) | **5.0×** |
| Cross-category browsing on day 1 | **2.5×** |
| Weekend traffic on day 1 | **0.92×** |

Activation is an earlier funnel step than purchase. First-day view volume and category exploration travel with later cart activity.

### Session volume (Poisson)

Var/mean = 0.98. Poisson is appropriate.

Browsing more distinct items raises expected session count (IRR **1.20**). Cross-category visitors generate more sessions (IRR **1.53**).

### Category switching (negative binomial)

Var/mean = **92.6**. Poisson underfits.

Negative binomial AIC: **178,232**. Poisson AIC: **289,729**.

More views raise expected category switches (IRR **2.45**). Some product categories show systematically less switching than others — navigation structure matters.

### Return gap (Gamma, N = 385,595)

Fit to visitors with non-zero inter-event gaps. Outcomes capped at the 99th percentile.

| Predictor | Rate ratio |
|---|---:|
| Return visitor | **1,259×** |
| More category switches (log scale) | **0.28×** |
| Cross-category visitor | **5.1×** |

Return visitors have much longer gaps between events — they come back later. Active category switching shortens gaps, consistent with comparison shopping within a session.

## Business Meaning

The model separates behavior types.

| Behavior | What it is | What the model tells you |
|---|---|---|
| Purchase | Intent outcome | Who is likely to buy after early signals |
| Cart activity | Activation outcome | Who is likely to escalate before checkout |
| Sessions | Engagement volume | How breadth and timing relate to return visits |
| Category switching | Exploration | Where navigation creates comparison friction |
| Return gaps | Cadence | How long visitors wait between actions |

These are not the same variable. Treating them as one regression problem loses the product structure.

## What this does not prove

The model does not prove causality.

This is behavioral telemetry. The data shows association, segmentation, and prediction. It does not prove that category browsing causes conversion, or that weekend traffic causes lower intent.

It does show **which observed behaviors travel with the outcome**. That is still valuable for product development because it tells the team where to inspect, test, and intervene.

## Business Action

Use early-session behavior to decide what the product should do next.

1. **High-exploration visitors** (many items, cross-category) → help them compare and decide; do not treat them as low intent
2. **Weekend-first traffic** → treat as lower-intent unless proven otherwise; test weekday retargeting
3. **Category-specific conversion odds** differ by 3–6× → build category-specific landing and checkout paths
4. **Category switching** → simplify navigation where switches cluster; negative binomial confirms high variance across visitors
5. **Test each intervention** with a clean holdout — associations from telemetry are hypotheses, not shipped changes

## Conclusion

GLMs are useful for product development because product telemetry has structure.

A purchase is not a session count. A session count is not a time gap. A time gap is not a probability.

**Better product analysis starts when the model respects the behavior.**

Model choice should follow the shape of the decision.

---

## Reproduce

```bash
pip install -e ".[glm]"

# Fit models (prediction window → future outcomes)
PYTHONPATH=src python3 scripts/run_archive_glm.py

# Validate: leakage checks, chronological holdout, 20-fold CV, segment holdouts
PYTHONPATH=src python3 scripts/run_archive_glm_validation.py
```

Outputs:

- `outputs/archive_glm_report.md` — in-sample fit by outcome shape
- `outputs/archive_glm_validation_report.md` — out-of-sample validation
- `outputs/archive_glm_validation_results.json` — structured metrics

### Validation design

Do not test only in-sample fit. The validation pipeline checks three things:

1. **Leakage** — predictors from first 24 hours only; outcomes from days after that; per-visitor timestamp audit (0 violations)
2. **Out-of-sample performance** — chronological 60/20/20 split by `first_seen`; test metrics from final 20% only
3. **Coefficient stability** — 20-fold CV on train+validation; segment holdouts by top category

**Product question validated:** Given what the product knows early, can it predict what the visitor will do next?

Data: `archive/events.csv` (Retailrocket e-commerce events)
