# A Product Model Earns Trust Only When It Beats the Simplest Useful Rule

*A worked example with real e-commerce telemetry, GLMs, future outcomes, and baseline tests.*

---

## 1. The product problem

Product teams often fit models before they define the decision. They ask whether a model performs well. They rarely ask whether it beats the simple rule a product team would already use without a model.

A logistic regression on conversion can look impressive in a deck. Then someone asks: *Does this beat “predict the category average”? Does it beat “heavy browsers convert more”?*

Often it does not.

**A product model earns trust only when it beats the simplest useful product rule on future behavior.**

This article walks through one real run on the Retailrocket e-commerce archive and reports what happened — not what might happen under better features or a bigger sample.

---

## 2. Real telemetry

The Retailrocket archive records product views, add-to-cart events, transactions, category changes, sessions, and return timing. The full corpus covers **1.4 million visitors** and **2.7 million events**.

The product question:

**Given what the product knows early, can it predict what the visitor will do next?**

### Run used for the results below

| Setting | Value |
|---|---|
| Raw events ingested | 200,000 |
| Visitors in cohort | 108,499 |
| Prediction window | First 5 events per visitor |
| Outcome window | Events after the prediction cutoff through day 30 |
| Primary test | Chronological holdout — final 21,700 visitors by `first_seen` |
| Stability check | 20-fold CV on train + validation |
| Segment check | Leave-one-top-category-out holdouts |

Results in this article come from that single validation run. A full-corpus rerun may shift point estimates; the method and gates stay the same.

---

## 3. Outcome shape

Different behaviors need different model families.

| Product question | Outcome | Shape | GLM family |
|---|---|---|---|
| Will they buy later? | Future conversion | Binary | Logistic |
| Will they add to cart later? | Future cart activation | Binary | Logistic |
| How many future sessions? | Future session count | Count | Poisson |
| How much category switching? | Future category switches | Overdispersed count | Negative binomial |
| How long between returns? | Future return gap | Positive, skewed | Gamma |

On the full Retailrocket cohort, session counts are close to equi-dispersed (variance ≈ mean). Category switches are wildly overdispersed (variance / mean ≈ 93). Return gaps are positive and heavy-tailed (variance / mean ≈ 150).

Conversion was a probability. Sessions were counts. Category switches were overdispersed counts. Return gaps were positive and skewed. The model had to fit the behavior before any product claim.

### Why conversion rates look different across runs

Future conversion is rare, and the rate moves with how you define “early.”

On this run:

- **Cohort-wide** future conversion (first 5 events → day 30 outcome): **0.34%**
- **Chronological test fold** only: **0.14%** (about 1 purchase per 700 visitors)

Other analyses on the same archive using a **first-24-hour** prediction window have reported cohort rates near **0.11%**. Tighter or looser early windows change the denominator and the base rate. Under every definition we tested, future purchase stays sparse enough that ranking can be useful while automated intervention is not.

---

## 4. Leakage-safe design

Predictors come only from the prediction window. Outcomes come only from later behavior. A per-visitor timestamp audit checks that the last prediction event strictly precedes the first outcome event. No visitor appears in both train and test within a split.

That design forces the question a live product must answer: *What can we infer from partial information about what happens next?*

---

## 5. Model family choice

**Logistic** for future conversion and cart activation.

**Poisson** for future session counts when variance is near the mean.

**Negative binomial** for category switches when variance exceeds the mean by an order of magnitude.

**Gamma (log link)** for positive, skewed return gaps.

On early browsing signals, return visitors and broader item exploration associate with later purchase. Weekend-first traffic associates with lower later conversion. Those patterns are interpretable as odds ratios — but interpretation comes after out-of-sample validation, not instead of it.

---

## 6. Validation

**Chronological holdout** is the primary test. Visitors are ordered by first seen. The earliest 60% train, the next 20% tune and support stability checks, the final 20% test. No random shuffle.

**Twenty-fold cross-validation** on train + validation estimates coefficient and metric stability. Binary outcomes use stratified folds.

**Segment holdout** trains on all visitors except one top category, then tests on that category. Navigation and intent differ by category; a model that only works on the head category is not ready for broad deployment.

---

## 7. Baseline challenge

Every GLM is compared to simple rules a product team might use without a model. Baselines are fit on the train split and scored on the chronological test split only.

**Binary outcomes:** global base rate, category base rate, return-visitor base rate, browse-depth bucket base rate.

**Count outcomes:** train mean, category mean, browse-depth bucket mean.

**Return gap:** train median, category median, browse-depth bucket median.

The best baseline on the test set wins per outcome. The GLM is judged against that winner — not the weakest alternative.

For logistic models we compare AUC, PR-AUC, log loss, Brier score, lift at 5/10/20%, top-decile capture, and calibration by decile. For count and Gamma models we compare mean deviance, MAE, RMSE, and decile calibration.

---

## 8. Product usefulness gates

A model is useful for product action only if it beats the best simple rule on predefined gate metrics.

| Outcome | Gate |
|---|---|
| Cart activation | Beat best baseline on PR-AUC, Brier score, and lift at 10% |
| Purchase conversion | Beat best baseline on PR-AUC and lift at 10%; if test base rate &lt; 0.25%, mark **directional** (ranking/research, not automation) |
| Session count & category switches | Beat best baseline on mean deviance and MAE |
| Return gap | Beat best baseline on mean deviance and MAE |

High AUC on a rare outcome can mislead. PR-AUC, lift, and the baseline challenge sit in front of any product decision.

---

## 9. Results

### Summary table

| Outcome | Shape | GLM family | Best simple baseline | GLM won gates? | Status | Product action |
|---|---|---|---|:---:|---|---|
| Cart activation | Binary | Logistic | Browse-depth bucket rate | **No** | Not useful | Do not automate cart nudges from this model yet |
| Purchase conversion | Binary | Logistic | Browse-depth bucket rate | **No** | Directional | Use for ranking and research only |
| Future sessions | Count | Poisson | Train mean count | **Yes** | Product useful | Target engagement campaigns by predicted session volume |
| Category switching | Overdispersed count | Negative binomial | Train mean switch count | **Yes** | Product useful | Test cross-category navigation on high-switch scores |
| Return gap | Positive skewed | Gamma | Train median gap | **No** | Not useful | Keep fixed cadence reminders; revisit features |

### Cart activation — not useful

**Best baseline:** browse-depth bucket base rate.

The GLM improved PR-AUC (0.085 vs 0.040, more than double the baseline) but **lost on Brier score and lift at 10%** (9.2× vs the baseline’s 10.0× on the test fold).

**What a product team should do differently:** Treat early browse depth as a strong heuristic — it already captures most of the lift a simple team would use. Do not ship GLM-driven cart nudges from this feature set. Revisit the prediction window or add richer early signals, then rerun the baseline challenge.

**Test that would prove action:** A/B cart nudges on GLM high scores *after* the model clears all three gates.

### Purchase conversion — directional

**Best baseline:** browse-depth bucket base rate.

Test-fold base rate: **0.14%**. The GLM beat the baseline on PR-AUC (0.023 vs 0.014) but **missed lift at 10%** (8.7× vs 10.0×). Status is **directional**, not product useful for automation.

**What a product team should do differently:** Use scores to prioritize analyst review or holdout research cohorts — not checkout offers at scale. The signal may rank intent; the event is too sparse on this sample for broad claims.

**Test that would prove action:** Larger corpus with lift@10% and calibration review before any automated offer.

### Future sessions — product useful

**Best baseline:** train mean session count.

The GLM beat the baseline on mean deviance (0.142 vs 0.315) and MAE (0.070 vs 0.129) — roughly **45–55% better** on the test fold.

**What a product team should do differently:** Shift from “everyone gets the same re-engagement email” to volume-tiered campaigns keyed on predicted future sessions. Low predicted volume may need activation; high predicted volume may need depth, not frequency.

**Test that would prove action:** Engagement prompts on visitors scored above the GLM threshold vs category mean.

### Category switching — product useful

**Best baseline:** train mean switch count.

The GLM beat the baseline on mean deviance (0.084 vs 0.172) and MAE (0.037 vs 0.069) — roughly **47–51% better**.

**What a product team should do differently:** Invest in cross-category paths and comparison UX for visitors scored as high switchers. The pattern is bursty (negative binomial beats Poisson); navigation friction is real, not Poisson-tidy.

**Test that would prove action:** Cross-category recommendation modules on high predicted-switch visitors.

### Return gap — not useful

**Best baseline:** train median return gap.

The GLM **did not** beat the median shortcut on MAE (4.69 hours vs 1.12 hours for the baseline on the test fold). Status: not useful for timing decisions.

**What a product team should do differently:** Keep fixed-delay reminders or category-level median cadence. Do not personalize timing from this GLM until it clears deviance and MAE gates.

**Test that would prove action:** Timed reminders on long-gap predictions only after a winning rerun.

---

## 10. Conclusion

The GLM did not matter because it was advanced. It mattered because it respected the shape of the behavior — then had to beat the simplest useful product rule.

On this Retailrocket run, two count outcomes cleared the bar. Two binary outcomes did not, despite visible association in the coefficients. Return gap lost to a median shortcut. That is the point of the baseline challenge: it turns a modeling exercise into a product decision.

**A product model earns trust only when it beats the simplest useful product rule on future behavior.**

---

*This is predictive and associational analysis. It does not prove causality. Product action should come from a controlled test or a clean holdout.*
