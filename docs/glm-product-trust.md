# A Product Model Earns Trust Only When It Beats the Simplest Useful Rule

*A full-corpus e-commerce example with GLMs, future outcomes, and baseline gates.*

---

## 1. The product problem

Product teams often fit models before they define the decision. They ask whether a model performs well. They rarely ask whether it beats the simple rule a product team would already use without a model.

A logistic regression on conversion can look impressive in a deck. Then someone asks: *Does this beat “heavy browsers convert more”?*

Often it does not.

**A product model earns trust only when it beats the simplest useful product rule on future behavior.**

This article reports one full-corpus run on Retailrocket, built to see which models survive contact with future behavior and simple product baselines. The headline is not that GLMs help product analytics. The headline is narrower:

**Only one model survived the product test.**

---

## 2. The run

Retailrocket records views, add-to-cart events, transactions, sessions, and return timing.

| Setting | Value |
|---|---|
| Visitors in cohort | 1,407,580 |
| Prediction window | First 5 events per visitor |
| Outcome window | Later events through day 30 |
| Chronological split | 844,548 train / 281,516 validation / 281,516 test |
| Primary test | Final 20% of visitors by first-seen time |

Predictors come only from the first five events. Outcomes come only from later behavior. A per-visitor timestamp check confirms no leakage. No visitor sits in both train and test within a split.

---

## 3. Why the full corpus matters

Small samples can make product analytics feel cleaner than it is. They also make weak models easier to believe.

This run used the full Retailrocket visitor corpus: 1.4 million visitors, scored from early behavior against future outcomes. That scale changed the nature of the test. The goal was not to find a model that looked good on a convenient slice. The goal was to let the data reject weak candidates.

That matters for product development. A team does not need more impressive coefficients. It needs fewer false starts. Full-corpus analytics makes the test harsher. Fast analytics makes the loop practical.

The result was useful because it was selective. One model survived. Four did not.

---

## 4. Five behaviors, five model families

| Product question | Outcome | Shape | GLM |
|---|---|---|---|
| Will they add to cart later? | Future cart activation | Binary | Logistic |
| Will they buy later? | Future conversion | Binary | Logistic |
| How many future sessions? | Future session count | Count | Poisson |
| How much category switching? | Future category switches | Count | Negative binomial / Poisson |
| How long between returns? | Future return gap | Positive, skewed | Gamma |

Each model had to beat the best simple operational baseline on locked gate metrics — not beat a weak baseline, and not win on a vanity metric alone.

---

## 5. The answer

| Outcome | Status | Best baseline | GLM result | Product interpretation |
|---|---|---|---|---|
| Cart activation | **Product useful** | Browse-depth bucket rate | PR-AUC 0.070 vs 0.043; lift@10% 8.90× vs 8.88× | Early browsing can help target cart nudges |
| Purchase conversion | Not useful | Browse-depth bucket rate | Wins lift@5%; loses PR-AUC and lift@10% | Does not beat the simple rule for deployment |
| Future sessions | Not useful | Browse-depth bucket mean | Better MAE/RMSE; worse mean deviance | Average error improved; distribution gate failed |
| Category switching | **Invalid in this run** | — | Degenerate all-zero outcome | No product conclusion; category join missing |
| Return gap | Not useful | Browse-depth median gap | Loses on MAE (20.2 vs 10.6 hours) | Median timing rule still wins |

Cart activation is the only deployable candidate. The rest were rejected — or, for category switching, exposed as unpublishable.

---

## 6. The centerpiece: cart activation

**Best simple rule:** browse-depth bucket base rate.

| Metric | GLM | Browse-depth baseline |
|---|---:|---:|
| PR-AUC | 0.070 | 0.043 |
| Lift at 10% | 8.90× | 8.88× |
| Brier score | 0.00447 | 0.00452 |

Early log views associate with later cart activity at an odds ratio near **67×**. Log items associate near **3×**.

The honest claim is not that the model transformed the action rule:

**The model improved ranking quality, but the top-decile action rule was already strong.**

Lift at 10% barely moved. PR-AUC moved clearly. That is the nuance a product team needs: better ranking for prioritization, not a revolution in who sits in the top decile.

**What to do differently:** Test cart nudges, comparison tools, or guided discovery on high-score visitors — against the browse-depth rule, not against random assignment alone.

---

## 7. The counterexamples

### Purchase conversion — not useful

Test-fold future conversion was about **0.27%** (cohort-wide about **0.33%**) under first-5-events → day-30. The GLM won lift at 5% and lost PR-AUC and lift at 10% to the browse-depth bucket baseline.

**A high-signal model can still fail the deployment gate.**

Coefficients looked interesting. The simple browse-depth rule still owned the contact-rate metrics that matter for offers. Use any residual signal for research ranking only — not automated conversion interventions.

### Future sessions — not useful

The GLM beat the browse-depth mean on MAE and RMSE and lost on mean deviance. Better average error was not enough. The distribution-sensitive gate blocked deployment for session targeting.

### Return gap — not useful

The GLM lost on MAE to a browse-depth median gap rule (**20.2 vs 10.6 hours**). Revisit timing stays with a simple median cadence for now. Baseline deviance in this run also looks suspicious and should be audited before anyone trusts a timing model from this target definition.

### Category switching — invalid in this run

The outcome collapsed to all zeros. The run never joined item-category properties, and the raw event file has no category field. That is a data-preparation gap, not a product finding. No navigation recommendation should be drawn until the join is fixed and the baseline challenge is rerun.

---

## 8. The surprising result: most models failed

Without the baseline challenge, several fits looked statistically interesting: large odds ratios, tidy families, out-of-sample AUC that photographs well.

With the baseline challenge, only cart activation earned product-useful status. Purchase failed. Sessions failed. Return gap failed. Category switching could not even be scored as a valid outcome.

That is the point. A product model does not earn trust because it fits a GLM family. It earns trust because it beats the simple rule on future behavior — and the method should kill weak or broken candidates before they become interventions.

---

## 9. Conclusion

The worked example produced **one** deployable candidate: cart activation. It also rejected four tempting candidates. That is a feature, not a failure. Product analytics should kill weak models before they become product interventions.

**A product model earns trust only when it beats the simplest useful product rule on future behavior.**

---

*This is predictive and associational analysis. It does not prove causality. Product action should come from a controlled test or a clean holdout.*
