# Phase II – What did TiRex-2 learn? (Concept)

> Concept for opening the black box of TiRex-2 on the TIME benchmark, building directly on the Phase I findings. Implementation lives in `phase2/` and `phase2.ipynb`; results are appended at the end of this file.

## 0. Starting point (Phase I findings we build on)

| ID | Finding (Phase I) | Source |
|----|-------------------|--------|
| F1 | Negative ACF1 → higher error; positive ACF1 → lower error | team_blue |
| F2 | High seasonal strength → lower error and narrower intervals | blue + red |
| F3 | Trend strength has **no consistent within-dataset effect** on error, but error *variance* grows strongly with it (pooled effect is dataset-confounded) | team_blue |
| F4 | Two failure shapes: (a) **high trend** → forecast stays flat at last value while truth drifts (US_Term_Structure); (b) **low trend, level switching** → forecast flat in the middle (Coastal_T_S) | team_blue |
| F5 | **Mean-reversion prior**: forecast drift is opposite to the historic trend | team_red |
| F6 | **Seasonal amplitude damping** (≈75 % of expected amplitude even at strong seasonality) + **flat-lining** (Coastal_T_S, current_velocity) | team_red |
| F7 | UMAP "noise cluster": smooth, trending, non-seasonal economic series → MASE ≈ 1.1, flat forecasts, exploding intervals | team_red |
| F8 | Interval width tracks error (ρ≈0.42) but some configs have ρ<0 (over-confident under structural breaks); SG_Carpark width contracts at full-period horizon | team_red |
| F9 | Horizon degradation short → medium → long | team_red |

## 1. Concept

### 1.1 What is inside the model (relevant for method choice)
* Pipeline: `PostProcessor` (**non-learned trend detection + first-order differencing**, `tta_diff=True` by default) → `Scaler` (instance norm + arcsinh) → `Tokenizer` (non-overlapping patches) → `input_patch_embedding` (residual MLP, input = patch values + NaN mask) → **stack of blocks** (time mixer = forward xLSTM alternating mLSTM/sLSTM; variate mixer = grouped attention) → `stack_out_norm` → `output_patch_embedding` (9 quantiles × patch).
* **Univariate ⇒ the variate-mixer attention is trivial (1 token per group). Attention maps are therefore NOT informative** for our setting. The meaningful internals are:
  * per-block hidden states (`TiRex2._forward_layerwise` already yields them),
  * xLSTM gate pre-activations (`igate_preact`/`fgate_preact` in mLSTM, `fgate`/`igate` in sLSTM) → forget gates = "how long does the model remember",
  * gradients (`_predict(..., preserve_grad=True)` outside `torch.no_grad`).
* NaN is a native "missing" signal (explicit mask channel) → **masking a patch with NaN is an in-distribution perturbation**, an ideal baseline for occlusion/LIME/SHAP (avoids the classic "zero baseline is out of distribution" problem).
* The differencing switch is a hand-crafted rule, not learned. Part of F4/F5/F7 may be caused by *whether the diff-path fires* → must be logged per window and controlled for.

### 1.2 Guiding principle
Not "show some saliency maps", but **hypothesis → contrast → consistency check**:
1. Define behaviour groups from Phase I (failure vs. success).
2. Compare **failing vs. successful windows *within the same dataset/config*** (matched pairs) — Phase I showed pooled effects are dataset-confounded (F3).
3. Use ≥2 complementary techniques per hypothesis: one **attribution** view (which input parts drive the output) and one **representation** view (where does the input land in the model's internal space / what is decodable) — then a **counterfactual** test to confirm causally.

### 1.3 Behaviour groups (unit = forecast window)
| Group | Definition (window_cube) | Phase I link |
|-------|--------------------------|--------------|
| G-trend-fail | trend_strength ≥ q90, seasonal_strength low, MASE > 1.1 | F4a, F5, F7 |
| G-trend-ok | same feature range, MASE < 0.7 (same datasets where possible) | control for G-trend-fail |
| G-switch-fail | trend_strength ≤ q10, MASE > 1.1, flat forecast (Coastal_T_S …) | F4b, F6 |
| G-season-ok | seasonal_strength ≥ 0.8, MASE < 0.7 | F2, F6 (damping) |
| G-negacf | e_acf1 < 0 vs. matched e_acf1 > 0 | F1 |
| G-overconf | narrow 80 % interval (low width decile within config) but high error, vs. matched well-calibrated windows | F8 |

Scope (confirmed): **short term only**. Seasonal amplitude damping and horizon degradation are deprioritised (damping only as side-product of G-switch-fail flat-lining).
Sample size: start with **100 windows per group** (≈600 total, stratified, max ~15 per dataset); after a runtime benchmark of LIME/SHAP on the GPU, scale up (target 150–200/group) if feasible. Same sample set reused by all techniques so results are directly comparable.

### 1.4 Hypotheses and technique pairs

**H1 – Context usage / "short memory" in failures** (F4, F6, F7)
*Failing windows rely almost exclusively on the most recent patches; successful seasonal windows also use lags at multiples of the season period.*
* T1 Integrated Gradients / gradient×input over time steps (scalar targets: mean median-forecast, forecast slope, 80 % interval width, window error vs. truth).
* T2 **LIME / KernelSHAP over context patches** (interpretable features = context segments on/off; off = NaN-masked).
* T3 xLSTM **forget-gate effective memory** per layer (∏ f_t → decay horizon in patches).
* Metrics: *recency index* (share of attribution mass in last k patches), *periodic-lag mass* (attribution at lags ≈ m·season).
* Combination: do gradient-based and perturbation-based attributions agree on recency? Does short gate memory coincide with high recency index?

**H2 – Which signal component drives the forecast (trend vs. season vs. noise)** (F1, F2, F3, F5)
*For failing trend series the model "explains" its forecast through level/noise, not trend; for good seasonal series through the seasonal component.*
* T4 **STL-component Shapley ("decomposition SHAP")**: players = {level, trend, seasonal, residual} from STL of the context; coalition = sum of included components (excluded = replaced by constant/smooth baseline). 4 players → exact Shapley with 16 forward passes/window. Directly maps model behaviour onto the Phase I feature axes.
* T1 IG aggregated per component (projection of IG onto STL components) as a second, gradient-based view.
* Combination: compare component shares for fail vs. ok groups; test whether negative-ACF1 windows get high residual attribution (model trying to forecast noise).

**H3 – Representation space: are failures a region of the model's internal space?** (F3, F7, F8)
*Failing windows occupy a distinct region of the hidden space; behaviour (flat-lining, mean reversion) is more predictable from representations than from TS features.*
* T5 Hidden-state embedding: last-context-token state per block → UMAP (per layer), colored by group/MASE/dataset/features; **layer slider** to see when groups separate.
* T6 **k-NN analysis**: (a) neighbour label purity of failures in representation space vs. TIME feature space (Phase I UMAP space); (b) kNN regression of MASE / flat-share from representations vs. from features; (c) nearest-neighbour galleries (query failure + 5 neighbours with forecasts).
* T7 **Linear probes per layer**: decode trend slope, seasonal strength, season period, ACF1, entropy, diff-flag, and "will fail" from hidden states. Probe curves fail vs. ok.
* Combination: if trend slope is decodable in middle layers but not at the last layer for G-trend-fail → "information present but not used"; cross-check with H1 attributions.

**H4 – Causal confirmation with counterfactual/synthetic inputs** (F5, F6, F9)
* T8 Controlled perturbations of real windows and synthetic series: add linear trend of slope s, add level shift / regime switch near the end of context (structural break → F8 over-confidence), add noise, flip sign of ACF1 structure (F1). Measure response curves: predicted slope vs. input slope (mean-reversion = slope < 0 or < identity), interval width vs. break size (does uncertainty react?), flat-line probability vs. noise level. Run with `tta_diff` on/off to separate learned behaviour from the hand-crafted diff rule.

### 1.5 Key visualizations
1. **Lag-attribution profile**: mean |attribution| vs. lag (lag normalised by season period), fail vs. ok, with CI bands — one panel per group pair. (H1)
2. **Recency-index violin/scatter** vs. MASE, colored by group; within-dataset matched lines. (H1)
3. **Attribution overlay strip**: context + forecast + truth with IG heatmap underneath and LIME patch bars — linked gallery for selected points. (H1)
4. **Forget-gate memory heatmap** (layer × context patch) per group. (H1)
5. **Component Shapley stacked bars / ternary plot** (trend / seasonal / residual share) colored by MASE. (H2)
6. **Interactive representation explorer** (plotly + ipywidgets): UMAP of hidden states, layer slider, color selector, click → attribution strip of that window. (H3)
7. **Probe-accuracy-vs-layer curves**, fail vs. ok. (H3)
8. **kNN comparison**: neighbour-purity bars and kNN-predicted vs. true MASE (representation vs. feature space). (H3)
9. **Counterfactual response curves** (input slope → output slope, amplitude in → out), diff on/off. (H4)

## 2. Results

Executed in [team_blue/phase2.ipynb](/home/noah/aiviz/team_blue/phase2.ipynb). Behaviour groups use the short-term windows of the TIME benchmark, with 100 windows per group (switch_fail: 50). Each contrast compares fail and ok windows within the same dataset, so dataset effects do not drive the comparison.

### 2.1 Hypothesis outcomes

| Hypothesis | Outcome | Main evidence |
|---|---|---|
| Step 0: rule-based differencing (`tta_diff`) explains the failures | **Rejected** | Fires on 1.6 % of windows; MASE 0.429 vs 0.430 with/without; at most 6 % of any failure group is flagged. |
| H1: failures rely only on recent patches | **Not supported as one claim** | Integrated Gradients (IG) gives less recency for failures (level −0.084, p = 0.002; error −0.106, p = 0.002). SHAP and LIME give more recency for slope (SHAP +0.052, p = 0.003; LIME +0.061, p = 0.027). The methods disagree in sign. |
| H2: failures are less trend-driven, more noise-driven | **Supported for trend windows** | STL trend share of the level attribution 0.78 vs 0.85 (p = 0.012); trend share of width 0.11 vs 0.23 (p = 0.007); residual share of slope 0.42 vs 0.24 (p = 0.007). Switch and ACF tests are underpowered. |
| H3: failures form a distinct region of the representation | **Partly supported** | Switch AUC up to 0.95 (layers 6–9); ACF up to 0.87 (layer 7); calibration up to 0.74 (layer 4); trend only about 0.58. kNN purity peaks at layer 8 (0.40 vs 0.23 base rate). |
| H4: counterfactuals reproduce the failures | **Supported for trend onset** | A recent ramp starting 4H before the end is ignored in trend windows (pass-through about 0), but adopted in season and switch windows (0.44 to 0.52). A global ramp is followed fully (0.87, or 1.0 with differencing on). |

### 2.2 What the results show

- **Direction at the output (direction table).** `trend_fail` has a steeper history than `trend_ok` (abs slope 0.36 vs 0.17), but its truth moves about five times as far (2.24 vs 0.45). The forecast reverts toward the mean in 51 % of windows vs 50 %, so mean reversion (F5) is not supported. `switch_fail` jumps 0.93 scale units away from the last observation at the first step, then stays flat (abs forecast slope 0.07). `overconf` has the largest truth drift (2.65) and an 80 % interval coverage of 0.06, i.e. the interval almost never contains the truth.
- **Representation probes.** The forecast slope becomes linearly readable toward the output (R² 0.18 at layer 4, 0.38 at layer 12). The historical OLS slope is only weakly readable (R² about −0.04 at layer 12, max about 0.10). Its out-of-fold predicted medians still differ by group: 0.19 in `trend_ok` vs 0.08 in `trend_fail`. Only this contrast is interpretable, because the probe's scale does not match the observed medians. The trend history is encoded less clearly in failing windows.
- **Memory.** At mLSTM block 10, gate memory is 0.344 for `trend_fail` and 0.331 for `trend_ok`, both above `season_ok` and `calibrated` (about 0.19 to 0.23). The difference inside the trend pair is small, so memory tracks the input type, not failure.
- **Level shifts (cached run `cf_level.parquet`; figure in notebook cell 37).** At lags ≤ 0.3H, the median adoption (share of the shift the forecast follows) is 0.58 for `overconf`, vs 0.79 for `calibrated` and 0.75 for `season_ok`; `switch_fail` is at 0.61. Median interval width ratio is 3.0 at short lags vs 1.6 at longer lags, pooled across groups.
- **AR residual experiment.** MASE is lowest at φ = −0.9 (0.55) and about 0.7 otherwise. The synthetic setting does not reproduce the F1 negative-ACF failures, so F1 is probably confounded with other series properties.

### 2.3 Synthesis

1. **Trend failures are late-onset, unanticipated drift.** The model under-weights a trend that starts near the end of the context. The representation does not separate these windows from successful ones, so the failure is not a distinct region of the space.
2. **Switch and ACF failures are visible mid-stack.** They are linearly separable at layers 6–9.
3. **Overconfidence goes with large drift and weak adoption of level shifts.**

### 2.4 Caveats

- **Multiple comparisons.** About 48 attribution tests are uncorrected. The smallest p-values (about 0.002) would not survive Bonferroni correction. Treat attribution results as hypothesis-generating.
- **Small groups.** `switch_fail` has 50 windows over 7 datasets. Its paired within-dataset tests have only 5 usable datasets, so the smallest possible Wilcoxon p-value is 0.0625.
- **Method dependence.** Attribution profiles agree weakly between methods (LIME–SHAP 0.70 for slope, 0.27 to 0.36 for other targets). Claims about recency need a sign that holds in at least two methods.
- **Cached results.** The level-shift and AR counterfactual numbers come from the cached run in `output/phase2/` (`cf_level.parquet`, `cf_ar.parquet`), not from the final notebook execution. Re-run them before quoting them as final.

### 2.5 Open points

- Confirm the level-shift numbers against the notebook figure (cell 37), since they come from the cache.
- Multiple-comparison correction, if the team wants confirmatory claims.
- Test whether the F1 negative-ACF failures reproduce on real series with controlled ACF.

