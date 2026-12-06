# Presentation Draft – "Jurassic Plots": When does TiRex-2 fail, and why?

**Length:** about 10 min, 12 slides (about 45–60 s per slide)
**Style:** one message per slide. The plot carries the slide. Use one headline sentence as the takeaway and at most 2–3 short bullets as speaker notes, not slide text.
**Visual system:** white background, one accent colour for *fail* (red) and one for *ok* (blue), used the same way in every plot. Put the headline at the top as a full sentence. The plot fills about 75 % of the slide. Put the source and n in small grey text bottom-right.

> ⚠️ Team Red plots exist only as notebook outputs in [team_red/Final.ipynb](team_red/Final.ipynb). Export them as PNG (e.g. `fig.savefig("team_red/plots/<name>.png")`) before building slides. Team Blue plots in `team_blue/plots/` use a **dark theme**. Re-export them in the light theme so all slides look the same.

---

## Story arc & timing

| # | Section | Slide | Time |
|---|---------|-------|------|
| 1 | Hook | Title + the question | 0:30 |
| 2 | Problem | Aggregate scores hide failure modes | 0:45 |
| 3 | Setup | Data, model, starting point | 1:00 |
| 4 | Phase I | Approach: black box, inputs ↔ outputs | 0:30 |
| 5 | Results I | Where it fails: features, not domains | 1:00 |
| 6 | Results I | Pooled ≠ within-dataset (trend confound) | 0:45 |
| 7 | Results I | Two failure shapes | 1:00 |
| 8 | Phase II | Approach: opening the box | 0:45 |
| 9 | Results II | Late trends are ignored (counterfactual) | 1:00 |
| 10 | Results II | Inside the model: what is encoded? | 1:00 |
| 11 | Reflection | AI usage: helped vs. hurt | 1:15 |
| 12 | Wrap-up | 3 takeaways | 0:30 |

---

## 1 · Title

**"When does TiRex-2 fail, and why?"**
*Uncovering failure modes of a zero-shot forecasting model*
Team Jurassic Plots: Noah Pichler, Florian Ploder, Nicola-Anastasia Steopan, Tobias Barcik

- Visual: one hero forecast example as a background element, e.g. the flat forecast vs. drifting truth from
  `team_blue/plots/forecasts_high_trend_high_MASE.png` (crop to a single panel, faded)

---

## 2 · The problem

**Headline:** *"A good benchmark score tells us nothing about **when** the model fails."*

- Visual: [team_red/Final.ipynb](team_red/Final.ipynb) cell 3: `plot_config_overview` (MASE per config with MASE = 1 naive line)
- Notes:
  - Foundation models promise "forecast anything zero-shot"
  - Most configs beat the naive baseline, but some (Crypto D, Job_Claims W) don't
  - Our question: *which input properties drive failure, and what does the model do internally?*

---

## 3 · Data, model & starting point

**Headline:** *"98 forecasting tasks, one zero-shot model, no fine-tuning."*

Three-column layout (icon + 1 line each):

| Data: **TIME benchmark** | Model: **TiRex-2** | Starting point |
|---|---|---|
| ~50 fresh datasets, 98 tasks, 5,460 samples, many domains & frequencies | xLSTM-based, zero-shot, SOTA in its size class, runs on CPU | Not used in TiRex-2 training → fair test. Published per-series features (trend, seasonality, ACF1, entropy …) |

- Visual: small schematic: *context → TiRex-2 → 9 quantiles* plus a short/medium/long horizon strip
- Optional mini-plot: [team_red/Final.ipynb](team_red/Final.ipynb) cell 11: `plot_term_comparison` (horizon degradation) as a "sanity baseline"
- Note: univariate only, all horizons run, then features joined into a **data cube** (`output/data_cube/`)

---

## 4 · Phase I – Black-box approach

**Headline:** *"Phase I: only look at inputs and outputs."*

- Visual: simple 3-step pipeline graphic:
  `Time-series features` ⟶ `TiRex-2 forecast` ⟶ `Error / uncertainty / forecast shape`
- Two pairs, two lenses (one line each):
  - **Team Red (AI-aided):** domain / frequency / uncertainty / clustering (UMAP)
  - **Team Blue (human-only):** feature ↔ error scatter, within-dataset checks, real forecast inspection

---

## 5 · Results I – Features explain errors

**Headline:** *"Seasonality helps, negative autocorrelation hurts."*

- Hero visual: `team_blue/plots/trendStrength_vs_seasonalStrength_vs_MAE.png` (or the ACF1 version `acf1_vs_trend_strenght_MAE.png`)
- Secondary (small, right side): `team_blue/plots/entropy.png` → *"plausibility check: uncertainty grows with entropy"*
- Notes:
  - High seasonal strength → lower error **and** narrower intervals (both teams found this)
  - Negative ACF1 → higher error
  - Seasonal **amplitude damping**: ~75 % of expected amplitude ([team_red/Final.ipynb](team_red/Final.ipynb) cell 30 `plot_seasonal_damping`) is an optional backup slide

---

## 6 · Results I – The trend trap

**Headline:** *"Trend 'hurts' overall, but within a dataset the effect disappears."*

- Visual: `team_blue/plots/trend_strength_pooled_vs_within.png` (left: pooled rises, right: within-dataset flat)
- Notes:
  - Pooled: MASE 0.67 → 0.87, share of MASE > 1 goes 6 % → 43 %
  - Within dataset: no consistent effect, but error **variance** grows
  - Lesson that shaped Phase II: **always compare inside the same dataset**

---

## 7 · Results I – Two ways to fail

**Headline:** *"When TiRex-2 fails, it goes flat."*

- Visual: 2 × 1 forecast strip (one panel each, context + truth + forecast + 80 % band):
  - (a) **High trend:** forecast stays at last value while truth drifts (US_Term_Structure), from `team_blue/plots/forecasts_high_trend_high_MASE.png`
  - (b) **Low trend, level switching:** forecast flat in the middle (Coastal_T_S), from `team_blue/plots/forecasts_low_trend_high_MASE.png`
- Small footer: the UMAP "noise cluster" (smooth, trending, non-seasonal economic series, MASE ≈ 1.1) points the same way.
  Source: [team_red/Final.ipynb](team_red/Final.ipynb) cell 38 `plot_embedding_panels`
- Transition line: *"We know **when** it fails. Phase II asks **why**."*

---

## 8 · Phase II – Opening the box

**Headline:** *"Phase II: compare failing and successful windows from the same dataset."*

- Visual: method map (2 × 2 grid with icons):

  | Attribution | Representation |
  |---|---|
  | Integrated Gradients, LIME, SHAP, STL-component Shapley | Hidden states per layer, linear probes, kNN, mLSTM gate memory |
  | **Counterfactuals:** inject trends, level shifts, AR noise | **Step 0:** rule out the hand-crafted differencing (`tta_diff`) |

- Behaviour groups: `trend fail/ok`, `switch fail`, `seasonal ok`, `ACF1 < 0 / > 0.5`, `over-confident / calibrated` (100 windows each)
- One-line Step 0 result: *differencing fires on only 1.6 % of windows. The failures come from the learned network.*
  (backup visual: `output/phase2/figures/tta_diff.png`)

---

## 9 · Results II – Late trends are ignored

**Headline:** *"TiRex-2 follows a long trend but ignores one that starts late."*

- Hero visual: `output/phase2/figures/cf_trend.png`
  - Left/middle: global ramp, all groups follow the identity (pass-through ≈ 0.87–1.0)
  - Right: recent ramp (last 4H), **trend windows ≈ 0 pass-through** vs. seasonal/switch ≈ 0.44–0.52
- Supporting (small): `output/phase2/figures/stl_shapley.png`: failing trend windows rely more on the **residual** for slope (0.42 vs 0.24)
- Notes: explains failure shape (a). In these windows the truth drifts about 5× as far as in `trend ok`, and the model doesn't anticipate it.
  The mean-reversion idea from Phase I (F5) was **not** confirmed (51 % vs 50 %).

---

## 10 · Results II – What the model "knows" inside

**Headline:** *"Switch failures show up in the hidden states. Trend failures don't."*

- Hero visual: `output/phase2/figures/probes.png` (right panel: fail-vs-ok AUC per layer)
  - switch AUC up to **0.95** (layers 6–9), ACF up to 0.87, calibration 0.74, **trend ≈ 0.58**
- Optional visual: `output/phase2/figures/layer_maps.png` (UMAP of hidden states by layer)
- Notes:
  - Probes use dataset-grouped CV, so they cannot work by recognising the dataset
  - Trend failures look like successes inside the model → *the problem is in the input (a late surprise), not a region of the model's space*
  - Honest caveat (one line): attribution methods only partly agree with each other (`method_agreement.png`) and p-values are uncorrected, so these results are hypothesis-generating

---

## 11 · Reflection on AI usage

**Headline:** *"AI widened our ideas but also our blind spots."*

Layout: two columns (✅ helped / ⚠️ hurt) + one "best practice" bar at the bottom.

| ✅ Helped | ⚠️ Hurt |
|---|---|
| Fast brainstorming & hypotheses (H1–H5, Phase II concept) | Idea overload: many plots showing the same thing |
| Caught pipeline pitfalls (unbalanced datasets, baselines, confounds) | Overclaiming: statements stronger than the plots support |
| Large Phase II toolbox (IG, SHAP, probes) implemented quickly | Misread plots: wrong heatmap row/column ("ARCH z = 2.3" was actually trend) |
| | LLMs contradict each other and themselves across chats |
| | Long, hard-to-change code; less ownership of the project |

- Bottom bar (best practice): **"Send the code + the plot + your own reading, then ask 'why?'"**
- Visual idea: the misread heatmap ([ai-interactions/feature_profile.png](ai-interactions/feature_profile.png) if exported) with the AI quote overlaid and the correct row circled
- Phase I comparison (one line): *the human-only pair understood their results more deeply; the AI-aided pair covered more ground*
- Phase II (Team Blue as AI pair): AI drafted the concept (`ai-interactions/phase2.md`). We kept the hypothesis → contrast → counterfactual structure, and **rejected/corrected** claims (H1 not supported, F5 rejected)

---

## 12 · Takeaways

**Headline:** *"Three things we learned about TiRex-2."*

1. **Features, not domains:** seasonality helps, negative ACF1 hurts. Pooled trend effects are a dataset artefact.
2. **It goes flat when surprised:** late-onset trends and level switches are not extrapolated.
3. **Some failures are visible inside, some are not:** switch failures are linearly decodable mid-stack, but trend failures look like successes.

- Visual: three small icons or mini-thumbnails of slides 5, 9, 10
- Close: *"Questions?"*

---

## Backup slides (if asked)

| Topic | Plot |
|---|---|
| Horizon degradation | [team_red/Final.ipynb](team_red/Final.ipynb) cell 11 `plot_term_comparison` |
| Frequency effects (Coastal_T_S vs current_velocity) | [team_red/Final.ipynb](team_red/Final.ipynb) cells 13–14 `plot_freq_comparison` |
| Uncertainty tracks error (ρ ≈ 0.42) | [team_red/Final.ipynb](team_red/Final.ipynb) cell 23 `plot_width_vs_error` |
| Seasonal damping | [team_red/Final.ipynb](team_red/Final.ipynb) cell 30 `plot_seasonal_damping` |
| Attribution method agreement | `output/phase2/figures/method_agreement.png` |
| Lag profiles | `output/phase2/figures/lag_profiles_level.png`, `lag_profiles_slope.png` |
| Gate memory | `output/phase2/figures/gate_memory.png` |
| Level-shift & AR counterfactuals | `output/phase2/figures/cf_level.png`, `cf_ar.png` |
| kNN purity | `output/phase2/figures/knn.png` |
| Example attribution strip | `output/phase2/figures/strip_test.png` |
