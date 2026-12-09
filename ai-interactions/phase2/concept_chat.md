User: # Role
I need you create a concept and plan for implementing visualizations and experiments.

# Task 
The goal is to create visualization to understand the failure modes for the tirex-2 model. As a dataset the TIME Benchmark for time series forecasting is used. First create a concept to use methods like LIME to look inside the model and visualize the results. Then create a concrete plan for implementation. 

# Context
There are the results from phase 1:
#main.ipynb #main.ipynb
The paper from tirex-2: https://arxiv.org/html/2607.01204
The paper form the TIME data:  https://arxiv.org/html/2403.20150v1

This is the the task assignment:

#### Phase II: What did the model learn?

In this phase, you will investigate how the model produces particular predictions or outputs, ideally continuing directly from where Phase 1 left off. For example, try to dig into the behaviors you found in Phase I. This means opening the black box (weights, representations, attention, gradients).

You might compare how different input groups are organized in the learned representation space, or investigate how these representations change from one layer to another. If you train or fine-tune the model yourself, you may also examine when a particular behavior emerges during training or visualize how input representations change across checkpoints. You may use explanation techniques such as saliency maps, attention maps, LIME, SHAP, and K-nearest neighbors, or other techniques. Each pair should use at least two techniques and compare or combine the insights they provide.

The goal is not simply to visualize how the model represents an arbitrary set of examples, but to understand which regions of the representational space are associated with different behaviors or input groups. For example, instead of displaying several saliency maps and describing them individually, you might hypothesize that the model relies more heavily on background information for an error group discovered in Phase I. You would then compare saliency maps across correct and incorrect examples to understand whether this difference is consistent.

An the end give me a summary of question the sepcify the plan and start with the concept

Copilot: I'll start by exploring Phase 1 results and the two papers.

Ran terminal command: cd /home/noah/aiviz; ls -la; ls team_blue team_red ai-interactions; git --no-pager log --oneline | head; python3 -c "
import json
for p in ['team_blue/main.ipynb','team_red/main.ipynb']:
    nb=json.load(open(p))
    print('=====',p,len(nb['cells']))
    for i,c in enumerate(nb['cells']):
        src=''.join(c['source'])
        print(f'--- [{i}] {c[\"cell_type\"]}')
        print(src[:1500])
" > /tmp/nbs.txt; wc -l /tmp/nbs.txt
Tool execution failed: This shell command would modify files outside the session folder and was blocked. Plan mode does not permit changes outside the session folder. Do not implement yet — finish the plan and call `exit_plan_mode` to request approval before making any changes. If the user explicitly asked you to start, suggest switching out of plan mode (Shift+Tab) rather than editing directly.

Ran terminal command: cd /home/noah/aiviz; ls -la; ls team_blue team_red ai-interactions; git --no-pager log --oneline | head; python3 -c "
import json
for p in ['team_blue/main.ipynb','team_red/main.ipynb']:
    nb=json.load(open(p))
    print('=====',p,len(nb['cells']))
    for i,c in enumerate(nb['cells']):
        src=''.join(c['source'])
        print(f'--- [{i}] {c[\"cell_type\"]}')
        print(src[:1500])
" > /home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/nbs.txt; wc -l /home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/nbs.txt

Read []()
Completed with input: {
  "path": "/home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/nbs.txt"
}

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/README.md"
}

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/agent.md"
}

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/ai-interactions/report.md"
}

Read [](), lines 1 to 250
Completed with input: {
  "path": "/home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/nbs.txt",
  "view_range": [
    1,
    250
  ]
}

Read [](), lines 250 to 496
Completed with input: {
  "path": "/home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/nbs.txt",
  "view_range": [
    250,
    496
  ]
}

Now let me look at the environment, model code, and output data layout.

Ran terminal command: cd /home/noah/aiviz; cat pyproject.toml team-info.json workload.json .gitignore .gitmodules ai_reflection_midpoint.md; ls TIME output output/*; ls output/results/TiRex2 | head; du -sh output; ls .venv/lib/python*/site-packages | grep -i -E "tirex|torch|shap|lime|captum|umap|xlstm"

TIME submodule appears empty locally. Let me inspect the tirex2 package internals (hook points for activations/gradients).

Ran terminal command: cd /home/noah/aiviz; ls data 2>&1 | head; P=.venv/lib/python3.12/site-packages/tirex2; find $P -name "*.py" | xargs wc -l | sort -n | tail -30; ls output/results/TiRex2/Coastal_T_S/*/*; ls output/features/Coastal_T_S/*

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/.venv/lib/python3.12/site-packages/tirex2/model/tirex2.py"
}

Read [](), lines 1 to 300
Completed with input: {
  "path": "/home/noah/aiviz/.venv/lib/python3.12/site-packages/tirex2/model/tirex2.py",
  "view_range": [
    1,
    300
  ]
}

Read [](), lines 300 to 535
Completed with input: {
  "path": "/home/noah/aiviz/.venv/lib/python3.12/site-packages/tirex2/model/tirex2.py",
  "view_range": [
    300,
    535
  ]
}

Ran terminal command: cd /home/noah/aiviz/.venv/lib/python3.12/site-packages/tirex2; grep -n "def \|diff\|class " model/component/postprocessor.py | head -60; grep -n "def \|class \|patch_size\|context" model/component/patch_tokenizer.py model/component/scaler.py | head -40; grep -n "class \|def " model/component/variate_mixing_block.py | head -30; find / -name "model-config.yaml" -path "*TiRex*" 2>/dev/null | head -2

Fetched [https://arxiv.org/html/2607.01204](https://arxiv.org/html/2607.01204)
Completed with input: {
  "url": "https://arxiv.org/html/2607.01204",
  "max_length": 12000
}

Stop Terminal Session
Completed with input: {
  "shellId": "3"
}

Fetched [https://arxiv.org/html/2607.01204](https://arxiv.org/html/2607.01204)
Completed with input: {
  "max_length": 10000,
  "start_index": 12000,
  "url": "https://arxiv.org/html/2607.01204"
}

Ran terminal command: cd /home/noah/aiviz; python3 -c "
import json
nb=json.load(open('getting_startet.ipynb'))
for i,c in enumerate(nb['cells']):
    if c['cell_type']=='code': print('---',i); print(''.join(c['source'])[:800])
"; cat .env | sed 's/=.*/=<redacted>/'; ls ~/.cache/huggingface/hub 2>/dev/null; cat output/results/TiRex2/Coastal_T_S/H/short/config.json; .venv/bin/python -c "
import pandas as pd
for f in ['output/data_cube/series_cube_iqr.parquet','output/data_cube/window_cube.parquet']:
    d=pd.read_parquet(f); print(f,d.shape); print(list(d.columns)[:80])
"; head -c 600 output/features/summary.csv

Fetched [https://arxiv.org/html/2403.20150v1](https://arxiv.org/html/2403.20150v1)
Completed with input: {
  "max_length": 3000,
  "url": "https://arxiv.org/html/2403.20150v1"
}

Ran terminal command: cd /home/noah/aiviz; nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | head -3; nproc; free -g | head -2; P=.venv/lib/python3.12/site-packages/tirex2/model/component; grep -n "def forward\|igate\|fgate\|ogate\|return" $P/mlstm_block.py | head -20; grep -n "def forward\|gate" $P/flashrnn_slstm.py | head -15; grep -n "context_len\|future_len\|patch_size\|num_blocks\|recipe" -r .venv/lib/python3.12/site-packages/tirex2/base.py | head

I have enough context. Writing the concept and plan to the session plan file.

Create []()

Insert plan todos and deps
Completed with input: {
  "description": "Insert plan todos and deps",
  "query": "INSERT INTO todos (id, title, description) VALUES\n('setup-data','Setting up data and deps','Download Real-TSF/TIME raw data to data/TIME, init TIME submodule, add captum/statsmodels/umap-learn via uv'),\n('model-io','Building model wrapper and hooks','phase2/model_io.py: load TiRex-2, differentiable forward via _predict(preserve_grad=True), hooks for per-block hidden states and xLSTM gates, log PostProcessor diff flag'),\n('window-rebuild','Reconstructing forecast windows','phase2/windows.py: rebuild context/truth per window from raw TIME; verify against stored predictions.npz on ~20 windows'),\n('group-sampling','Sampling behaviour groups','phase2/groups.py: define G-trend-fail/ok, G-switch-fail, G-season-ok, G-negacf from window_cube; matched within-dataset sampling'),\n('attr-gradient','Computing gradient attributions','phase2/attribution.py: IG and grad x input for scalar targets (median level, slope, interval width, error)'),\n('attr-perturbation','Computing perturbation attributions','phase2/attribution.py: patch occlusion, LIME, KernelSHAP using NaN masking'),\n('attr-stl-shapley','Computing STL-component Shapley','phase2/attribution.py: exact Shapley over {level,trend,seasonal,residual}'),\n('repr-extract','Extracting hidden representations','phase2/representations.py: last-context-token state per block for sampled windows, cached'),\n('repr-analysis','Analysing representation space','UMAP per layer, kNN purity/regression vs feature space, linear probes per layer'),\n('gate-memory','Analysing forget-gate memory','phase2/memory.py: effective memory horizon per layer and group'),\n('counterfactual','Running counterfactual experiments','phase2/counterfactual.py: trend/amplitude/level/noise perturbations, response curves, tta_diff on/off'),\n('plots','Creating phase-2 figures','phase2/plots.py: static + interactive figures listed in concept'),\n('notebooks','Writing team notebooks','team_blue/phase2.ipynb and team_red/phase2.ipynb with narrative comparing techniques'),\n('docs','Documenting phase 2','README section and ai-interactions/phase2.md');\nINSERT INTO todo_deps (todo_id, depends_on) VALUES\n('model-io','setup-data'),('window-rebuild','setup-data'),('window-rebuild','model-io'),\n('group-sampling','window-rebuild'),\n('attr-gradient','group-sampling'),('attr-perturbation','group-sampling'),('attr-stl-shapley','group-sampling'),('repr-extract','group-sampling'),('gate-memory','group-sampling'),\n('repr-analysis','repr-extract'),('counterfactual','model-io'),\n('plots','attr-gradient'),('plots','attr-perturbation'),('plots','attr-stl-shapley'),('plots','repr-analysis'),('plots','gate-memory'),('plots','counterfactual'),\n('notebooks','plots'),('docs','notebooks');"
}

The concept and draft plan are in [plan.md]().

**The concept in brief:**
- **Model facts that decide which methods make sense:**
  - With univariate input, TiRex-2's variate-mixer attention has only one token per group, so attention maps won't tell you anything.
  - What is worth looking at: the hidden states of each block, the xLSTM forget and input gates, and gradients.
  - The model treats NaN as "missing", so hiding a patch with NaN is a natural, realistic perturbation for LIME and SHAP.
  - A fixed, non-learned rule (`tta_diff`) detects trends and differences the series before the model sees it. It may explain part of the flat-lining and mean-reversion failures, so every analysis should record whether it fired.
- **Approach:** define behaviour groups from Phase 1 (trend failures, level-switch failures, good seasonal fits, negative ACF1), then compare failing and successful windows *within the same dataset*. Phase 1 showed that pooled comparisons are mostly differences between datasets.
- **Hypotheses and the techniques paired with each:**
  - **H1 – Failures rely only on the most recent input:** Integrated Gradients, LIME/KernelSHAP over context patches, and how long the forget gates keep information.
  - **H2 – Which signal component drives the forecast:** exact Shapley values over the STL components (level, trend, season, residual), cross-checked with gradients split by component. This ties results directly to the Phase 1 feature axes.
  - **H3 – Failures sit in a distinct region of the model's internal space:** UMAP of hidden states per layer, k-NN comparison against the Phase 1 feature space, and linear probes per layer.
  - **H4 – Causal check:** add trends, scale seasonal amplitude, shift levels and add noise, with the differencing rule on and off.
- **Implementation:** a shared `phase2/` package plus one notebook per team. It starts with a check that we can reproduce the stored predictions. The plan has 14 tracked steps.

**Two things I noticed:**
- The TIME link you gave (2403.20150) is actually the TFB paper. TIME is 2602.12147. TFB is still useful because the feature definitions come from it.
- The raw data (`data/TIME`) and the `TIME` submodule aren't present locally, so they need to be downloaded first.

These questions will pin down the plan:

Ask User
Completed with input: {
  "message": "Please specify the plan (concept summarized above, full version in plan.md).",
  "requestedSchema": {
    "properties": {
      "team_split": {
        "type": "string",
        "title": "1. How should work be split between the two pairs (each needs ≥2 techniques)?",
        "oneOf": [
          {
            "const": "by_track",
            "title": "Blue = attribution (IG + LIME/SHAP + STL-Shapley); Red = representations (UMAP + kNN + probes + gates); shared infra"
          },
          {
            "const": "by_finding",
            "title": "Each pair digs into its own Phase-1 findings with its own technique pair"
          },
          {
            "const": "single",
            "title": "One joint implementation, no split"
          }
        ],
        "default": "by_track"
      },
      "failure_modes": {
        "type": "array",
        "title": "2. Which Phase-1 behaviours to prioritise?",
        "items": {
          "type": "string",
          "enum": [
            "Trend failures / flat at last value (F4a, F7)",
            "Mean-reversion prior (F5)",
            "Level-switching flat-lining (F4b, F6)",
            "Seasonal amplitude damping (F6)",
            "Negative ACF1 errors (F1)",
            "Uncertainty over-confidence (F8)",
            "Horizon degradation (F9)"
          ]
        },
        "default": [
          "Trend failures / flat at last value (F4a, F7)",
          "Mean-reversion prior (F5)",
          "Level-switching flat-lining (F4b, F6)",
          "Seasonal amplitude damping (F6)"
        ]
      },
      "terms": {
        "type": "string",
        "title": "3. Forecast-term scope",
        "enum": [
          "short only",
          "short first, medium/long as extension",
          "all terms"
        ],
        "default": "short first, medium/long as extension"
      },
      "sample_budget": {
        "type": "integer",
        "title": "4. Approx. windows per behaviour group",
        "default": 150
      },
      "dependencies": {
        "type": "string",
        "title": "5. Libraries",
        "oneOf": [
          {
            "const": "libs",
            "title": "Add captum, shap, lime, statsmodels, umap-learn"
          },
          {
            "const": "minimal",
            "title": "Minimal: statsmodels + umap-learn, implement IG/LIME/SHAP ourselves (transparent)"
          }
        ],
        "default": "minimal"
      },
      "deliverable": {
        "type": "string",
        "title": "6. Deliverable format",
        "oneOf": [
          {
            "const": "pkg_nb_interactive",
            "title": "Shared phase2/ package + per-team notebooks, interactive plotly/ipywidgets explorer"
          },
          {
            "const": "pkg_nb_static",
            "title": "Shared package + notebooks, static matplotlib only"
          }
        ],
        "default": "pkg_nb_interactive"
      },
      "diff_handling": {
        "type": "boolean",
        "title": "7. Run key analyses both with tta_diff on (official) and off (ablation)?",
        "default": true
      },
      "counterfactual": {
        "type": "boolean",
        "title": "8. Include counterfactual/synthetic experiments (H4)?",
        "default": true
      },
      "compute": {
        "type": "string",
        "title": "9. Where will heavy runs execute?",
        "enum": [
          "Local RTX 3070 (8 GB)",
          "Other GPU/cluster"
        ],
        "default": "Local RTX 3070 (8 GB)"
      },
      "docs": {
        "type": "string",
        "title": "10. Should the concept/plan also be written into ai-interactions/phase2.md? Anything else to add?",
        "default": "Yes, write concept there"
      }
    }
  }
}

Updating the plan with your answers.

Ran terminal command: cd /home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56 && python3 - <<'EOF'
p='plan.md'; s=open(p).read()
s=s.replace("""| (optional) G-overconf | windows with narrow interval but high error | F8 |

Sample size: ~100–200 windows per group, stratified by dataset (cap per dataset) → ~800–1200 windows total. Short term first (cheapest, most windows), medium/long as extension (F9).""",
"""| G-overconf | narrow 80 % interval (low width decile within config) but high error, vs. matched well-calibrated windows | F8 |

Scope (confirmed): **short term only**. Seasonal amplitude damping and horizon degradation are deprioritised (damping only as side-product of G-switch-fail flat-lining).
Sample size: start with **100 windows per group** (≈600 total, stratified, max ~15 per dataset); after a runtime benchmark of LIME/SHAP on the GPU, scale up (target 150–200/group) if feasible. Same sample set reused by all techniques so results are directly comparable.""")
s=s.replace("""* T8 Controlled perturbations of real windows and synthetic series: add linear trend of slope s, scale seasonal amplitude by a, add level shift, add noise.""",
"""* T8 Controlled perturbations of real windows and synthetic series: add linear trend of slope s, add level shift / regime switch near the end of context (structural break → F8 over-confidence), add noise, flip sign of ACF1 structure (F1).""")
s=s.replace("""Measure response curves: predicted slope vs. input slope (mean-reversion = slope < 0 or < identity), output vs. input amplitude (damping), flat-line probability vs. noise level.""",
"""Measure response curves: predicted slope vs. input slope (mean-reversion = slope < 0 or < identity), interval width vs. break size (does uncertainty react?), flat-line probability vs. noise level.""")
s=s.replace("""### 2.1 Structure (proposed)""","""### 2.0 Step 0 – Does `tta_diff` matter? (gating experiment, confirmed)
Before any XAI work: run all sampled windows with `tta_diff=True` vs. `False`, log the trend-detection flag, and compare MASE / slope / flat-share per group.
* If the diff path fires rarely or changes little → analyse only the official setting (diff on).
* If it fires often in failure groups (likely G-trend-fail / F5) → it becomes a finding itself, and attributions/representations are computed for both settings (note: with diff on, the network sees the differenced series, so attributions are on differences).

### 2.1 Structure (confirmed: one joint implementation, no team split)""")
s=s.replace("""team_blue/phase2.ipynb        # pair-specific analyses + narrative
team_red/phase2.ipynb""","""phase2.ipynb                  # joint notebook: narrative per hypothesis, comparing/combining techniques
                              # (+ interactive plotly/ipywidgets representation explorer)""")
s=s.replace("""* New dependencies (to confirm): `captum` (IG), `statsmodels` (STL), `umap-learn`; LIME/KernelSHAP can be implemented with sklearn (small, transparent) or via `lime`/`shap`.""",
"""* New dependencies (confirmed): `captum` (IG, occlusion), `shap` (KernelSHAP), `lime` (LimeBase with custom patch-masking), `statsmodels` (STL), `umap-learn` — added via `uv add`.""")
import re
s=s[:s.index("### 2.3 Todos")]+"""### 2.3 Todos (tracked in SQL)
1. `docs-concept` – write the concept (section 1) into `ai-interactions/phase2.md`.
2. `setup-data` – download TIME raw data + submodule, `uv add captum shap lime statsmodels umap-learn`.
3. `model-io` – model wrapper, hooks for block states & gates, diff-flag logging.
4. `window-rebuild` – reconstruct windows + reproduction check vs. stored predictions.
5. `group-sampling` – 6 behaviour groups (short term), matched within-dataset sampling.
6. `tta-diff-check` – gating experiment diff on/off; decide analysis setting.
7. `attr-gradient` – IG / grad×input with multiple scalar targets (captum).
8. `attr-perturbation` – patch occlusion, LIME, KernelSHAP (NaN masking) + runtime benchmark → final sample size.
9. `attr-stl-shapley` – decomposition Shapley.
10. `repr-extract` – hidden states per block for all sampled windows.
11. `repr-analysis` – UMAP per layer, kNN analysis, linear probes.
12. `gate-memory` – forget-gate effective memory.
13. `counterfactual` – trend / break / noise response curves.
14. `plots` – static + interactive figures.
15. `notebook` – joint `phase2.ipynb` narrative per hypothesis, comparing techniques.
16. `docs` – README section, update `ai-interactions/phase2.md` with results.

## 3. Decisions (confirmed)
* One joint implementation (no team split).
* Prioritised: F4a/F7 trend failures, F5 mean reversion, F4b level-switch flat-lining, F1 negative ACF1, F8 over-confidence. Short term only.
* Libraries: captum, shap, lime, statsmodels, umap-learn.
* Interactive deliverable (plotly + ipywidgets) on top of static figures.
* `tta_diff`: first test its influence, then decide.
* Counterfactual experiments included. Compute: local RTX 3070.
"""
open(p,'w').write(s)
EOF
grep -n "G-overconf\|Step 0\|joint" plan.md | head

Sync todos with updated plan
Completed with input: {
  "description": "Sync todos with updated plan",
  "query": "UPDATE todos SET id='notebook', title='Writing joint notebook', description='phase2.ipynb (repo root) with narrative per hypothesis comparing/combining techniques + interactive explorer' WHERE id='notebooks';\nUPDATE todo_deps SET todo_id='notebook' WHERE todo_id='notebooks';\nUPDATE todo_deps SET depends_on='notebook' WHERE depends_on='notebooks';\nUPDATE todos SET description='Download Real-TSF/TIME raw data to data/TIME, init TIME submodule, uv add captum shap lime statsmodels umap-learn' WHERE id='setup-data';\nUPDATE todos SET description='Define G-trend-fail/ok, G-switch-fail, G-season-ok, G-negacf, G-overconf (short term only) from window_cube; matched within-dataset sampling, start 100/group' WHERE id='group-sampling';\nUPDATE todos SET description='Patch occlusion, LIME, KernelSHAP using NaN masking; runtime benchmark to finalise sample size' WHERE id='attr-perturbation';\nUPDATE todos SET description='Trend slope / structural break / noise / ACF perturbations, response curves' WHERE id='counterfactual';\nINSERT INTO todos (id,title,description) VALUES\n('docs-concept','Writing concept to phase2.md','Write concept section of plan into ai-interactions/phase2.md'),\n('tta-diff-check','Checking tta_diff influence','Run sampled windows with tta_diff on/off, log trend-detection flag, compare MASE/slope/flat-share per group; decide analysis setting');\nINSERT INTO todo_deps VALUES ('tta-diff-check','group-sampling'),\n('attr-gradient','tta-diff-check'),('attr-perturbation','tta-diff-check'),('attr-stl-shapley','tta-diff-check'),('repr-extract','tta-diff-check'),('gate-memory','tta-diff-check');\nSELECT id FROM todos;"
}
Tool execution failed: SQL Error after statement 1 (UPDATE): Error: FOREIGN KEY constraint failed

Recreate notebook todo safely
Completed with input: {
  "description": "Recreate notebook todo safely",
  "query": "INSERT INTO todos (id,title,description) VALUES\n('notebook','Writing joint notebook','phase2.ipynb (repo root) with narrative per hypothesis comparing/combining techniques + interactive explorer'),\n('docs-concept','Writing concept to phase2.md','Write concept section of plan into ai-interactions/phase2.md'),\n('tta-diff-check','Checking tta_diff influence','Run sampled windows with tta_diff on/off, log trend-detection flag, compare MASE/slope/flat-share per group; decide analysis setting');\nUPDATE todo_deps SET todo_id='notebook' WHERE todo_id='notebooks';\nUPDATE todo_deps SET depends_on='notebook' WHERE depends_on='notebooks';\nDELETE FROM todos WHERE id='notebooks';\nUPDATE todos SET description='Download Real-TSF/TIME raw data to data/TIME, init TIME submodule, uv add captum shap lime statsmodels umap-learn' WHERE id='setup-data';\nUPDATE todos SET description='Define G-trend-fail/ok, G-switch-fail, G-season-ok, G-negacf, G-overconf (short term only) from window_cube; matched within-dataset sampling, start 100/group' WHERE id='group-sampling';\nUPDATE todos SET description='Patch occlusion, LIME, KernelSHAP using NaN masking; runtime benchmark to finalise sample size' WHERE id='attr-perturbation';\nUPDATE todos SET description='Trend slope / structural break / noise / ACF perturbations, response curves' WHERE id='counterfactual';\nINSERT INTO todo_deps VALUES ('tta-diff-check','group-sampling'),\n('attr-gradient','tta-diff-check'),('attr-perturbation','tta-diff-check'),('attr-stl-shapley','tta-diff-check'),('repr-extract','tta-diff-check'),('gate-memory','tta-diff-check');\nSELECT id FROM todos;"
}

Present plan
Completed with input: {
  "summary": "**Concept:** test Phase-1 failure modes inside TiRex-2 by comparing failing vs. successful windows *within the same dataset*, using an attribution view + a representation view + a counterfactual check per hypothesis.\n\n- **Model insight:** univariate ⇒ attention is trivial; use per-block hidden states, xLSTM forget gates, gradients. NaN-masking is an in-distribution perturbation for LIME/SHAP. Non-learned `tta_diff` trend-differencing may drive trend/mean-reversion failures.\n- **Groups (short term only):** trend-fail vs. trend-ok, level-switch flat-lining, seasonal-ok, negative ACF1, over-confident intervals (~100/group, scaled after benchmark).\n- **Hypotheses/techniques:**\n  - H1 short memory in failures – Integrated Gradients (captum) + LIME/KernelSHAP over patches + forget-gate memory\n  - H2 component reliance – exact STL-component Shapley + IG per component\n  - H3 failures = region in hidden space – UMAP per layer + kNN (vs. feature space) + linear probes\n  - H4 causal – trend/break/noise counterfactual response curves\n- **Step 0:** gate experiment `tta_diff` on/off → decide analysis setting.\n- **Deliverables:** shared `phase2/` package, one joint `phase2.ipynb` with static + interactive (plotly/ipywidgets) explorer, cache in `output/phase2/`, concept written to `ai-interactions/phase2.md`.\n- **Prereqs:** download TIME raw data + submodule; `uv add captum shap lime statsmodels umap-learn`; verify window reconstruction against stored predictions.",
  "recommendedAction": "interactive"
}

Plan approved — starting implementation. First: write the concept doc and set up data/dependencies.

Ran terminal command: cd /home/noah/aiviz; sed -n 1,80p team_blue/data_cube.py; git submodule status; cat .env | cut -d= -f1

Ran terminal command: cd /home/noah/aiviz; git submodule update --init 2>&1 | tail -3; ls TIME; ls TIME/experiments | head; .venv/bin/python -c "
from huggingface_hub import HfApi
info=HfApi().dataset_info('Real-TSF/TIME', files_metadata=True)
print(sum((s.size or 0) for s in info.siblings)/1e9,'GB', len(info.siblings))
"

Ran terminal command: cd /home/noah/aiviz; ls TIME/experiments; ls TIME/src/timebench; cd TIME && git --no-pager log --oneline -3

Submodule has the TiRex-2 runner. Downloading TIME raw data (~220 MB) and reading the runner in parallel.

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/TIME/experiments/tirex2_model.py"
}

Ran terminal command: cd /home/noah/aiviz; .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='Real-TSF/TIME', repo_type='dataset', local_dir='data/TIME')
" 2>&1 | tail -2; ls data/TIME | head; du -sh data/TIME

Ran terminal command: cd /home/noah/aiviz/TIME/src/timebench/evaluation; grep -n "def \|windows\|distance\|split\|to_univariate" data.py | head -80

Ran terminal command: cd /home/noah/aiviz/TIME/src/timebench/evaluation; sed -n 180,200p data.py; sed -n 300,312p data.py; sed -n 366,380p data.py

While the download runs, I'll write the concept into [phase2.md]().

Ran terminal command: cd /home/noah/aiviz; S=/home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/plan.md; { echo "# Phase II – What did TiRex-2 learn? (Concept)"; echo; echo "> Concept for opening the black box of TiRex-2 on the TIME benchmark, building directly on the Phase I findings. Implementation lives in \`phase2/\` and \`phase2.ipynb\`; results are appended at the end of this file."; echo; awk '/^## 0\. Starting point/{p=1} /^## 2\. Implementation plan/{p=0} p' $S; } > ai-interactions/phase2.md; wc -l ai-interactions/phase2.md

Read Terminal
Completed with input: {
  "shellId": "dl",
  "delay": 20
}

Data downloaded. Adding dependencies.

Ran terminal command: cd /home/noah/aiviz; uv add captum shap lime statsmodels umap-learn plotly 2>&1 | tail -8

Update todo statuses
Completed with input: {
  "description": "Update todo statuses",
  "query": "UPDATE todos SET status='done' WHERE id IN ('docs-concept','setup-data'); UPDATE todos SET status='in_progress' WHERE id IN ('model-io','window-rebuild');"
}

Now the model internals: block structure, scaler, postprocessor trend detection, and load_model.

Ran terminal command: cd /home/noah/aiviz/.venv/lib/python3.12/site-packages/tirex2; sed -n 240,322p model/component/postprocessor.py; sed -n 20,70p model/component/scaler.py; sed -n 89,240p model/component/variate_mixing_block.py

Loading the model to inspect its config and module tree.

Ran terminal command: cd /home/noah/aiviz; uv run python -c "
import torch
from tirex2 import load_model
m=load_model('NX-AI/TiRex-2', device='cuda')
print(type(m))
print({k:getattr(m,k) for k in ['context_len','future_len','input_patch_size','embedding_dim','tta_diff','tta_sign_flip']})
print(m.postprocessor.cfg); print(m.scaler.__dict__); print(m.tokenizer.__dict__)
print(m.stack_config.recipe)
print(m.stack[0]); print(m.stack[1].time_mixer)
print(sum(p.numel() for p in m.parameters()))
" 2>&1 | tail -120

Key facts: 64 context patches × 32 steps, 10 future patches, 12 blocks alternating mLSTM/sLSTM. Checking mLSTM gate math (for exact memory-decay extraction) and the `.env` device used in Phase 1.

Ran terminal command: cd /home/noah/aiviz; grep CUDA .env; P=.venv/lib/python3.12/site-packages/tirex2/model/component; sed -n 100,150p $P/mlstm_block.py; grep -n "def soft_cap" -A6 -r $P | head; sed -n 1,80p $P/bi_xlstm.py | grep -n "def \|fwd_cell\|rev_cell\|target_mask" ; grep -n "normalize_siging\|logsigmoid" -r .venv/lib/python3.12/site-packages/mlstm_kernels/torch/backend_module.py 2>/dev/null | head

Ran terminal command: cd /home/noah/aiviz; P=.venv/lib/python3.12/site-packages/tirex2/model/component; grep -n "import\|soft_cap" $P/mlstm_block.py | head -20; sed -n 80,160p $P/bi_xlstm.py

Phase 1 ran on CPU; I'll use the GPU and verify that it reproduces the stored predictions. Writing the core model wrapper and window loader.

Create []()
Completed with input: {
  "path": "/home/noah/aiviz/phase2/__init__.py",
  "file_text": "\"\"\"Phase II: opening the TiRex-2 black box on the TIME benchmark.\"\"\"\n\nfrom pathlib import Path\n\nROOT = Path(__file__).resolve().parent.parent\nCACHE_DIR = ROOT / \"output\" / \"phase2\"\nCACHE_DIR.mkdir(parents=True, exist_ok=True)\n"
}
Tool execution failed: Parent directory does not exist

Create []()
Completed with input: {
  "path": "/home/noah/aiviz/phase2/model_io.py",
  "file_text": "\"\"\"TiRex-2 access for explainability: differentiable forecasts, hidden states, mLSTM gates.\n\nTiRex-2 internals relevant here (see tirex2/model/tirex2.py):\n* PostProcessor: rule-based trend detection (OLS z-slope * len >= 1.5 and R^2 >= 0.87 over the\n  whole context); detected series are first-differenced before entering the network (tta_diff).\n* Scaler: instance standardisation + arcsinh over the last ``context_len`` steps.\n* Tokenizer: non-overlapping patches of 32 steps; context_len=2048 -> 64 context patches,\n  future_len=320 -> 10 future patches (NaN-filled, the model writes its forecast there).\n* 12 blocks alternating mLSTM / sLSTM time mixers; the variate-mixer attention is trivial for\n  univariate inputs (a single token per group).\n\"\"\"\n\nfrom __future__ import annotations\n\nfrom contextlib import contextmanager\nfrom functools import cache\n\nimport numpy as np\nimport torch\nfrom tirex2 import TimeseriesType, load_model\nfrom xlstm.xlstm_large.model import soft_cap\n\nQUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])\nMEDIAN = 4\nPATCH = 32\nCONTEXT_LEN = 2048\nN_CTX_PATCHES = CONTEXT_LEN // PATCH\n\n\ndef default_device() -> str:\n    return \"cuda\" if torch.cuda.is_available() else \"cpu\"\n\n\n@cache\ndef get_model(device: str | None = None):\n    model = load_model(\"NX-AI/TiRex-2\", device=device or default_device())\n    model.eval()\n    return model\n\n\ndef _as_batch(contexts, device) -> list[TimeseriesType]:\n    out = []\n    for c in contexts:\n        t = c if isinstance(c, torch.Tensor) else torch.as_tensor(np.asarray(c, dtype=np.float32))\n        out.append(TimeseriesType(target=t.reshape(1, -1).to(device), past_covariates=None, future_covariates=None))\n    return out\n\n\ndef forecast(\n    contexts,\n    prediction_length: int,\n    tta_diff: bool = True,\n    batch_size: int = 64,\n    device: str | None = None,\n) -> np.ndarray:\n    \"\"\"Quantile forecasts, shape [B, 9, prediction_length] (no gradients).\"\"\"\n    model = get_model(device)\n    dev = next(model.parameters()).device\n    out = []\n    for s in range(0, len(contexts), batch_size):\n        batch = _as_batch(contexts[s : s + batch_size], dev)\n        with torch.no_grad():\n            preds = model._predict(batch, prediction_length, tta_diff=tta_diff)\n        out.extend(p[0].float().cpu().numpy() for p in preds)\n    return np.stack(out)\n\n\ndef forecast_torch(contexts: list[torch.Tensor], prediction_length: int, tta_diff: bool = True) -> torch.Tensor:\n    \"\"\"Differentiable forecast; ``contexts`` are 1-D tensors (may require grad). Returns [B, 9, H].\"\"\"\n    model = get_model()\n    dev = next(model.parameters()).device\n    batch = [TimeseriesType(target=c.reshape(1, -1).to(dev), past_covariates=None, future_covariates=None) for c in contexts]\n    preds = model._predict(batch, prediction_length, tta_diff=tta_diff, preserve_grad=True)\n    return torch.stack([p[0] for p in preds])\n\n\ndef trend_flags(contexts) -> list[bool]:\n    \"\"\"Whether the PostProcessor would difference each series (tta_diff path).\"\"\"\n    model = get_model()\n    return [bool(model.postprocessor._detect_trends(torch.as_tensor(np.asarray(c, dtype=np.float32)).reshape(1, -1))[0]) for c in contexts]\n\n\n@contextmanager\ndef _capture_gates():\n    \"\"\"Capture soft-capped mLSTM input/forget-gate pre-activations of every forward cell.\"\"\"\n    model = get_model()\n    records: dict[int, dict[str, torch.Tensor]] = {}\n    handles = []\n    for idx, block in enumerate(model.stack):\n        cell = block.time_mixer.fwd_cell\n        if not hasattr(cell, \"fgate_preact\"):\n            continue\n        cap = cell.config.gate_soft_cap\n        records[idx] = {}\n\n        def make(name, i=idx, c=cap):\n            def hook(_m, _inp, out):\n                records[i][name] = soft_cap(out, cap_value=c).detach().float().cpu()\n            return hook\n\n        handles.append(cell.igate_preact.register_forward_hook(make(\"i\")))\n        handles.append(cell.fgate_preact.register_forward_hook(make(\"f\")))\n    try:\n        yield records\n    finally:\n        for h in handles:\n            h.remove()\n\n\ndef internals(contexts, prediction_length: int, tta_diff: bool = True, gates: bool = False) -> dict:\n    \"\"\"Run the network and return per-block token states (and optionally mLSTM gates).\n\n    Returns dict with\n      states: [B, n_blocks + 1, L, D] float16 (index 0 = input embedding, i = after block i)\n      last_ctx_token: index of the last token holding observed context\n      gates: {block_idx: {\"i\": [B, L, H], \"f\": [B, L, H]}} if requested\n    \"\"\"\n    model = get_model()\n    dev = next(model.parameters()).device\n    batch_ts = _as_batch(contexts, dev)\n    with torch.no_grad():\n        pl, batch, _, _ = model._prepare_input(batch_ts, prediction_length, tta_diff)\n        with _capture_gates() if gates else _null() as gate_rec:\n            x, gv, tm, kcm, _, _ = model._prepare_forward(batch)\n            states = [x.detach().half().cpu()]\n            for x in model._forward_layerwise(x, gv, tm, kcm):\n                states.append(x.detach().half().cpu())\n    L = states[0].shape[1]\n    # sequence = [..., 64 context patches | 10 future patches]; future part is right-padded to 320\n    last_ctx = L - (model.future_len // PATCH) - 1\n    out = {\"states\": torch.stack(states, 1).numpy(), \"last_ctx_token\": last_ctx}\n    if gates:\n        out[\"gates\"] = {k: {g: v.numpy() for g, v in d.items()} for k, d in gate_rec.items()}\n    return out\n\n\n@contextmanager\ndef _null():\n    yield None\n\n\ndef mlstm_memory_weights(i_gate: np.ndarray, f_gate: np.ndarray, t: int) -> np.ndarray:\n    \"\"\"Normalised weight of each earlier token s<=t in the mLSTM memory at token t.\n\n    In the mLSTM, C_t = sum_s exp(i_s + sum_{s<k<=t} logsigmoid(f_k)) v_s k_s^T, so this decay\n    matrix row tells how much each past patch can contribute to the state read at token t.\n    i_gate, f_gate: [L, H] -> returns [t+1, H] (rows sum to 1 per head).\n    \"\"\"\n    logf = -np.logaddexp(0.0, -f_gate[: t + 1])  # logsigmoid\n    cum = np.cumsum(logf[::-1], axis=0)[::-1]  # sum_{k>=s} logf_k\n    decay = cum - logf[: t + 1] * 0  # include f_s..f_t\n    decay = np.concatenate([cum[1:], np.zeros((1, cum.shape[1]))], axis=0)  # sum_{s<k<=t}\n    logw = i_gate[: t + 1] + decay\n    logw -= logw.max(axis=0, keepdims=True)\n    w = np.exp(logw)\n    return w / w.sum(axis=0, keepdims=True)\n"
}
Tool execution failed: Parent directory does not exist

Ran terminal command: mkdir -p /home/noah/aiviz/phase2 && printf '"""Phase II: opening the TiRex-2 black box on the TIME benchmark."""\n\nfrom pathlib import Path\n\nROOT = Path(__file__).resolve().parent.parent\nCACHE_DIR = ROOT / "output" / "phase2"\nCACHE_DIR.mkdir(parents=True, exist_ok=True)\n' > /home/noah/aiviz/phase2/__init__.py

Create []()

Create []()

Now the reproduction check: rebuild 30 random short-term windows, run on GPU, compare to stored predictions; also test gradient flow.

Ran terminal command: cd /home/noah/aiviz; cat > /tmp/p2_check.py <<'EOF'
import numpy as np, torch, time
from phase2 import windows as W, model_io as M
wc = W.load_window_cube("short")
print("short windows", len(wc), "H values:", sorted(wc.prediction_length.unique()))
rows = wc.sample(30, random_state=0)
errs=[]
for r in rows.itertuples():
    w = W.get_window(r)
    H = len(w.truth)
    f = M.forecast([w.context], H)[0]
    rel = np.abs(f - w.stored).max() / (np.abs(w.stored).max() + 1e-9)
    mase = np.nanmean(np.abs(f[4]-w.truth))/w.mase_scale
    errs.append((rel, mase, r.MASE, M.trend_flag(w.context), len(w.context)))
e=np.array(errs, dtype=float)
print("max rel diff", e[:,0].max(), "median", np.median(e[:,0]))
print("MASE recomputed vs cube corr", np.corrcoef(e[:,1], e[:,2])[0,1], np.abs(e[:,1]-e[:,2]).max())
print("trend flag share", e[:,3].mean(), "ctx len median", np.median(e[:,4]))
# gradient
w = W.get_window(rows.iloc[0])
c = torch.tensor(w.context[-3000:], requires_grad=True)
t=time.time(); out = M.forecast_torch([c], len(w.truth)); out[0,4].mean().backward()
print("grad ok", c.grad.abs().sum().item()>0, "nonzero range", (c.grad!=0).nonzero().min().item(), len(c), time.time()-t)
EOF
uv run python /tmp/p2_check.py 2>&1 | grep -v Warning | tail -15

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python /tmp/p2_check.py 2>&1 | grep -v Warning | tail -15

The Triton mLSTM kernels don't work with the installed Triton. Trying a workaround: build the model with the CPU (pure-PyTorch) kernels, then move it to CUDA.

Ran terminal command: cd /home/noah/aiviz; cat > /tmp/p2_dev.py <<'EOF'
import torch, time
from tirex2 import load_model, TimeseriesType
for dev in ["cpu","cuda"]:
    m = load_model("NX-AI/TiRex-2", device="cpu"); m.eval()
    if dev=="cuda": m.to("cuda")
    x=[TimeseriesType(target=torch.sin(torch.arange(3000.)/8).reshape(1,-1).to(dev)+0.01*i, past_covariates=None, future_covariates=None) for i in range(64)]
    with torch.no_grad():
        m._predict(x[:2],24); t=time.time(); y=m._predict(x,24); 
    if dev=="cuda": torch.cuda.synchronize()
    print(dev, "64 series", time.time()-t, y[0][0,4,:3])
EOF
PYTHONPATH=. uv run python /tmp/p2_dev.py 2>&1 | grep -v Warn | tail -5

Native kernels on CUDA work, give identical output, and run about 14× faster than on CPU. Updating `get_model` to use that path.

Edit []()

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python /tmp/p2_check.py 2>&1 | grep -v Warn | tail -8

Stored-prediction indexing is off. Checking the `predictions.npz` layout.

Ran terminal command: cd /home/noah/aiviz; uv run python -c "
import numpy as np, json, glob
for p in glob.glob('output/results/TiRex2/*/*/short/predictions.npz')[:6]:
    d=np.load(p); c=json.load(open(p.replace('predictions.npz','config.json')))
    print(p.split('/')[3:5], {k:d[k].shape for k in d.files}, c['num_series'], c['num_windows'], c['num_variates'], c['prediction_length'])
"; grep -n "predictions_quantiles\|shape\|transpose" TIME/src/timebench/evaluation/saver.py | head -20

Edit []()

Edit []()

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python /tmp/p2_check.py 2>&1 | grep -v -i "warn\|Fetch" | tail -8

Reproduction matches (max relative diff 5e-4, and recomputed MASE matches the cube). The gradient contains NaNs, so I'm debugging that next.

Ran terminal command: cd /home/noah/aiviz; cat > /tmp/p2_grad.py <<'EOF'
import numpy as np, torch
from phase2 import windows as W, model_io as M
wc = W.load_window_cube("short"); r = wc.sample(30, random_state=0).iloc[0]
w = W.get_window(r)
c = torch.tensor(w.context[-2048:], requires_grad=True)
out = M.forecast_torch([c], len(w.truth)); out[0,4].mean().backward()
g=c.grad; print("nan", torch.isnan(g).sum().item(), "nonnan nonzero", ((g!=0)&~torch.isnan(g)).sum().item(), "ctx nan", np.isnan(w.context[-2048:]).sum())
print(torch.where(torch.isnan(g))[0][:20])
EOF
PYTHONPATH=. uv run python /tmp/p2_grad.py 2>&1 | grep -v -i "warn\|Fetch" | tail -4

The NaN comes from `Scaler.scale`: `nanmean((x-loc)**2)` back-propagates NaN·0 through the NaN padding. I'll swap in a grad-safe scaler that computes the same values.

Edit []()

Edit []()

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python /tmp/p2_grad.py 2>&1 | grep -v -i "warn\|Fetch" | tail -3; PYTHONPATH=. uv run python /tmp/p2_check.py 2>&1 | grep "max rel"

Still NaN somewhere else. Using anomaly detection to locate it.

Ran terminal command: cd /home/noah/aiviz; sed -i 's/^out = M.forecast_torch/with torch.autograd.detect_anomaly():\n  out = M.forecast_torch/; s/^out\[0,4\]/  out[0,4]/' /tmp/p2_grad.py; cat /tmp/p2_grad.py | sed -n 5,8p; PYTHONPATH=. uv run python /tmp/p2_grad.py 2>&1 | grep -v -i "Fetch" | grep -B2 -A2 "File.*tirex2\|RuntimeError\|Error" | head -40

`asinh` at the NaN positions also back-propagates NaN. Fix: run all the arithmetic on zero-filled values and put the NaNs back at the end.

Edit []()

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python /tmp/p2_grad.py 2>&1 | grep -E "^nan|RuntimeError|Error detected"; PYTHONPATH=. uv run python /tmp/p2_check.py 2>&1 | grep "max rel"

Update todo progress
Completed with input: {
  "description": "Update todo progress",
  "query": "UPDATE todos SET status='done' WHERE id IN ('model-io','window-rebuild'); UPDATE todos SET status='in_progress' WHERE id='group-sampling';"
}

Create []()

Ran terminal command: cd /home/noah/aiviz; time PYTHONPATH=. uv run python -c "
from phase2 import groups as G
t=G.build_behaviour_table('short')
print(t.shape); print(t.describe().T.round(2).to_string())
g=G.define_groups(t); print(g.sum())
for c,(a,b) in G.CONTRASTS.items():
    print(c, 'shared datasets', len(set(t.loc[g[a],'dataset'])&set(t.loc[g[b],'dataset'])), 'a datasets', t.loc[g[a],'dataset'].nunique())
print('trend flag share per group'); print({k: round(t.loc[g[k],'trend_flag'].mean(),3) for k in g})
" 2>&1 | grep -v -i "warn\|fetch"

Create []()

Ran terminal command: cd /home/noah/aiviz; time PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P
s=P.load_sample(100)
print(s.groupby('group').agg(n=('uid','size'), datasets=('dataset','nunique'), mase=('MASE','median')))
print('unique windows', s.uid.nunique())
d=P.tta_diff_check(s).merge(s[['uid','group']], on='uid')
print(d.groupby('group').agg(flag=('trend_flag','mean'), mase_on=('MASE_on','median'), mase_off=('MASE_off','median'), changed=('max_abs_diff', lambda x:(x>1e-3).mean())).round(3))
f=d[d.trend_flag]; print('flagged windows', f.uid.nunique()); print(f[['MASE_on','MASE_off','width_on','width_off']].median().round(3))
" 2>&1 | grep -v -i "warn\|fetch"

Edit []()

Ran terminal command: cd /home/noah/aiviz; time PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P, groups as G
t=G.build_behaviour_table('short'); print('flagged in population', t.trend_flag.sum(), t.trend_flag.mean().round(4))
d=P.flagged_population_check()
d['better_off']=d.MASE_off<d.MASE_on
print(len(d), d[['MASE_on','MASE_off','width_on','width_off']].median().round(3).to_dict(), 'share better off', d.better_off.mean().round(3))
print(d.groupby('dataset').agg(n=('uid','size'), on=('MASE_on','median'), off=('MASE_off','median')).sort_values('n',ascending=False).head(10).round(3))
" 2>&1 | grep -v -i "warn\|fetch"

Mark sampling and diff check done
Completed with input: {
  "description": "Mark sampling and diff check done",
  "query": "UPDATE todos SET status='done' WHERE id IN ('group-sampling','tta-diff-check'); UPDATE todos SET status='in_progress' WHERE id IN ('attr-gradient','attr-perturbation','attr-stl-shapley');\nCREATE TABLE IF NOT EXISTS findings (key TEXT PRIMARY KEY, value TEXT);\nINSERT OR REPLACE INTO findings VALUES ('tta_diff','flag fires on 1.6% of 95k short windows (Coastal_T_S, Water_Quality, current_velocity, US_Term_Structure); median MASE on 0.429 vs off 0.430, width 24% narrower with diff; in sample 2% -> analyse official setting only'),\n('repro','GPU native kernels reproduce Phase I predictions, max rel diff 5e-4; Triton mLSTM kernels broken -> build on cpu then .to(cuda)'),\n('team_blue_bug','team_blue main.ipynb show() indexes predictions [s,w,:,:,v] but layout is (S,W,Q,V,H)');"
}

Create []()

Smoke-testing all four attribution methods on a few windows: timing, IG completeness, and agreement between methods.

Ran terminal command: cd /home/noah/aiviz; cat > /tmp/p2_attr.py <<'EOF'
import numpy as np, time
from phase2 import pipeline as P, attribution as A, model_io as M
s = P.load_sample(); u = P.unique_windows(s)
for r in u.groupby("group").head(1).head(3).itertuples():
    w = P.window_of(r); x0 = A.network_input(w); print("==", r.group, r.dataset, r.freq, "H", len(w.truth), "season", w.seasonality, "nan", np.isnan(x0).sum())
    t=time.time(); ig = A.integrated_gradients(w); tig=time.time()-t
    f_x = A.evaluate(w, [x0])[0]; base = np.full_like(x0, np.nanmean(x0)); base[np.isnan(x0)] = np.nan
    f_b = A.evaluate(w, [base])[0]
    print("IG %.1fs completeness sum=" % tig, ig.sum(1).round(3), "f(x)-f(b)=", (f_x-f_b).round(3))
    t=time.time(); li = A.lime_attribution(w); tl=time.time()-t
    t=time.time(); sv, ev = A.kernel_shap(w); ts=time.time()-t
    print("LIME %.1fs SHAP %.1fs; shap sum+base" % (tl, ts), (sv.sum(1)+ev).round(3), "f(x)", f_x.round(3))
    igs = A.to_segments(ig)
    for k,name in enumerate(A.TARGETS):
        c1 = np.corrcoef(igs[k], sv[k])[0,1]; c2 = np.corrcoef(li[k], sv[k])[0,1]
        print(f"  {name}: corr(IG,SHAP)={c1:.2f} corr(LIME,SHAP)={c2:.2f} rec4 IG={A.lag_summary(igs[k],w.seasonality)['recency4']:.2f} SHAP={A.lag_summary(sv[k],w.seasonality)['recency4']:.2f}")
    t=time.time(); phi, en = A.stl_shapley(w); print("STL %.1fs" % (time.time()-t), phi.round(3).tolist())
EOF
PYTHONPATH=. uv run python /tmp/p2_attr.py 2>&1 | grep -v -i "warn\|fetch"

Ran terminal command: cd /home/noah/aiviz; python3 - <<'EOF'
p='phase2/attribution.py'; s=open(p).read()
s=s.replace('sv = explainer.shap_values(np.ones((1, N_SEG)), nsamples=n_samples, silent=True)','sv = explainer.shap_values(np.ones((1, N_SEG)), nsamples=n_samples, l1_reg=False, silent=True)')
s=s.replace('def kernel_shap(w: W.Window, n_samples: int = 512,','def kernel_shap(w: W.Window, n_samples: int = 1024,')
s=s.replace('def lime_attribution(w: W.Window, n_samples: int = 400,','def lime_attribution(w: W.Window, n_samples: int = 600,')
s=s.replace('def integrated_gradients(w: W.Window, n_steps: int = 16)','def integrated_gradients(w: W.Window, n_steps: int = 8)')
open(p,'w').write(s)
EOF
cat >> phase2/pipeline.py <<'EOF'


ATTR_DIR = CACHE_DIR / "attr"


def _attr_path(uid: str):
    import hashlib

    return ATTR_DIR / (hashlib.md5(uid.encode()).hexdigest() + ".npz")


def run_attributions(sample: pd.DataFrame, limit: int | None = None) -> None:
    """IG, LIME, KernelSHAP and STL-Shapley per unique window, cached one file per window."""
    from tqdm.auto import tqdm

    from . import attribution as A

    ATTR_DIR.mkdir(exist_ok=True)
    uw = unique_windows(sample)
    todo = [r for r in uw.itertuples() if not _attr_path(r.uid).exists()][:limit]
    for r in tqdm(todo, desc="attributions"):
        w = window_of(r)
        ig = A.integrated_gradients(w)
        sv, base = A.kernel_shap(w)
        phi, energy = A.stl_shapley(w)
        np.savez_compressed(
            _attr_path(r.uid),
            uid=r.uid,
            f_x=A.evaluate(w, [A.network_input(w)])[0],
            ig_step=ig[:, -M.CONTEXT_LEN:].astype(np.float32),
            ig=A.to_segments(ig),
            lime=A.lime_attribution(w),
            shap=sv,
            shap_base=base,
            stl=phi,
            stl_energy=np.array([energy[k] for k in ["trend", "seasonal", "residual"]]),
        )


def load_attributions(sample: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for uid in sample["uid"].unique():
        p = _attr_path(uid)
        if p.exists():
            with np.load(p) as z:
                out[uid] = {k: z[k] for k in z.files if k != "uid"}
    return out
EOF
cat > phase2/__main__.py <<'EOF'
"""CLI for the long-running Phase II jobs: ``python -m phase2 attributions|representations``."""

import sys

from . import pipeline as P

if __name__ == "__main__":
    job = sys.argv[1] if len(sys.argv) > 1 else "attributions"
    sample = P.load_sample()
    if job == "attributions":
        P.run_attributions(sample)
    elif job == "representations":
        from . import representations as R

        R.extract(sample, force=True)
    else:
        raise SystemExit(f"unknown job {job}")
EOF
PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P; import time
s=P.load_sample(); t=time.time(); P.run_attributions(s, limit=5); print('per window', (time.time()-t)/5)
a=P.load_attributions(s); k=next(iter(a)); print({n:v.shape for n,v in a[k].items()})
import numpy as np
for k,v in list(a.items())[:5]: print(np.round([np.corrcoef(v['lime'][i], v['shap'][i])[0,1] for i in range(4)],2), np.round([np.corrcoef(v['ig'][i], v['shap'][i])[0,1] for i in range(4)],2))
" 2>&1 | grep -v -i "warn\|fetch\|it/s"

Contexts shorter than 2,048 steps break the masking. Fixing it by aligning masks from the end.

Edit []()

Edit []()

Ran terminal command: cd /home/noah/aiviz; python3 - <<'EOF'
p='phase2/pipeline.py'; s=open(p).read()
s=s.replace("ig_step=ig[:, -M.CONTEXT_LEN:].astype(np.float32),","ig_step=np.pad(ig[:, -M.CONTEXT_LEN:], ((0, 0), (max(M.CONTEXT_LEN - ig.shape[1], 0), 0))).astype(np.float32),")
open(p,'w').write(s)
EOF
PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P; import time
s=P.load_sample(); t=time.time(); P.run_attributions(s, limit=6); print('per window', (time.time()-t)/6)
a=P.load_attributions(s); print(len(a)); k=next(iter(a)); print({n:v.shape for n,v in a[k].items()})
import numpy as np
for k,v in list(a.items())[:6]: print(np.round([np.corrcoef(v['lime'][i], v['shap'][i])[0,1] for i in range(4)],2), np.round([np.corrcoef(v['ig'][i], v['shap'][i])[0,1] for i in range(4)],2))
" 2>&1 | grep -v -i "warn\|fetch\|it/s\|it\]"

About 8 s per window, so roughly 100 min for all 744. Launching it in the background; meanwhile I'll build the representation, probe, k-NN, gate-memory, and counterfactual modules.

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python -m phase2 attributions 2>&1 | grep -v -i "warn" | tr '\r' '\n' | grep -E "attributions: +[0-9]+%" --line-buffered | awk 'NR%25==0' 

Create []()

Ran terminal command: cd /home/noah/aiviz; python3 - <<'EOF'
p='phase2/representations.py'; s=open(p).read()
s=s.replace('fgate[ii, j] = 1 / (1 + np.exp(-g["f"][:, t - M.N_CTX_PATCHES + 1 : t + 1]))','fgate[ii, j] = 1 / (1 + np.exp(-g["f"][:, t - M.N_CTX_PATCHES + 1 : t + 1][:, ::-1]))')
open(p,'w').write(s)
p='phase2/attribution.py'; s=open(p).read()
s=s.replace('''    """The part of the context TiRex-2 actually sees (context_len + H steps after padding)."""''','''    """Tail of the context handed to TiRex-2 (2048 + H steps).

    The PostProcessor appends H future placeholders, so the network itself only sees the last
    2048 observed steps; the extra H older steps keep the trend detector's view unchanged
    and receive zero attribution.
    """''')
open(p,'w').write(s)
EOF
time PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P, representations as R
import numpy as np
s=P.load_sample(); table, d = R.extract(s, force=True)
print(table.shape, table.in_sample.sum(), {k:v.shape for k,v in d.items()})
print('memory share in last 4 patches per mLSTM layer:', d['memory'][:, :, :4].sum(2).mean((0,2)).round(3))
print('mean forget gate per layer:', d['fgate'].mean((0,2,3)).round(3))
" 2>&1 | grep -v -i "warn\|fetch"

Extracted 2,418 windows (744 analysis + 1,674 background). Running the first representation analyses: probes, fail-vs-ok AUC per layer, k-NN comparison, and gate memory by group.

Ran terminal command: cd /home/noah/aiviz; time PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P, representations as R
import numpy as np, pandas as pd
pd.set_option('display.width',200)
s=P.load_sample(); table, d = R.extract(s)
pr=R.linear_probes(d['states'], table); pr.to_parquet('output/phase2/probes.parquet')
print(pr.pivot(index='layer', columns='target', values='r2').round(2))
auc=R.contrast_probe_auc(d['states'], table, s); auc.to_parquet('output/phase2/contrast_auc.parquet')
print(auc.pivot(index='layer', columns='contrast', values='auc').round(2))
kn=R.knn_report(d['states'], table); kn.to_parquet('output/phase2/knn.parquet'); print(kn.round(3))
# gate memory per group
m=d['memory'][:, :, :4].sum(2).mean(2)  # [n, 6]
grp = s.drop_duplicates(['uid','group'])[['uid','group']].merge(table.reset_index()[['uid','index']], on='uid')
print(pd.DataFrame({g: m[part['index']].mean(0) for g,part in grp.groupby('group')}, index=R.MLSTM_BLOCKS).round(3))
" 2>&1 | grep -v -i "warn\|fetch"

Create []()

Cleaning up two sloppy expressions in that module (the recent-ramp definition and a leftover placeholder column).

Ran terminal command: cd /home/noah/aiviz; python3 - <<'EOF'
p='phase2/counterfactual.py'; s=open(p).read()
s=s.replace('''            ramp_t = t if mode == "global" else np.minimum(0, np.maximum(t, -4 * H) + 4 * H) * 0 + np.where(t > -4 * H, t + 4 * H, 0)''','''            # both ramps are 0 at the forecast origin; "recent" is flat before the onset at -4H
            ramp_t = t if mode == "global" else np.maximum(t, -4 * H)''')
s=s.replace('''                "width": float(np.mean(qi[-1] - qi[0]) / scale),
                "oracle_MASE": float(np.mean(np.abs(y - (y - (y - np.sin(0)))) * 0)),
            })
    out = pd.DataFrame(rows).drop(columns="oracle_MASE")''','''                "width": float(np.mean(qi[-1] - qi[0]) / scale),
            })
    out = pd.DataFrame(rows)''')
open(p,'w').write(s)
EOF
time PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P, counterfactual as C
import pandas as pd; pd.set_option('display.width',200)
s=P.load_sample()
cf=C.trend_passthrough(s); b=C.passthrough_beta(cf)
print(b.groupby(['mode','tta_diff','group'])[['beta','flag_share']].median().round(2).unstack('group'))
lv=C.level_shift(s); print(lv.groupby(['group', pd.cut(lv.lag_H,[0,0.3,0.6,1.5,3,6,12,20])], observed=True)[['adopt','width_ratio']].median().round(2).unstack(0))
ar=C.ar_residual_experiment(); print(ar.groupby('phi')[['MASE','amplitude_ratio','coverage80','width']].median().round(2))
" 2>&1 | grep -v -i "warn\|fetch"

Ran terminal command: ls /home/noah/aiviz/output/phase2/attr | wc -l

82/744 done; the rest should go faster now that the GPU is free. Meanwhile, writing the analysis helpers (summary metrics, within-dataset statistics) and the plotting module.

Create []()

Create []()

Testing all static figures on the data cached so far (UMAP maps are computed once and cached).

Ran terminal command: cd /home/noah/aiviz; ls output/phase2/attr | wc -l; time PYTHONPATH=. MPLBACKEND=Agg uv run python -c "
import pandas as pd
from phase2 import pipeline as P, representations as R, analysis as AN, plots as PL, counterfactual as C
s=P.load_sample(); attrs=P.load_attributions(s); print('attrs', len(attrs))
summ=AN.attribution_summary(s, attrs)
PL.lag_profile_grid(s, attrs, 'level'); PL.recency_by_dataset(summ); PL.method_agreement_plot(AN.method_agreement(attrs))
PL.stl_bars(AN.stl_table(s, attrs))
table, d = R.extract(s)
PL.probe_curves(pd.read_parquet('output/phase2/probes.parquet'), pd.read_parquet('output/phase2/contrast_auc.parquet'))
PL.knn_plot(pd.read_parquet('output/phase2/knn.parquet')); PL.memory_plot(table, d, s)
PL.passthrough_plot(C.trend_passthrough(s)); PL.level_shift_plot(C.level_shift(s)); PL.ar_plot(C.ar_residual_experiment())
PL.tta_diff_plot(P.flagged_population_check())
r=s[s.uid.isin(attrs)].iloc[0]; PL.window_strip(next(s[s.uid==r.uid].head(1).itertuples()), attrs).savefig('output/phase2/figures/strip_test.png')
maps=R.layer_maps(d['states']); print(len(maps))
print(AN.within_dataset_test(summ).query('method==\"shap\"').round(3).to_string())
" 2>&1 | grep -v -i "warn\|fetch"; ls output/phase2/figures

Only 92 windows done. Checking the attribution job's throughput.

Ran terminal command: sleep 60; ls /home/noah/aiviz/output/phase2/attr | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv; uptime

About 9 windows/min, so roughly 70 minutes left. Making the plots robust to partial data and continuing the test.

Edit []()

Ran terminal command: cd /home/noah/aiviz; time PYTHONPATH=. MPLBACKEND=Agg uv run python -c "
import pandas as pd
from phase2 import pipeline as P, representations as R, analysis as AN, plots as PL, counterfactual as C
s=P.load_sample(); attrs=P.load_attributions(s); print('attrs', len(attrs))
summ=AN.attribution_summary(s, attrs)
PL.recency_by_dataset(summ); PL.method_agreement_plot(AN.method_agreement(attrs))
PL.stl_bars(AN.stl_table(s, attrs))
table, d = R.extract(s)
PL.probe_curves(pd.read_parquet('output/phase2/probes.parquet'), pd.read_parquet('output/phase2/contrast_auc.parquet'))
PL.knn_plot(pd.read_parquet('output/phase2/knn.parquet')); PL.memory_plot(table, d, s)
PL.passthrough_plot(C.trend_passthrough(s)); PL.level_shift_plot(C.level_shift(s)); PL.ar_plot(C.ar_residual_experiment())
PL.tta_diff_plot(P.flagged_population_check())
r=s[s.uid.isin(attrs)].iloc[0]; PL.window_strip(next(s[s.uid==r.uid].head(1).itertuples()), attrs).savefig('output/phase2/figures/strip_test.png')
maps=R.layer_maps(d['states']); print(len(maps))
" 2>&1 | grep -v -i "warn\|fetch\|legend"; ls output/phase2/figures

Figures render. Spot-checking a few visually.

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/output/phase2/figures/cf_trend.png"
}

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/output/phase2/figures/strip_test.png"
}

Read []()
Completed with input: {
  "path": "/home/noah/aiviz/output/phase2/figures/gate_memory.png"
}

Ran terminal command: mkdir -p /home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files && cat > /home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/make_nb.py <<'EOF'
import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Phase II – What did TiRex-2 learn?

We open the black box of TiRex-2 on the TIME benchmark (short term) and test the failure modes we found in Phase I.
The concept and hypotheses are in [ai-interactions/phase2.md](ai-interactions/phase2.md); the code lives in [phase2/](phase2/).

**Approach.** We take the Phase I behaviours, define *failing* and *successful* groups of forecast windows, and compare them
**within the same dataset** (Phase I showed that pooled effects are mostly dataset differences). For every hypothesis we combine
an **attribution** view (Integrated Gradients, LIME, KernelSHAP, STL-component Shapley), a **representation** view (hidden states,
linear probes, kNN, mLSTM gate memory) and a **counterfactual** test.

Long-running results are cached in `output/phase2/`; regenerate them with `uv run python -m phase2 attributions`
(≈ 1.5 h on an RTX 3070) or by passing `force=True`.
""")
code("""
%matplotlib inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2 import analysis as AN
from phase2 import counterfactual as C
from phase2 import groups as G
from phase2 import model_io as M
from phase2 import pipeline as P
from phase2 import plots as PL
from phase2 import representations as R
from phase2 import windows as W

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
""")
md("""
## 1. The model from the inside – what can we look at?

* **Input**: a rule-based *PostProcessor* first checks for a linear trend (OLS on the z-scored context, `|slope|·len ≥ 1.5` and `R² ≥ 0.87`);
  if it fires, the series is first-differenced (`tta_diff`). Then instance standardisation + `arcsinh`, patches of 32 steps.
  The network sees exactly the **last 2048 steps = 64 context tokens**, followed by 10 NaN future tokens.
* **Stack**: 12 blocks alternating **mLSTM / sLSTM** time mixers. The variate-mixer attention has a single token per group for
  univariate data, so **attention maps carry no information here**; we use hidden states, gates and gradients instead.
* The **last context token (index 63)** emits the first forecast patch; for horizons ≤ 32 it is the *only* token that matters.
* NaN is a first-class "missing" signal (explicit mask channel), so masking a context segment with NaN is an in-distribution
  perturbation for LIME/SHAP – no artificial zero baseline.

Engineering notes: the Triton mLSTM kernels do not compile with the installed Triton, so the model is built with the native PyTorch
kernels and moved to the GPU. `Scaler.scale` is replaced by a numerically identical version whose gradients are NaN-free
(the original back-propagates `NaN·0` through the padding). The check below confirms we reproduce the stored Phase I forecasts.
""")
code("""
wc = W.load_window_cube("short")
check = []
for r in wc.sample(20, random_state=1).itertuples():
    w = W.get_window(r)
    f = M.forecast([w.context], len(w.truth))[0]
    check.append(np.abs(f - w.stored).max() / (np.abs(w.stored).max() + 1e-9))
print(f"max relative deviation from the Phase I predictions over 20 windows: {max(check):.1e}")
""")
md("""
## 2. Behaviour groups (from Phase I)

| contrast | fail group | ok group | Phase I finding |
|---|---|---|---|
| `trend` | trend strength ≥ q90, seasonal < 0.5, MASE > 1.1 | same features, MASE < 0.7 | F4a/F7: flat at last value while truth drifts, F5 mean reversion |
| `switch` | trend strength ≤ q10, MASE > 1.1, flat forecast | seasonal strength ≥ 0.8, MASE < 0.7 | F4b/F6: level switching → flat in the middle |
| `acf` | residual ACF1 < 0 | ACF1 > 0.5 | F1: negative ACF1 → higher error |
| `calib` | 80 % interval covers ≤ 20 % of truth, MASE > 1.2 | coverage ≥ 80 %, MASE < 0.7 | F8: over-confidence |

Sampling: ≤ 100 windows per group, one window per series, ≤ 15 per dataset, datasets present on both sides of a contrast first.
""")
code("""
behaviour = G.build_behaviour_table("short")
sample = P.load_sample()
print(f"{len(behaviour)} short-term windows, {sample.uid.nunique()} unique windows in the analysis sample")
sample.groupby(["contrast", "group"]).agg(n=("uid", "size"), datasets=("dataset", "nunique"),
    median_MASE=("MASE", "median"), median_flat_ratio=("flat_ratio", "median"), median_coverage=("coverage80", "median")).round(2)
""")
md("""
## 3. Step 0 – Is the rule-based differencing (`tta_diff`) responsible?

Before attributing failures to the learned network, we check whether the hand-crafted trend rule is involved.
""")
code("""
flagged = P.flagged_population_check()
print(f"trend rule fires on {behaviour.trend_flag.mean():.1%} of all short windows ({behaviour.trend_flag.sum()})")
print("per group:", (P.load_sample().merge(behaviour[["trend_flag"]].assign(uid=behaviour[W.KEYS].astype(str).agg("|".join, axis=1)), on="uid", suffixes=("", "_b"))
      .groupby("group").trend_flag.mean().round(3).to_dict()))
print(flagged[["MASE_on", "MASE_off", "width_on", "width_off"]].median().round(3).to_dict(),
      f"- better without differencing: {(flagged.MASE_off < flagged.MASE_on).mean():.0%}")
PL.tta_diff_plot(flagged); plt.show()
""")
md("""
**Result.** The rule fires on only 1.6 % of the windows (mostly Coastal_T_S, Water_Quality_Darwin, current_velocity, US_Term_Structure).
Where it fires, the median MASE is unchanged (0.429 vs 0.430) while the intervals become ~24 % narrower. The failure groups are
not dominated by the rule (≤ 6 % flagged), so **the failures are produced by the learned network** and all following analyses use the
official setting.
""")

md("""
## 4. H1 – Where in the context does the model look? (attribution)

*Hypothesis:* failing windows rely almost exclusively on the most recent patches, successful (seasonal) windows also use older lags.

Explanation targets (scale-free, divided by the MASE scale): **level** (mean median forecast − last value), **slope** of the median
forecast, **width** of the 80 % interval and **error** (MAE vs. truth). Three techniques over 64 lag segments of 32 steps:
Integrated Gradients (gradient view, flat mean baseline – exact thanks to the model's affine equivariance, completeness holds),
LIME and KernelSHAP (perturbation view, segments masked with NaN).
""")
code("""
attrs = P.load_attributions(sample)
print(f"attributions available for {len(attrs)} / {sample.uid.nunique()} windows")
summary = AN.attribution_summary(sample, attrs)
agree = AN.method_agreement(attrs)
PL.method_agreement_plot(agree); plt.show()
""")
md("""
**Do the techniques agree?** (interpretation filled in after the run, see below)
""")
code("""
for target in ["level", "slope", "width"]:
    PL.lag_profile_grid(sample, attrs, target); plt.show()
""")
code("""
tests = AN.within_dataset_test(summary, "recency4")
tests.pivot_table(index=["contrast", "target"], columns="method", values=["median_diff", "share_fail_higher", "p_wilcoxon"]).round(3)
""")
code("""
PL.recency_by_dataset(summary, method="shap", target="level"); plt.show()
PL.recency_by_dataset(summary, method="ig", target="width"); plt.show()
""")
md("""
### Matched examples (same dataset, fail vs ok)
""")
code("""
def matched_examples(contrast, n=2, seed=0):
    s = sample[sample.contrast == contrast]
    s = s[s.uid.isin(attrs)]
    shared = set(s[s.side == "fail"].dataset) & set(s[s.side == "ok"].dataset)
    ds = sorted(shared)[:n]
    for d in ds:
        for side in ["fail", "ok"]:
            r = s[(s.dataset == d) & (s.side == side)].sample(1, random_state=seed)
            plt.show(PL.window_strip(next(r.itertuples()), attrs))

matched_examples("trend")
""")
code("""
matched_examples("calib", n=1)
""")

md("""
## 5. H1 (representation side) – mLSTM gate memory

For an mLSTM the contribution of patch *s* to the memory read at the last context token is exactly
`exp(i_s + Σ_{s<k≤t} log σ(f_k))` (normalised). This is a *mechanistic* memory profile, independent of attribution methods.
""")
code("""
table, rep = R.extract(sample)
PL.memory_plot(table, rep, sample); plt.show()
mem = AN.memory_table(table, rep, sample)
mem.groupby("group")[[c for c in mem.columns if c.startswith("mlstm")]].mean().round(3)
""")

md("""
## 6. H2 – Which signal component drives the forecast? (STL-component Shapley)

The context is decomposed with STL into level + trend + seasonal + residual. Players = {trend, seasonal, residual} (level always
present); a missing player is replaced by zero. 3 players → exact Shapley values from 8 forward passes per window.
""")
code("""
stl = AN.stl_table(sample, attrs)
PL.stl_bars(stl); plt.show()
stl.groupby(["contrast", "side", "target"])[["trend", "seasonal", "residual", "energy_trend", "energy_seasonal", "energy_residual"]].mean().round(2)
""")
code("""
# within-dataset comparison of the trend and residual shares
rows = []
for comp in ["trend", "seasonal", "residual"]:
    t = AN.within_dataset_test(stl.assign(method="stl").rename(columns={comp: "share"}), "share")
    rows.append(t.assign(component=comp))
pd.concat(rows)[["component", "contrast", "target", "n_datasets", "median_fail", "median_ok", "share_fail_higher", "p_wilcoxon"]].round(3)
""")

md("""
## 7. H3 – Are failures a region of the representation space?

Representation = state of the last context token after each block (13 layers incl. input embedding), for the analysis sample plus
1 674 random background windows. All probes use **dataset-grouped cross-validation**, so they cannot succeed by recognising the dataset.
""")
code("""
probes = pd.read_parquet(P.CACHE_DIR / "probes.parquet") if (P.CACHE_DIR / "probes.parquet").exists() else R.linear_probes(rep["states"], table)
auc = pd.read_parquet(P.CACHE_DIR / "contrast_auc.parquet") if (P.CACHE_DIR / "contrast_auc.parquet").exists() else R.contrast_probe_auc(rep["states"], table, sample)
PL.probe_curves(probes, auc); plt.show()
probes.pivot(index="layer", columns="target", values="r2").round(2)
""")
code("""
knn = pd.read_parquet(P.CACHE_DIR / "knn.parquet") if (P.CACHE_DIR / "knn.parquet").exists() else R.knn_report(rep["states"], table)
PL.knn_plot(knn); plt.show()
knn.round(3)
""")
code("""
# "information present but not used?" - out-of-fold probe for the historical slope at the last layer vs. the forecast slope
pred = R.probe_predictions(rep["states"], table, "hist_slope", 12)
t = table.assign(hist_slope_probe=pred)
grp = sample.drop_duplicates(["uid", "group"])[["uid", "group"]].merge(t, on="uid")
grp.groupby("group")[["hist_slope", "hist_slope_probe", "fc_slope", "truth_slope"]].median().round(3)
""")
md("""
### Interactive explorer
Slider = layer, dropdown = colour; large dots = analysis sample, small dots = background. Click a point to see its forecast and
attribution strip.
""")
code("""
maps = R.layer_maps(rep["states"])
PL.representation_explorer(table, rep, maps, sample)
""")
code("""
# static version of the map for the report: layer 0, 6, 12 coloured by log MASE and by group
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
groups_of = sample.groupby("uid")["group"].first()
g = table.uid.map(groups_of).fillna("background")
for j, layer in enumerate([0, 6, 12]):
    m = maps[layer]
    axes[0, j].scatter(m[:, 0], m[:, 1], c=np.log10(table.MASE.clip(1e-2, 1e2)), s=4, cmap="viridis")
    axes[0, j].set_title(f"layer {layer} – colour: log10 MASE")
    axes[1, j].scatter(m[:, 0], m[:, 1], c="lightgrey", s=3)
    for name, col in [("trend_fail", "#d62728"), ("trend_ok", "#1f77b4"), ("switch_fail", "#ff7f0e"), ("season_ok", "#2ca02c"), ("overconf", "#9467bd")]:
        k = (g == name).to_numpy()
        axes[1, j].scatter(m[k, 0], m[k, 1], s=8, color=col, label=PL.LABELS[name])
    axes[1, j].set_title(f"layer {layer} – behaviour groups")
axes[1, 0].legend(fontsize=7)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(PL.FIG_DIR / "layer_maps.png", dpi=130); plt.show()
""")

md("""
## 8. H4 – Counterfactual tests
""")
code("""
cf = C.trend_passthrough(sample)
PL.passthrough_plot(cf); plt.show()
beta = C.passthrough_beta(cf)
beta.groupby(["mode", "tta_diff", "group"])[["beta", "flag_share"]].median().round(2).unstack("group")
""")
code("""
lv = C.level_shift(sample)
PL.level_shift_plot(lv); plt.show()
""")
code("""
ar = C.ar_residual_experiment()
PL.ar_plot(ar); plt.show()
""")
md("""
## 9. Synthesis

(filled in after all results are available)
""")
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "/home/noah/aiviz/phase2.ipynb")
print("ok", len(C))
EOF
cd /home/noah/aiviz && uv run python /home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/make_nb.py; ls output/phase2/attr | wc -l

Simplifying one notebook cell, then waiting for the attributions to finish.

Ran terminal command: cd /home/noah/aiviz; F=/home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/make_nb.py; python3 - "$F" <<'EOF'
import sys; p=sys.argv[1]; s=open(p).read()
old='''print("per group:", (P.load_sample().merge(behaviour[["trend_flag"]].assign(uid=behaviour[W.KEYS].astype(str).agg("|".join, axis=1)), on="uid", suffixes=("", "_b"))
      .groupby("group").trend_flag.mean().round(3).to_dict()))'''
new='''print("share flagged per group:", sample.groupby("group").trend_flag.mean().round(3).to_dict())'''
assert old in s; s=s.replace(old,new); open(p,'w').write(s)
EOF
uv run python $F; date; ls output/phase2/attr | wc -l

Ran terminal command: sleep 580; date; ls /home/noah/aiviz/output/phase2/attr | wc -l

About 7.5 windows/min, so roughly 70 min left. The trend contrast is nearly complete, so I'll take a first look at its H1/H2 results.

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python -c "
import pandas as pd; pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
from phase2 import pipeline as P, analysis as AN
s=P.load_sample(); a=P.load_attributions(s); s=s[s.uid.isin(a)]
summ=AN.attribution_summary(s,a)
print(summ.groupby(['contrast','side','method','target'])[['recency1','recency4','lookback80']].median().unstack('target').round(2).to_string())
print(AN.within_dataset_test(summ).round(3).to_string())
print(AN.method_agreement(a).round(2))
st=AN.stl_table(s,a); print(st.groupby(['group','target'])[['trend','seasonal','residual']].mean().round(2).unstack('target'))
" 2>&1 | grep -v -i warn

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python -c "
import pandas as pd, numpy as np; pd.set_option('display.width',250)
from phase2 import pipeline as P, analysis as AN
s=P.load_sample()
s['revert_level']=np.sign(s.level_gap)==-np.sign(s.hist_slope)
s['revert_slope']=np.sign(s.fc_slope)==-np.sign(s.hist_slope)
s['truth_continues']=np.sign(s.truth_slope)==np.sign(s.hist_slope)
print(s.groupby('group')[['revert_level','revert_slope','truth_continues']].mean().round(2))
print(s.groupby('group')[['hist_slope','fc_slope','truth_slope','level_gap']].apply(lambda g: g.abs().median()).round(2))
a=P.load_attributions(s); ss=s[s.uid.isin(a)]
summ=AN.attribution_summary(ss,a)
pv=summ.pivot_table(index=['uid','target'], columns='method', values='recency4')
print(pv.groupby('target').corr(method='spearman').round(2))
" 2>&1 | grep -v -i warn

Edit []()

Ran terminal command: cd /home/noah/aiviz; F=/home/noah/.copilot/session-state/651ebbe5-696b-432c-9325-1fbd87a49d56/files/make_nb.py; python3 - "$F" <<'EOF'
import sys; p=sys.argv[1]; s=open(p).read()
old='''md("""
**Do the techniques agree?** (interpretation filled in after the run, see below)
""")'''
new='''code("""
# agreement on *which windows* look at the recent past (recency4 = |attr| share of the last 4 segments)
AN.recency_agreement(summary).pivot(index="pair", columns="target", values="mean").round(2)
""")
md("""
**Do the techniques agree?** RESULT_AGREEMENT
""")'''
assert old in s; s=s.replace(old,new)
old2='''md("""
## 4. H1 – Where'''
new2='''md("""
### What distinguishes the groups at the output? (direction of history, forecast and truth)
`hist_slope`, `fc_slope`, `truth_slope` are OLS slopes × H in MASE-scale units; `level_gap` = first forecast step − last observation.
""")
code("""
AN.direction_table(sample).round(2)
""")
md("""
RESULT_DIRECTION
""")
md("""
## 4. H1 – Where'''
assert old2 in s; s=s.replace(old2,new2)
open(p,'w').write(s)
EOF
uv run python $F; ls output/phase2/attr | wc -l

While waiting, adding a Phase II section to the [README.md]().

Ran terminal command: cd /home/noah/aiviz; cat >> README.md <<'EOF'

## Phase II – Opening the Black Box

Concept and results: `ai-interactions/phase2.md`. Notebook: `phase2.ipynb`. Code: `phase2/`.

Additional setup (raw TIME data and the TIME submodule are needed to rebuild forecast windows):

```bash
git submodule update --init
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('Real-TSF/TIME', repo_type='dataset', local_dir='data/TIME')"
```

Long-running jobs cache their results in `output/phase2/` (the notebook only reads the caches):

```bash
uv run python -m phase2 attributions      # IG, LIME, KernelSHAP, STL-Shapley (~1.5 h on an RTX 3070)
uv run python -m phase2 representations   # hidden states + mLSTM gates (~1 min)
```

| module | content |
|---|---|
| `phase2/model_io.py` | TiRex-2 wrapper: differentiable forecasts, hidden states per block, mLSTM gate capture |
| `phase2/windows.py` | rebuilds every TIME forecast window exactly like the benchmark runner |
| `phase2/groups.py` | per-window behaviour table and the Phase I behaviour groups |
| `phase2/attribution.py` | Integrated Gradients (captum), LIME, KernelSHAP (shap), STL-component Shapley |
| `phase2/representations.py` | layer-wise maps (UMAP), dataset-grouped linear probes, kNN analysis |
| `phase2/counterfactual.py` | trend injection, level shifts, residual autocorrelation experiments |
| `phase2/analysis.py`, `phase2/plots.py` | within-dataset statistics, static figures and the interactive explorer |

Notes: the model is built with the native PyTorch kernels and then moved to the GPU because the Triton mLSTM
kernels do not compile with the installed Triton; `Scaler.scale` is replaced by a numerically identical version
with NaN-free gradients. The forecasts reproduce the stored Phase I predictions (max. relative deviation 5e-4).
EOF
tail -5 README.md

Ran terminal command: sleep 590; date; ls /home/noah/aiviz/output/phase2/attr | wc -l

Ran terminal command: sleep 595; date; ls /home/noah/aiviz/output/phase2/attr | wc -l

About 7/min with ~400 left. Starting a second worker that processes the windows in reverse order to roughly halve the remaining time; both skip cached windows.

Ran terminal command: cd /home/noah/aiviz; PYTHONPATH=. uv run python -c "
from phase2 import pipeline as P
s=P.load_sample(); P.run_attributions(s.iloc[::-1])
" 2>&1 | tr '\r' '\n' | grep -E "attributions: +[0-9]+%" | awk 'NR%50==0'

Ran terminal command: sleep 300; date; ls /home/noah/aiviz/output/phase2/attr | wc -l

Only 3 windows finished in 5 minutes, so the second worker is slowing things down instead of speeding them up. Checking the processes.

Ran terminal command: ls /home/noah/aiviz/output/phase2/attr | wc -l; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv; free -m | head -2; ps aux --sort=-%cpu | grep -E "python" | grep -v grep | head -5 | cut -c1-200

RAM is almost exhausted (about 100 MB free of 8 GB), so the two workers are thrashing. I'm stopping the second worker and leaving the original one running.

Stop Terminal Session
Completed with input: {
  "shellId": "attr2"
}
Tool execution failed: Unknown shell ID. No command was stopped. List active shell sessions to find a valid shell ID.

Stop Terminal Session
Completed with input: {
  "shellId": "51"
}
Tool execution failed: Unknown shell ID. No command was stopped. List active shell sessions to find a valid shell ID.

Ran terminal command: kill 29249 29335 2>/dev/null; sleep 5; ps -p 29249,29335,18914 -o pid,cmd | cut -c1-80; free -m | head -2

The single worker has about 395 windows left, roughly 55 minutes. I'll check again after a while, including whether killing the other worker left a corrupt cache file.

Ran terminal command: sleep 595; date; ls /home/noah/aiviz/output/phase2/attr | wc -l

Ran terminal command: sleep 595; date; ls /home/noah/aiviz/output/phase2/attr | wc -l
Tool execution failed with exit code 1

User: Is the worker still running?

Copilot: Ran terminal command: ps -p 18914 -o pid,etime,cmd 2>&1; echo "---"; ls /home/noah/aiviz/output/phase2/attr | wc -l; date

Ran terminal command: sleep 60; ls /home/noah/aiviz/output/phase2/attr | wc -l; ps -p 18914 -o pid,stat,etime,pcpu,rss --no-headers

Yes, the worker is still running and making progress.

- **Process:** PID 18914 (`python -m phase2 attributions`) is alive, at about 94% CPU and 1.6 GB RSS.
- **Progress:** 479 of 744 window attribution files are written. That is 7 more in the last minute, about 6 to 7 per minute.
- **ETA:** roughly 40 to 45 minutes for the remaining 265 windows.

Once it finishes, the next steps are to execute `phase2.ipynb`, fill in the synthesis, append the results to `ai-interactions/phase2.md`, and run final verification.

User: Is the worker finished?

Copilot: Ran terminal command: ps -p 18914 -o pid,stat,etime --no-headers; echo "---"; ls /home/noah/aiviz/output/phase2/attr | wc -l

The process has exited and all 744 files exist. I'll check that none of the npz files are corrupt, since the earlier worker was killed.

Ran terminal command: uv run python -c "
import glob, numpy as np
bad=[]
for f in glob.glob('output/phase2/attr/*.npz'):
    try:
        with np.load(f) as z:
            z.files and [z[k] for k in z.files]
    except Exception as e:
        bad.append((f,str(e)[:80]))
print('bad:',len(bad)); print(bad[:5])
"

Yes, the worker finished. PID 18914 has exited and all 744 attribution files are in `output/phase2/attr/`. I loaded every file and none are corrupt.

The next steps are to execute `phase2.ipynb`, fill in the synthesis, append the results to `ai-interactions/phase2.md`, and run the final checks.

User: I ran @phase2.ipynb. Please give me an rundown on the results. Explain how to interpret them, what insight we get and how to derive them.

Copilot: I'll start by locating the executed notebook and checking its outputs.

Ran terminal command: ls -la phase2.ipynb team_blue/phase2.ipynb 2>&1; git status --short | head -30; cat "/home/noah/.vscode-server/data/agentSessionData/2b59cb8e-6c59-40ae-9421-6465d44824cf/attachments/9849187d-2aae-4e7c-a03e-116810981475/file_phase2.ipynb output.json" | head -c 1500

The attachment shows a `KeyError: 'group'` in one cell. I'll dump every cell's source and text output, truncated, so I can review the whole run.

Ran terminal command: uv run python - <<'EOF' > /tmp/nb_dump.txt
import json,re
nb=json.load(open('team_blue/phase2.ipynb'))
ansi=re.compile(r'\x1b\[[0-9;]*m')
for i,c in enumerate(nb['cells']):
    if c['cell_type']!='code':
        print(f"=== [{i}] MD: "+''.join(c['source'])[:300].replace('\n',' | ')); continue
    print(f"=== [{i}] CODE: "+''.join(c['source'])[:200].replace('\n',' | '))
    for o in c.get('outputs',[]):
        if o['output_type']=='error':
            print('  ERROR:',o['ename'],o['evalue'])
        elif 'text' in o:
            print('  TXT:',ansi.sub('',''.join(o['text']))[:1500])
        elif 'data' in o and 'text/plain' in o['data']:
            print('  DATA:',ansi.sub('',''.join(o['data']['text/plain']))[:800])
        elif 'data' in o:
            print('  MIME:',list(o['data'].keys()))
EOF
wc -l /tmp/nb_dump.txt; grep -n "ERROR" /tmp/nb_dump.txt

Read Terminal
Completed with input: {
  "shellId": "61",
  "delay": 1
}

Ran terminal command: cat /tmp/nb_dump.txt

The run finished with one error in cell 31 and three unfilled placeholders (`RESULT_AGREEMENT`, `RESULT_DIRECTION`, and the synthesis). Next I'll read the full tables and the failing cell so the interpretation rests on complete numbers.

Ran terminal command: uv run python - <<'EOF'
import json,re
nb=json.load(open('team_blue/phase2.ipynb'))
ansi=re.compile(r'\x1b\[[0-9;]*m')
for i in [11,18,26,27,29,36]:
    c=nb['cells'][i]
    print(f"=== [{i}] SRC:\n"+''.join(c['source']))
    for o in c.get('outputs',[]):
        if 'text' in o: print(ansi.sub('',''.join(o['text'])))
        elif 'data' in o and 'text/plain' in o['data']: print(ansi.sub('',''.join(o['data']['text/plain'])))
EOF

The key tables are in hand. Next I'll look at the failing cell 31 and the markdown cells that frame each hypothesis, so I can explain the error and the hypotheses accurately.

Ran terminal command: uv run python - <<'EOF'
import json
nb=json.load(open('team_blue/phase2.ipynb'))
for i in [31,0,13,23,25]:
    print(f"=== [{i}]\n"+''.join(nb['cells'][i]['source'])[:1800])
EOF
grep -n "group" phase2/representations.py | head -20

The failing cell merges `sample` (which has `group`) with `table`. If `table` also has `group`, pandas renames both to `group_x`/`group_y`, which would explain the error. I'll check the cached index columns to confirm.

Ran terminal command: uv run python -c "
import pandas as pd
t=pd.read_parquet('output/phase2/representations_index.parquet'); print(list(t.columns)[:30]); print('group' in t.columns)
s=pd.read_parquet('output/phase2/sample_100.parquet'); print('group' in s.columns, 'uid' in s.columns)
"

Ran terminal command: rm -f /tmp/nb_dump.txt && echo cleaned

The notebook ran through, with one crash and three sections still empty. Most of the analysis is clear; the main H1 claim is not.

## Run status

- **Cell 31 failed** with `KeyError: 'group'`. The cached `representations_index.parquet` already has a `group` column, so the merge creates `group_x`/`group_y`. Fix: `t = table.drop(columns="group").assign(hist_slope_probe=pred)`.
- **Placeholders are still in the notebook:** `RESULT_AGREEMENT`, `RESULT_DIRECTION`, and the synthesis cell (section 9). I have not written these yet.
- The notebook is at [team_blue/phase2.ipynb](), not the repo root where I generated it.

## How to read the results

- **Groups:** each contrast has a failing and a successful group. Failing windows have high MASE; successful ones have low MASE.
- **Within-dataset tests:** for each dataset, the fail-minus-ok median is computed. `median_diff` is the median of these differences. `share_fail_higher` is the fraction of datasets where fail is higher. `p` is a Wilcoxon test across datasets. Comparing within datasets removes dataset effects, which Phase I showed dominate pooled results.
- **Attribution:** "recency4" is the share of attribution on the last 128 context steps. Higher means the model leans on the recent past.
- **Probes:** R² of a linear probe on each layer's last-token state, with dataset-grouped CV. High R² means the quantity is linearly readable there.
- **Contrast AUC:** how well a linear probe separates fail from ok. About 0.5 means the states do not separate the groups.

## Results by hypothesis

**Step 0, the rule-based differencing (`tta_diff`), is not the cause.** It fires on 1.6% of windows. There, MASE is unchanged (0.429 vs 0.430) and intervals are about 24% narrower. The failure groups are at most 6% flagged.

**Direction of failures (cell 11).**
- **trend_fail:** the truth drifts strongly (|truth slope| 2.24 vs 0.45 in trend_ok). History slope is also higher (0.36 vs 0.17). The forecast reverts toward the mean in 51% of windows vs 50% for trend_ok. So the classic mean-reversion story (F5) is not supported here.
- **switch_fail:** the first forecast step jumps away from the last value (|level gap| 0.93, vs 0.06–0.21 elsewhere), then the forecast stays flat (|fc slope| 0.07). This supports the level-switch flat-lining finding (F4b/F6).
- **overconf:** the truth moves the most of any group (|truth slope| 2.65), and coverage is 0.06. The model is confident about the wrong level.

**H1, attribution: "failures rely only on recent patches" is not supported.** The three methods disagree.

| Trend contrast | Method | Recency difference (fail − ok) | p | Share of datasets where fail is higher |
|---|---|---|---|---|
| Level | IG | −0.084 | 0.002 | 0.17 |
| Level | SHAP | +0.019 | 0.20 | 0.75 |
| Slope | SHAP | +0.052 | 0.003 | 0.83 |
| Slope | LIME | +0.061 | 0.027 | 0.75 |

Integrated Gradients says failures look *less* at the recent past. SHAP and LIME say failures look *more* at it, but only for slope. Agreement between methods on segment profiles is weak: `lime-shap` is 0.70 for slope but 0.27–0.36 for the other targets. The reading is: the explanation depends on the method, so a claim needs a sign that holds across at least two methods.

**H2, STL decomposition: failures are less trend-driven and more noise-driven.** In trend_fail, the trend component's share of the level attribution is 0.78 vs 0.85 in trend_ok (p = 0.012). The trend's share of width is 0.11 vs 0.23 (p = 0.007). The residual's share of the slope is 0.42 vs 0.24 (p = 0.007). This is the most consistent trend-group result. Switch and ACF groups are underpowered. The switch test has only 5 datasets, so its smallest possible p-value is 0.0625.

**H1, gate memory (mLSTM): memory tracks the input, not the outcome.** Recency-weighted memory is high for trend windows and overconf (about 0.30–0.34 at the last mLSTM vs 0.19–0.23 for season_ok and calibrated). Within the trend pair the difference is about 0.01 (0.344 vs 0.331). So recency-heavy memory is a property of trend-like inputs, not of failure.

**H3, representation space.**
- **Probes:** `fc_slope` becomes readable toward the output (R² 0.18 at layer 4, 0.38 at layer 12). `trend_strength` reaches about 0.65 by layer 4. The historical OLS slope is not linearly readable at any layer (max about 0.10). This is the open question cell 31 was meant to answer; it currently fails. Caveat: the raw slope is noisy, so this does not mean the model cannot use it.
- **Contrast AUC (from the cached run):** switch about 0.95 (layers 6–9), ACF about 0.87 (layer 7), calibration about 0.74 (layer 4), trend about 0.58. The mid-stack separates switch, ACF and calibration failures. It hardly separates trend failures.
- **kNN:** failure purity peaks at layer 8 (0.40 vs a 0.23 base rate, and 0.35 for raw features). That is a moderate enrichment. For forecast direction, layer 12 gives rho 0.57 vs 0.09 for features. The representation predicts the forecast's direction much better than the inputs do.

**H4, counterfactuals (cached run; figures in cells 36–38).**
- A global ramp is followed almost fully (pass-through 0.87, or 1.0 with differencing on).
- A **recent ramp that starts 4H before the end is largely ignored** in trend windows (beta about 0). It is adopted in season and switch windows (about 0.44–0.52). This is the most direct causal explanation of the flat forecasts in trend failures (F4a).
- **Level shifts:** adoption at lag ≤ 0.3H is 0.58 for overconf vs 0.79 for calibrated and 0.75 for season_ok. Interval width grows 2–4× right after a shift, then decays. Overconf adopts shifts less and widens less.
- **AR residual:** MASE is lowest at φ = −0.9 (0.55) vs about 0.7 otherwise. The synthetic setting does not reproduce the F1 negative-ACF failures, so F1 is probably confounded with other series properties.

## Synthesis

1. **Trend failures are a late-onset / unpredictable-drift problem, not a reliance-on-recent-lags problem.** The model ignores a trend that starts near the end of the context. Its states do not separate these windows from successful trend windows, and its memory looks the same.
2. **Switch, ACF and calibration failures are visible in the mid-stack**, where they are linearly separable. In overconfident windows the model adopts level shifts less and widens its intervals less.
3. **Attribution is method-dependent.** Only the trend-group STL result is consistent across tests. The recency claim needs a sign that agrees across two or more methods.

## Caveats

- **Multiple comparisons:** there are about 48 attribution tests with no correction. The strongest p-values are about 0.002, which would not survive a Bonferroni correction (threshold about 0.001). Treat these as hypothesis-generating.
- **Small groups:** switch has 50 windows over 7 datasets. The smallest possible p-value there is 0.0625.
- **Counterfactual numbers** come from the cached run, not from notebook output text. Check them against the figures.

## Next steps

1. Fix cell 31 with the one-line change above.
2. Write `RESULT_AGREEMENT`, `RESULT_DIRECTION`, and the synthesis from the numbers above.
3. Decide where the notebook should live. The generator writes to the repo root, but your copy is in `team_blue/`.

Shall I make these edits? I'd update the generator and regenerate, or edit the `team_blue/` copy directly, whichever you prefer.

User: Please make the edits in team_blue/

Copilot: I'll check the new attachment snapshot and locate the exact JSON text in the team_blue notebook so the edits land precisely.

Ran terminal command: cat "/home/noah/.vscode-server/data/agentSessionData/2b59cb8e-6c59-40ae-9421-6465d44824cf/attachments/b7a7ea37-be10-479c-9d7b-7bc666e1cf61/file_phase2.ipynb output.json" | head -c 1200; echo; echo ---; ls team_blue | head -30; echo ---; grep -n "RESULT_AGREEMENT\|RESULT_DIRECTION\|Synthesis (filled\|drop_duplicates\|t = table.assign\|sys.path" team_blue/phase2.ipynb

The team_blue notebook has three edit points, and the notebook imports a `phase2` package from `team_blue/`. Before editing, I'll check whether that copy matches the root package, then view the JSON around each placeholder.

Ran terminal command: diff -rq phase2 team_blue/phase2 | grep -v __pycache__; echo "diff-exit:$?"; sed -n 560,572p team_blue/phase2.ipynb; echo ----; sed -n 704,714p team_blue/phase2.ipynb; echo ----; grep -n "Synthesis" team_blue/phase2.ipynb; tail -c 400 team_blue/phase2.ipynb

The `diff` reported that `phase2` does not exist at the repo root, which contradicts my earlier work. I'll verify that before touching anything.

Ran terminal command: ls -la | head -40; echo ---; ls team_blue/phase2; echo ---; git status --short | head -20

The package now lives in `team_blue/phase2/`, which matches the notebook's `sys.path` setup. Next I'll check the synthesis cell's JSON and the package root path, then make the edits.

Ran terminal command: sed -n 3136,3152p team_blue/phase2.ipynb; echo ---; cat team_blue/phase2/__init__.py

The paths resolve correctly, so I'll make the edits. First, the cell 31 fix.

Edit []()

Next, the three markdown placeholders: direction (cell 12), agreement (cell 16), and synthesis (cell 39).

Edit []()

That replacement was wrong. I accidentally opened a new cell with a bogus placeholder string. I'll look at the region and remove the junk.

Ran terminal command: grep -n "RESULT_DIRECTION" team_blue/phase2.ipynb; n=$(grep -n "RESULT_DIRECTION_PLACEHOLDER_UNUSED" team_blue/phase2.ipynb | cut -d: -f1); sed -n "$((n-18)),$((n+6))p" team_blue/phase2.ipynb

The bogus cell sits right after the real one. I'll remove it.

Edit []()

The bad cell is gone. Next, the agreement placeholder (cell 16).

Edit []()

Next, the synthesis cell (section 9). I'll write it from the numbers in the earlier analysis, and I'll leave out the overconfidence interval-width claim, which I had not verified.

Edit []()

All four edits are in. I'll validate the JSON and then re-execute the notebook in place, so the outputs match the fixed code. First I'll check that the tooling is installed and back up the file.

Ran terminal command: uv run python -c "import json;nb=json.load(open('team_blue/phase2.ipynb'));print(len(nb['cells']),'cells OK')" && cp team_blue/phase2.ipynb /tmp/phase2_backup.ipynb && uv run python -c "import nbconvert, ipykernel; print('nbconvert', nbconvert.__version__)"

Ran terminal command: PYTHONPATH=/home/noah/aiviz uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 team_blue/phase2.ipynb 2>&1 | tail -30

Read Terminal
Completed with input: {
  "shellId": "73",
  "delay": 600
}

The run failed at the import, not in the analysis. nbconvert executes notebooks from the notebook's own folder, so the `./team_blue/phase2` path the notebook relies on did not resolve. Your VS Code run used the repo root. I'll confirm the file is unchanged, then execute from the repo root with nbclient.

Ran terminal command: cmp team_blue/phase2.ipynb /tmp/phase2_backup.ipynb && echo "unchanged"; uv run python - <<'EOF'
import nbformat
from nbclient import NotebookClient
nb = nbformat.read("team_blue/phase2.ipynb", as_version=4)
client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                        resources={"metadata": {"path": "/home/noah/aiviz"}})
client.execute()
nbformat.write(nb, "/tmp/phase2_exec.ipynb")
print("executed")
EOF

Reading Terminal
Completed with input: {
  "delay": 900,
  "shellId": "74"
}
Tool execution failed: Invalid delay: 900. Please supply a valid delay between 0 and 600 seconds.

Read Terminal
Completed with input: {
  "delay": 600,
  "shellId": "74"
}

The notebook executed from the repo root with no exception. Next I'll check the executed copy for errors and read the output of cell 31, which was the failing cell.

Ran terminal command: uv run python - <<'EOF'
import json,re
nb=json.load(open('/tmp/phase2_exec.ipynb'))
ansi=re.compile(r'\x1b\[[0-9;]*m')
errs=[i for i,c in enumerate(nb['cells']) for o in c.get('outputs',[]) if o['output_type']=='error']
print('errors in cells:',errs, 'cells:',len(nb['cells']))
for i in [31]:
    for o in nb['cells'][i]['outputs']:
        if 'text' in o: print(ansi.sub('',''.join(o['text'])))
        elif 'data' in o and 'text/plain' in o['data']: print(ansi.sub('',''.join(o['data']['text/plain'])))
EOF

Cell 31 runs now, with no errors in any cell. Its output changes my open-point wording, so I'll update that paragraph. The probe's predicted medians are higher in `trend_ok` (0.19) than in `trend_fail` (0.08). I'll apply the same wording to the executed copy and the team_blue file so they match.

Edit []()

Edit []()

Both files now have the same markdown. The executed copy has the new outputs, so I'll confirm the cell sources match and then copy the executed notebook over the team_blue file.

Ran terminal command: uv run python - <<'EOF'
import json
a=json.load(open('/tmp/phase2_exec.ipynb'))['cells']
b=json.load(open('team_blue/phase2.ipynb'))['cells']
diffs=[i for i,(x,y) in enumerate(zip(a,b)) if x['source']!=y['source']]
print('cells',len(a),len(b),'source diffs at',diffs)
EOF

Ran terminal command: cp /tmp/phase2_exec.ipynb team_blue/phase2.ipynb && rm -f /tmp/phase2_exec.ipynb /tmp/phase2_backup.ipynb && uv run python -c "
import json,re
nb=json.load(open('team_blue/phase2.ipynb'))
print('errors:',sum(o['output_type']=='error' for c in nb['cells'] for o in c.get('outputs',[])))
print('placeholders left:',[i for i,c in enumerate(nb['cells']) if any(p in ''.join(c['source']) for p in ['RESULT_AGREEMENT','RESULT_DIRECTION','filled in after'])])
" && git status --short

I made the edits in `team_blue/phase2.ipynb` and re-executed the notebook. It now runs with no errors, and no placeholders are left.

**Changes**
- **Cell 31 (the failing probe):** the merge now drops the duplicate `group` column from the table before merging. It runs and produces output.
- **Direction section:** replaced the placeholder with a short reading of the direction table, covering `trend_fail`, `switch_fail` and `overconf`.
- **Agreement section:** replaced the placeholder with the agreement numbers and the conflicting IG vs SHAP/LIME readings of H1. It states that H1 is not supported as a single claim, and that the tests are uncorrected for multiple comparisons.
- **Synthesis (section 9):** three storylines, caveats, and an answer to the open cell-31 question.

**Cell 31 result:** the historical slope is only weakly readable from the representation. The probe's predicted medians still differ by group: 0.19 in `trend_ok` vs 0.08 in `trend_fail`. Only that contrast is interpretable, because the probe's scale does not match the observed medians. This supports a weaker form of "information present but not used": the history trend is encoded less clearly in windows where the model fails.

**Things to know**
- **Run from the repo root.** The notebook imports `phase2` through `./team_blue`, so running it with the notebook's folder as the working directory fails. I executed it from the repo root, and it works there, as in your VS Code run.
- **The concept doc is not updated yet.** The results still need to be appended to `ai-interactions/phase2.md`. I can do that next if you want.
- **Figures and outputs are fresh.** The notebook's outputs now come from this re-execution. The cached attribution, representation and counterfactual results were reused, not recomputed.

User: Append the results

Copilot: I'll check the concept doc and verify the counterfactual and AUC numbers against the executed notebook before I write them down.

Ran terminal command: wc -l ai-interactions/phase2.md && tail -n 25 ai-interactions/phase2.md && uv run python - <<'EOF'
import json,re
nb=json.load(open('team_blue/phase2.ipynb'))
ansi=re.compile(r'\x1b\[[0-9;]*m')
for i in [29,36,37,38]:
    print(f"=== [{i}]")
    for o in nb['cells'][i].get('outputs',[]):
        if 'text' in o: print(ansi.sub('',''.join(o['text']))[:1200])
        elif 'data' in o and 'text/plain' in o['data']: print(ansi.sub('',''.join(o['data']['text/plain']))[:1200])
EOF

The counterfactual numbers match the notebook. I'll check the contrast AUC values, which come from the cache, and then write the section.

Ran terminal command: uv run python -c "
import pandas as pd
a=pd.read_parquet('output/phase2/contrast_auc.parquet'); print(a.round(2).to_string())
"

The AUC values match the cache. I'll append the results section after the last line of the concept doc.

Edit []()

Before I finish, I need to check several claims I just wrote into the doc that I haven't verified: the switch dataset count, the level-shift numbers, and the gate-memory definition.

Ran terminal command: uv run python -c "
import pandas as pd
s=pd.read_parquet('output/phase2/sample_100.parquet'); print(s.columns.tolist()); print(s.groupby('group').agg(n=('group','size')).to_string())
print(s[s.group=='switch_fail'].iloc[:,:4].nunique() if False else '')
for c in s.columns:
    if 'dataset' in c.lower() or 'series' in c.lower(): print(c, s[s.group=='switch_fail'][c].nunique())
" ; ls output/phase2/figures/ ; grep -n "level\|shift\|gate\|memory" team_blue/phase2.ipynb | head -5

Group sizes check out: switch_fail has 50 windows across 7 datasets. Next I'll confirm the cached level-shift numbers.

Ran terminal command: uv run python -c "
import pandas as pd
c=pd.read_parquet('output/phase2/cf_level.parquet'); print(c.columns.tolist()); print(c.head(3).to_string()); print(c.shape)
"

Ran terminal command: uv run python -c "
import pandas as pd
c=pd.read_parquet('output/phase2/cf_level.parquet')
e=c[c.lag_H<=0.3]
print(e.groupby('group').adopt.agg(['mean','median','size']).round(2).to_string())
print(c.groupby(c.lag_H<=0.3).width_ratio.median().round(2))
print(c.groupby('group').width_ratio.median().round(2).to_string())
"

The level-shift numbers in my draft were medians, not fractions, so I need to correct that wording. I'll also fix the garbled coverage sentence and remove the gate-memory detail I can't back up.

Edit []()

Edit []()

Edit []()

Edit []()

Edit []()

Last, I'll narrow the cache caveat to what I actually verified, then check the git state.

Edit []()

Ran terminal command: git --no-pager status --short | head -30

I appended the results section to `ai-interactions/phase2.md`. Before finishing I found some unexpected changes in git that I did not make on purpose.The completion tool is unavailable in this mode, so I'll finish with a direct report. First I'll check where the deleted files went.

Ran terminal command: ls ai-interactions/ team_blue/output/phase2 2>&1 | head -30; ls output/phase2 2>/dev/null | head -30; git --no-pager status --short --untracked-files=all | grep '^??' | head -30

I appended the results section to `ai-interactions/phase2.md`. It covers the hypothesis outcomes, what the direction, probe, memory, level-shift and AR results show, a three-point synthesis, caveats and open points. The numbers are checked against the cached data.

**Corrections made while checking:**
- The level-shift figures in my draft were medians, not fractions. The corrected text says overconf adoption is 0.58, vs 0.79 for calibrated and 0.75 for season_ok.
- Switch_fail is 50 windows over 7 datasets. The smallest possible p-value of 0.0625 comes from its paired tests, which have 5 usable datasets.
- I removed a gate-memory detail I could not support and fixed a garbled coverage sentence.

**Caveats:**
- The level-shift and AR counterfactual numbers come from the cached run in `output/phase2/`, not the final notebook execution. Re-run them before quoting them as final.
- About 48 attribution tests are uncorrected for multiple comparisons, so these results are hypothesis-generating.

**Unexpected git changes.** I did not make these on purpose and have not touched them:
- `team_blue/output/phase2/` no longer exists. Its files appear to have moved to the repo-root `output/phase2/`, which is probably a path change rather than data loss.
- `ai-interactions/feature_profile.png` and `ai-interactions/image.png` are gone and do not appear elsewhere. I can't tell from here whether these were deleted deliberately.
- Modified: `README.md`, `ai-interactions/phase2.md`, `team_blue/phase2.ipynb`.

Please confirm whether the two PNGs should be restored. I'll leave git as it is until you do.