# Phase II

Shortened versions of the most important prompts and answers.

## QUESTION: Prompt(1)
In Phase I we found that TiRex-2 forecasts flat lines for series with a strong trend and for series that jump between levels. How can we look inside the model to find out why?

## ANSWER:
TiRex-2 is an xLSTM with 12 blocks, so you can take the hidden state after every block and work with it:

- Linear probes: can failing and successful series be separated at each layer? Use dataset-grouped cross-validation, so the probe can't just recognise the dataset.
- Forecast lens: decode the hidden state of every layer into a forecast and watch how the prediction forms through the network.
- Saliency: which part of the history moves the forecast?

Also check the postprocessor first. It has a hard-coded trend rule (R² ≥ 0.87) that switches the model to forecasting differences, which could explain some flat or trending forecasts without the network being involved.

## QUESTION: Prompt(2)
Can you check if these Phase II results are real, or if some of them are just nice visualisations?

## ANSWER:
Each claim was re-run with a simple baseline and with bootstrap confidence intervals that resample whole datasets (series of one dataset are not independent).

- Holds: the probes beat the baseline (0.70 vs 0.61), short spikes are pulled back in 57 of 57 series, the saliency pattern also holds inside datasets.
- Does not hold: the causal trace, and "the trend switch mostly hurts" (only better in 20 of 34 series, basically a coin flip).

Those two should not go on the slides.

## QUESTION: Prompt(3)
In the lens plot the fail line rises up to layer 10 and then drops in the last two layers. Is layer 11 some kind of penalty layer?

## ANSWER:
Probably not. The drop from layer 10 to 12 is 0.14, but its 90% CI is [−0.07, 0.29], so it includes 0. It is mostly driven by two datasets (Global_Influenza and US_Term_Structure). The rise in the ok group is real (CI [0.02, 0.31]). So don't interpret the drop, only the overall picture: the failing series never get a clear direction in any layer.

## QUESTION: Prompt(4)
Our probe slide says switch and ACF failures are visible inside TiRex-2, but trend failures are not (AUC about 0.58). I want one slide that explains why. Use exactly our Trend group from the slides: top 10% trend strength, seasonal strength < 0.5, ok = MASE_mean < 0.7, fail = MASE_mean > 1.1. Decode every layer with the tuned lens (output/phase2/tuned_lens.pkl), and plot per layer whether the forecast goes in the right direction and how far it goes. Please give me the code and use the same light style as our other slides (white background, red = fail, blue = ok).

## ANSWER:
Measure two things per layer on the first test window:

- direction: Spearman between the decoded move (forecast mean − last level) and the true move, across series
- share of the move: decoded move / true move (1 = goes all the way, 0 = flat at the last value)

Because current_velocity alone has 106 of the ok series, take at most 15 series per dataset and resample whole datasets for the CIs.

```python
trend = cube[
    (cube.feat_trend_strength > cube.feat_trend_strength.quantile(0.9))
    & (cube.feat_seasonal_strength < 0.5)
]
groups = {"ok": trend[trend.MASE_mean < 0.7], "fail": trend[trend.MASE_mean > 1.1]}

rows = []
for g, d in groups.items():
    for r in d.sample(frac=1, random_state=0).groupby("dataset").head(15).itertuples():
        series, test_start, pl, *_ = xray.load_row(r)
        context, truth = series[:test_start], series[test_start : test_start + pl]
        F = xray.lens(model, context, pl, maps)[
            :, 4
        ]  # median forecast per layer [13, pl]
        last = np.nanmean(context[-32:])
        row = dict(group=g, dataset=r.dataset, true_move=np.nanmean(truth) - last)
        row.update({f"move{l}": np.nanmean(F[l]) - last for l in range(13)})
        rows.append(row)
L = pd.DataFrame(rows)


def cboot(df, stat, n=500):
    """90% CI, resampling whole datasets."""
    idx = [np.flatnonzero(df.dataset.values == k) for k in df.dataset.unique()]
    vals = [
        stat(
            df.iloc[
                np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
            ]
        )
        for _ in range(n)
    ]
    return np.nanpercentile(vals, [5, 95])
```

Plot: two panels (direction, share of the move) over layers 0 to 12, one line per group with a CI band, and grey out layers 0 to 1 because the linear lens is unreliable there.

Result: ok reaches a direction of 0.81 at layer 12 and goes 75% of the way. Fail stays near 0 and ends at 0.24, and goes only 6% of the way, so it is flat in every layer.

## QUESTION: Prompt(5)
The fail group has almost no direction in any layer. But how do I know the model is the problem and not the data? Can you add a simple baseline to the plot?

## ANSWER:
Fit a straight line to the history and extend it over the forecast horizon. Try three versions: the last 2 horizons, the last 8 horizons and the whole context. If the lines also miss the direction for the failures, the direction is simply not in the history.

```python
for k in [2, 8, None]:
    y = context[-k * pl :] if k else context
    x, ok = np.arange(len(y)), ~np.isnan(y)
    b, a = np.polyfit(x[ok], y[ok], 1)
    line_move = np.mean(a + b * (len(y) + np.arange(pl))) - last
```

Show the best of the three as a diamond next to layer 12.

|  | model (layer 12) | line, last 2 | line, last 8 | line, whole context |
|---|---|---|---|---|
| fail | 0.24 | 0.15 | 0.33 | 0.26 |
| ok | 0.81 | 0.44 | 0.24 | −0.12 |

For the failures, the lines are just as bad as the model (right sign in about 55%, a coin flip). For the ok series the model is much better than any line. So the model is not overlooking a trend: the drift in the failing series starts after the history ends.

## QUESTION: Prompt(6)
Can you make a small animation for the slide? Pick one ok and one failing trend series from the same dataset, and show how the decoded forecast changes from layer 2 to layer 12.

## ANSWER:
Two current_velocity series (20 min, long horizon), so only the behaviour differs. Each frame decodes one layer. Between layers the forecast is interpolated so the motion is smooth.

```python
steps = np.r_[
    np.full(6, 2.0), np.linspace(2, 12, 61), np.full(24, 12.0)
]  # hold, move, hold


def draw(i):
    t = steps[i]
    l0, w = int(t), t - int(t)
    for ax, e in zip(axes, examples):
        ax.clear()
        F = e["F"][l0] * (1 - w) + e["F"][min(l0 + 1, 12)] * w  # between two layers
        ax.plot(np.arange(-len(e["hist"]), 0), e["hist"], color=GREY)
        ax.plot(e["truth"], color=TEXT, ls="--", label="truth")
        ax.fill_between(np.arange(len(F[4])), F[0], F[8], color=e["color"], alpha=0.15)
        ax.plot(F[4], color=e["color"], lw=2.6, label="decoded forecast")
    fig.suptitle(f"Forecast decoded after layer {t:4.1f} / 12")


FuncAnimation(fig, draw, frames=len(steps)).save(
    "plots/anim/p2_lens_trend.gif", writer=PillowWriter(fps=15)
)
```

In the ok series the forecast turns towards the truth in the last layers. In the failing one the history is flat, the truth only starts rising after the forecast start, and the forecast stays at the last level in every layer.
## QUESTION: Prompt(7)
We have too many notebooks. How should I merge my results into my teammate's Phase II notebook without changing much of it?

## ANSWER:
Add one section at the end of his notebook with three short parts (forecast lens, pull to the mean, trend switch) and one part on where your results agree or disagree with his. Put the slow model code into one helper file and cache the results, so the notebook cells only load and plot. Then the old notebooks are not needed anymore.

----------------

For the following 2 prompt is the full history documented in a seperate file

## PROMPT for Concept

```md
# Role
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
```

## PROMPT for Review

```md
I need to take one step back and have a look at  the big picutre. Give me simple explanations:
What is the output of phase1?
What was planned for phase 2?
What was implemented? 
What happened and what are the results?

Give me easy explanations, I am confused what happend. I am also not that familiar with the methods used to create the results. 

Context:
@phase2.md
@phase2.ipynb
```
