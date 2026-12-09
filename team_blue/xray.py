"""Helpers for section 10 of phase2.ipynb: run TiRex-2, decode every layer (forecast lens), trend switch.

The compute_* functions are slow (they run the model). The notebook caches their results in output/phase2/.
"""

import json

import datasets
import numpy as np
import pandas as pd
import torch
from tirex2 import TimeseriesType, load_model

from team_blue.data_cube import DATA_DIR, RESULTS_DIR, load_dataset_config

CTX = 2048  # TiRex-2 sees the last 2048 steps


def get_model(device="cpu"):
    model = load_model("NX-AI/TiRex-2", device=device)
    model.eval()
    return model


def load_row(r):
    """Series, test start, prediction length, stored forecast and MASE scale for one cube row."""
    run = RESULTS_DIR / "TiRex2" / str(r.dataset) / str(r.freq) / str(r.term)
    config = json.loads((run / "config.json").read_text())
    name = f"{r.dataset}/{r.freq}"
    target = datasets.load_from_disk(str(DATA_DIR / name))[int(r.series_idx)]["target"]
    series = np.atleast_2d(np.array(target, dtype=float))[r.variate_idx]
    test_start = len(series) - load_dataset_config()[name]["test_length"]
    forecast = np.load(run / "predictions.npz")["predictions_quantiles"].astype(float)
    forecast = forecast[r.series_idx, :, :, r.variate_idx] * config["prediction_scale_factor"]
    metrics = np.load(run / "metrics.npz")
    scale = (metrics["MAE"] / metrics["MASE"])[r.series_idx, :, r.variate_idx]  # MASE denominator per window
    return series, test_start, config["prediction_length"], forecast, scale


def _ts(context):
    return TimeseriesType(target=torch.tensor(np.asarray(context)[None], dtype=torch.float32),
                          past_covariates=None, future_covariates=None)


def gate(model, context):
    """The built-in trend switch: (score, r2, on). On = forecast differences instead of the series."""
    x = np.asarray(context, dtype=float)
    x = x[~np.isnan(x)]
    score, r2 = model.postprocessor._ols_sigma_score(np.arange(len(x), dtype=float), x, len(x))
    on = score >= model.postprocessor.cfg.trend_threshold and r2 >= model.postprocessor.cfg.trend_min_r2
    return score, r2, on


def forecast(model, context, pl, diff=True):
    """Quantile forecast [9, pl]. diff=False turns the trend switch off."""
    with torch.no_grad():
        return model.predict([_ts(context)], pl, tta_diff=diff)[0][0].cpu().numpy()


def hidden(model, context, pl, diff=True):
    """Hidden state after every layer: [13, tokens, 512] (layer 0 = patch embedding)."""
    with torch.no_grad():
        _, batch, _, _ = model._prepare_input([_ts(context)], pl, diff)
        x, groups, target_mask, known, _, _ = model._prepare_forward(batch)
        layers = [x] + list(model._forward_layerwise(x, groups, target_mask, known))
    return torch.stack([h[0] for h in layers]).cpu().numpy()


def lens(model, context, pl, tuned, diff=True):
    """Forecast lens: decode every layer through the output head -> [13, 9, pl] (layer 12 = the real forecast).

    tuned: {layer: (W, b)} linear maps from layer l to the last layer (see fit_tuned_lens).
    """
    ts = [_ts(context)]
    with torch.no_grad():
        _, batch, args, kw = model._prepare_input(ts, pl, diff)
        x, groups, target_mask, known, scaler_state, tok_state = model._prepare_forward(batch)
        out = []
        for l, h in enumerate([x] + list(model._forward_layerwise(x, groups, target_mask, known))):
            if l in tuned:
                W, b = (torch.as_tensor(a, dtype=h.dtype, device=h.device) for a in tuned[l])
                h = h @ W + b
            y = model.output_patch_embedding(model.stack_out_norm(h)).unflatten(-1, (9, 32)).transpose(1, 2)
            y = model.tokenizer.output_transform(y, tok_state)
            y = model.scaler.re_scale(y, scaler_state)[..., :-32][:, :, -model.future_len:][:, :, :pl]
            out.append(model._prepare_output(ts, y, pl, *args, preserve_grad=False, **kw)[0][0].cpu().numpy())
    return np.stack(out)


# ---------------------------------------------------------------- slow computations (cached by the notebook)

def fit_tuned_lens(model, cube, per_ds=10, seed=0):
    """Ridge map h_l -> h_12 for every layer, fitted on half of the datasets (the other half stays unseen)."""
    rng = np.random.default_rng(seed)
    ds = sorted(cube.dataset.unique())
    train = sorted(rng.choice(ds, len(ds) // 2, replace=False))
    rows = cube[cube.dataset.isin(train)].groupby("dataset").sample(frac=1, random_state=seed).groupby("dataset").head(per_ds)
    X = []
    for r in rows.itertuples():
        series, test_start, pl, *_ = load_row(r)
        X.append(hidden(model, series[:test_start], pl)[:, 63:73])  # last history token + future tokens
    X = np.concatenate(X, 1).astype(np.float64)
    maps = {}
    for l in range(12):
        A = np.c_[X[l], np.ones(len(X[l]))]
        coef = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ X[12])
        maps[l] = (coef[:-1].astype(np.float32), coef[-1].astype(np.float32))
    return dict(maps=maps, train_ds=train)


def compute_trend_lens(model, groups, maps, per_ds=15):
    """Decoded move per layer vs the true move, first test window. groups: {"ok": cube rows, "fail": cube rows}."""
    rows = []
    for g, d in groups.items():
        for r in d.sample(frac=1, random_state=0).groupby("dataset").head(per_ds).itertuples():
            series, test_start, pl, *_ = load_row(r)
            context, truth = series[:test_start], series[test_start:test_start + pl]
            if np.isnan(truth).all() or np.isnan(context[-32:]).all():
                continue
            F = lens(model, context, pl, maps)[:, 4]
            last = np.nanmean(context[-32:])
            row = dict(group=g, dataset=r.dataset, row=r.Index, true_move=np.nanmean(truth) - last)
            row.update({f"move{l}": np.nanmean(F[l]) - last for l in range(13)})
            rows.append(row)
    return pd.DataFrame(rows)


def line_rules(cube, rows, k_horizons=(2, 8, None)):
    """Move of a straight line fitted to the last k horizons of the history (None = whole context)."""
    out = []
    for row in rows:
        series, test_start, pl, *_ = load_row(cube.loc[row])
        context = series[:test_start]
        last, d = np.nanmean(context[-32:]), {}
        for k in k_horizons:
            y = context[-k * pl:] if k else context
            x, ok = np.arange(len(y)), ~np.isnan(y)
            b, a = np.polyfit(x[ok], y[ok], 1)
            d[f"line_{k or 'all'}"] = np.mean(a + b * (len(y) + np.arange(pl))) - last
        out.append(d)
    return pd.DataFrame(out)


def _r2_gap(c):
    """R² of a line through the history and (history mean - last level) / IQR."""
    c = np.asarray(c, float)[-CTX:]
    m, t = ~np.isnan(c), np.arange(len(c))
    a, b = np.polyfit(t[m], c[m], 1)
    r2 = 1 - (c[m] - a * t[m] - b).var() / (c[m].var() + 1e-12)
    last, iqr = np.nanmean(c[-32:]), np.subtract(*np.nanpercentile(c, [75, 25])) + 1e-9
    return r2, (np.nanmean(c) - last) / iqr, last, iqr


def compute_spike_test(model, cube, per_ds=3):
    """Flat real series (no trend, last level at the mean). The last level is moved up/down by 1 or 2 IQR as
    a short spike (32 steps), a level shift (256 steps) or a ramp over the whole history with the same gap.
    pull = how far the forecast goes back to the history mean (1 = all the way, 0 = stays)."""
    flat = []
    for r in cube.itertuples():
        series, test_start, pl, *_ = load_row(r)
        ctx, truth = series[:test_start][-CTX:], series[test_start:test_start + pl]
        if np.isnan(truth).all() or np.isnan(ctx).mean() > 0.1 or len(ctx) < 512:
            continue
        r2, gap, *_ = _r2_gap(ctx)
        if r2 < 0.3 and abs(gap) < 0.2:
            flat.append(dict(row=r.Index, dataset=r.dataset))
    pick = pd.DataFrame(flat).groupby("dataset").sample(frac=1, random_state=0).groupby("dataset").head(per_ds)
    rows = []
    for r in pick.itertuples():
        series, test_start, pl, *_ = load_row(cube.loc[r.row])
        ctx = series[:test_start][-CTX:]
        n, iqr = len(ctx), np.subtract(*np.nanpercentile(ctx, [75, 25])) + 1e-9
        for kind in ["short", "long", "trend"]:
            for k in [1, 2]:
                for sign in [1, -1]:
                    x = ctx.copy()
                    if kind == "trend":
                        x = x + sign * k * iqr * (2 * n / (n - 32)) * np.arange(n) / n
                    else:
                        e = 32 if kind == "short" else 256
                        x[-e:] += sign * k * iqr
                    _, gap, last, iqr_x = _r2_gap(x)
                    pred = (np.nanmean(forecast(model, x, pl)[4]) - last) / iqr_x
                    rows.append(dict(row=r.row, dataset=r.dataset, kind=kind, k=k, gap=gap, pred=pred,
                                     direction="up" if sign > 0 else "down"))
    return pd.DataFrame(rows)


def compute_switch(model, cube, n_control=4, n_windows=8):
    """MASE with the trend switch ON and OFF: series where it fires (+ control: other high-trend series, forced ON).
    Returns (gate per series, accuracy per window)."""
    gate_rows = []
    for r in cube.itertuples():
        series, test_start, *_ = load_row(r)
        gate_rows.append(dict(row=r.Index, gate_on=bool(gate(model, series[:test_start])[2])))
    G = pd.DataFrame(gate_rows)
    pp, original = model.postprocessor, model.postprocessor._detect_trends
    fired = cube.loc[G[G.gate_on].row]
    hi = cube[(cube.feat_trend_strength > cube.feat_trend_strength.quantile(0.9)) & ~cube.index.isin(fired.index)]
    control = hi.groupby("dataset").sample(frac=1, random_state=0).groupby("dataset").head(n_control)
    rows = []
    for group, sel in [("fired", fired), ("control", control)]:
        for r in sel.itertuples():
            series, test_start, pl, stored, scale = load_row(r)
            for w in np.unique(np.linspace(0, len(scale) - 1, min(len(scale), n_windows)).astype(int)):
                ctx, truth = series[:test_start + w * pl], series[test_start + w * pl:test_start + (w + 1) * pl]
                if np.isnan(truth).all() or not np.isfinite(scale[w]) or scale[w] <= 0:
                    continue
                f_off = forecast(model, ctx, pl, diff=False)
                pp._detect_trends = lambda x: [True] * (1 if x.ndim == 1 else x.shape[0])
                f_on = forecast(model, ctx, pl)
                pp._detect_trends = original
                mase = lambda f: np.nanmean(np.abs(f[4] - truth)) / scale[w]
                rows.append(dict(row=r.Index, dataset=r.dataset, group=group, window=w, fired_here=bool(gate(model, ctx)[2]),
                                 mase_on=mase(f_on), mase_off=mase(f_off)))
    return G, pd.DataFrame(rows)
