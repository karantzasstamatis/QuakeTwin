"""QuakeTwin v4.0 pre-registered validation toolkit.

Functions for the four tests in Section 11 of the preprint:
  11.1 freeze_parameters, brier, brier_skill, reliability_table  (blind building-level benchmark)
  11.2 loeo_cv                                                   (site / attenuation adjustments)
  11.3 stratified_sample, v_shift                               (exposure audit)
Only NumPy and pandas are needed. Nothing here fits anything to the benchmark data.
"""
from __future__ import annotations
import hashlib, json, datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd


# ---------- 11.1 Freeze every parameter before scoring ----------
def freeze_parameters(param_file: str | Path, registry: str | Path = "frozen_registry.json") -> str:
    """Hash the parameter file and append the hash, file name and UTC time to a registry.
    Run this BEFORE opening the benchmark data, then deposit the registry (e.g. on Zenodo/OSF)."""
    p = Path(param_file)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    reg = Path(registry)
    entries = json.loads(reg.read_text()) if reg.exists() else []
    entries.append({"file": p.name, "sha256": digest,
                    "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
    reg.write_text(json.dumps(entries, indent=2))
    return digest


def verify_frozen(param_file: str | Path, expected_sha256: str) -> None:
    """Raise if the parameter file changed after freezing."""
    got = hashlib.sha256(Path(param_file).read_bytes()).hexdigest()
    if got != expected_sha256:
        raise RuntimeError(f"Parameter file changed after freezing: {got} != {expected_sha256}")


# ---------- 11.1 Scoring ----------
def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Brier score for binary outcome y (0/1) and forecast probability p."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def brier_skill(p: np.ndarray, y: np.ndarray, p_ref: np.ndarray | float) -> float:
    """Brier skill score against a reference forecast (e.g. the observed base rate
    per municipality, which needs no model). >0 means QuakeTwin beats the reference."""
    p_ref = np.broadcast_to(np.asarray(p_ref, float), np.shape(p))
    b, b_ref = brier(p, y), brier(p_ref, y)
    return float(1 - b / b_ref) if b_ref > 0 else float("nan")


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10,
                      strategy: str = "quantile", n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Predicted vs observed frequency of P(D>=k) by bin, with 90% bootstrap intervals.
    'quantile' bins give equal counts, which suits the very low probabilities typical here."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        yb = y[m]
        boots = rng.choice(yb, size=(n_boot, yb.size), replace=True).mean(axis=1)
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": int(m.sum()),
                     "mean_predicted": p[m].mean(), "observed": yb.mean(),
                     "obs_lo90": np.quantile(boots, 0.05), "obs_hi90": np.quantile(boots, 0.95)})
    return pd.DataFrame(rows)


def score_all_grades(probs: pd.DataFrame, observed_grade: pd.Series, ref: pd.DataFrame,
                     ks=(2, 3, 4)) -> pd.DataFrame:
    """probs: columns 'p_ge_k' per building; observed_grade: EMS-98 grade 0-5;
    ref: same columns, reference forecast. Returns Brier and skill per k."""
    out = []
    for k in ks:
        y = (observed_grade >= k).astype(int).to_numpy()
        p = probs[f"p_ge_{k}"].to_numpy()
        out.append({"k": k, "n": len(y), "observed_rate": y.mean(), "mean_predicted": p.mean(),
                    "brier": brier(p, y), "brier_skill_vs_ref": brier_skill(p, y, ref[f"p_ge_{k}"].to_numpy())})
    return pd.DataFrame(out)


# ---------- 11.2 Leave-one-event-out cross-validation ----------
def loeo_cv(data: pd.DataFrame, fit, predict, event_col: str = "event",
            obs_col: str = "observed", base_col: str = "baseline") -> pd.DataFrame:
    """For each event: fit an adjustment on the other events only, predict the held-out event.
    fit(train_df) -> model ; predict(model, test_df) -> np.ndarray of adjusted predictions.
    'baseline' is the unadjusted model prediction for the same rows."""
    rows = []
    for ev in data[event_col].unique():
        train, test = data[data[event_col] != ev], data[data[event_col] == ev]
        model = fit(train)
        adj = np.asarray(predict(model, test), float)
        r_base = test[obs_col].to_numpy() - test[base_col].to_numpy()
        r_adj = test[obs_col].to_numpy() - adj
        rows.append({"event": ev, "n": len(test),
                     "mean_resid_base": r_base.mean(), "mean_resid_adj": r_adj.mean(),
                     "rmse_base": float(np.sqrt(np.mean(r_base ** 2))),
                     "rmse_adj": float(np.sqrt(np.mean(r_adj ** 2)))})
    res = pd.DataFrame(rows)
    res["improved"] = res["rmse_adj"] < res["rmse_base"]
    return res


def adopt_adjustment(cv: pd.DataFrame) -> bool:
    """Pre-registered decision rule: adopt only if held-out RMSE falls on average
    AND in more than half of the events."""
    return bool(cv["rmse_adj"].mean() < cv["rmse_base"].mean() and cv["improved"].mean() > 0.5)


# ---------- 11.3 Stratified exposure audit ----------
def stratified_sample(buildings: pd.DataFrame, strata: list[str], n_total: int = 200,
                      seed: int = 2027) -> pd.DataFrame:
    """Proportional stratified sample with at least 5 per stratum. Fixed seed so the
    sample is reproducible and chosen before anyone looks at the buildings."""
    rng = np.random.default_rng(seed)
    groups = buildings.groupby(strata, observed=True)
    sizes = groups.size()
    alloc = np.maximum(5, np.round(sizes / sizes.sum() * n_total)).astype(int)
    parts = []
    for key, g in groups:
        k = min(len(g), int(alloc.loc[key]))
        parts.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    return pd.concat(parts)


def v_shift(v_sampled: np.ndarray, v_observed: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean shift observed - sampled V with a 90% bootstrap interval (paired by building)."""
    d = np.asarray(v_observed, float) - np.asarray(v_sampled, float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n_boot, d.size), replace=True).mean(axis=1)
    return {"n": int(d.size), "mean_shift": float(d.mean()),
            "lo90": float(np.quantile(boots, 0.05)), "hi90": float(np.quantile(boots, 0.95))}


if __name__ == "__main__":
    # Self-test on synthetic data only. These numbers are not results.
    rng = np.random.default_rng(1)
    p = rng.beta(0.5, 20, 5000); y = rng.random(5000) < p
    print("brier", round(brier(p, y), 4), "skill vs base rate", round(brier_skill(p, y, y.mean()), 3))
    print(reliability_table(p, y, 5).round(4).to_string(index=False))
    ev = pd.DataFrame({"event": np.repeat(range(6), 30), "observed": rng.normal(5, 1, 180)})
    ev["baseline"] = ev["observed"] + 0.4 + rng.normal(0, .5, 180)
    cv = loeo_cv(ev, lambda tr: (tr.observed - tr.baseline).mean(), lambda m, te: te.baseline + m)
    print("adopt offset:", adopt_adjustment(cv))
    b = pd.DataFrame({"muni": rng.choice(["Marousi", "Lykovrysi-Pefki"], 2000),
                      "tercile": rng.integers(0, 3, 2000), "id": range(2000)})
    s = stratified_sample(b, ["muni", "tercile"], 200); print("audit sample", len(s))
    print(v_shift(rng.normal(.42, .05, 200), rng.normal(.45, .06, 200)))
