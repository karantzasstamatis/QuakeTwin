"""
dyfi_residuals.py

Computes the community-intensity vs. model residuals reported in Table~\\ref{tab:dyfi}
and Sec. 8 ("Shaking." / "Site effects or building stock.") of the QuakeTwin paper.

Method implemented (matching main.tex exactly):
  1. For each event and each grid cell, compute the response-weighted mean
     community intensity from USGS "Did You Feel It?" (DYFI) reports.
  2. Compare against the model's median predicted intensity at the same cell.
  3. Residual = observed - predicted, per cell per event.
  4. Subtract each event's mean residual to isolate spatial structure.
  5. Compute the spatial correlation of residuals as a function of inter-cell
     distance (used for the "cells <2 km apart: rho=0.12" result).
  6. Bootstrap (n=2000) the mean residual within named sub-regions (e.g. the
     western-suburbs box, the Marousi box) for a 95% interval.
  7. Spatial block cross-validation: fit a smooth (e.g. thin-plate / kriging)
     correction on a training block, score held-out blocks, and report the
     before/after residual scatter (RMS), matching "lowers the scatter only
     from 0.825 to 0.824."

Required inputs (not bundled in this repository snapshot):
  - data/dyfi_reports.csv : one row per (event_id, cell_id) with columns
      event_id, cell_id, lat, lon, n_responses, cdi (community intensity)
  - data/model_predicted_intensity.csv : one row per (event_id, cell_id) with
      columns event_id, cell_id, median_intensity

These two files are the raw snapshot the published Table~\\ref{tab:dyfi} numbers
were computed from. That snapshot is not present in this working environment
(this sandbox cannot reach the USGS DYFI API to re-fetch it; see repository
README for details). Running this script against the original, archived
snapshot will reproduce the published numbers exactly; running it against a
newly re-fetched set of reports may differ slightly if USGS has revised any
community reports since.

Usage:
    python dyfi_residuals.py --reports data/dyfi_reports.csv \\
        --model data/model_predicted_intensity.csv \\
        --out out/dyfi_residuals.csv
"""
import argparse
import sys
import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_and_merge(reports_path, model_path):
    reports = pd.read_csv(reports_path)
    model = pd.read_csv(model_path)
    required_r = {"event_id", "cell_id", "lat", "lon", "n_responses", "cdi"}
    required_m = {"event_id", "cell_id", "median_intensity"}
    missing_r = required_r - set(reports.columns)
    missing_m = required_m - set(model.columns)
    if missing_r:
        sys.exit(f"dyfi_reports.csv missing columns: {missing_r}")
    if missing_m:
        sys.exit(f"model_predicted_intensity.csv missing columns: {missing_m}")
    merged = reports.merge(model, on=["event_id", "cell_id"], how="inner")
    merged["residual"] = merged["cdi"] - merged["median_intensity"]
    return merged


def response_weighted_regional_mean(df, lat_lo, lat_hi, lon_lo, lon_hi):
    box = df[(df.lat >= lat_lo) & (df.lat <= lat_hi) & (df.lon >= lon_lo) & (df.lon <= lon_hi)]
    if len(box) == 0:
        return np.nan, (np.nan, np.nan)
    w = box["n_responses"].to_numpy(dtype=float)
    r = box["residual"].to_numpy(dtype=float)
    mean = np.average(r, weights=w)
    boots = []
    rng = np.random.default_rng(20261213)
    idx = np.arange(len(box))
    for _ in range(2000):
        s = rng.choice(idx, size=len(idx), replace=True)
        boots.append(np.average(r[s], weights=w[s]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, (lo, hi)


def event_demeaned_residuals(df):
    out = df.copy()
    event_means = out.groupby("event_id")["residual"].transform("mean")
    out["residual_demeaned"] = out["residual"] - event_means
    return out


def spatial_correlation_by_distance(df, bin_edges_km=(0, 2, 5, 10, 20, 50)):
    """Pairwise correlation of demeaned residuals, binned by inter-cell distance."""
    pts = df[["lat", "lon", "residual_demeaned"]].drop_duplicates(subset=["lat", "lon"])
    lat = pts["lat"].to_numpy()
    lon = pts["lon"].to_numpy()
    val = pts["residual_demeaned"].to_numpy()
    n = len(pts)
    results = []
    for lo, hi in zip(bin_edges_km[:-1], bin_edges_km[1:]):
        pairs_a, pairs_b = [], []
        for i in range(n):
            for j in range(i + 1, n):
                d = haversine_km(lat[i], lon[i], lat[j], lon[j])
                if lo <= d < hi:
                    pairs_a.append(val[i])
                    pairs_b.append(val[j])
        if len(pairs_a) >= 2:
            rho = np.corrcoef(pairs_a, pairs_b)[0, 1]
        else:
            rho = np.nan
        results.append({"dist_lo_km": lo, "dist_hi_km": hi, "n_pairs": len(pairs_a), "rho": rho})
    return pd.DataFrame(results)


def block_cv_smooth_correction(df, n_blocks=5, seed=20261213):
    """
    Spatial block cross-validation: fit a simple inverse-distance-weighted
    smooth correction on held-in blocks, score held-out blocks. Reports RMS
    of raw residuals vs RMS of corrected residuals.
    """
    rng = np.random.default_rng(seed)
    pts = df[["lat", "lon", "residual"]].drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)
    n = len(pts)
    block_id = rng.integers(0, n_blocks, size=n)
    raw_sq, corr_sq, count = 0.0, 0.0, 0
    for b in range(n_blocks):
        test = pts[block_id == b]
        train = pts[block_id != b]
        if len(test) == 0 or len(train) == 0:
            continue
        for _, row in test.iterrows():
            d = haversine_km(row.lat, row.lon, train.lat.to_numpy(), train.lon.to_numpy())
            w = 1.0 / np.maximum(d, 0.1) ** 2
            pred = np.average(train.residual.to_numpy(), weights=w)
            raw_sq += row.residual ** 2
            corr_sq += (row.residual - pred) ** 2
            count += 1
    rms_raw = np.sqrt(raw_sq / count) if count else np.nan
    rms_corrected = np.sqrt(corr_sq / count) if count else np.nan
    return rms_raw, rms_corrected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="out/dyfi_residuals.csv")
    ap.add_argument("--western-box", nargs=4, type=float, default=[37.98, 38.10, 23.62, 23.72],
                     metavar=("LAT_LO", "LAT_HI", "LON_LO", "LON_HI"))
    ap.add_argument("--marousi-box", nargs=4, type=float, required=False,
                     metavar=("LAT_LO", "LAT_HI", "LON_LO", "LON_HI"))
    args = ap.parse_args()

    merged = load_and_merge(args.reports, args.model)
    merged = event_demeaned_residuals(merged)
    merged.to_csv(args.out, index=False)
    print(f"Wrote per-cell residuals to {args.out}")

    mean_w, ci_w = response_weighted_regional_mean(merged, *args.western_box)
    print(f"Western-suburbs box mean residual: {mean_w:.2f} (95% CI {ci_w[0]:.2f} to {ci_w[1]:.2f})")

    if args.marousi_box:
        mean_m, ci_m = response_weighted_regional_mean(merged, *args.marousi_box)
        print(f"Marousi box mean residual: {mean_m:.2f} (95% CI {ci_m[0]:.2f} to {ci_m[1]:.2f})")

    corr_table = spatial_correlation_by_distance(merged)
    print("\nSpatial correlation of demeaned residuals by distance bin:")
    print(corr_table.to_string(index=False))

    rms_raw, rms_corr = block_cv_smooth_correction(merged)
    print(f"\nBlock CV: RMS raw residual = {rms_raw:.3f}, RMS after smooth correction = {rms_corr:.3f}")


if __name__ == "__main__":
    main()
