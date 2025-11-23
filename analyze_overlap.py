#!/usr/bin/env python3
import argparse, json, os, sys, glob
from typing import Dict, Any, List
import pandas as pd
import numpy as np

def describe_series(x: pd.Series) -> Dict[str, Any]:
    q = x.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "count": int(x.shape[0]),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.shape[0] > 1 else 0.0,
        "min": float(x.min()),
        "p10": float(q.loc[0.10]),
        "p25": float(q.loc[0.25]),
        "p50": float(q.loc[0.50]),
        "p75": float(q.loc[0.75]),
        "p90": float(q.loc[0.90]),
        "max": float(x.max()),
    }

def load_timings(timings_path: str) -> Dict[int, Dict[str, float]]:
    if not os.path.isfile(timings_path):
        return {}
    with open(timings_path, "r") as f:
        data = json.load(f)
    out = {}
    for item in data.get("layers", []):
        out[int(item["layer"])] = {
            "calibration_time_s": float(item.get("calibration_time_s", np.nan)),
            "prune_time_s": float(item.get("prune_time_s", np.nan)),
        }
    return out

def analyze_layer(csv_path: str, low_jaccard_threshold: float) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    # Basic integrity checks
    assert {"t","t_plus_1","K","intersection","union","jaccard","intersection_rate"}.issubset(df.columns), \
        f"Unexpected columns in {csv_path}"

    # K and L
    Ks = df["K"].unique()
    K = int(Ks[0]) if len(Ks) == 1 else int(df["K"].mode().iloc[0])
    L = int(df["t_plus_1"].max()) + 1  # since last row is (L-2)->(L-1)

    # Stats
    j_desc = describe_series(df["jaccard"])
    ir_desc = describe_series(df["intersection_rate"])

    # Outliers by threshold and by IQR rule
    q1, q3 = df["jaccard"].quantile(0.25), df["jaccard"].quantile(0.75)
    iqr = q3 - q1
    iqr_cut = q1 - 1.5*iqr
    mask_low = (df["jaccard"] < low_jaccard_threshold) | (df["jaccard"] < iqr_cut)
    outliers = df.loc[mask_low, ["t","t_plus_1","jaccard","intersection_rate","intersection","union"]]

    # Correlation (guard for constant columns)
    corr = np.nan
    try:
        corr = float(np.corrcoef(df["intersection"], df["union"])[0,1])
    except Exception:
        pass

    return {
        "file": os.path.basename(csv_path),
        "layer": int(os.path.basename(csv_path).split("_")[-1].split(".")[0]),  # overlap_layer_{i}.csv
        "L": L,
        "K": K,
        "jaccard": j_desc,
        "intersection_rate": ir_desc,
        "corr_intersection_union": corr,
        "low_jaccard_count": int(outliers.shape[0]),
        "low_jaccard_rows": outliers.to_dict(orient="records"),
    }

def main():
    ap = argparse.ArgumentParser(description="Analyze overlap CSVs (all layers) and summarize.")
    ap.add_argument("overlap_dir", help="Path to the 'overlap' directory containing overlap_layer_*.csv")
    ap.add_argument("--low-jaccard", type=float, default=0.70,
                    help="Threshold to flag low-overlap transitions (default: 0.70)")
    ap.add_argument("--out", default=None,
                    help="Output directory for summaries (default: same as overlap_dir)")
    args = ap.parse_args()

    overlap_dir = os.path.abspath(args.overlap_dir)
    out_dir = os.path.abspath(args.out or args.overlap_dir)
    os.makedirs(out_dir, exist_ok=True)

    csvs = sorted(glob.glob(os.path.join(overlap_dir, "overlap_layer_*.csv")))
    if not csvs:
        print(f"No overlap_layer_*.csv files found in {overlap_dir}", file=sys.stderr)
        sys.exit(1)

    # Try to load timings.json if it sits next to the overlap dir
    timings_path = os.path.join(os.path.dirname(overlap_dir), "timings.json")
    timings_map = load_timings(timings_path)

    per_layer: List[Dict[str, Any]] = []
    for p in csvs:
        stats = analyze_layer(p, args.low_jaccard)
        lid = stats["layer"]
        if lid in timings_map:
            stats.update(timings_map[lid])
        per_layer.append(stats)

    # Aggregate (overall) stats, weighted by row counts
    all_rows = []
    for s in per_layer:
        df = pd.DataFrame(s["low_jaccard_rows"])  # only outliers; for overall we need full series
        # Load full file again for global aggregation (cheap)
        full_df = pd.read_csv(os.path.join(overlap_dir, f"overlap_layer_{s['layer']}.csv"))
        full_df["layer"] = s["layer"]
        all_rows.append(full_df)
    big = pd.concat(all_rows, ignore_index=True)

    overall = {
        "layers_analyzed": len(per_layer),
        "L": int(big["t_plus_1"].max()) + 1 if not big.empty else None,
        "K_mode": int(big["K"].mode().iloc[0]),
        "jaccard": describe_series(big["jaccard"]),
        "intersection_rate": describe_series(big["intersection_rate"]),
    }

    # Build compact CSV summaries
    summary_rows = []
    outlier_rows = []
    for s in per_layer:
        summary_rows.append({
            "layer": s["layer"],
            "L": s["L"],
            "K": s["K"],
            "jacc_mean": s["jaccard"]["mean"],
            "jacc_std": s["jaccard"]["std"],
            "jacc_min": s["jaccard"]["min"],
            "jacc_p10": s["jaccard"]["p10"],
            "jacc_p25": s["jaccard"]["p25"],
            "jacc_p50": s["jaccard"]["p50"],
            "jacc_p75": s["jaccard"]["p75"],
            "jacc_p90": s["jaccard"]["p90"],
            "jacc_max": s["jaccard"]["max"],
            "ir_mean": s["intersection_rate"]["mean"],
            "ir_std": s["intersection_rate"]["std"],
            "ir_min": s["intersection_rate"]["min"],
            "ir_p10": s["intersection_rate"]["p10"],
            "ir_p25": s["intersection_rate"]["p25"],
            "ir_p50": s["intersection_rate"]["p50"],
            "ir_p75": s["intersection_rate"]["p75"],
            "ir_p90": s["intersection_rate"]["p90"],
            "ir_max": s["intersection_rate"]["max"],
            "corr_intersection_union": s["corr_intersection_union"],
            "low_jaccard_count": s["low_jaccard_count"],
            "calibration_time_s": s.get("calibration_time_s", np.nan),
            "prune_time_s": s.get("prune_time_s", np.nan),
        })
        for r in s["low_jaccard_rows"]:
            outlier_rows.append({
                "layer": s["layer"], **r
            })

    summary_df = pd.DataFrame(summary_rows).sort_values("layer")
    summary_csv = os.path.join(out_dir, "overlap_layer_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    outliers_df = pd.DataFrame(outlier_rows).sort_values(["layer","t"]) if outlier_rows else pd.DataFrame(
        columns=["layer","t","t_plus_1","jaccard","intersection_rate","intersection","union"]
    )
    outliers_csv = os.path.join(out_dir, "overlap_outliers.csv")
    outliers_df.to_csv(outliers_csv, index=False)

    # Save JSON too (full detail)
    out_json = {
        "overall": overall,
        "per_layer": per_layer,
        "timings_loaded": bool(timings_map),
        "low_jaccard_threshold": args.low_jaccard,
    }
    json_path = os.path.join(out_dir, "overlap_summary.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)

    # Console summary
    print(f"[OK] Analyzed {len(per_layer)} layers from: {overlap_dir}")
    print(f" - Overall Jaccard mean={overall['jaccard']['mean']:.4f}  std={overall['jaccard']['std']:.4f}")
    print(f" - Overall IntersectionRate mean={overall['intersection_rate']['mean']:.4f}  std={overall['intersection_rate']['std']:.4f}")
    print(f" - Layer summaries: {summary_csv}")
    print(f" - Outliers (low Jaccard): {outliers_csv}")
    print(f" - Full JSON: {json_path}")

if __name__ == "__main__":
    main()
