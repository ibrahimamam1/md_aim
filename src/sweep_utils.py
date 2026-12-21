"""
sweep_utils.py
--------------
Shared utilities for aggregating evaluation results and writing sweep summaries.
"""

import csv
import json
import os

import numpy as np

SUMMARY_METRIC_KEYS = [
    "success_rate",
    "collision_rate",
    "average_speed",
    "traversal_time",
    "waiting_time",
    "min_ttc",
    "min_safe_gap",
    "mean_abs_jerk",
    "train_seconds",
]


def load_evaluation_summary(summary_path):
    """Load per-scenario summaries and compute weighted overall metrics."""
    with open(summary_path) as f:
        per_scen = json.load(f)
    if not per_scen:
        return {}, {}

    total_runs = sum(int(s["runs_count"]) for s in per_scen.values())
    if total_runs <= 0:
        return per_scen, {}

    metric_keys = [
        k for k in next(iter(per_scen.values())).keys()
        if k not in ("seed", "runs_count")
    ]
    overall = {"eval_runs": total_runs}
    for key in metric_keys:
        overall[key] = sum(
            float(s[key]) * int(s["runs_count"]) for s in per_scen.values()
        ) / float(total_runs)
    return per_scen, overall


def build_base_row(run_dir, seed, **extra):
    """Return an initialized sweep result row dict."""
    row = dict(extra)
    row.update(
        {
            "seed": seed,
            "status": "ok",
            "train_seconds": "",
            "eval_runs": "",
            "success_rate": "",
            "collision_rate": "",
            "average_speed": "",
            "traversal_time": "",
            "waiting_time": "",
            "min_ttc": "",
            "min_safe_gap": "",
            "near_collision_mean": "",
            "emergency_braking_mean": "",
            "mean_abs_jerk": "",
            "run_dir": run_dir,
        }
    )
    return row


def write_results_csv(sweep_dir, rows):
    """Write per-run sweep_results.csv."""
    if not rows:
        return None
    results_csv = os.path.join(sweep_dir, "sweep_results.csv")
    with open(results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return results_csv


def aggregate_grouped_rows(rows, group_key, sort_fn=None):
    """Aggregate completed rows by ``group_key`` into mean/std summary dicts."""
    ok_rows = [r for r in rows if r["status"] == "ok" and r.get("success_rate") != ""]
    if not ok_rows:
        return []

    grouped = {}
    for row in ok_rows:
        grouped.setdefault(row[group_key], []).append(row)

    keys = sorted(grouped.keys(), key=sort_fn) if sort_fn else list(grouped.keys())
    summary_rows = []
    for key_val in keys:
        group = grouped[key_val]
        entry = {group_key: key_val, "n_seeds": len(group)}
        for metric in SUMMARY_METRIC_KEYS:
            vals = [float(r[metric]) for r in group if r.get(metric) not in (None, "")]
            if vals:
                entry[f"{metric}_mean"] = float(np.mean(vals))
                entry[f"{metric}_std"] = float(np.std(vals))
            else:
                entry[f"{metric}_mean"] = ""
                entry[f"{metric}_std"] = ""
        summary_rows.append(entry)
    return summary_rows


def write_summary_csv(sweep_dir, summary_rows):
    """Write aggregated sweep_summary.csv."""
    if not summary_rows:
        return None
    summary_csv = os.path.join(sweep_dir, "sweep_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    return summary_csv
