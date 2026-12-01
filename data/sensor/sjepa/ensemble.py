"""
Ensemble activity predictions from VLM runs and/or S-JEPA CSV preds.

VLM CSVs are built from lmms_eval samples jsonl (columns: trial_id, y, pred, ok).
S-JEPA CSVs come from ``train eval`` (columns: trial_id, activity, y, pred, ok)
  — pull from Delta:
    rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/ \\
      sensor_work/sjepa_runs/

Usage:
    PYTHONPATH=. .venv/bin/python -m data.sensor.sjepa.ensemble
"""

from __future__ import annotations

import json
import os
from collections import Counter

import pandas as pd

from data.sensor.sjepa.dataset import ACTIVITIES

ENSEMBLE_DIR = os.path.join("sensor_work", "ensemble")


def _norm_activity(s: str) -> str:
    s = str(s).lower().strip().strip(" *")
    aliases = {
        "rtt": "rtt exercise",
        "shelf": "shelf exercise",
        "facewash": "face wash",
        "face-wash": "face wash",
    }
    s = aliases.get(s, s)
    for a in ACTIVITIES:
        if a == s or a in s:
            return a
    return s


def _to_activity(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.isdigit() and int(s) < len(ACTIVITIES):
        return ACTIVITIES[int(s)]
    return _norm_activity(s)


def load_pred_csv(path: str, name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "y" in df.columns:
        df["y_name"] = df["y"].map(_to_activity)
    elif "activity" in df.columns:
        df["y_name"] = df["activity"].map(_to_activity)
    else:
        raise ValueError(f"{path}: need y or activity column")
    df["pred_name"] = df["pred"].map(_to_activity)
    return df[["trial_id", "y_name", "pred_name"]].rename(columns={"pred_name": name})


def majority_vote(row, cols: list[str]) -> str:
    votes = [row[c] for c in cols if pd.notna(row[c])]
    if not votes:
        return ""
    counts = Counter(votes)
    # ties: prefer first model in cols order
    best = counts.most_common()
    top = best[0][1]
    tied = {a for a, n in best if n == top}
    for c in cols:
        if row[c] in tied:
            return row[c]
    return best[0][0]


def oracle(row, cols: list[str]) -> str:
    """Upper bound: correct if any model is correct."""
    y = row["y_name"]
    for c in cols:
        if row[c] == y:
            return y
    return row[cols[0]]


def evaluate(df: pd.DataFrame, pred_col: str) -> dict:
    ok = (df[pred_col] == df["y_name"]).astype(int)
    by = df.assign(ok=ok).groupby("y_name").ok.mean().sort_values(ascending=False)
    return {
        "n": int(len(df)),
        "accuracy": float(ok.mean()),
        "correct": int(ok.sum()),
        "by_activity": {k: float(v) for k, v in by.items()},
    }


def main():
    os.makedirs(ENSEMBLE_DIR, exist_ok=True)
    sources = {}
    vlm = {
        "vlm_plot": os.path.join(ENSEMBLE_DIR, "vlm_plot.csv"),
        "vlm_text": os.path.join(ENSEMBLE_DIR, "vlm_text.csv"),
        "vlm_plot_text": os.path.join(ENSEMBLE_DIR, "vlm_plot_text.csv"),
        "vlm_poses64": os.path.join(ENSEMBLE_DIR, "vlm_poses64.csv"),
        "vlm_poses_adaptive": os.path.join(ENSEMBLE_DIR, "vlm_poses_adaptive.csv"),
    }
    for name, path in vlm.items():
        if os.path.exists(path):
            sources[name] = load_pred_csv(path, name)

    sjepa_paths = {
        "sjepa_joints": os.path.join("sensor_work", "sjepa_runs", "finetune", "preds_test.csv"),
        "sjepa_sensors": os.path.join("sensor_work", "sjepa_runs", "finetune_sensors", "preds_test.csv"),
        "sjepa_reg": os.path.join("sensor_work", "sjepa_runs", "finetune_reg", "preds_test.csv"),
        "hybrid_jepa_rf": os.path.join("sensor_work", "sjepa_runs", "hybrid_jepa_rf", "preds_test.csv"),
    }
    for name, path in sjepa_paths.items():
        if os.path.exists(path):
            sources[name] = load_pred_csv(path, name)

    if not sources:
        raise SystemExit("No prediction CSVs found. Build VLM CSVs / rsync S-JEPA preds first.")

    # Join on trial_id
    names = list(sources)
    base = sources[names[0]][["trial_id", "y_name"]].copy()
    for name in names:
        base = base.merge(sources[name][["trial_id", name]], on="trial_id", how="inner")
    print(f"Joined {len(base)} trials from: {', '.join(names)}")

    combos = []
    # singles
    for name in names:
        combos.append((name, [name]))
    # useful pairs / triples
    if {"vlm_plot", "vlm_plot_text"} <= set(names):
        combos.append(("vote_plot+plot_text", ["vlm_plot_text", "vlm_plot"]))
    if {"vlm_plot", "vlm_poses_adaptive"} <= set(names):
        combos.append(("vote_plot+poses_adaptive", ["vlm_plot", "vlm_poses_adaptive"]))
    if {"vlm_plot_text", "vlm_poses_adaptive"} <= set(names):
        combos.append(("vote_plot_text+poses_adaptive", ["vlm_plot_text", "vlm_poses_adaptive"]))
    if {"vlm_plot", "vlm_plot_text", "vlm_poses_adaptive"} <= set(names):
        combos.append(("vote_plot+plot_text+poses_adaptive", ["vlm_plot_text", "vlm_plot", "vlm_poses_adaptive"]))
    if "sjepa_joints" in names and "vlm_plot" in names:
        combos.append(("vote_sjepa_joints+plot", ["vlm_plot", "sjepa_joints"]))
    if "sjepa_joints" in names and "vlm_plot_text" in names:
        combos.append(("vote_sjepa_joints+plot_text", ["vlm_plot_text", "sjepa_joints"]))
    if "sjepa_joints" in names and {"vlm_plot", "vlm_plot_text"} <= set(names):
        combos.append(("vote_sjepa_joints+plot+plot_text", ["vlm_plot_text", "vlm_plot", "sjepa_joints"]))
    if "sjepa_joints" in names and {"vlm_plot_text", "vlm_poses_adaptive"} <= set(names):
        combos.append(("vote_sjepa_joints+plot_text+poses_adaptive",
                        ["vlm_plot_text", "vlm_poses_adaptive", "sjepa_joints"]))
    if {"sjepa_joints", "sjepa_sensors"} <= set(names) and "vlm_plot_text" in names:
        combos.append(("vote_sjepa_both+plot_text", ["vlm_plot_text", "sjepa_joints", "sjepa_sensors"]))
    if "sjepa_reg" in names and {"vlm_plot_text", "vlm_poses_adaptive"} <= set(names):
        combos.append(("vote_sjepa_reg+plot_text+poses_adaptive",
                        ["vlm_plot_text", "vlm_poses_adaptive", "sjepa_reg"]))
    if "hybrid_jepa_rf" in names and {"vlm_plot_text", "vlm_poses_adaptive"} <= set(names):
        combos.append(("vote_hybrid+plot_text+poses_adaptive",
                        ["hybrid_jepa_rf", "vlm_plot_text", "vlm_poses_adaptive"]))
    if "hybrid_jepa_rf" in names and "vlm_plot_text" in names:
        combos.append(("vote_hybrid+plot_text", ["hybrid_jepa_rf", "vlm_plot_text"]))
    if "hybrid_jepa_rf" in names and "sjepa_reg" in names and "vlm_plot_text" in names:
        combos.append(("oracle_hybrid|plot_text", ["hybrid_jepa_rf", "vlm_plot_text"]))
    # oracles (upper bound)
    if "sjepa_joints" in names and "vlm_plot_text" in names:
        combos.append(("oracle_sjepa_joints|plot_text", ["vlm_plot_text", "sjepa_joints"]))
    if {"vlm_plot", "vlm_plot_text", "vlm_poses_adaptive"} <= set(names):
        combos.append(("oracle_three_vlm", ["vlm_plot_text", "vlm_plot", "vlm_poses_adaptive"]))

    rows = []
    for label, cols in combos:
        df = base.copy()
        if label.startswith("oracle_"):
            df[label] = df.apply(lambda r: oracle(r, cols), axis=1)
        elif len(cols) == 1:
            df[label] = df[cols[0]]
        else:
            df[label] = df.apply(lambda r: majority_vote(r, cols), axis=1)
        m = evaluate(df, label)
        rows.append({"name": label, "accuracy": round(100 * m["accuracy"], 2), "correct": m["correct"], "n": m["n"]})
        print(f"{label:45s}  {100*m['accuracy']:5.2f}%  ({m['correct']}/{m['n']})")

    summary = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    summary.to_csv(os.path.join(ENSEMBLE_DIR, "summary.csv"), index=False)
    with open(os.path.join(ENSEMBLE_DIR, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\nBest:")
    print(summary.head(10).to_string(index=False))
    if "sjepa_joints" not in names:
        print("\nNOTE: S-JEPA preds not found locally. On Mac run:")
        print(
            "  rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:"
            "/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/finetune/preds_test.csv "
            "sensor_work/sjepa_runs/finetune/"
        )
        print(
            "  rsync -av hhuynh1@dt-login01.delta.ncsa.illinois.edu:"
            "/u/hhuynh1/vlms4rehab/sensor_work/sjepa_runs/finetune_sensors/preds_test.csv "
            "sensor_work/sjepa_runs/finetune_sensors/"
        )
        print("Then re-run: PYTHONPATH=. .venv/bin/python -m data.sensor.sjepa.ensemble")


if __name__ == "__main__":
    main()
