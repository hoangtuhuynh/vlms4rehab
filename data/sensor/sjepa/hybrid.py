"""
High-upside hybrid: S-JEPA motion embeddings + RF-style sensor statistics.

Professor path (diagnose / regularize JEPA) stays separate. This script adds the
signal RF already uses (tabular sensor stats) on top of JEPA features, which is
the most realistic route to a large accuracy jump while still using JEPA.

Usage (after pretrain exists):
    PYTHONPATH=. python -m data.sensor.sjepa.hybrid \\
      --jepa-checkpoint sensor_work/sjepa_runs/pretrain/encoder_last.pt \\
      --out sensor_work/sjepa_runs/hybrid_jepa_rf
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from data.sensor.baseline import trial_features
from data.sensor.preprocess import CHANNELS
from data.sensor.sjepa.dataset import ACTIVITIES, ACTIVITY_TO_ID, INPUT_NUM_JOINTS, SkeletonSeqDataset
from data.sensor.sjepa.model import SJEPA


def build_backbone_from_ckpt(ckpt_path: str, device: torch.device) -> tuple[SJEPA, str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    input_mode = ckpt.get("input", "joints")
    args = ckpt.get("args") or ckpt.get("backbone_args") or {}
    model = SJEPA(
        num_frames=120,
        num_joints=INPUT_NUM_JOINTS.get(input_mode, 12),
        t_patch=4,
        dim=int(args.get("dim", 256)),
        encoder_depth=int(args.get("encoder_depth", 6)),
        predictor_depth=int(args.get("predictor_depth", 3)),
        heads=int(args.get("heads", 8)),
        mask_ratio=float(args.get("mask_ratio", 0.9)),
        drop=0.0,
    )
    state = ckpt["model"]
    # finetune checkpoints wrap as ActivityHead → keys like backbone.encoder...
    if any(k.startswith("backbone.") for k in state):
        state = {k[len("backbone.") :]: v for k, v in state.items() if k.startswith("backbone.")}
    model.load_state_dict(state, strict=False)
    # Prefer target encoder for frozen features.
    model.encoder.load_state_dict(model.target_encoder.state_dict())
    model.eval()
    return model.to(device), input_mode


@torch.no_grad()
def extract_jepa_features(seq_dir: str, ckpt_path: str, batch_size: int = 32, workers: int = 4) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, input_mode = build_backbone_from_ckpt(ckpt_path, device)
    # Always embed joints for motion fundamentals (even if ckpt was sensors).
    input_mode = "joints"
    ds = SkeletonSeqDataset(seq_dir, splits=None, length=120, augment=False, labeled=True, input_mode=input_mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda")
    rows = []
    feats = []
    for batch in loader:
        x = batch["joints"].to(device)
        feat = backbone.forward_features(x).cpu().numpy()
        for tid, act, f in zip(batch["trial_id"], batch["activity"], feat):
            rows.append({"trial_id": str(tid), "activity": str(act)})
            feats.append(f)
    index = pd.read_csv(os.path.join(seq_dir, "index.csv"))
    index["trial_id"] = index.trial_id.astype(str)
    feat_mat = np.stack(feats, axis=0)
    out = pd.DataFrame(rows)
    out = out.merge(index[["trial_id", "subject", "split", "impairment"]], on="trial_id", how="left")
    for i in range(feat_mat.shape[1]):
        out[f"jepa_{i}"] = feat_mat[:, i]
    return out


def extract_sensor_features(trials_dir: str, trial_ids: list[str]) -> pd.DataFrame:
    meta = pd.read_csv(os.path.join(trials_dir, "trials.csv"))
    meta = meta[meta.trial_id.isin(trial_ids)].copy()
    feats = []
    ids = []
    for r in meta.itertuples():
        path = os.path.join(trials_dir, f"{r.trial_id}.npz")
        X = np.load(path)["X"]
        # use all channels in CHANNELS order
        if X.shape[1] != len(CHANNELS):
            X = X[:, : len(CHANNELS)]
        feats.append(trial_features(np.nan_to_num(X.astype(np.float64)), float(r.duration_s)))
        ids.append(r.trial_id)
    F = np.nan_to_num(np.vstack(feats))
    out = pd.DataFrame({"trial_id": ids})
    for i in range(F.shape[1]):
        out[f"sens_{i}"] = F[:, i]
    return out


def _eval_split(clf, X, y, meta, split: str) -> dict:
    m = (meta.split == split).to_numpy()
    if m.sum() == 0:
        return {"split": split, "n": 0, "accuracy": None}
    pred = clf.predict(X[m])
    return {
        "split": split,
        "n": int(m.sum()),
        "accuracy": float(accuracy_score(y[m], pred)),
    }


def train_and_eval(name: str, X: np.ndarray, y: np.ndarray, meta: pd.DataFrame, seed: int, model: str) -> tuple[dict, np.ndarray, object]:
    tr = (meta.split == "training").to_numpy()
    if model == "rf":
        clf = RandomForestClassifier(
            n_estimators=500,
            n_jobs=-1,
            random_state=seed,
            class_weight="balanced",
        )
        clf.fit(X[tr], y[tr])
    else:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        )
        clf.fit(X[tr], y[tr])

    rows = {"name": name, "model": model}
    for split in ("training", "test", "none"):
        ev = _eval_split(clf, X, y, meta, split)
        rows[f"acc_{split}"] = ev["accuracy"]
        rows[f"n_{split}"] = ev["n"]
    # predictions on test for ensemble later
    test_m = (meta.split == "test").to_numpy()
    test_pred = clf.predict(X[test_m])
    test_ids = meta.loc[test_m, "trial_id"].to_numpy()
    return rows, np.column_stack([test_ids, test_pred]), clf


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq", default=os.path.join("sensor_work", "skeleton_seq"))
    parser.add_argument("--trials", default=os.path.join("sensor_work", "trials_25hz"))
    parser.add_argument(
        "--jepa-checkpoint",
        default=os.path.join("sensor_work", "sjepa_runs", "pretrain", "encoder_last.pt"),
    )
    parser.add_argument("--out", default=os.path.join("sensor_work", "sjepa_runs", "hybrid_jepa_rf"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--head", choices=["rf", "logreg", "both"], default="both")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("=== extract JEPA embeddings ===", flush=True)
    jepa = extract_jepa_features(args.seq, args.jepa_checkpoint, batch_size=args.batch_size, workers=args.workers)
    jepa_cols = [c for c in jepa.columns if c.startswith("jepa_")]
    jepa.to_pickle(os.path.join(args.out, "jepa_features.pkl"))
    print(f"jepa features: n={len(jepa)} dim={len(jepa_cols)}", flush=True)

    print("=== extract sensor stats (RF-style) ===", flush=True)
    sens = extract_sensor_features(args.trials, jepa.trial_id.tolist())
    sens_cols = [c for c in sens.columns if c.startswith("sens_")]
    print(f"sensor features: n={len(sens)} dim={len(sens_cols)}", flush=True)

    df = jepa.merge(sens, on="trial_id", how="inner")
    y = df.activity.map(ACTIVITY_TO_ID).to_numpy()
    meta = df[["trial_id", "subject", "split", "activity", "impairment"]].copy()
    X_j = df[jepa_cols].to_numpy(dtype=np.float64)
    X_s = df[sens_cols].to_numpy(dtype=np.float64)
    X_h = np.concatenate([X_j, X_s], axis=1)

    heads = ["rf", "logreg"] if args.head == "both" else [args.head]
    results = []
    pred_frames = []
    for head in heads:
        for name, X in (
            ("jepa_only", X_j),
            ("sensor_stats_only", X_s),
            ("jepa+sensor_hybrid", X_h),
        ):
            print(f"=== train {name} / {head} ===", flush=True)
            row, test_pairs, clf = train_and_eval(name, X, y, meta, args.seed, head)
            results.append(row)
            print(row, flush=True)
            pred_df = pd.DataFrame(test_pairs, columns=["trial_id", "pred"])
            pred_df["trial_id"] = pred_df["trial_id"].astype(str)
            # map int pred if needed
            pred_df["pred"] = pred_df["pred"].map(lambda p: int(p) if str(p).isdigit() else ACTIVITY_TO_ID.get(str(p), -1))
            # actually RF predicts activity strings if y was strings - we used ints
            act = meta[meta.split == "test"][["trial_id", "activity"]].copy()
            act["trial_id"] = act["trial_id"].astype(str)
            pred_df = act.merge(pred_df, on="trial_id")
            pred_df["y"] = pred_df["activity"].map(ACTIVITY_TO_ID)
            pred_df["ok"] = (pred_df["y"] == pred_df["pred"]).astype(int)
            pred_path = os.path.join(args.out, f"preds_test_{name}_{head}.csv")
            pred_df.to_csv(pred_path, index=False)
            pred_frames.append((name, head, pred_path, float(pred_df.ok.mean())))

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(args.out, "results.csv"), index=False)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Best hybrid preds as default preds_test.csv for ensemble
    best = max(pred_frames, key=lambda t: t[3])
    best_df = pd.read_csv(best[2])
    best_df.to_csv(os.path.join(args.out, "preds_test.csv"), index=False)
    summary = {
        "best": {"name": best[0], "head": best[1], "test_acc": best[3]},
        "all": results,
        "note": "sensor_stats_only should be near RF (~89%). Hybrid aims to beat JEPA-only (69%) using JEPA+sensors.",
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===")
    print(res.to_string(index=False))
    print(f"\nBest test: {best[0]} / {best[1]} = {100*best[3]:.2f}%  -> {args.out}/preds_test.csv")


if __name__ == "__main__":
    main()
