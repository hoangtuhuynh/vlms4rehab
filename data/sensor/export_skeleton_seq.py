"""
Export each sensor trial as a sequence for S-JEPA / MAMP-style models.

Output per trial (sensor_work/skeleton_seq/<trial_id>.npz):
    joints        (T, 12, 3)  reconstructed 3D stick-figure joints
    sensors       (T, 76)     raw wearable channels (same as preprocess CHANNELS)
    t             (T,)
    activity, split, trial_id, joint_names, sensor_names

Usage:
    PYTHONPATH=. .venv/bin/python -m data.sensor.export_skeleton_seq --jobs 8
    PYTHONPATH=. .venv/bin/python -m data.sensor.export_skeleton_seq --jobs 8 --overwrite
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from data.sensor.preprocess import CHANNELS
from data.sensor.render import load_trial
from data.sensor.skeleton import (
    HALF_SHOULDER,
    HEAD_OFFSET,
    NECK_LEN,
    TRUNK_LEN,
    _angle,
    _arm,
    _rot_x,
)

JOINT_NAMES = [
    "pelvis",
    "neck",
    "head",
    "shoulder_center",
    "shoulder_np",
    "elbow_np",
    "wrist_np",
    "hand_np",
    "shoulder_p",
    "elbow_p",
    "wrist_p",
    "hand_p",
]


def pose3d(row: np.ndarray) -> np.ndarray:
    """Return (V, 3) joint positions for one time step, before the 2-D view projection."""
    lean = _rot_x(-_angle(row, "trunk_thoracicflexion_deg", -60, 90))
    to_world = lambda v: lean @ v
    neck = to_world(np.array([0.0, 0.0, TRUNK_LEN]))
    shoulder_center = to_world(np.array([0.0, 0.0, TRUNK_LEN + NECK_LEN]))
    points = {
        "pelvis": np.zeros(3),
        "neck": neck,
        "shoulder_center": shoulder_center,
        "head": to_world(np.array([0.0, 0.0, TRUNK_LEN + NECK_LEN + HEAD_OFFSET])),
    }
    for arm, side in (("np", -1.0), ("p", 1.0)):
        flip = np.diag([side, 1.0, 1.0])
        shoulder = shoulder_center + to_world(np.array([side * HALF_SHOULDER, 0.0, 0.0]))
        elbow, wrist, hand = _arm(row, arm)
        points[f"shoulder_{arm}"] = shoulder
        points[f"elbow_{arm}"] = shoulder + to_world(flip @ elbow)
        points[f"wrist_{arm}"] = shoulder + to_world(flip @ wrist)
        points[f"hand_{arm}"] = shoulder + to_world(flip @ hand)
    return np.stack([points[n] for n in JOINT_NAMES], axis=0).astype(np.float32)


def trial_joints(trial: dict) -> np.ndarray:
    """(T, V, 3) joint sequence for one trial."""
    X = trial["X"]
    out = np.empty((len(X), len(JOINT_NAMES), 3), dtype=np.float32)
    for i in range(len(X)):
        out[i] = pose3d(X[i])
    return out


def _export_one(args):
    data_dir, out_dir, trial_id, activity, split, overwrite = args
    out_path = os.path.join(out_dir, f"{trial_id}.npz")
    if os.path.exists(out_path) and not overwrite:
        # Upgrade old files that have joints but no sensors.
        with np.load(out_path, allow_pickle=True) as old:
            if "sensors" in old.files and "joints" in old.files:
                return out_path
            joints = old["joints"] if "joints" in old.files else None
            t_old = old["t"] if "t" in old.files else None
        trial = load_trial(data_dir, trial_id)
        if joints is None:
            joints = trial_joints(trial)
        t = t_old if t_old is not None else (trial["t"] - trial["t"][0]).astype(np.float32)
        sensors = np.nan_to_num(trial["X"]).astype(np.float32)
        np.savez_compressed(
            out_path,
            joints=joints,
            sensors=sensors,
            t=t,
            activity=np.asarray(activity),
            split=np.asarray(split),
            trial_id=np.asarray(trial_id),
            joint_names=np.asarray(JOINT_NAMES),
            sensor_names=np.asarray(CHANNELS),
        )
        return out_path

    trial = load_trial(data_dir, trial_id)
    joints = trial_joints(trial)
    sensors = np.nan_to_num(trial["X"]).astype(np.float32)
    t = (trial["t"] - trial["t"][0]).astype(np.float32)
    np.savez_compressed(
        out_path,
        joints=joints,
        sensors=sensors,
        t=t,
        activity=np.asarray(activity),
        split=np.asarray(split),
        trial_id=np.asarray(trial_id),
        joint_names=np.asarray(JOINT_NAMES),
        sensor_names=np.asarray(CHANNELS),
    )
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=os.path.join("sensor_work", "trials_25hz"))
    parser.add_argument("--out", default=os.path.join("sensor_work", "skeleton_seq"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--trials", nargs="+", help="only these trial ids")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    meta = pd.read_csv(os.path.join(args.data, "trials.csv"))
    if args.trials:
        meta = meta[meta.trial_id.isin(args.trials)]
    jobs = [
        (args.data, args.out, r.trial_id, r.activity, r.split, args.overwrite)
        for r in meta.itertuples()
    ]
    if args.jobs <= 1:
        paths = [_export_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            paths = list(ex.map(_export_one, jobs, chunksize=4))

    # Always rebuild the index from the full trials.csv ∩ existing npz files,
    # so a --trials smoke export does not wipe the full index.
    full = pd.read_csv(os.path.join(args.data, "trials.csv"))
    have = {f[:-4] for f in os.listdir(args.out) if f.endswith(".npz")}
    index = full[full.trial_id.isin(have)][["trial_id", "subject", "patient", "activity", "split", "impairment"]].copy()
    index["path"] = index.trial_id + ".npz"
    sample = np.load(os.path.join(args.out, index.path.iloc[0]))
    index.to_csv(os.path.join(args.out, "index.csv"), index=False)
    print(
        f"Exported/updated {len(paths)} sequences in {args.out} "
        f"(index has {len(index)} trials)\n"
        f"  joints  {sample['joints'].shape}   (T, 12, 3)\n"
        f"  sensors {sample['sensors'].shape if 'sensors' in sample.files else 'MISSING'}\n"
        f"  splits: {index.split.value_counts().to_dict()}"
    )


if __name__ == "__main__":
    main()
