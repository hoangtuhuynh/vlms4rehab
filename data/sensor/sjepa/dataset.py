"""Load exported sequences and resize to a fixed length (paper uses T=120).

Input modes:
  joints   — 12 reconstructed 3D joints (first S-JEPA run)
  sensors  — all 76 wearable channels as tokens (richer; closer to the random forest)
  both     — joints + sensors concatenated
  rich     — joints + joint-angle channels + hand-acceleration magnitudes
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from data.sensor.export_skeleton_seq import JOINT_NAMES
from data.sensor.preprocess import CHANNELS

ACTIVITIES = [
    "brushing",
    "combing",
    "deodorant",
    "drinking",
    "face wash",
    "feeding",
    "glasses",
    "rtt exercise",
    "shelf exercise",
]
ACTIVITY_TO_ID = {a: i for i, a in enumerate(ACTIVITIES)}

ANGLE_IDX = [i for i, c in enumerate(CHANNELS) if c.endswith("_deg")]
HAND_ACC_IDX = {
    "p": [CHANNELS.index(f"p_hand_acc_{a}_mg") for a in "xyz"],
    "np": [CHANNELS.index(f"np_hand_acc_{a}_mg") for a in "xyz"],
}

INPUT_NUM_JOINTS = {
    "joints": 12,
    "sensors": 76,
    "both": 12 + 76,
    "rich": 12 + len(ANGLE_IDX) + 2,
}


def resize_sequence(x: np.ndarray, length: int) -> np.ndarray:
    """Linearly resample (T, V, C) to (length, V, C)."""
    t, v, c = x.shape
    if t == length:
        return x.astype(np.float32)
    if t < 2:
        return np.repeat(x.astype(np.float32), length, axis=0)[:length]
    src = np.linspace(0.0, 1.0, t, dtype=np.float64)
    dst = np.linspace(0.0, 1.0, length, dtype=np.float64)
    out = np.empty((length, v, c), dtype=np.float32)
    flat = x.reshape(t, -1)
    for j in range(flat.shape[1]):
        out.reshape(length, -1)[:, j] = np.interp(dst, src, flat[:, j]).astype(np.float32)
    return out


def random_crop_resize(x: np.ndarray, length: int, min_ratio: float = 0.5) -> np.ndarray:
    t = len(x)
    ratio = float(np.random.uniform(min_ratio, 1.0))
    crop = max(2, int(round(t * ratio)))
    start = 0 if crop >= t else int(np.random.randint(0, t - crop + 1))
    return resize_sequence(x[start : start + crop], length)


def geometric_augment(joints: np.ndarray, strong: bool = False) -> np.ndarray:
    """3-D view changes for reconstructed joints (stronger = wider yaw/noise/time jitter upstream)."""
    x = joints.copy()
    yaw_deg = 45.0 if strong else 30.0
    yaw = np.radians(np.random.uniform(-yaw_deg, yaw_deg))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    x = x @ rot.T
    shift = 0.15 if strong else 0.1
    x[..., 0] += np.random.uniform(-shift, shift)
    x[..., 1] += np.random.uniform(-shift, shift)
    if strong:
        scale = float(np.random.uniform(0.9, 1.1))
        x *= scale
        x += np.random.normal(0.0, 0.01, size=x.shape).astype(np.float32)
    if np.random.rand() < 0.5:
        x[..., 0] *= -1.0
        swap = x.copy()
        swap[:, 4:8] = x[:, 8:12]
        swap[:, 8:12] = x[:, 4:8]
        x = swap
    return x.astype(np.float32)


def normalize_joints(joints: np.ndarray) -> np.ndarray:
    x = joints.copy()
    x = x - x[:, 0:1, :]
    shoulder_w = np.linalg.norm(x[:, 8] - x[:, 4], axis=-1)
    scale = float(np.median(shoulder_w[shoulder_w > 1e-4])) if np.any(shoulder_w > 1e-4) else 1.0
    return (x / max(scale, 1e-3)).astype(np.float32)


def sensors_to_tokens(sensors: np.ndarray) -> np.ndarray:
    """(T, C) -> (T, C, 3) with the value in x and zeros in y/z."""
    t, c = sensors.shape
    out = np.zeros((t, c, 3), dtype=np.float32)
    out[..., 0] = sensors
    return out


def normalize_sensor_tokens(tokens: np.ndarray) -> np.ndarray:
    """Per-channel z-score over time (stable across units: deg, mg, rot)."""
    x = tokens[..., 0]
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-3)
    out = tokens.copy()
    out[..., 0] = (x - mean) / std
    return out.astype(np.float32)


def sensor_augment(tokens: np.ndarray) -> np.ndarray:
    """Noise + small channel dropout for wearable tokens."""
    x = tokens.copy()
    x[..., 0] += np.random.normal(0.0, 0.05, size=x[..., 0].shape).astype(np.float32)
    if np.random.rand() < 0.3:
        drop = np.random.rand(x.shape[1]) < 0.1
        x[:, drop, 0] = 0.0
    return x


def build_rich_tokens(joints: np.ndarray, sensors: np.ndarray) -> np.ndarray:
    """joints (T,12,3) + angle channels + hand-acc magnitudes."""
    angles = sensors_to_tokens(sensors[:, ANGLE_IDX])
    p = np.linalg.norm(sensors[:, HAND_ACC_IDX["p"]], axis=1, keepdims=True) / 1000.0
    n = np.linalg.norm(sensors[:, HAND_ACC_IDX["np"]], axis=1, keepdims=True) / 1000.0
    hands = sensors_to_tokens(np.concatenate([p, n], axis=1).astype(np.float32))
    return np.concatenate([joints, angles, hands], axis=1)


def subject_train_val_ids(
    seq_dir: str,
    val_frac: float = 0.15,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    """Hold out a fraction of *subjects* from the training split for validation."""
    index = pd.read_csv(os.path.join(seq_dir, "index.csv"))
    train = index[index.split == "training"].copy()
    if "subject" not in train.columns:
        # fall back to trial-level split
        ids = train.trial_id.astype(str).tolist()
        rng = np.random.RandomState(seed)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * val_frac)))
        return ids[n_val:], ids[:n_val]
    subjects = sorted(train.subject.astype(str).unique().tolist())
    rng = np.random.RandomState(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_frac)))
    val_subj = set(subjects[:n_val])
    train_ids = train[~train.subject.astype(str).isin(val_subj)].trial_id.astype(str).tolist()
    val_ids = train[train.subject.astype(str).isin(val_subj)].trial_id.astype(str).tolist()
    return train_ids, val_ids


class SkeletonSeqDataset(Dataset):
    def __init__(
        self,
        seq_dir: str,
        splits: list[str] | None = None,
        length: int = 120,
        augment: bool = False,
        labeled: bool = True,
        input_mode: str = "joints",
        trial_ids: list[str] | None = None,
        strong_augment: bool = False,
    ):
        if input_mode not in INPUT_NUM_JOINTS:
            raise ValueError(f"input_mode must be one of {list(INPUT_NUM_JOINTS)}")
        self.seq_dir = seq_dir
        self.length = length
        self.augment = augment
        self.strong_augment = strong_augment
        self.labeled = labeled
        self.input_mode = input_mode
        self.num_joints = INPUT_NUM_JOINTS[input_mode]
        index = pd.read_csv(os.path.join(seq_dir, "index.csv"))
        if splits is not None:
            index = index[index.split.isin(splits)].reset_index(drop=True)
        if trial_ids is not None:
            want = set(map(str, trial_ids))
            index = index[index.trial_id.astype(str).isin(want)].reset_index(drop=True)
        self.index = index
        self.joint_names = JOINT_NAMES

    def __len__(self) -> int:
        return len(self.index)

    def _load_arrays(self, path: str):
        data = np.load(path, allow_pickle=True)
        joints = data["joints"].astype(np.float32)
        needs_sensors = self.input_mode != "joints"
        if "sensors" in data.files:
            sensors = data["sensors"].astype(np.float32)
        elif needs_sensors:
            raise RuntimeError(
                f"{path} has no 'sensors' array. Re-run: "
                "python -m data.sensor.export_skeleton_seq --jobs 8"
            )
        else:
            sensors = np.zeros((len(joints), len(CHANNELS)), dtype=np.float32)
        return joints, sensors

    def __getitem__(self, i: int) -> dict:
        row = self.index.iloc[i]
        joints, sensors = self._load_arrays(os.path.join(self.seq_dir, row.path))

        # Crop/resize on the time axis using the same indices for joints and sensors.
        if self.augment:
            t = len(joints)
            ratio = float(np.random.uniform(0.5, 1.0))
            crop = max(2, int(round(t * ratio)))
            start = 0 if crop >= t else int(np.random.randint(0, t - crop + 1))
            joints = resize_sequence(joints[start : start + crop], self.length)
            sensors = resize_sequence(sensors_to_tokens(sensors[start : start + crop]), self.length)[..., 0]
        else:
            joints = resize_sequence(joints, self.length)
            sensors = resize_sequence(sensors_to_tokens(sensors), self.length)[..., 0]

        joints_n = normalize_joints(joints)
        sensor_tok = normalize_sensor_tokens(sensors_to_tokens(sensors))

        if self.input_mode == "joints":
            x = joints_n
            if self.augment:
                x = geometric_augment(x, strong=self.strong_augment)
        elif self.input_mode == "sensors":
            x = sensor_tok
            if self.augment:
                x = sensor_augment(x)
        elif self.input_mode == "both":
            j = geometric_augment(joints_n, strong=self.strong_augment) if self.augment else joints_n
            s = sensor_augment(sensor_tok) if self.augment else sensor_tok
            x = np.concatenate([j, s], axis=1)
        else:  # rich
            j = geometric_augment(joints_n, strong=self.strong_augment) if self.augment else joints_n
            # rebuild rich from normalized pieces
            angles = sensor_tok[:, ANGLE_IDX]
            p = np.linalg.norm(sensors[:, HAND_ACC_IDX["p"]], axis=1, keepdims=True) / 1000.0
            n = np.linalg.norm(sensors[:, HAND_ACC_IDX["np"]], axis=1, keepdims=True) / 1000.0
            # z-score hand mags over time
            hands = np.concatenate([p, n], axis=1).astype(np.float32)
            hands = (hands - hands.mean(0, keepdims=True)) / np.maximum(hands.std(0, keepdims=True), 1e-3)
            hands = sensors_to_tokens(hands)
            if self.augment:
                angles = sensor_augment(angles)
                hands = sensor_augment(hands)
            x = np.concatenate([j, angles, hands], axis=1)

        item = {
            "joints": torch.from_numpy(x.astype(np.float32)),  # (T, V, 3) — name kept for train loop
            "trial_id": str(row.trial_id),
        }
        if self.labeled:
            item["label"] = ACTIVITY_TO_ID[str(row.activity)]
            item["activity"] = str(row.activity)
        return item
