"""
Train S-JEPA on our sensor sequences.

Input modes (--input):
  joints   12 reconstructed 3D joints (baseline S-JEPA run: 69.3%)
  sensors  all 76 wearable channels (richer; this experiment)
  both     joints + sensors
  rich     joints + angles + hand-acc magnitudes

Examples:
    PYTHONPATH=. python -m data.sensor.sjepa.train pretrain --input joints \\
        --out sensor_work/sjepa_runs/pretrain
    PYTHONPATH=. python -m data.sensor.sjepa.train finetune --input joints \\
        --checkpoint sensor_work/sjepa_runs/pretrain/encoder_last.pt \\
        --out sensor_work/sjepa_runs/finetune_reg \\
        --drop 0.1 --weight-decay 0.1 --val-frac 0.15 --patience 15 --strong-augment
    PYTHONPATH=. python -m data.sensor.sjepa.train finetune --linear-probe \\
        --checkpoint sensor_work/sjepa_runs/pretrain/encoder_last.pt \\
        --out sensor_work/sjepa_runs/finetune_probe
    PYTHONPATH=. python -m data.sensor.sjepa.train diagnose \\
        --pretrain-dir sensor_work/sjepa_runs/pretrain \\
        --checkpoint sensor_work/sjepa_runs/finetune_probe/best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.sensor.sjepa.dataset import (
    ACTIVITIES,
    INPUT_NUM_JOINTS,
    SkeletonSeqDataset,
    subject_train_val_ids,
)
from data.sensor.sjepa.model import ActivityHead, SJEPA


def cosine_momentum(epoch: int, epochs: int, m_start: float = 0.996, m_end: float = 1.0) -> float:
    return m_end - (m_end - m_start) * (math.cos(math.pi * epoch / max(epochs, 1)) + 1) * 0.5


def make_loader(args, splits, augment, labeled, shuffle, trial_ids=None):
    ds = SkeletonSeqDataset(
        args.data,
        splits=splits,
        length=120,
        augment=augment,
        labeled=labeled,
        input_mode=args.input,
        trial_ids=trial_ids,
        strong_augment=getattr(args, "strong_augment", False),
    )
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=shuffle,
    )


def build_model(args) -> SJEPA:
    return SJEPA(
        num_frames=120,
        num_joints=INPUT_NUM_JOINTS[args.input],
        t_patch=4,
        dim=args.dim,
        encoder_depth=args.encoder_depth,
        predictor_depth=args.predictor_depth,
        heads=args.heads,
        mask_ratio=args.mask_ratio,
        drop=getattr(args, "drop", 0.0),
    )


def pretrain(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    loader = make_loader(args, splits=None, augment=True, labeled=False, shuffle=True)
    print(f"pretrain input={args.input} num_joints={INPUT_NUM_JOINTS[args.input]} n={len(loader.dataset)}", flush=True)
    model = build_model(args).to(device)
    opt = torch.optim.AdamW(
        list(model.encoder.parameters()) + list(model.predictor.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        t0 = time.time()
        mom = cosine_momentum(epoch, args.epochs)
        for batch in loader:
            joints = batch["joints"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model.forward_pretrain(joints)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            model.update_target(mom)
            losses.append(float(loss.detach().cpu()))
        row = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "momentum": mom,
            "sec": round(time.time() - t0, 1),
            "input": args.input,
        }
        history.append(row)
        print(row, flush=True)
        payload = {"model": model.state_dict(), "args": vars(args), "epoch": epoch + 1, "input": args.input}
        torch.save(payload, os.path.join(args.out, "encoder_last.pt"))
        if (epoch + 1) % max(1, args.epochs // 5) == 0:
            torch.save(payload, os.path.join(args.out, f"encoder_ep{epoch+1}.pt"))
    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    _write_pretrain_summary(args.out, history)


def _write_pretrain_summary(out_dir: str, history: list[dict]):
    if not history:
        return
    losses = [h["loss"] for h in history]
    summary = {
        "epochs": len(history),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_min": float(min(losses)),
        "loss_best_epoch": int(np.argmin(losses) + 1),
        "rel_drop": float((losses[0] - losses[-1]) / max(abs(losses[0]), 1e-8)),
    }
    with open(os.path.join(out_dir, "pretrain_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"pretrain_summary: {summary}", flush=True)


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        logits = model(batch["joints"].to(device))
        pred = logits.argmax(dim=-1).cpu()
        y = batch["label"]
        correct += int((pred == y).sum())
        total += len(y)
    return correct / max(total, 1)


def finetune(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    use_val = args.val_frac > 0
    if use_val:
        train_ids, val_ids = subject_train_val_ids(args.data, val_frac=args.val_frac, seed=args.seed)
        train_loader = make_loader(
            args, splits=["training"], augment=True, labeled=True, shuffle=True, trial_ids=train_ids
        )
        val_loader = make_loader(
            args, splits=["training"], augment=False, labeled=True, shuffle=False, trial_ids=val_ids
        )
        print(
            f"finetune input={args.input} train_n={len(train_loader.dataset)} "
            f"val_n={len(val_loader.dataset)} val_frac={args.val_frac} "
            f"linear_probe={args.linear_probe} drop={args.drop} wd={args.weight_decay}",
            flush=True,
        )
    else:
        train_loader = make_loader(args, ["training"], augment=True, labeled=True, shuffle=True)
        val_loader = None
        print(
            f"finetune input={args.input} n={len(train_loader.dataset)} "
            f"(no val; selecting by train_acc) linear_probe={args.linear_probe}",
            flush=True,
        )

    backbone = build_model(args)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        backbone.load_state_dict(ckpt["model"], strict=False)
        backbone.encoder.load_state_dict(backbone.target_encoder.state_dict())
    model = ActivityHead(
        backbone,
        num_classes=len(ACTIVITIES),
        freeze_backbone=args.linear_probe,
        drop=args.drop,
    ).to(device)
    params = model.fc.parameters() if args.linear_probe else model.parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    best = -1.0
    best_epoch = 0
    bad_epochs = 0
    history = []
    for epoch in range(args.epochs):
        model.train()
        # Dropout in frozen backbone is off anyway; keep head in train mode for its dropout.
        if args.linear_probe:
            model.backbone.eval()
        losses = []
        t0 = time.time()
        for batch in train_loader:
            joints = batch["joints"].to(device)
            y = batch["label"].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(joints)
            loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        train_acc = accuracy(model, train_loader, device)
        val_acc = accuracy(model, val_loader, device) if val_loader is not None else None
        select_acc = val_acc if val_acc is not None else train_acc
        row = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "train_acc": train_acc,
            "val_acc": val_acc,
            "sec": round(time.time() - t0, 1),
            "input": args.input,
            "linear_probe": args.linear_probe,
        }
        history.append(row)
        print(row, flush=True)
        payload = {
            "model": model.state_dict(),
            "backbone_args": vars(args),
            "activities": ACTIVITIES,
            "input": args.input,
            "epoch": epoch + 1,
            "train_acc": train_acc,
            "val_acc": val_acc,
        }
        torch.save(payload, os.path.join(args.out, "last.pt"))
        if select_acc >= best:
            best = select_acc
            best_epoch = epoch + 1
            bad_epochs = 0
            torch.save(payload, os.path.join(args.out, "best.pt"))
        else:
            bad_epochs += 1
            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch + 1} (best_epoch={best_epoch}, best={best:.4f})", flush=True)
                break

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    summary = {
        "best_epoch": best_epoch,
        "best_select_acc": float(best),
        "final_train_acc": history[-1]["train_acc"] if history else None,
        "final_val_acc": history[-1]["val_acc"] if history else None,
        "linear_probe": args.linear_probe,
        "drop": args.drop,
        "weight_decay": args.weight_decay,
        "val_frac": args.val_frac,
        "strong_augment": args.strong_augment,
        "label_smoothing": args.label_smoothing,
    }
    with open(os.path.join(args.out, "finetune_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"finetune_summary: {summary}", flush=True)


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "input" in ckpt and not getattr(args, "input_set_by_user", False):
        args.input = ckpt["input"]
    # Restore arch/dropout from checkpoint when present.
    bargs = ckpt.get("backbone_args") or {}
    for key in ("dim", "encoder_depth", "predictor_depth", "heads", "mask_ratio", "drop"):
        if key in bargs:
            setattr(args, key, bargs[key])

    backbone = build_model(args)
    model = ActivityHead(backbone, num_classes=len(ACTIVITIES), drop=getattr(args, "drop", 0.0)).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    loader = make_loader(args, [args.split], augment=False, labeled=True, shuffle=False)
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["joints"].to(device))
            pred = logits.argmax(dim=-1).cpu().tolist()
            for tid, act, y, p in zip(batch["trial_id"], batch["activity"], batch["label"].tolist(), pred):
                rows.append({"trial_id": tid, "activity": act, "y": y, "pred": p, "ok": int(y == p)})
    import pandas as pd

    df = pd.DataFrame(rows)
    acc = df.ok.mean()
    by = df.groupby("activity").ok.mean().sort_values(ascending=False)
    print(f"input={args.input} split={args.split}  n={len(df)}  accuracy={acc:.4f}")
    print(by.to_string())
    out = args.out or os.path.dirname(args.checkpoint)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"preds_{args.split}.csv"), index=False)
    with open(os.path.join(out, f"metrics_{args.split}.json"), "w") as f:
        json.dump(
            {"input": args.input, "split": args.split, "n": len(df), "accuracy": float(acc), "by_activity": by.to_dict()},
            f,
            indent=2,
        )


def diagnose(args):
    """Summarize pretrain loss + optional probe/finetune metrics for professor Qs."""
    report = {"pretrain": None, "probe_or_ft": None}
    hist_path = os.path.join(args.pretrain_dir, "history.json")
    sum_path = os.path.join(args.pretrain_dir, "pretrain_summary.json")
    if os.path.exists(sum_path):
        with open(sum_path) as f:
            report["pretrain"] = json.load(f)
    elif os.path.exists(hist_path):
        with open(hist_path) as f:
            history = json.load(f)
        _write_pretrain_summary(args.pretrain_dir, history)
        with open(sum_path) as f:
            report["pretrain"] = json.load(f)
    else:
        print(f"WARNING: no pretrain history under {args.pretrain_dir}")

    if args.checkpoint:
        # Re-eval on test for a one-line number if checkpoint given.
        args.split = "test"
        args.out = args.out or os.path.dirname(args.checkpoint)
        evaluate(args)
        metrics = os.path.join(args.out, "metrics_test.json")
        if os.path.exists(metrics):
            with open(metrics) as f:
                report["probe_or_ft"] = json.load(f)
        ft_sum = os.path.join(os.path.dirname(args.checkpoint), "finetune_summary.json")
        if os.path.exists(ft_sum):
            with open(ft_sum) as f:
                report["finetune_summary"] = json.load(f)

    out = args.out or args.pretrain_dir
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "diagnose_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"wrote {path}")


def add_shared_args(p):
    p.add_argument("--data", default=os.path.join("sensor_work", "skeleton_seq"))
    p.add_argument("--input", choices=list(INPUT_NUM_JOINTS), default="joints")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--encoder-depth", type=int, default=6)
    p.add_argument("--predictor-depth", type=int, default=3)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--mask-ratio", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--drop", type=float, default=0.0, help="dropout in encoder blocks + classifier head")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("pretrain")
    add_shared_args(p_pre)
    p_pre.add_argument("--out", default=os.path.join("sensor_work", "sjepa_runs", "pretrain"))
    p_pre.add_argument("--strong-augment", action="store_true")

    p_ft = sub.add_parser("finetune")
    add_shared_args(p_ft)
    p_ft.add_argument("--out", default=os.path.join("sensor_work", "sjepa_runs", "finetune"))
    p_ft.add_argument("--checkpoint", default="")
    p_ft.add_argument("--linear-probe", action="store_true", help="freeze encoder; tests pretrain quality")
    p_ft.add_argument("--val-frac", type=float, default=0.15, help="subject holdout from training; 0 disables")
    p_ft.add_argument("--patience", type=int, default=15, help="early stop patience on val (0=off)")
    p_ft.add_argument("--label-smoothing", type=float, default=0.0)
    p_ft.add_argument("--strong-augment", action="store_true")
    p_ft.set_defaults(epochs=100, lr=3e-4, drop=0.1, weight_decay=0.1)

    p_ev = sub.add_parser("eval")
    add_shared_args(p_ev)
    p_ev.add_argument("--out", default="")
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--split", default="test")

    p_diag = sub.add_parser("diagnose")
    add_shared_args(p_diag)
    p_diag.add_argument("--pretrain-dir", default=os.path.join("sensor_work", "sjepa_runs", "pretrain"))
    p_diag.add_argument("--checkpoint", default="", help="optional probe/finetune ckpt to eval on test")
    p_diag.add_argument("--out", default="")

    args = parser.parse_args()
    # Smaller default batch for denser sensor tokens.
    if args.input in ("sensors", "both") and args.batch_size == 32:
        args.batch_size = 16
    if args.cmd == "pretrain":
        pretrain(args)
    elif args.cmd == "finetune":
        finetune(args)
    elif args.cmd == "diagnose":
        diagnose(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
