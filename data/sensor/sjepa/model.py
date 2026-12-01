"""Minimal S-JEPA model for our 12-joint sensor skeletons.

Architecture pieces:
  - Skeleton patch embed + motion-aware masking  (from MAMP)
  - View encoder + EMA target encoder + predictor (from I-JEPA / S-JEPA)
  - Latent matching with optional centering       (from S-JEPA)
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, dim, hidden, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Block(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        return x + self.mlp(self.norm2(x))


class SkeletonEncoder(nn.Module):
    """Embed (B, T, V, 3) into joint-time tokens and encode with a transformer."""

    def __init__(
        self,
        num_frames=120,
        num_joints=12,
        t_patch=4,
        dim=256,
        depth=6,
        heads=8,
        mlp_ratio=4.0,
        drop=0.0,
    ):
        super().__init__()
        assert num_frames % t_patch == 0
        self.num_frames = num_frames
        self.num_joints = num_joints
        self.t_patch = t_patch
        self.dim = dim
        self.t_grid = num_frames // t_patch
        self.num_tokens = self.t_grid * num_joints

        # Same idea as MAMP SkeleEmbed: Conv2d over (time, joint).
        self.proj = nn.Conv2d(3, dim, kernel_size=(t_patch, 1), stride=(t_patch, 1))
        self.temp_embed = nn.Parameter(torch.zeros(1, self.t_grid, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, num_joints, dim))
        nn.init.trunc_normal_(self.temp_embed, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def embed(self, joints: torch.Tensor) -> torch.Tensor:
        # joints: (B, T, V, 3) -> (B, Te, V, C)
        x = joints.permute(0, 3, 1, 2).contiguous()  # B,3,T,V
        x = self.proj(x)  # B,C,Te,V
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x + self.temp_embed + self.pos_embed
        return x  # B, Te, V, C

    def forward_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (B, L, C)
        x = tokens
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        x = self.embed(joints).flatten(1, 2)  # B, Te*V, C
        return self.forward_tokens(x)


class Predictor(nn.Module):
    def __init__(self, dim=256, pred_dim=256, depth=3, heads=8, mlp_ratio=4.0, num_tokens=360):
        super().__init__()
        self.proj_in = nn.Linear(dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([Block(pred_dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.proj_out = nn.Linear(pred_dim, dim)

    def forward(self, visible: torch.Tensor, ids_keep: torch.Tensor, ids_mask: torch.Tensor) -> torch.Tensor:
        """
        visible: (B, L_vis, C) encoder features of visible tokens
        ids_keep / ids_mask: (B, L_vis) / (B, L_mask) indices into the full token grid
        returns predicted features for masked tokens: (B, L_mask, C)
        """
        b, _, c = visible.shape
        x = self.proj_in(visible)
        # Build full sequence with mask tokens, then take only masked positions after transformer.
        full = self.mask_token.expand(b, self.pos_embed.size(1), -1).clone()
        full = full + self.pos_embed
        # Scatter visible tokens into their positions.
        vis = x + self.pos_embed.expand(b, -1, -1).gather(
            1, ids_keep.unsqueeze(-1).expand(-1, -1, x.size(-1))
        )
        full = full.scatter(1, ids_keep.unsqueeze(-1).expand(-1, -1, full.size(-1)), vis)
        for blk in self.blocks:
            full = blk(full)
        full = self.proj_out(self.norm(full))
        return full.gather(1, ids_mask.unsqueeze(-1).expand(-1, -1, full.size(-1)))


class SJEPA(nn.Module):
    def __init__(
        self,
        num_frames=120,
        num_joints=12,
        t_patch=4,
        dim=256,
        encoder_depth=6,
        predictor_depth=3,
        heads=8,
        mask_ratio=0.9,
        motion_tau=0.75,
        drop=0.0,
    ):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.motion_tau = motion_tau
        self.num_joints = num_joints
        self.t_patch = t_patch
        self.encoder = SkeletonEncoder(
            num_frames=num_frames,
            num_joints=num_joints,
            t_patch=t_patch,
            dim=dim,
            depth=encoder_depth,
            heads=heads,
            drop=drop,
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = Predictor(
            dim=dim,
            pred_dim=dim,
            depth=predictor_depth,
            heads=heads,
            num_tokens=self.encoder.num_tokens,
        )
        self.register_buffer("center", torch.zeros(dim))
        self.center_momentum = 0.9

    @torch.no_grad()
    def update_target(self, momentum: float):
        for p_t, p_s in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            p_t.data.mul_(momentum).add_(p_s.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def motion_aware_mask(self, joints: torch.Tensor):
        """Hide tokens with high motion more often (MAMP / S-JEPA). Returns ids_keep, ids_mask."""
        b, t, v, _ = joints.shape
        # Motion magnitude per frame, then average inside each temporal patch.
        motion = torch.zeros(b, t, v, device=joints.device)
        motion[:, 1:] = (joints[:, 1:] - joints[:, :-1]).norm(dim=-1)
        te = t // self.t_patch
        motion = motion.view(b, te, self.t_patch, v).mean(dim=2)  # B, Te, V
        score = motion.reshape(b, -1)  # B, L
        # Softmax temperature: higher score => more likely masked.
        prob = torch.softmax(score / max(self.motion_tau, 1e-6), dim=-1)
        l = score.size(1)
        n_keep = max(1, int(l * (1.0 - self.mask_ratio)))
        # Sample without replacement using Gumbel-top-k on log probs (keep low-motion).
        # Actually S-JEPA/MAMP keep low-motion visible and mask high-motion. So keep = lowest motion scores.
        # Use noise for stochasticity.
        noise = -torch.log(prob + 1e-8) + torch.rand_like(score) * 0.1
        ids_shuffle = torch.argsort(noise, dim=1)  # small noise first => keep
        ids_keep = ids_shuffle[:, :n_keep]
        ids_mask = ids_shuffle[:, n_keep:]
        return ids_keep.sort(dim=1).values, ids_mask.sort(dim=1).values

    def forward_pretrain(self, joints: torch.Tensor) -> dict:
        ids_keep, ids_mask = self.motion_aware_mask(joints)
        # View encoder on visible tokens only.
        emb = self.encoder.embed(joints).flatten(1, 2)  # B, L, C
        visible = emb.gather(1, ids_keep.unsqueeze(-1).expand(-1, -1, emb.size(-1)))
        visible = self.encoder.forward_tokens(visible)
        pred = self.predictor(visible, ids_keep, ids_mask)

        with torch.no_grad():
            target = self.target_encoder(joints)  # B, L, C  (full context)
            target = target.gather(1, ids_mask.unsqueeze(-1).expand(-1, -1, target.size(-1)))
            # S-JEPA centering.
            batch_center = target.mean(dim=(0, 1))
            self.center.mul_(self.center_momentum).add_(batch_center, alpha=1.0 - self.center_momentum)
            target = target - self.center

        # Soft cross-entropy in feature space (S-JEPA), with temperatures.
        # Fall back-friendly: also report smooth-L1 (I-JEPA style).
        tp, tt = 0.1, 0.06
        log_p = F.log_softmax(pred / tp, dim=-1)
        q = F.softmax(target / tt, dim=-1)
        loss_ce = -(q * log_p).sum(dim=-1).mean()
        loss_l1 = F.smooth_l1_loss(pred, target)
        return {"loss": loss_ce, "loss_ce": loss_ce.detach(), "loss_l1": loss_l1.detach()}

    def forward_features(self, joints: torch.Tensor) -> torch.Tensor:
        """Mean-pooled encoder features for classification (use target encoder at finetune/eval)."""
        enc = self.target_encoder if not self.training else self.encoder
        tokens = enc(joints)
        return tokens.mean(dim=1)


class ActivityHead(nn.Module):
    def __init__(
        self,
        backbone: SJEPA,
        num_classes: int = 9,
        freeze_backbone: bool = False,
        drop: float = 0.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(backbone.encoder.dim, num_classes)

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self.backbone.forward_features(joints)
        else:
            # During finetune, use the trainable encoder (copy weights from target at start).
            tokens = self.backbone.encoder(joints)
            feat = tokens.mean(dim=1)
        return self.fc(self.drop(feat))
