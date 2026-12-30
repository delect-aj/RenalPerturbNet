"""Unified RenCure / RenalPerturbNet model architectures, losses, and end-to-end wrapper.

Contains:
- GTExCellStateEncoder: 978-landmark Denoising Masked Autoencoder pretrained on GTEx v8 normal tissues
- Stage A (RenalPerturbNetCore, StageAConfig): Dual-regime dose-time FiLM + tri-path cell context +
  gene-level basal FiLM + low-rank OOD-shrunk interaction + high-dose stress residual
- FewShotCellAdapter: Lightweight cell-adapter + rank-8 output residual for rapid primary kidney adaptation
- Stage A Losses (differentiable_progeny_ulm, StageACompositeLoss)
- Stage B (CoreGeneTranslator, PlatformCalibrator, StageBPretrainCalibTranslator, translator_loss, eval_rna_metrics):
  Zero-circularity CrossNet + SwiGLU + ConditionedLowRankMoE translator (978 L1000 -> 1,134 GTEx v8 renal genes)
- End-to-End Wrapper (RenalPerturbNet)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# GTEx v8 Normal-Tissue Cell State Encoder (978 -> 384 -> 128 -> 384 -> 978)
# ==============================================================================

class GTExCellStateEncoder(nn.Module):
    """Denoising masked autoencoder pretrained on donor-disjoint GTEx v8 normal tissue profiles."""

    def __init__(self, in_dim: int = 978, hidden_dim: int = 384, latent_dim: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor, mask_prob: float = 0.25) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training and mask_prob > 0.0:
            keep = (torch.rand_like(x) >= mask_prob).float()
            x_in = x * keep
        else:
            x_in = x
        z = self.encoder(x_in)
        rec = self.decoder(z)
        return rec, z


# ==============================================================================
# Stage A: RenalPerturbNet-Core (978 L1000 Landmarks)
# ==============================================================================

@dataclass
class StageAConfig:
    unimol_dim: int = 512
    ecfp4_dim: int = 2048
    rdkit_dim: int = 20
    drug_hidden_dim: int = 256
    ecfp_hidden_dim: int = 64
    ecfp_dropout: float = 0.50
    drug_latent_noise: float = 0.05
    x0_dim: int = 978
    p0_dim: int = 296
    cell_hidden_dim: int = 128
    cell_basal_rank: int = 64
    coexpr_rank: int = 16
    grn_dim: int = 296
    landmark_dim: int = 978
    x0_feature_dropout: float = 0.25
    dropout: float = 0.15
    unimol_dropout: float = 0.20
    drug_res_dropout: float = 0.20
    shared_head_dropout: float = 0.25
    ema_momentum: float = 0.99
    cell_mode: str = "both"          # "both" | "x0_only" | "p0_only"
    dose_mode: str = "monotonic"     # "monotonic" | "concat" | "fourier"
    use_ema_center: bool = True
    use_gtex_context: bool = True
    gtex_dim: int = 128
    gtex_dropout: float = 0.20
    inter_rank: int = 64
    ood_center: float = 0.75
    ood_temp: float = 10.0
    ood_floor: float = 0.25
    n_centroids: int = 141
    use_linear_prior: bool = False
    mol_mode: str = "ecfp4_only"    # "ecfp4_only" (default v5 simplified) | "full_3sig" (legacy)


class RenalPerturbNetCore(nn.Module):
    """Co-expression-decorrelated drug-cell perturbation model with Uni-Mol-dominant encoder,
    low-rank cell context, orthogonal mechanism stream, and TF/pathway regulatory bottleneck."""

    def __init__(
        self,
        cfg: StageAConfig,
        cell_centroids: Optional[np.ndarray] = None,
        coexpr_basis: Optional[np.ndarray] = None,
        grn_prior: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.cfg = cfg
        dh = cfg.drug_hidden_dim

        # Molecular encoder: default single-stream ECFP4 (2048 -> ecfp_hidden_dim -> dh);
        # legacy "full_3sig" mode retained only for backward-compatible checkpoint loading.
        self.ecfp_drop = nn.Dropout(cfg.ecfp_dropout)
        self.ecfp_branch = nn.Sequential(
            nn.Linear(cfg.ecfp4_dim, cfg.ecfp_hidden_dim),
            nn.LayerNorm(cfg.ecfp_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(cfg.ecfp_hidden_dim, dh),
        )
        if cfg.mol_mode == "full_3sig":
            self.drug_proj = nn.Sequential(
                nn.Linear(cfg.unimol_dim + cfg.rdkit_dim, dh),
                nn.LayerNorm(dh),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
            )
            nn.init.normal_(self.ecfp_branch[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ecfp_branch[-1].bias)
            self.ecfp_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.drug_res = nn.Sequential(
            nn.Linear(dh, dh),
            nn.GELU(),
            nn.Dropout(cfg.drug_res_dropout),
            nn.Linear(dh, dh),
        )
        self.drug_ln = nn.LayerNorm(dh)

        self.pert_ln = nn.LayerNorm(dh)
        if cfg.dose_mode == "monotonic":
            self.dt_film = nn.Sequential(
                nn.Linear(4, 64),
                nn.GELU(),
                nn.Linear(64, 2 * dh),
            )
            nn.init.zeros_(self.dt_film[-1].weight)
            nn.init.zeros_(self.dt_film[-1].bias)
            self.w_pos = nn.Parameter(torch.tensor([-0.5], dtype=torch.float32))
            self.b_amp = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
            self.w_d = nn.Parameter(torch.tensor([-0.5], dtype=torch.float32))
            self.b_d = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
        elif cfg.dose_mode == "concat":
            self.dose_mlp = nn.Sequential(
                nn.Linear(dh + 2, dh),
                nn.LayerNorm(dh),
                nn.GELU(),
            )
        elif cfg.dose_mode == "fourier":
            freqs = torch.exp(torch.linspace(0.0, math.log(32.0), 8))
            self.register_buffer("fourier_freqs", freqs)
            self.dose_mlp = nn.Sequential(
                nn.Linear(dh + 17, dh),
                nn.LayerNorm(dh),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unknown dose_mode: {cfg.dose_mode}")

        ch = cfg.cell_hidden_dim
        self.x0_ln = nn.LayerNorm(cfg.x0_dim)
        self.x0_enc = nn.Sequential(
            nn.Linear(cfg.x0_dim, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, ch),
            nn.LayerNorm(ch),
        )
        self.p0_ln = nn.LayerNorm(cfg.p0_dim)
        self.p0_enc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(cfg.p0_dim, ch),
            nn.GELU(),
            nn.Linear(ch, ch),
            nn.LayerNorm(ch),
        )

        if cfg.cell_mode == "both":
            cell_fuse_in = ch * 2
        elif cfg.cell_mode in ("x0_only", "p0_only"):
            cell_fuse_in = ch
        else:
            raise ValueError(f"Unknown cell_mode: {cfg.cell_mode}")

        if cfg.use_gtex_context:
            self.gtex_ln = nn.LayerNorm(cfg.gtex_dim)
            self.gtex_drop = nn.Dropout(cfg.gtex_dropout)
            cell_fuse_in += cfg.gtex_dim

        # Gene-level basal FiLM modulation on shared drug response
        if cfg.cell_mode != "p0_only":
            self.alpha_x0 = nn.Parameter(torch.zeros(cfg.x0_dim, dtype=torch.float32))
        if cfg.cell_mode != "x0_only":
            self.linear_p0_scale = nn.Linear(cfg.p0_dim, cfg.landmark_dim, bias=False)
            nn.init.normal_(self.linear_p0_scale.weight, mean=0.0, std=0.005)

        self.cell_gate_mlp = nn.Sequential(
            nn.Linear(cell_fuse_in, dh),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(dh, dh),
        )
        self.cell_gate_skip = nn.Linear(cell_fuse_in, dh)

        self.cell_basal_mlp = nn.Sequential(
            nn.Linear(cell_fuse_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, cfg.landmark_dim),
        )
        if cfg.cell_mode != "p0_only":
            self.cell_basal_x0_skip = nn.Sequential(
                nn.Linear(cfg.x0_dim, cfg.cell_basal_rank, bias=False),
                nn.Linear(cfg.cell_basal_rank, cfg.landmark_dim, bias=False),
            )
            nn.init.normal_(self.cell_basal_x0_skip[0].weight, mean=0.0, std=0.03)
            nn.init.normal_(self.cell_basal_x0_skip[1].weight, mean=0.0, std=0.01)
        if cfg.cell_mode != "x0_only":
            self.cell_basal_p0_skip = nn.Linear(cfg.p0_dim, cfg.landmark_dim, bias=False)
            nn.init.normal_(self.cell_basal_p0_skip.weight, mean=0.0, std=0.005)
        self.act_gate_head = nn.Linear(dh, 1)

        # Dual-stream disentangled output: low-rank co-expression vs. orthogonal nonlinear mechanism
        self.coexpr_head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(dh, 64),
            nn.GELU(),
            nn.Linear(64, cfg.coexpr_rank),
        )
        self.shared_head = nn.Sequential(
            nn.Linear(dh, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(cfg.shared_head_dropout),
            nn.Linear(512, cfg.landmark_dim),
        )

        # Biological regulatory pathway/TF bottleneck (PROGENy + CollecTRI -> landmark genes)
        self.grn_head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(dh + cell_fuse_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, cfg.grn_dim),
        )
        nn.init.normal_(self.grn_head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.grn_head[-1].bias)
        self.grn_scale = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))

        if coexpr_basis is not None:
            cb_t = torch.from_numpy(np.asarray(coexpr_basis, dtype=np.float32))
        else:
            cb_t = torch.zeros(cfg.coexpr_rank, cfg.landmark_dim, dtype=torch.float32)
        self.register_buffer("coexpr_basis", cb_t)

        if grn_prior is not None:
            gp_t = torch.from_numpy(np.asarray(grn_prior, dtype=np.float32))
        else:
            gp_t = torch.zeros(cfg.grn_dim, cfg.landmark_dim, dtype=torch.float32)
        self.register_buffer("grn_prior", gp_t)

        # Low-rank drug x cell interaction bottleneck with OOD centroid shrinkage
        self.w_inter_down = nn.Linear(dh, cfg.inter_rank, bias=False)
        self.w_inter_up = nn.Linear(cfg.inter_rank, cfg.landmark_dim, bias=False)
        nn.init.normal_(self.w_inter_down.weight, mean=0.0, std=0.03)
        nn.init.normal_(self.w_inter_up.weight, mean=0.0, std=0.02)
        self.lambda_scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        # High-dose stress residual branch (>10 uM)
        self.w_hd = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self.b_hd = nn.Parameter(torch.tensor([-1.5], dtype=torch.float32))
        self.stress_head = nn.Sequential(
            nn.Linear(dh + cell_fuse_in, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, cfg.landmark_dim),
        )
        nn.init.normal_(self.stress_head[-1].weight, mean=0.0, std=0.005)
        nn.init.zeros_(self.stress_head[-1].bias)

        if cell_centroids is not None:
            c_t = torch.from_numpy(np.asarray(cell_centroids, dtype=np.float32))
            c_t = c_t - c_t.mean(dim=-1, keepdim=True)
            c_t = F.normalize(c_t, dim=-1)
        else:
            c_t = torch.zeros(cfg.n_centroids, cfg.x0_dim, dtype=torch.float32)
        self.register_buffer("cell_centroids", c_t)

        self.register_buffer("mu_ema", torch.zeros(dh, dtype=torch.float32))
        self.register_buffer("ema_initialized", torch.tensor(False, dtype=torch.bool))

        if cfg.use_linear_prior:
            lin_dim = cfg.ecfp4_dim + cfg.x0_dim + 2
            self.register_buffer("lin_W", torch.zeros((lin_dim, cfg.landmark_dim), dtype=torch.float32))
            self.register_buffer("lin_b", torch.zeros((cfg.landmark_dim,), dtype=torch.float32))
            self.register_buffer("lin_dose_mean", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("lin_dose_std", torch.tensor(1.0, dtype=torch.float32))

    def init_zero_residual_heads(self) -> None:
        """Zero-initialize all final output linear heads so Epoch 0 starts exactly at the linear prior."""
        head_names = (
            "shared_head",
            "stress_head",
            "cell_basal_mlp",
            "cell_basal_x0_skip",
            "cell_basal_p0_skip",
            "coexpr_head",
            "grn_head",
            "w_inter_up",
        )
        for mod_name in head_names:
            mod = getattr(self, mod_name, None)
            if mod is not None:
                for m in reversed(list(mod.modules())):
                    if isinstance(m, nn.Linear):
                        nn.init.zeros_(m.weight)
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
                        break

    def set_linear_prior(self, lin_prior: Dict) -> None:
        """Load closed-form zero-leakage L2 linear prior weights into registered buffers."""
        assert self.cfg.use_linear_prior, "cfg.use_linear_prior must be True"
        self.lin_W.copy_(lin_prior["W"].to(self.lin_W.device, dtype=self.lin_W.dtype))
        self.lin_b.copy_(lin_prior["b"].to(self.lin_b.device, dtype=self.lin_b.dtype))
        self.lin_dose_mean.fill_(float(lin_prior["dose_mean"]))
        self.lin_dose_std.fill_(float(lin_prior["dose_std"]))

    def encode_pert(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ec = self.ecfp_branch(self.ecfp_drop(ecfp4))
        if self.cfg.mol_mode == "full_3sig":
            u_in = (
                F.dropout(unimol, p=self.cfg.unimol_dropout, training=self.training)
                if self.cfg.unimol_dropout > 0.0
                else unimol
            )
            base = self.drug_proj(torch.cat([u_in, rdkit_desc], dim=-1))
            h = base + torch.clamp(self.ecfp_gate, 0.0, 1.0) * ec
        else:
            h = ec
        z_drug = self.drug_ln(h + self.drug_res(h))
        if self.training and self.cfg.drug_latent_noise > 0.0:
            z_drug = z_drug + self.cfg.drug_latent_noise * torch.randn_like(z_drug)

        d_clamped = torch.clamp(dose_uM, min=1e-4, max=1e5)
        d_shift = (torch.log10(d_clamped + 1e-4) - math.log10(1e-4)).unsqueeze(-1)
        d_high = F.relu(torch.log10(d_clamped) - 1.0).unsqueeze(-1)
        t_feat = torch.log2(torch.clamp(time_h, min=1e-2) / 24.0).unsqueeze(-1)

        if self.cfg.dose_mode == "monotonic":
            dt_vec = torch.cat([d_shift, d_high, t_feat, d_shift * t_feat], dim=-1)
            gamma_dt, beta_dt = self.dt_film(dt_vec).chunk(2, dim=-1)
            amp = F.softplus(F.softplus(self.w_pos) * d_shift + self.b_amp)
            z_pert = amp * self.pert_ln(z_drug * (1.0 + 0.5 * torch.tanh(gamma_dt)) + beta_dt)
            g_d = torch.sigmoid(F.softplus(self.w_d) * d_shift + self.b_d)
        elif self.cfg.dose_mode == "concat":
            z_pert = self.dose_mlp(torch.cat([z_drug, d_shift, t_feat], dim=-1))
            g_d = torch.ones_like(d_shift)
        else:
            ang = d_shift * self.fourier_freqs.unsqueeze(0)
            ff = torch.cat([torch.sin(ang), torch.cos(ang), t_feat], dim=-1)
            z_pert = self.dose_mlp(torch.cat([z_drug, ff], dim=-1))
            g_d = torch.ones_like(d_shift)
        return z_pert, g_d, d_shift, d_high

    def encode_cell(
        self,
        x0: torch.Tensor,
        p0: torch.Tensor,
        h_gtex: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        x0_in = None
        p0_in = None
        feats = []
        if self.cfg.cell_mode != "p0_only":
            x0_in = F.dropout(self.x0_ln(x0), p=self.cfg.x0_feature_dropout, training=self.training)
            feats.append(self.x0_enc(x0_in))
        if self.cfg.cell_mode != "x0_only":
            p0_in = self.p0_ln(p0)
            feats.append(self.p0_enc(p0_in))
        if self.cfg.use_gtex_context:
            if h_gtex is None:
                raise ValueError("h_gtex must be provided when StageAConfig.use_gtex_context is True.")
            feats.append(self.gtex_drop(self.gtex_ln(h_gtex)))

        h_cell = torch.cat(feats, dim=-1)
        cell_gate = torch.tanh(self.cell_gate_mlp(h_cell) + 0.5 * self.cell_gate_skip(h_cell))
        dx_cb = self.cell_basal_mlp(h_cell)
        if x0_in is not None:
            dx_cb = dx_cb + self.cell_basal_x0_skip(x0_in)
        if p0_in is not None:
            dx_cb = dx_cb + self.cell_basal_p0_skip(p0_in)

        scale_logits = x0.new_zeros((x0.shape[0], self.cfg.landmark_dim))
        if x0_in is not None:
            scale_logits = scale_logits + self.alpha_x0.unsqueeze(0) * x0_in
        if p0_in is not None:
            scale_logits = scale_logits + self.linear_p0_scale(p0_in)
        gene_scale = 1.0 + 0.5 * torch.tanh(scale_logits)
        return h_cell, cell_gate, dx_cb, x0_in, p0_in, gene_scale

    def forward(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0: torch.Tensor,
        p0: torch.Tensor,
        h_gtex: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        z_pert, g_d, d_shift, d_high = self.encode_pert(unimol, ecfp4, rdkit_desc, dose_uM, time_h)
        h_cell, cell_gate, dx_cb, x0_in, _, gene_scale = self.encode_cell(x0, p0, h_gtex)

        if self.cfg.dose_mode == "monotonic":
            g_act = g_d * (1.0 - torch.exp(-2.0 * d_shift)) * torch.sigmoid(self.act_gate_head(z_pert))
        else:
            g_act = torch.sigmoid(self.act_gate_head(z_pert))
        dx_cell_basal = g_act * dx_cb

        # Unbounded low-rank co-expression stream (top-K principal axes)
        dx_coexpr = gene_scale * ((self.coexpr_head(z_pert) * g_d) @ self.coexpr_basis)

        # Orthogonal nonlinear mechanism + TF/pathway regulatory bottleneck stream
        grn_act = self.grn_head(torch.cat([z_pert, h_cell], dim=-1)) * g_d
        raw_mech = gene_scale * self.shared_head(z_pert) + self.grn_scale * (grn_act @ self.grn_prior)
        dx_mech = raw_mech - (raw_mech @ self.coexpr_basis.T) @ self.coexpr_basis
        dx_shared = dx_coexpr + dx_mech

        z_p_inter = z_pert * g_d
        if self.cfg.use_ema_center:
            if self.training and not getattr(self, "freeze_ema", False):
                batch_mean = z_p_inter.detach().mean(dim=0)
                if not bool(self.ema_initialized.item()):
                    self.mu_ema.copy_(batch_mean)
                    self.ema_initialized.fill_(True)
                else:
                    m = self.cfg.ema_momentum
                    self.mu_ema.mul_(m).add_(batch_mean, alpha=1.0 - m)
            z_p_c = z_p_inter - self.mu_ema.unsqueeze(0)
        else:
            z_p_c = z_p_inter

        if x0_in is not None and self.cell_centroids.norm(dim=-1).max().item() > 1e-6:
            x0_c = x0 - x0.mean(dim=-1, keepdim=True)
            x0_unit = F.normalize(x0_c, dim=-1)
            max_cos = (x0_unit @ self.cell_centroids.T).max(dim=-1).values
            s_ood = self.cfg.ood_floor + (1.0 - self.cfg.ood_floor) * torch.sigmoid(
                (max_cos - self.cfg.ood_center) * self.cfg.ood_temp
            )
        else:
            s_ood = torch.ones(x0.shape[0], device=x0.device, dtype=x0.dtype)

        dx_inter_lr = s_ood.unsqueeze(-1) * (
            self.lambda_scale * self.w_inter_up(self.w_inter_down(z_p_c * cell_gate))
        )
        hd_gate = torch.sigmoid(self.w_hd * d_high + self.b_hd) * (d_high > 0.0).float()
        dx_stress = hd_gate * self.stress_head(torch.cat([z_pert, h_cell], dim=-1))
        dx_inter = dx_inter_lr + dx_stress

        dx_deep = dx_shared + dx_cell_basal + dx_inter
        if self.cfg.use_linear_prior:
            dz = ((torch.log10(torch.clamp(dose_uM, min=1e-6)) - self.lin_dose_mean) / self.lin_dose_std).unsqueeze(-1)
            t24 = (time_h >= 12.0).to(ecfp4.dtype).unsqueeze(-1)
            lin_feat = torch.cat([ecfp4, x0, dz, t24], dim=-1)
            dx_lin = lin_feat @ self.lin_W + self.lin_b
            dx_hat = dx_lin + dx_deep
        else:
            dx_hat = dx_deep
        return {
            "dx_hat": dx_hat,
            "dx_deep": dx_deep,
            "dx_shared": dx_shared,
            "dx_cell_basal": dx_cell_basal,
            "dx_inter": dx_inter,
            "cell_gate": cell_gate,
            "z_pert": z_pert,
            "s_ood": s_ood.detach(),
        }


# ==============================================================================
# Few-Shot Primary Kidney Cell Adapter
# ==============================================================================

class FewShotCellAdapter(nn.Module):
    """Lightweight adapter for new primary kidney cells using a small set of reference drugs.

    Freezes the chemical encoder and shared perturbation head, while adapting only cell-state
    projections, gene-level basal FiLM, interaction weights, and a rank-8 residual output adapter.
    """

    def __init__(self, base_model: RenalPerturbNetCore, rank: int = 8) -> None:
        super().__init__()
        self.base = base_model
        dim = base_model.cfg.landmark_dim
        self.adapter = nn.Sequential(
            nn.Linear(dim, rank, bias=False),
            nn.GELU(),
            nn.Linear(rank, dim, bias=True),
        )
        nn.init.normal_(self.adapter[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.adapter[2].weight)
        nn.init.zeros_(self.adapter[2].bias)

        frozen_prefixes = (
            "drug_proj",
            "drug_res",
            "drug_ln",
            "dt_film",
            "dose_mlp",
            "pert_ln",
            "w_pos",
            "b_amp",
            "w_d",
            "b_d",
            "shared_head",
        )
        for name, param in self.base.named_parameters():
            param.requires_grad = not any(name.startswith(p) for p in frozen_prefixes)

    def forward(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0: torch.Tensor,
        p0: torch.Tensor,
        h_gtex: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.base(unimol, ecfp4, rdkit_desc, dose_uM, time_h, x0, p0, h_gtex=h_gtex)
        dx = out["dx_hat"]
        return dx + self.adapter(dx)

    @classmethod
    def adapt_on_support(
        cls,
        base_model: RenalPerturbNetCore,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0: torch.Tensor,
        p0: torch.Tensor,
        dx_target: torch.Tensor,
        h_gtex: Optional[torch.Tensor] = None,
        steps: int = 50,
        lr: float = 3e-4,
        weight_decay: float = 1e-3,
        l2_sp_weight: float = 0.05,
        rank: int = 8,
    ) -> "FewShotCellAdapter":
        """Fit a lightweight cell adapter on K reference drugs for an unseen primary cell type."""
        adapted = cls(copy.deepcopy(base_model), rank=rank).to(x0.device)
        trainable = [(n, p) for n, p in adapted.named_parameters() if p.requires_grad]
        anchor = {n: p.detach().clone() for n, p in trainable}
        opt = torch.optim.AdamW([p for _, p in trainable], lr=lr, weight_decay=weight_decay)

        adapted.train()
        for _ in range(steps):
            pred = adapted(unimol, ecfp4, rdkit_desc, dose_uM, time_h, x0, p0, h_gtex=h_gtex)
            l_reg = F.smooth_l1_loss(pred, dx_target, beta=0.5)
            pc = pred - pred.mean(dim=-1, keepdim=True)
            yc = dx_target - dx_target.mean(dim=-1, keepdim=True)
            l_cos = (1.0 - F.cosine_similarity(pc, yc, dim=-1)).mean()
            l2sp = sum(0.5 * (p - anchor[n]).pow(2).sum() for n, p in trainable)
            loss = l_reg + 0.75 * l_cos + l2_sp_weight * l2sp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 2.0)
            opt.step()
        adapted.eval()
        return adapted


# ==============================================================================
# Stage A Losses
# ==============================================================================

def differentiable_progeny_ulm(dx_978: torch.Tensor, W_progeny: torch.Tensor) -> torch.Tensor:
    """Compute differentiable PROGENy-14 ULM t-statistics."""
    G = float(dx_978.shape[1])
    Xc = dx_978 - dx_978.mean(dim=1, keepdim=True)
    X_norm = torch.clamp(torch.norm(Xc, dim=1, keepdim=True), min=1e-6)
    Wc = W_progeny - W_progeny.mean(dim=0, keepdim=True)
    W_norm = torch.clamp(torch.norm(Wc, dim=0, keepdim=True), min=1e-6)
    r = (Xc @ Wc) / (X_norm @ W_norm)
    r = torch.clamp(r, -0.999, 0.999)
    return r * torch.sqrt((G - 2.0) / torch.clamp(1.0 - r * r, min=1e-4))


class StageACompositeLoss(nn.Module):
    def __init__(
        self,
        W_progeny: torch.Tensor,
        w_reg: float = 1.0,
        deg_top_frac: float = 0.10,
        deg_weight: float = 2.0,
        w_cos: float = 0.75,
        w_dm: float = 0.25,
        w_path: float = 0.20,
        w_cell_diff: float = 0.70,
        inter_l2_weight: float = 0.03,
        basal_l2_weight: float = 0.002,
    ):
        super().__init__()
        self.register_buffer("W_progeny", W_progeny.float())
        self.w_reg = w_reg
        self.deg_top_frac = deg_top_frac
        self.deg_weight = deg_weight
        self.w_cos = w_cos
        self.w_dm = w_dm
        self.w_path = w_path
        self.w_cell_diff = w_cell_diff
        self.inter_l2_weight = inter_l2_weight
        self.basal_l2_weight = basal_l2_weight

    def forward(
        self,
        dx_hat: torch.Tensor,
        dx_true: torch.Tensor,
        dx_inter: torch.Tensor,
        sw_reg: torch.Tensor,
        dx_cell_basal: Optional[torch.Tensor] = None,
        mu_drug: Optional[torch.Tensor] = None,
        has_mu_drug: Optional[torch.Tensor] = None,
        pair_a: Optional[torch.Tensor] = None,
        pair_b: Optional[torch.Tensor] = None,
        sw_dir: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        sw_r = sw_reg / torch.clamp(sw_reg.mean(), min=1e-6)
        sw_d_raw = sw_dir if sw_dir is not None else sw_reg
        sw_d = sw_d_raw / torch.clamp(sw_d_raw.mean(), min=1e-6)

        # Pure Miller et al. (Nature Biotechnology 2026) continuous WMSE (eps=0)
        abs_y = dx_true.abs()
        y_min = abs_y.amin(dim=1, keepdim=True)
        y_max = abs_y.amax(dim=1, keepdim=True)
        a_norm = (abs_y - y_min) / (y_max - y_min + 1e-8)
        w_raw = a_norm.pow(2)
        w_miller = w_raw / torch.clamp(w_raw.sum(dim=1, keepdim=True), min=1e-8)
        wmse_per_sample = ((dx_hat - dx_true).pow(2) * w_miller).sum(dim=1)
        l_reg = 0.25 * (wmse_per_sample * sw_r).mean()

        dh_c = dx_hat - dx_hat.mean(dim=-1, keepdim=True)
        dt_c = dx_true - dx_true.mean(dim=-1, keepdim=True)
        pearson_sim = F.cosine_similarity(dh_c, dt_c, dim=-1)
        l_cos = ((1.0 - pearson_sim) * sw_d).mean()

        if mu_drug is not None and has_mu_drug is not None and bool(has_mu_drug.any()):
            mask = has_mu_drug
            dh_dm = dx_hat[mask] - mu_drug[mask]
            dt_dm = dx_true[mask] - mu_drug[mask]
            valid_dm = (dh_dm.norm(dim=-1) > 1e-6) & (dt_dm.norm(dim=-1) > 1e-6)
            if bool(valid_dm.any()):
                dm_cos = F.cosine_similarity(dh_dm[valid_dm], dt_dm[valid_dm], dim=-1)
                l_dm = ((1.0 - dm_cos) * sw_d[mask][valid_dm]).mean()
            else:
                l_dm = dx_hat.new_zeros(())
        else:
            l_dm = dx_hat.new_zeros(())

        p_hat = differentiable_progeny_ulm(dx_hat, self.W_progeny)
        p_true = differentiable_progeny_ulm(dx_true, self.W_progeny)
        p_cos = 1.0 - F.cosine_similarity(p_hat, p_true, dim=-1)
        p_sl1 = F.smooth_l1_loss(p_hat / 5.0, p_true / 5.0, beta=0.5, reduction="none").mean(dim=1)
        l_path = ((0.5 * p_cos + 0.1 * p_sl1) * sw_d).mean()

        if self.w_cell_diff > 0.0 and pair_a is not None and pair_b is not None and len(pair_a) > 0:
            diff_hat = dx_hat[pair_a] - dx_hat[pair_b]
            diff_true = dx_true[pair_a] - dx_true[pair_b]
            diff_cos = 1.0 - F.cosine_similarity(diff_hat, diff_true, dim=-1)
            diff_mse = F.mse_loss(diff_hat, diff_true, reduction="none").mean(dim=1)
            l_cell_diff = (0.4 * diff_cos + 0.1 * diff_mse).mean()
        else:
            l_cell_diff = dx_hat.new_zeros(())

        l_inter = dx_inter.pow(2).mean()
        l_basal = dx_cell_basal.pow(2).mean() if dx_cell_basal is not None else dx_hat.new_zeros(())

        total = (
            self.w_reg * l_reg
            + self.w_cos * l_cos
            + self.w_dm * l_dm
            + self.w_path * l_path
            + self.w_cell_diff * l_cell_diff
            + self.inter_l2_weight * l_inter
            + self.basal_l2_weight * l_basal
        )
        return {
            "total": total,
            "l_reg": l_reg.detach(),
            "l_cos": l_cos.detach(),
            "l_dm": l_dm.detach(),
            "l_path": l_path.detach(),
            "l_cell_diff": l_cell_diff.detach(),
            "l_inter": l_inter.detach(),
            "l_basal": l_basal.detach(),
        }


class SoftWhitenedSpectralLoss(nn.Module):
    """Balances gradient weight across gene co-expression principal axes."""

    def __init__(self, Vt_np: np.ndarray, lam_np: np.ndarray, alpha: float = 0.35, tau_frac: float = 0.05):
        super().__init__()
        self.register_buffer("Vt", torch.from_numpy(Vt_np.astype(np.float32)))
        lam = lam_np.astype(np.float64)
        tau = tau_frac * float(np.mean(lam))
        w = (lam + tau) ** (-alpha)
        w = w / np.mean(w)
        self.register_buffer("pc_weights", torch.from_numpy(w.astype(np.float32)))

    def forward(
        self, dx_hat: torch.Tensor, dx_true: torch.Tensor, sw: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        err_pc = (dx_hat - dx_true) @ self.Vt.T
        per_sample = (
            F.smooth_l1_loss(err_pc, torch.zeros_like(err_pc), beta=0.5, reduction="none")
            * self.pc_weights.unsqueeze(0)
        ).mean(dim=1)
        if sw is None:
            return per_sample.mean()
        sw_n = sw / torch.clamp(sw.mean(), min=1e-6)
        return (per_sample * sw_n).mean()


# ==============================================================================
# Stage B: Zero-Circularity Gene Extrapolation (CrossNet + SwiGLU + CondMoE)
# ==============================================================================

class PreNormSwiGLUBlock(nn.Module):
    """Pre-Norm SwiGLU residual block capturing multiplicative gene interactions."""

    def __init__(self, dim: int = 1024, hidden: int = 1024, dropout: float = 0.15) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(dim, hidden)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        gated = F.silu(self.w1(h)) * self.w2(h)
        return x + self.drop(self.w3(self.drop(gated)))


class LowRankCrossNet(nn.Module):
    """Two-layer low-rank cross network on landmark gene inputs."""

    def __init__(self, dim: int = 978, rank: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            ln = nn.LayerNorm(dim)
            v = nn.Linear(dim, rank, bias=False)
            u = nn.Linear(rank, dim, bias=True)
            nn.init.normal_(u.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(u.bias)
            self.layers.append(nn.ModuleDict({"ln": ln, "v": v, "u": u}))

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for layer in self.layers:
            xl = x0 * layer["u"](layer["v"](layer["ln"](xl))) + xl
        return xl


class ConditionedLowRankMoE(nn.Module):
    """Implicit cell-state routed mixture of low-rank linear experts."""

    def __init__(self, in_dim: int = 978, out_dim: int = 1134, n_experts: int = 8, rank: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.router = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_experts),
        )
        self.V = nn.Parameter(torch.empty(n_experts, in_dim, rank))
        self.U = nn.Parameter(torch.empty(n_experts, rank, out_dim))
        nn.init.normal_(self.V, mean=0.0, std=1.0 / np.sqrt(in_dim))
        nn.init.normal_(self.U, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pi = F.softmax(self.router(x), dim=-1)
        h_r = torch.einsum("bi,kir->bkr", x, self.V)
        y_k = torch.einsum("bkr,kro->bko", h_r, self.U)
        y_moe = torch.einsum("bko,bk->bo", y_k, pi)
        return y_moe, pi


class CoreGeneTranslator(nn.Module):
    """Pretrained on real GTEx v8 RNA-seq: CrossNet + SwiGLU + Conditioned Low-Rank MoE."""

    def __init__(self, in_dim: int = 978, out_dim: int = 1134, hidden_dim: int = 1024, dropout: float = 0.15) -> None:
        super().__init__()
        self.linear_skip = nn.Linear(in_dim, out_dim)
        self.cross = LowRankCrossNet(dim=in_dim, rank=64, n_layers=2)
        self.moe = ConditionedLowRankMoE(in_dim=in_dim, out_dim=out_dim, n_experts=8, rank=64, dropout=dropout)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([
            PreNormSwiGLUBlock(hidden_dim, hidden_dim, dropout),
            PreNormSwiGLUBlock(hidden_dim, hidden_dim, dropout),
        ])
        self.out_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.normal_(self.out_head[1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_head[1].bias)

    def forward(self, x_rna978_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_cross = self.cross(x_rna978_z)
        h = self.in_proj(x_cross)
        for blk in self.blocks:
            h = blk(h)
        y_moe, pi = self.moe(x_rna978_z)
        out = self.linear_skip(x_rna978_z) + y_moe + self.out_head(h)
        return out, pi


class PlatformCalibrator(nn.Module):
    """Maps standardized L1000 978 landmarks -> standardized RNA-seq 978 landmark space."""

    def __init__(self, dim: int = 978, hidden_dim: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.linear_proj = nn.Linear(dim, dim)
        nn.init.eye_(self.linear_proj.weight)
        nn.init.zeros_(self.linear_proj.bias)
        self.res_net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        nn.init.normal_(self.res_net[4].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.res_net[4].bias)

    def forward(self, x_l1000_z: torch.Tensor) -> torch.Tensor:
        return self.linear_proj(x_l1000_z) + self.res_net(x_l1000_z)


class ReversePlatformCalibrator(nn.Module):
    """Maps standardized RNA-seq 978 landmarks -> standardized L1000 978 landmark space."""

    def __init__(self, dim: int = 978, hidden_dim: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.linear_proj = nn.Linear(dim, dim)
        nn.init.eye_(self.linear_proj.weight)
        nn.init.zeros_(self.linear_proj.bias)
        self.res_net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        nn.init.normal_(self.res_net[4].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.res_net[4].bias)

    def forward(self, x_rna_z: torch.Tensor) -> torch.Tensor:
        return self.linear_proj(x_rna_z) + self.res_net(x_rna_z)


class StageBPretrainCalibTranslator(nn.Module):
    """End-to-end Stage B translator: PlatformCalibrator + CoreGeneTranslator."""

    def __init__(self, lm_valid_mask: np.ndarray) -> None:
        super().__init__()
        self.calibrator = PlatformCalibrator(dim=978, hidden_dim=512, dropout=0.15)
        self.core = CoreGeneTranslator(in_dim=978, out_dim=1134, hidden_dim=1024, dropout=0.15)
        self.register_buffer("lm_mask", torch.from_numpy(lm_valid_mask.astype(np.float32)).unsqueeze(0))

    def forward(self, x_l1000_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_cal = self.calibrator(x_l1000_z) * self.lm_mask
        pred_1134, pi = self.core(x_cal)
        return pred_1134, x_cal, pi


def translator_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Composite Stage B loss: MSE + sample cosine + centered gene cosine."""
    mse = F.mse_loss(pred, tgt)
    cos_sample = (1.0 - F.cosine_similarity(pred, tgt, dim=1)).mean()
    p_c = pred - pred.mean(dim=0, keepdim=True)
    t_c = tgt - tgt.mean(dim=0, keepdim=True)
    valid_g = (p_c.norm(dim=0) > 1e-6) & (t_c.norm(dim=0) > 1e-6)
    cos_gene = (1.0 - F.cosine_similarity(p_c[:, valid_g], t_c[:, valid_g], dim=0)).mean() if bool(valid_g.any()) else pred.new_zeros(())
    return mse + 0.20 * cos_sample + 0.20 * cos_gene


def eval_rna_metrics(tgt: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Compute sample Pearson r, gene Pearson r, overall R2, and gene-wise R2 on RNA-seq targets."""
    t = tgt.astype(np.float64)
    p = pred.astype(np.float64)

    tc_s = t - t.mean(axis=1, keepdims=True)
    pc_s = p - p.mean(axis=1, keepdims=True)
    den_s = np.sqrt((tc_s ** 2).sum(axis=1) * (pc_s ** 2).sum(axis=1))
    ok_s = den_s > 1e-8
    sample_r = float(np.mean((tc_s[ok_s] * pc_s[ok_s]).sum(axis=1) / den_s[ok_s]))

    tc_g = t - t.mean(axis=0, keepdims=True)
    pc_g = p - p.mean(axis=0, keepdims=True)
    den_g = np.sqrt((tc_g ** 2).sum(axis=0) * (pc_g ** 2).sum(axis=0))
    ok_g = den_g > 1e-8
    gene_r_arr = (tc_g[:, ok_g] * pc_g[:, ok_g]).sum(axis=0) / den_g[ok_g]
    gene_r_mean = float(np.mean(gene_r_arr))
    gene_r_median = float(np.median(gene_r_arr))

    sse_total = float(np.sum((p - t) ** 2))
    sst_total = float(np.sum(tc_g ** 2))
    overall_r2 = float(1.0 - sse_total / sst_total)

    sse_g = np.sum((p - t) ** 2, axis=0)
    sst_g = np.sum(tc_g ** 2, axis=0)
    ok_var = sst_g > 1e-8
    gene_r2_arr = 1.0 - sse_g[ok_var] / sst_g[ok_var]
    mean_gene_r2 = float(np.mean(gene_r2_arr))
    median_gene_r2 = float(np.median(gene_r2_arr))

    return {
        "n_samples": int(t.shape[0]),
        "n_genes": int(t.shape[1]),
        "sample_pearson_r": round(sample_r, 4),
        "gene_pearson_mean": round(gene_r_mean, 4),
        "gene_pearson_median": round(gene_r_median, 4),
        "overall_r2": round(overall_r2, 4),
        "gene_r2_mean": round(mean_gene_r2, 4),
        "gene_r2_median": round(median_gene_r2, 4),
    }


# ==============================================================================
# Unified End-to-End Wrapper (Stage A + Stage B -> 978 + 1,134 Target Genes)
# ==============================================================================

class RenalPerturbNet(nn.Module):
    """End-to-end predictor combining Stage A (L1000 978), GTEx normal-tissue context, bidirectional calibration, and Stage B (1,134 renal genes)."""

    def __init__(
        self,
        stage_a: RenalPerturbNetCore,
        stage_b: StageBPretrainCalibTranslator,
        x0_mean: np.ndarray,
        x0_std: np.ndarray,
        l1_mean: np.ndarray,
        l1_std: np.ndarray,
        gtex_encoder: Optional[GTExCellStateEncoder] = None,
        reverse_calibrator: Optional[ReversePlatformCalibrator] = None,
        rna_mean: Optional[np.ndarray] = None,
        rna_std: Optional[np.ndarray] = None,
        p0_W: Optional[np.ndarray] = None,
        p0_mean: Optional[np.ndarray] = None,
        p0_std: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.stage_a = stage_a
        self.stage_b = stage_b
        self.gtex_encoder = gtex_encoder
        self.reverse_calibrator = reverse_calibrator
        self.register_buffer("x0_mean", torch.from_numpy(np.asarray(x0_mean, dtype=np.float32)))
        self.register_buffer("x0_std", torch.from_numpy(np.asarray(x0_std, dtype=np.float32)))
        self.register_buffer("l1_mean", torch.from_numpy(np.asarray(l1_mean, dtype=np.float32).reshape(1, -1)))
        self.register_buffer("l1_std", torch.from_numpy(np.asarray(l1_std, dtype=np.float32).reshape(1, -1)))
        if rna_mean is not None and rna_std is not None:
            self.register_buffer("rna_mean", torch.from_numpy(np.asarray(rna_mean, dtype=np.float32).reshape(1, -1)))
            self.register_buffer("rna_std", torch.from_numpy(np.asarray(rna_std, dtype=np.float32).reshape(1, -1)))
        else:
            self.rna_mean = None
            self.rna_std = None
        if p0_W is not None and p0_mean is not None and p0_std is not None:
            self.register_buffer("p0_W", torch.from_numpy(np.asarray(p0_W, dtype=np.float32)))
            self.register_buffer("p0_mean", torch.from_numpy(np.asarray(p0_mean, dtype=np.float32).reshape(1, -1)))
            self.register_buffer("p0_std", torch.from_numpy(np.asarray(p0_std, dtype=np.float32).reshape(1, -1)))
        else:
            self.p0_W = None
            self.p0_mean = None
            self.p0_std = None

    @classmethod
    def from_checkpoints(
        cls,
        stage_a_ckpt: Path,
        stage_b_ckpt: Path,
        device: torch.device,
        gtex_enc_ckpt: Optional[Path] = None,
        reverse_cal_ckpt: Optional[Path] = None,
        p0_cache_path: Optional[Path] = None,
        seed: Optional[int] = None,
    ) -> "RenalPerturbNet":
        ckpt_a = torch.load(stage_a_ckpt, map_location=device, weights_only=False)
        cfg_a = StageAConfig(**ckpt_a["cfg"])
        stage_a = RenalPerturbNetCore(cfg_a, cell_centroids=ckpt_a.get("cell_centroids")).to(device)
        stage_a.load_state_dict(ckpt_a["state_dict"], strict=True)

        ckpt_b = torch.load(stage_b_ckpt, map_location=device, weights_only=False)
        stage_b = StageBPretrainCalibTranslator(ckpt_b["lm_valid"]).to(device)
        stage_b.load_state_dict(ckpt_b["state_dict"], strict=True)

        gtex_encoder = None
        if cfg_a.use_gtex_context:
            enc_path = gtex_enc_ckpt if gtex_enc_ckpt is not None else stage_a_ckpt.parent / "gtex_cell_state_encoder.pt"
            ckpt_g = torch.load(enc_path, map_location=device, weights_only=False)
            gtex_encoder = GTExCellStateEncoder(latent_dim=cfg_a.gtex_dim).to(device)
            gtex_encoder.load_state_dict(ckpt_g["state_dict"], strict=True)

        reverse_calibrator = None
        rev_path = reverse_cal_ckpt if reverse_cal_ckpt is not None else stage_a_ckpt.parent / "reverse_platform_calibrator.pt"
        if rev_path.exists():
            ckpt_r = torch.load(rev_path, map_location=device, weights_only=False)
            reverse_calibrator = ReversePlatformCalibrator(dim=978, hidden_dim=512, dropout=0.15).to(device)
            s_map = ckpt_r.get("state_dicts_by_seed", {})
            if seed is not None and str(seed) in s_map:
                reverse_calibrator.load_state_dict(s_map[str(seed)], strict=True)
            else:
                reverse_calibrator.load_state_dict(ckpt_r["state_dict"], strict=True)

        p0_W = p0_mean = p0_std = None
        p0_path = p0_cache_path if p0_cache_path is not None else stage_a_ckpt.parents[2] / "cache/p0_shared978_cache.npz"
        if p0_path.exists():
            p0_npz = np.load(p0_path, allow_pickle=True)
            p0_W = np.concatenate([p0_npz["W_progeny"], p0_npz["W_collectri"]], axis=1).astype(np.float32)
            p0_mean = p0_npz["p0_mean"].astype(np.float32)
            p0_std = p0_npz["p0_std"].astype(np.float32)

        return cls(
            stage_a,
            stage_b,
            ckpt_a["x0_mean"],
            ckpt_a["x0_std"],
            ckpt_b["l1_mean"],
            ckpt_b["l1_std"],
            gtex_encoder=gtex_encoder,
            reverse_calibrator=reverse_calibrator,
            rna_mean=ckpt_b.get("rna_mean"),
            rna_std=ckpt_b.get("rna_std"),
            p0_W=p0_W,
            p0_mean=p0_mean,
            p0_std=p0_std,
        ).to(device)

    def _norm_l1000(self, x_raw_978: torch.Tensor) -> torch.Tensor:
        x_z = torch.clamp((x_raw_978 - self.l1_mean) / torch.clamp(self.l1_std, min=1e-6), -10.0, 10.0)
        return x_z * self.stage_b.lm_mask

    def _compute_p0_from_l1000(self, x_l1000_raw: torch.Tensor) -> torch.Tensor:
        assert self.p0_W is not None and self.p0_mean is not None and self.p0_std is not None, (
            "P0 weights not loaded; pass p0 explicitly or load p0_shared978_cache.npz"
        )
        G = float(x_l1000_raw.shape[1])
        Xc = x_l1000_raw - x_l1000_raw.mean(dim=1, keepdim=True)
        X_norm = torch.clamp(torch.norm(Xc, dim=1, keepdim=True), min=1e-12)
        Wc = self.p0_W - self.p0_W.mean(dim=0, keepdim=True)
        W_norm = torch.clamp(torch.norm(Wc, dim=0, keepdim=True), min=1e-12)
        r = torch.clamp((Xc @ Wc) / (X_norm @ W_norm), -0.999999, 0.999999)
        t_stats = r * torch.sqrt((G - 2.0) / torch.clamp(1.0 - r * r, min=1e-12))
        z = (t_stats - self.p0_mean) / torch.clamp(self.p0_std, min=1e-6)
        return torch.clamp(torch.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

    def forward(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0_raw_978: torch.Tensor,
        p0: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        x0_norm = torch.clamp((x0_raw_978 - self.x0_mean) / torch.clamp(self.x0_std, min=1e-6), -10.0, 10.0)
        x0_l1_z = self._norm_l1000(x0_raw_978)
        h_gtex = None
        if self.stage_a.cfg.use_gtex_context and self.gtex_encoder is not None:
            x_cal = self.stage_b.calibrator(x0_l1_z) * self.stage_b.lm_mask
            h_gtex = self.gtex_encoder.encode(x_cal)

        out_a = self.stage_a(unimol, ecfp4, rdkit_desc, dose_uM, time_h, x0_norm, p0, h_gtex=h_gtex)
        dx_hat_978 = out_a["dx_hat"]

        y0_nonlm_1134, _, _ = self.stage_b(x0_l1_z)
        y1_nonlm_1134, _, _ = self.stage_b(self._norm_l1000(x0_raw_978 + dx_hat_978))
        return {
            "dx_hat_978": dx_hat_978,
            "pred_nonlm_1134": y1_nonlm_1134,
            "dx_nonlm_1134": y1_nonlm_1134 - y0_nonlm_1134,
        }

    def predict_from_rnaseq(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0_rnaseq_978: torch.Tensor,
        p0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Predict perturbation deltas directly from real human RNA-seq (log2(TPM+1) or Pseudo-Bulk log2(CPM+1))."""
        assert self.reverse_calibrator is not None and self.rna_mean is not None and self.rna_std is not None, (
            "ReversePlatformCalibrator and GTEx RNA-seq stats must be loaded for predict_from_rnaseq."
        )
        lm_mask = self.stage_b.lm_mask
        x0_rna_z = torch.clamp((x0_rnaseq_978 - self.rna_mean) / torch.clamp(self.rna_std, min=1e-6), -10.0, 10.0) * lm_mask

        h_gtex = None
        if self.stage_a.cfg.use_gtex_context and self.gtex_encoder is not None:
            h_gtex = self.gtex_encoder.encode(x0_rna_z)

        x0_l1_z_hat = self.reverse_calibrator(x0_rna_z) * lm_mask
        x0_l1_raw_hat = x0_l1_z_hat * torch.clamp(self.l1_std, min=1e-6) + self.l1_mean
        x0_l1_raw_hat = torch.where(lm_mask > 0.5, x0_l1_raw_hat, self.x0_mean.view(1, -1))

        if p0 is None:
            p0 = self._compute_p0_from_l1000(x0_l1_raw_hat)

        x0_norm = torch.clamp((x0_l1_raw_hat - self.x0_mean) / torch.clamp(self.x0_std, min=1e-6), -10.0, 10.0)
        out_a = self.stage_a(unimol, ecfp4, rdkit_desc, dose_uM, time_h, x0_norm, p0, h_gtex=h_gtex)
        dx_hat_l1000_978 = out_a["dx_hat"]

        x_pre_rna_z = self.stage_b.calibrator(self._norm_l1000(x0_l1_raw_hat)) * lm_mask
        x_post_rna_z = self.stage_b.calibrator(self._norm_l1000(x0_l1_raw_hat + dx_hat_l1000_978)) * lm_mask
        dx_rna_978_z = x_post_rna_z - x_pre_rna_z
        dx_rna_978 = dx_rna_978_z * self.rna_std

        y0_1134, _ = self.stage_b.core(x0_rna_z)
        y1_1134, _ = self.stage_b.core(x0_rna_z + dx_rna_978_z)
        return {
            "dx_hat_l1000_978": dx_hat_l1000_978,
            "dx_rna_978": dx_rna_978,
            "dx_rna_1134": y1_1134 - y0_1134,
            "pred_rna_1134": y1_1134,
            "x0_l1000_hat": x0_l1_raw_hat,
        }


# ==============================================================================
# Stage 2: Human Kidney Domain-Transfer Model (UniCure PEFT-Style Adapter)
# ==============================================================================

class RenalTransferModel(nn.Module):
    """Wraps Stage 1 full-LINCS RenalPerturbNetCore with a domain-transfer output head.

    Maps L1000-space predictions dx_l1 to real human kidney TempO-Seq log2FC via:
        dx_rna = gamma_gene * dx_l1 + beta_gene + residual_adapter(dx_l1)
    Final adapter layer is zero-initialized and affine defaults to identity, so epoch 0
    matches pure Stage 1 zero-shot output identically.
    """

    BACKBONE_PREFIXES = (
        "core.drug_proj",
        "core.drug_res",
        "core.drug_ln",
        "core.dt_film",
        "core.dose_mlp",
        "core.pert_ln",
        "core.w_pos",
        "core.b_amp",
        "core.w_d",
        "core.b_d",
        "core.shared_head",
    )

    def __init__(
        self,
        stage1_core: RenalPerturbNetCore,
        adapter_rank: int = 32,
        adapter_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.core = copy.deepcopy(stage1_core)
        dim = self.core.cfg.landmark_dim
        self.gamma_gene = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.beta_gene = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.adapter = nn.Sequential(
            nn.Linear(dim, adapter_rank, bias=True),
            nn.LayerNorm(adapter_rank),
            nn.GELU(),
            nn.Dropout(adapter_dropout),
            nn.Linear(adapter_rank, dim, bias=True),
        )
        nn.init.normal_(self.adapter[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.adapter[0].bias)
        nn.init.zeros_(self.adapter[4].weight)
        nn.init.zeros_(self.adapter[4].bias)

    def is_backbone_param(self, name: str) -> bool:
        return any(name.startswith(pref) for pref in self.BACKBONE_PREFIXES)

    def split_named_params(self) -> Tuple[list, list]:
        bb, ad = [], []
        for n, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if self.is_backbone_param(n):
                bb.append((n, param))
            else:
                ad.append((n, param))
        return bb, ad

    def forward(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0: torch.Tensor,
        p0: torch.Tensor,
        h_gtex: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = self.core(unimol, ecfp4, rdkit_desc, dose_uM, time_h, x0, p0, h_gtex=h_gtex)
        dx_l1 = out["dx_hat"]
        gamma = torch.clamp(self.gamma_gene, min=0.05, max=5.0)
        dx_cal = gamma.unsqueeze(0) * dx_l1 + self.beta_gene.unsqueeze(0) + self.adapter(dx_l1)
        out["dx_l1"] = dx_l1
        out["dx_hat"] = dx_cal
        return out


# ==============================================================================
# Stage 2 v2: Four-Tier Parameter-Locked Anti-Collapse Renal Transfer Model
# ==============================================================================

class RenalTransferModelV2(nn.Module):
    """RenCure-v2 Stage 2 transfer wrapper with strict four-tier parameter locking.

    Key v2 upgrades over RenalTransferModel:
      - Freezes core.mu_ema buffer (zero drift during Stage 2 fine-tuning).
      - Explicit 100%-coverage four-tier parameter split (asserted at init):
          * Tier 0 (frozen, lr=0): single-cell-line basal/encoder channels
            (cell_basal_*, x0_enc, p0_enc, x0_ln, p0_ln, gtex_ln) to prevent
            drug-independent constant offset (offset_ratio collapse) and protect
            cross-cell-type conditioning slope (aPT/POD/FIB/MC/GEnC).
          * Tier 1 (strong lock, lr=4e-6, w_l2sp=0.75): molecular semantics &
            dose/activity scaling (ecfp_branch, drug_*, dt_film, pert_ln,
            w_pos/b_amp/w_d/b_d, shared_head, act_gate_head).
          * Tier 2 (medium-strong anchor, lr=1e-5, w_l2sp=0.35): gene interaction,
            decoder & stress head (coexpr_head, grn_*, w_inter_*, linear_p0_scale,
            cell_gate_*, stress_head, w_hd, b_hd, lambda_scale, alpha_x0).
          * Tier 3 (controlled lightweight adapter, lr=2e-4): gamma_gene clamped
            to [0.2, 3.0], L2-penalized beta_gene, rank-16 bias-free residual adapter.
    """

    TIER0_PREFIXES = (
        "core.cell_basal_p0_skip",
        "core.cell_basal_x0_skip",
        "core.cell_basal_mlp",
        "core.x0_enc",
        "core.p0_enc",
        "core.x0_ln",
        "core.p0_ln",
        "core.gtex_ln",
    )
    TIER1_PREFIXES = (
        "core.ecfp_branch",
        "core.drug_proj",
        "core.drug_res",
        "core.drug_ln",
        "core.dt_film",
        "core.dose_mlp",
        "core.pert_ln",
        "core.w_pos",
        "core.b_amp",
        "core.w_d",
        "core.b_d",
        "core.shared_head",
        "core.act_gate_head",
    )
    TIER2_PREFIXES = (
        "core.coexpr_head",
        "core.grn_head",
        "core.grn_scale",
        "core.w_inter_down",
        "core.w_inter_up",
        "core.linear_p0_scale",
        "core.cell_gate_mlp",
        "core.cell_gate_skip",
        "core.stress_head",
        "core.w_hd",
        "core.b_hd",
        "core.lambda_scale",
        "core.alpha_x0",
    )
    TIER3_PREFIXES = (
        "gamma_gene",
        "beta_gene",
        "adapter",
    )

    def __init__(
        self,
        stage1_core: RenalPerturbNetCore,
        adapter_rank: int = 16,
        adapter_dropout: float = 0.15,
        freeze_tier0: bool = True,
    ) -> None:
        super().__init__()
        self.core = copy.deepcopy(stage1_core)
        self.core.freeze_ema = True
        self.adapter_rank = int(adapter_rank)
        dim = self.core.cfg.landmark_dim
        self.gamma_gene = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.beta_gene = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        # Bias-free final projection prevents injecting a drug-independent constant offset
        self.adapter = nn.Sequential(
            nn.Linear(dim, adapter_rank, bias=True),
            nn.LayerNorm(adapter_rank),
            nn.GELU(),
            nn.Dropout(adapter_dropout),
            nn.Linear(adapter_rank, dim, bias=False),
        )
        nn.init.normal_(self.adapter[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.adapter[0].bias)
        nn.init.zeros_(self.adapter[4].weight)

        if freeze_tier0:
            for n, param in self.named_parameters():
                if any(n.startswith(pref) for pref in self.TIER0_PREFIXES):
                    param.requires_grad = False

        # Assert 100% parameter coverage on initialization
        _ = self.split_four_tier_params()

    def split_four_tier_params(self) -> Dict[str, list]:
        tiers: Dict[str, list] = {"tier0": [], "tier1": [], "tier2": [], "tier3": []}
        unmapped = []
        for n, param in self.named_parameters():
            matched = []
            if any(n.startswith(p) for p in self.TIER0_PREFIXES):
                matched.append("tier0")
            if any(n.startswith(p) for p in self.TIER1_PREFIXES):
                matched.append("tier1")
            if any(n.startswith(p) for p in self.TIER2_PREFIXES):
                matched.append("tier2")
            if any(n.startswith(p) for p in self.TIER3_PREFIXES):
                matched.append("tier3")
            if len(matched) != 1:
                unmapped.append((n, matched))
            else:
                tiers[matched[0]].append((n, param))
        assert len(unmapped) == 0, f"Unmapped or ambiguously mapped parameters in RenalTransferModelV2: {unmapped}"
        return tiers

    def forward(
        self,
        unimol: torch.Tensor,
        ecfp4: torch.Tensor,
        rdkit_desc: torch.Tensor,
        dose_uM: torch.Tensor,
        time_h: torch.Tensor,
        x0: torch.Tensor,
        p0: torch.Tensor,
        h_gtex: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = self.core(unimol, ecfp4, rdkit_desc, dose_uM, time_h, x0, p0, h_gtex=h_gtex)
        dx_l1 = out["dx_hat"]
        gamma = torch.clamp(self.gamma_gene, min=0.2, max=3.0)
        ad_res = self.adapter(dx_l1)
        dx_cal = gamma.unsqueeze(0) * dx_l1 + self.beta_gene.unsqueeze(0) + ad_res
        out["dx_l1"] = dx_l1
        out["adapter_res"] = ad_res
        out["dx_hat"] = dx_cal
        return out


# =============================================================================
# RenCure-v2: Compartment-Aware Pure Healthy Kidney Translator & Stage 3 Hybrid
# =============================================================================

class CompartmentCoreGeneTranslatorV2(nn.Module):
    """Pure healthy human kidney 978 LM -> D_nonlm translator in linear log2(CPM+1) z-score space.

    Injects learnable Compartment + Procurement embeddings:
      - Additive cond_bias isolates compartment/procurement baseline means (cancels in finite diff).
      - FiLM modulation (scale/shift) lets each kidney compartment modulate co-expression Jacobians.
    """

    def __init__(
        self,
        in_dim: int = 978,
        out_dim: int = 6966,
        hidden_dim: int = 1024,
        n_compartments: int = 10,
        n_procurements: int = 4,
        cond_dim: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_compartments = n_compartments
        self.n_procurements = n_procurements

        self.comp_emb = nn.Embedding(n_compartments, cond_dim)
        self.proc_emb = nn.Embedding(n_procurements, cond_dim)
        nn.init.normal_(self.comp_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proc_emb.weight, mean=0.0, std=0.02)

        self.linear_skip = nn.Linear(in_dim, out_dim)
        self.cond_bias = nn.Linear(2 * cond_dim, out_dim, bias=False)
        nn.init.zeros_(self.cond_bias.weight)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cond_film = nn.Linear(2 * cond_dim, 2 * hidden_dim)
        nn.init.zeros_(self.cond_film.weight)
        nn.init.zeros_(self.cond_film.bias)

        self.blocks = nn.ModuleList([
            PreNormSwiGLUBlock(hidden_dim, hidden_dim, dropout),
            PreNormSwiGLUBlock(hidden_dim, hidden_dim, dropout),
        ])
        self.out_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.normal_(self.out_head[1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out_head[1].bias)

    def forward(
        self,
        x_rna978_z: torch.Tensor,
        comp_id: Optional[torch.Tensor] = None,
        proc_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = x_rna978_z.shape[0]
        if comp_id is None:
            comp_id = torch.full((B,), self.n_compartments - 1, dtype=torch.long, device=x_rna978_z.device)
        if proc_id is None:
            proc_id = torch.full((B,), self.n_procurements - 1, dtype=torch.long, device=x_rna978_z.device)
        cond = torch.cat([self.comp_emb(comp_id), self.proc_emb(proc_id)], dim=-1)
        h = self.in_proj(x_rna978_z)
        film = self.cond_film(cond)
        gamma_f, beta_f = film.chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(gamma_f)) + beta_f
        for blk in self.blocks:
            h = blk(h)
        return self.linear_skip(x_rna978_z) + self.cond_bias(cond) + self.out_head(h)


class Stage3HybridTranslatorV2(nn.Module):
    """RenCure-v2 Stage 3 Hybrid Translator (anti-bypass, physical log2 scale consistent):
      - Unfrozen CompartmentCoreGeneTranslatorV2 (fine-tuned with low-LR L2-SP).
      - Variance-checked gamma_out >= 0.35 with L2 prior toward 1.0.
      - Low-rank linear residual delta_res (rank=32), no nonlinear nl_res bypass.
    """

    def __init__(
        self,
        base_core: CompartmentCoreGeneTranslatorV2,
        nonlm_std: np.ndarray,
        in_dim: int = 978,
        out_dim: int = 6966,
        res_rank: int = 32,
        gamma_min: float = 0.35,
        gamma_max: float = 2.50,
    ) -> None:
        super().__init__()
        self.core = copy.deepcopy(base_core)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.register_buffer("nonlm_std", torch.from_numpy(np.maximum(nonlm_std.astype(np.float32), 1e-4)))
        self.gamma_out = nn.Parameter(torch.full((out_dim,), 0.85, dtype=torch.float32))
        self.delta_down = nn.Linear(in_dim, res_rank, bias=False)
        self.delta_up = nn.Linear(res_rank, out_dim, bias=True)
        nn.init.normal_(self.delta_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.delta_up.weight)
        nn.init.zeros_(self.delta_up.bias)

    def effective_gamma(self) -> torch.Tensor:
        return torch.clamp(self.gamma_out, min=self.gamma_min, max=self.gamma_max)

    def forward_delta(
        self,
        x0_z: torch.Tensor,
        dx_978: torch.Tensor,
        rna_std: torch.Tensor,
        lm_valid: torch.Tensor,
        comp_id: Optional[torch.Tensor] = None,
        proc_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dx_z = (dx_978 / rna_std) * lm_valid
        y0 = self.core(x0_z, comp_id, proc_id)
        y1 = self.core(x0_z + dx_z, comp_id, proc_id)
        # Convert z-score delta back to physical log2(CPM+1) delta scale
        dy_renal = (y1 - y0) * self.nonlm_std.unsqueeze(0)
        dx_m = dx_978 * lm_valid
        res = self.delta_up(self.delta_down(dx_m))
        gamma = self.effective_gamma()
        pred = gamma.unsqueeze(0) * dy_renal + res
        return pred, dy_renal, res
