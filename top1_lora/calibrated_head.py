"""BilinearNoulPointerHead and 5-fold vendor-grouped Platt/Isotonic P(pay) calibrator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn

from top1_lora.config import assert_safetensors_only


class BilinearNoulPointerHead(nn.Module):
    """Low-rank bilinear interaction between last-token hidden state and 14-control vector."""

    def __init__(self, d_model: int, n_controls: int = 14, rank: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_controls = n_controls
        self.rank = rank
        self.w_hidden = nn.Parameter(torch.randn(rank, d_model) * 0.02)
        self.w_ctrl = nn.Parameter(torch.full((n_controls,), -1.5))
        self.w_bilinear = nn.Parameter(torch.zeros(rank, n_controls))
        self.bias = nn.Parameter(torch.tensor([1.0]))

    def forward(self, h_last: torch.Tensor, ctrl_vec: torch.Tensor) -> torch.Tensor:
        h_f = h_last.float()
        c_f = ctrl_vec.float()
        h_proj = torch.tanh(h_f @ self.w_hidden.t())
        bi_term = (h_proj * (c_f @ self.w_bilinear.t())).sum(dim=-1)
        ctrl_term = c_f @ self.w_ctrl
        return ctrl_term + bi_term + self.bias[0]

    def save_safetensors(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "w_hidden": self.w_hidden.detach().cpu().contiguous(),
            "w_ctrl": self.w_ctrl.detach().cpu().contiguous(),
            "w_bilinear": self.w_bilinear.detach().cpu().contiguous(),
            "bias": self.bias.detach().cpu().contiguous(),
        }
        save_file(tensors, str(path))

    @classmethod
    def load_safetensors(cls, path: Path, device: str = "cpu") -> BilinearNoulPointerHead:
        tensors = load_file(str(path), device=device)
        rank, d_model = tensors["w_hidden"].shape
        n_controls = tensors["w_ctrl"].shape[0]
        head = cls(d_model=d_model, n_controls=n_controls, rank=rank).to(device)
        with torch.no_grad():
            head.w_hidden.copy_(tensors["w_hidden"])
            head.w_ctrl.copy_(tensors["w_ctrl"])
            head.w_bilinear.copy_(tensors["w_bilinear"])
            head.bias.copy_(tensors["bias"])
        head.eval()
        return head


def _fit_single_head(
    h_tr: torch.Tensor,
    c_tr: torch.Tensor,
    y_tr: torch.Tensor,
    *,
    rank: int = 32,
    epochs: int = 160,
    lr: float = 1e-2,
    seed: int = 2026,
) -> BilinearNoulPointerHead:
    torch.manual_seed(seed)
    head = BilinearNoulPointerHead(d_model=int(h_tr.shape[1]), n_controls=int(c_tr.shape[1]), rank=rank)
    head.to(h_tr.device)
    opt = torch.optim.AdamW(
        [
            {"params": [head.w_ctrl, head.bias], "weight_decay": 0.01},
            {"params": [head.w_hidden, head.w_bilinear], "weight_decay": 1.5},
        ],
        lr=lr,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    head.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = head(h_tr, c_tr)
        loss = loss_fn(logits, y_tr.float())
        loss.backward()
        opt.step()
    head.eval()
    return head


def fit_calibrated_head_oof(
    hidden_states: np.ndarray,
    control_vectors: np.ndarray,
    token_margins: np.ndarray,
    labels_pay: np.ndarray,
    vendor_groups: list[str],
    output_dir: Path,
    *,
    rank: int = 32,
    seed: int = 2026,
) -> dict:
    """Fit 5-fold vendor-grouped BilinearNoulPointerHead + Platt/Isotonic calibrator."""
    n = len(labels_pay)
    unique_groups = len(set(vendor_groups))
    n_splits = min(5, max(2, unique_groups))

    h_all = torch.tensor(hidden_states, dtype=torch.float32)
    c_all = torch.tensor(control_vectors, dtype=torch.float32)
    y_all = torch.tensor(labels_pay, dtype=torch.float32)

    oof_comb_logits = np.zeros(n, dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_i, (tr_idx, va_idx) in enumerate(sgkf.split(hidden_states, labels_pay, vendor_groups)):
        fold_head = _fit_single_head(
            h_all[tr_idx], c_all[tr_idx], y_all[tr_idx], rank=rank, seed=seed + fold_i
        )
        with torch.no_grad():
            va_head_logits = fold_head(h_all[va_idx], c_all[va_idx]).cpu().numpy()
        oof_comb_logits[va_idx] = 0.60 * va_head_logits + 0.40 * token_margins[va_idx]

    # Fit Platt logistic scaler on OOF combined logits
    platt = LogisticRegression(C=1.0, solver="lbfgs")
    platt.fit(oof_comb_logits.reshape(-1, 1), labels_pay.astype(int))
    platt_probs = platt.predict_proba(oof_comb_logits.reshape(-1, 1))[:, 1]

    # Fit Isotonic calibrator with Jeffreys smoothing for diagnostic knots
    iso = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds="clip")
    iso.fit(oof_comb_logits, labels_pay.astype(float))

    # Grid search optimal pay threshold tau on OOF predictions
    best_tau = 0.50
    best_acc = -1.0
    for tau in np.linspace(0.25, 0.75, 101):
        preds = (platt_probs >= tau).astype(int)
        acc = float((preds == labels_pay.astype(int)).mean())
        if acc > best_acc or (acc == best_acc and abs(tau - 0.50) < abs(best_tau - 0.50)):
            best_acc = acc
            best_tau = float(round(tau, 4))

    full_head = _fit_single_head(h_all, c_all, y_all, rank=rank, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_path = output_dir / "decision_head.safetensors"
    cal_path = output_dir / "calibration.json"
    full_head.save_safetensors(head_path)

    cal_payload = {
        "platt_coef": float(platt.coef_[0][0]),
        "platt_intercept": float(platt.intercept_[0]),
        "optimal_threshold": best_tau,
        "oof_accuracy": round(best_acc, 5),
        "isotonic_x_thresholds": [float(x) for x in iso.X_thresholds_[:64]],
        "isotonic_y_thresholds": [float(y) for y in iso.y_thresholds_[:64]],
        "d_model": int(hidden_states.shape[1]),
        "n_controls": int(control_vectors.shape[1]),
        "rank": rank,
    }
    cal_path.write_text(json.dumps(cal_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert_safetensors_only(output_dir)
    return cal_payload
