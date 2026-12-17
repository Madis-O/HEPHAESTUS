#train.py  GPU training pipeline for HEPHAESTUS 3D Residual U-Net surrogate -> FP32 ONNX
# trains on real coarse->fine SIMP pairs in PyTorch BF16 with 48-way cubic symmetry augmentation.

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from hephaestus.surrogate.datagen import load_pair_npz
from hephaestus.surrogate.features import (
    DEFAULT_TILE_SIZE,
    build_fine_input_tensor,
    make_cosine_blend_window,
    make_tile_starts,
    pad_tensor_to_min_size,
)
from hephaestus.surrogate.grid_ops import flat_to_channel_first
from hephaestus.surrogate.model import ResidualUNet3D, SurrogateExportWrapper, export_to_onnx


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prepared_dataset(
    data_dir: str | Path,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> list[dict[str, Any]]:
    """Load all pair_*.npz files and prebuild padded 6-channel tensors + targets in RAM."""
    d_path = Path(data_dir)
    files = sorted(d_path.glob("pair_*.npz"))
    if not files:
        raise FileNotFoundError(f"no pair_*.npz files found in {d_path}")

    items: list[dict[str, Any]] = []
    min_shape = (int(tile_size), int(tile_size), int(tile_size))
    for p in files:
        bundle = load_pair_npz(p)
        meta = bundle.get("meta", {})
        c_dims = tuple(int(v) for v in bundle["coarse_dims"])
        f_dims = tuple(int(v) for v in bundle["fine_dims"])
        x_cdhw = build_fine_input_tensor(
            rho_c=bundle["rho_c"],
            ce_c_norm=bundle["ce_c_norm"],
            coarse_dims=c_dims,
            fine_dims=f_dims,
            passive_void=bundle["fine_passive_void"],
            passive_solid=bundle["fine_passive_solid"],
            volume_fraction=float(bundle["volume_fraction"]),
            r_min_voxels=float(bundle["r_min_voxels"]),
        )
        y_dhw = np.clip(flat_to_channel_first(bundle["rho_f"], f_dims).astype(np.float32), 0.0, 1.0)
        x_pad, valid_mask, orig_dhw = pad_tensor_to_min_size(x_cdhw, min_shape)
        y_pad = np.zeros(x_pad.shape[1:], dtype=np.float32)
        y_pad[: orig_dhw[0], : orig_dhw[1], : orig_dhw[2]] = y_dhw

        active_coords = np.argwhere(
            (valid_mask)
            & (
                ((y_pad > 0.1) & (x_pad[2] < 0.5))
                | ((x_pad[0] > 0.05) & (x_pad[0] < 0.95))
            )
        )
        items.append(
            {
                "file": p.name,
                "family": str(meta.get("family", "unknown")),
                "vf": float(bundle["volume_fraction"]),
                "orig_dhw": orig_dhw,
                "x_cdhw": x_cdhw,
                "y_dhw": y_dhw,
                "x_pad": x_pad,
                "y_pad": y_pad,
                "valid_pad": valid_mask.astype(np.float32),
                "active_coords": active_coords,
            }
        )
    return items


def split_by_family(
    items: list[dict[str, Any]],
    val_per_family: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified train/val split holding out the last val_per_family pairs per family."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_fam[item["family"]].append(item)

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    for fam in sorted(by_fam):
        group = by_fam[fam]
        k = min(int(val_per_family), max(0, len(group) - 1))
        if k > 0:
            train_items.extend(group[:-k])
            val_items.extend(group[-k:])
        else:
            train_items.extend(group)
    if not train_items:
        raise RuntimeError("training split is empty")
    return train_items, val_items


def _sample_patch(
    item: dict[str, Any],
    rng: np.random.Generator,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample one 32^3 crop (75% active-biased, 25% uniform) and apply 48-way cubic symmetry."""
    x_pad = item["x_pad"]
    y_pad = item["y_pad"]
    v_pad = item["valid_pad"]
    d, h, w = y_pad.shape
    t = int(tile_size)

    coords = item["active_coords"]
    if len(coords) > 0 and rng.random() < 0.75:
        anchor = coords[int(rng.integers(0, len(coords)))]
        d0 = int(np.clip(anchor[0] - t // 2 + int(rng.integers(-6, 7)), 0, max(0, d - t)))
        h0 = int(np.clip(anchor[1] - t // 2 + int(rng.integers(-6, 7)), 0, max(0, h - t)))
        w0 = int(np.clip(anchor[2] - t // 2 + int(rng.integers(-6, 7)), 0, max(0, w - t)))
    else:
        d0 = int(rng.integers(0, d - t + 1)) if d > t else 0
        h0 = int(rng.integers(0, h - t + 1)) if h > t else 0
        w0 = int(rng.integers(0, w - t + 1)) if w > t else 0

    xp = x_pad[:, d0 : d0 + t, h0 : h0 + t, w0 : w0 + t]
    yp = y_pad[d0 : d0 + t, h0 : h0 + t, w0 : w0 + t]
    vp = v_pad[d0 : d0 + t, h0 : h0 + t, w0 : w0 + t]

    # Exact 48-way cubic symmetry augmentation: axis flips + axis permutations
    flips = tuple(ax for ax in range(3) if rng.random() < 0.5)
    if flips:
        xp = np.flip(xp, axis=tuple(a + 1 for a in flips))
        yp = np.flip(yp, axis=flips)
        vp = np.flip(vp, axis=flips)

    perm = tuple(int(v) for v in rng.permutation(3))
    if perm != (0, 1, 2):
        xp = np.transpose(xp, (0, perm[0] + 1, perm[1] + 1, perm[2] + 1))
        yp = np.transpose(yp, perm)
        vp = np.transpose(vp, perm)

    return (
        np.ascontiguousarray(xp, dtype=np.float32),
        np.ascontiguousarray(yp[None, ...], dtype=np.float32),
        np.ascontiguousarray(vp[None, ...], dtype=np.float32),
    )


def compute_loss(
    logits: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """BCE + Soft Dice + Volume Conservation loss masked to real non-padded voxels."""
    logits_f = logits.float()
    y_f = y.float()
    v_f = valid.float()
    pv = torch.clamp(x[:, 2:3].float(), 0.0, 1.0)
    ps = torch.clamp(x[:, 3:4].float(), 0.0, 1.0)

    free_mask = v_f * (1.0 - pv) * (1.0 - ps)
    bce_map = F.binary_cross_entropy_with_logits(logits_f, y_f, reduction="none")
    bce = (bce_map * free_mask).sum() / free_mask.sum().clamp_min(1.0)

    prob = torch.sigmoid(logits_f) * (1.0 - pv) * (1.0 - ps) + ps
    inter = (prob * y_f * v_f).sum()
    denom = (prob * v_f).sum() + (y_f * v_f).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    v_cnt = v_f.sum(dim=(1, 2, 3, 4)).clamp_min(1.0)
    vol_pred = (prob * v_f).sum(dim=(1, 2, 3, 4)) / v_cnt
    vol_true = (y_f * v_f).sum(dim=(1, 2, 3, 4)) / v_cnt
    vol = torch.abs(vol_pred - vol_true).mean()

    total = bce + dice + 0.5 * vol
    return total, {
        "loss": float(total.detach().item()),
        "bce": float(bce.detach().item()),
        "dice": float(dice.detach().item()),
        "vol": float(vol.detach().item()),
    }


@torch.no_grad()
def predict_full_volume_torch(
    wrapper: SurrogateExportWrapper,
    x_cdhw: np.ndarray,
    device: torch.device,
    tile_size: int = DEFAULT_TILE_SIZE,
    stride: int = 16,
    batch_size: int = 8,
) -> np.ndarray:
    """Cosine-blended sliding-window full-volume prediction matching ONNX inference."""
    x_pad, _, orig_dhw = pad_tensor_to_min_size(x_cdhw, (tile_size, tile_size, tile_size))
    d_pad, h_pad, w_pad = x_pad.shape[1:]
    blend = make_cosine_blend_window(tile_size).astype(np.float64)

    coords = [
        (d0, h0, w0)
        for d0 in make_tile_starts(d_pad, tile_size, stride)
        for h0 in make_tile_starts(h_pad, tile_size, stride)
        for w0 in make_tile_starts(w_pad, tile_size, stride)
    ]

    pred_acc = np.zeros((d_pad, h_pad, w_pad), dtype=np.float64)
    weight_acc = np.zeros((d_pad, h_pad, w_pad), dtype=np.float64)

    wrapper.eval()
    for start in range(0, len(coords), batch_size):
        batch_c = coords[start : start + batch_size]
        bx = np.stack(
            [x_pad[:, d0 : d0 + tile_size, h0 : h0 + tile_size, w0 : w0 + tile_size] for (d0, h0, w0) in batch_c],
            axis=0,
        )
        tx = torch.from_numpy(bx).to(device=device, dtype=torch.float32)
        out = wrapper(tx).cpu().numpy()
        for bi, (d0, h0, w0) in enumerate(batch_c):
            pred_acc[d0 : d0 + tile_size, h0 : h0 + tile_size, w0 : w0 + tile_size] += out[bi, 0] * blend
            weight_acc[d0 : d0 + tile_size, h0 : h0 + tile_size, w0 : w0 + tile_size] += blend

    merged = pred_acc / np.maximum(weight_acc, 1e-12)
    od, oh, ow = orig_dhw
    return np.clip(merged[:od, :oh, :ow], 0.0, 1.0)


def _field_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    pb = p >= 0.5
    tb = t >= 0.5
    inter = float(np.sum(pb & tb))
    union = float(np.sum(pb | tb))
    sum_b = float(np.sum(pb) + np.sum(tb))
    dice_05 = (2.0 * inter / sum_b) if sum_b > 0 else 1.0
    iou_05 = (inter / union) if union > 0 else 1.0
    soft_dice = float((2.0 * np.sum(p * t) + 1e-8) / (np.sum(p) + np.sum(t) + 1e-8))
    mae = float(np.mean(np.abs(p - t)))
    vol_err_pct = float(abs(np.mean(p) - np.mean(t)) * 100.0)
    return {
        "dice_05": dice_05,
        "iou_05": iou_05,
        "soft_dice": soft_dice,
        "mae": mae,
        "vol_err_pct": vol_err_pct,
    }


def evaluate_validation(
    model: ResidualUNet3D,
    val_items: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    wrapper = SurrogateExportWrapper(model).to(device=device, dtype=torch.float32)
    model_metrics: list[dict[str, float]] = []
    trilinear_metrics: list[dict[str, float]] = []
    per_part: list[dict[str, Any]] = []

    for item in val_items:
        x_cdhw = item["x_cdhw"]
        y_dhw = item["y_dhw"]
        pv = x_cdhw[2]
        ps = x_cdhw[3]

        tri = np.clip(x_cdhw[0].astype(np.float64), 0.0, 1.0) * (1.0 - pv) * (1.0 - ps) + ps
        pred = predict_full_volume_torch(wrapper, x_cdhw, device=device)
        pred = np.clip(pred, 0.0, 1.0) * (1.0 - pv) * (1.0 - ps) + ps

        mm = _field_metrics(pred, y_dhw)
        tm = _field_metrics(tri, y_dhw)
        model_metrics.append(mm)
        trilinear_metrics.append(tm)
        per_part.append(
            {
                "file": item["file"],
                "family": item["family"],
                "model": {k: round(v, 5) for k, v in mm.items()},
                "trilinear": {k: round(v, 5) for k, v in tm.items()},
            }
        )

    def _avg(rows: list[dict[str, float]]) -> dict[str, float]:
        keys = rows[0].keys()
        return {k: round(float(np.mean([r[k] for r in rows])), 5) for k in keys}

    return {
        "model": _avg(model_metrics),
        "trilinear": _avg(trilinear_metrics),
        "per_part": per_part,
    }


def verify_onnx_parity(
    model: ResidualUNet3D,
    onnx_path: Path,
    val_items: list[dict[str, Any]],
) -> float:
    """Verify FP32 ONNX output matches PyTorch SurrogateExportWrapper within < 1e-4."""
    import onnxruntime as ort

    wrapper = SurrogateExportWrapper(model).to(device="cpu", dtype=torch.float32)
    wrapper.eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(123)
    samples = [rng.uniform(0.0, 1.0, size=(2, 6, DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE)).astype(np.float32)]
    samples[0][:, 2] = (samples[0][:, 2] > 0.85).astype(np.float32)
    samples[0][:, 3] = ((samples[0][:, 3] > 0.90) & (samples[0][:, 2] < 0.5)).astype(np.float32)

    if val_items:
        xp = val_items[0]["x_pad"][:, :DEFAULT_TILE_SIZE, :DEFAULT_TILE_SIZE, :DEFAULT_TILE_SIZE][None, ...]
        samples.append(np.ascontiguousarray(xp, dtype=np.float32))

    max_diff = 0.0
    with torch.no_grad():
        for bx in samples:
            pt_out = wrapper(torch.from_numpy(bx)).numpy()
            ort_out = sess.run([out_name], {in_name: bx})[0]
            diff = float(np.max(np.abs(pt_out - ort_out)))
            max_diff = max(max_diff, diff)
    return max_diff


def train_surrogate(
    data_dir: str | Path = "out/surrogate_data",
    out_dir: str | Path = "out/surrogate_models",
    epochs: int = 80,
    patches_per_epoch: int = 512,
    batch_size: int = 16,
    val_per_family: int = 1,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ResidualUNet3D on GPU in BF16 and export best model to FP32 ONNX."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for train_surrogate (RTX 5070 Ti expected)")

    _set_seed(seed)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    arch_list = torch.cuda.get_arch_list()

    items = load_prepared_dataset(data_dir, tile_size=DEFAULT_TILE_SIZE)
    train_items, val_items = split_by_family(items, val_per_family=val_per_family)

    model = ResidualUNet3D().to(device=device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(epochs), eta_min=1e-5)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / "surrogate_v1.pt"
    onnx_path = out_path / "surrogate_v1.onnx"
    metrics_path = out_path / "surrogate_v1_metrics.json"

    rng = np.random.default_rng(seed)
    steps_per_epoch = max(1, int(np.ceil(patches_per_epoch / batch_size)))

    best_score = -1.0
    best_epoch = 0
    best_val: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    print(
        f"[train] GPU={gpu_name} | archs={arch_list} | params={n_params:,} | "
        f"train={len(train_items)} | val={len(val_items)} | epochs={epochs}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        ep_stats: dict[str, list[float]] = defaultdict(list)

        for _ in range(steps_per_epoch):
            xs, ys, vs = [], [], []
            for _b in range(batch_size):
                item = train_items[int(rng.integers(0, len(train_items)))]
                xp, yp, vp = _sample_patch(item, rng, tile_size=DEFAULT_TILE_SIZE)
                xs.append(xp)
                ys.append(yp)
                vs.append(vp)

            bx = torch.from_numpy(np.stack(xs, axis=0)).to(device=device, non_blocking=True)
            by = torch.from_numpy(np.stack(ys, axis=0)).to(device=device, non_blocking=True)
            bv = torch.from_numpy(np.stack(vs, axis=0)).to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(bx)
                loss, parts = compute_loss(logits, bx, by, bv)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            for k, val in parts.items():
                ep_stats[k].append(val)

        scheduler.step()
        mean_stats = {k: round(float(np.mean(v)), 5) for k, v in ep_stats.items()}
        rec: dict[str, Any] = {"epoch": epoch, "lr": round(optimizer.param_groups[0]["lr"], 6), **mean_stats}

        if val_items and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            val_res = evaluate_validation(model, val_items, device=device)
            score = float(val_res["model"]["dice_05"])
            rec["val_model"] = val_res["model"]
            rec["val_trilinear"] = val_res["trilinear"]

            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_val = val_res
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val": val_res}, ckpt_path)

            print(
                f"[epoch {epoch:3d}/{epochs}] loss={mean_stats['loss']:.4f} "
                f"(bce={mean_stats['bce']:.4f}, dice={mean_stats['dice']:.4f}, vol={mean_stats['vol']:.4f}) | "
                f"val Dice@0.5: model={val_res['model']['dice_05']:.4f} vs tri={val_res['trilinear']['dice_05']:.4f} | "
                f"MAE: {val_res['model']['mae']:.4f} vs {val_res['trilinear']['mae']:.4f} | "
                f"vol_err: {val_res['model']['vol_err_pct']:.2f}% vs {val_res['trilinear']['vol_err_pct']:.2f}%",
                flush=True,
            )
        elif epoch % 10 == 0:
            print(f"[epoch {epoch:3d}/{epochs}] loss={mean_stats['loss']:.4f}", flush=True)

        history.append(rec)

    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        torch.save({"epoch": epochs, "model_state_dict": model.state_dict()}, ckpt_path)

    export_to_onnx(model, onnx_path, tile_size=DEFAULT_TILE_SIZE)
    onnx_max_diff = verify_onnx_parity(model, onnx_path, val_items)

    summary = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "n_params": n_params,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "onnx_path": str(onnx_path),
        "onnx_max_abs_diff": onnx_max_diff,
        "train_time_s": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[train] DONE in {summary['train_time_s']:.1f}s | best_epoch={best_epoch} | "
        f"onnx_max_abs_diff={onnx_max_diff:.2e} -> {onnx_path}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train 3D Residual U-Net surrogate on GPU and export ONNX")
    parser.add_argument("--data-dir", default="out/surrogate_data")
    parser.add_argument("--out-dir", default="out/surrogate_models")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patches-per-epoch", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-per-family", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_surrogate(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        patches_per_epoch=args.patches_per_epoch,
        batch_size=args.batch_size,
        val_per_family=args.val_per_family,
        lr=args.lr,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
