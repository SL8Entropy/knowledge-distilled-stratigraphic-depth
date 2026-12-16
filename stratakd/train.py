"""Training loop, losses, evaluation and metrics for the teacher and the distilled student."""
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import savgol_filter
from torch.utils.data import DataLoader

from . import config as C
from .data import WellDataset, collate, split_wells
from .geoprior import geo_prior
from .model import DepthNet, reparameterize

# ------------------------------------------------------------------------------------ losses


def masked_mean(values, mask):
    values = values[mask]
    return values.sum() * 0.0 if values.numel() == 0 else values.mean()


def huber(diff):
    a = diff.abs()
    q = torch.clamp(a, max=C.HUBER_DELTA)
    return 0.5 * q.square() + C.HUBER_DELTA * (a - q)


def task_loss(pred, logits, batch, slope):
    """(4 L_align + L_reg + L_GR [+ 5 L_slope]) / 60 over blocks with a valid target."""
    target, mask = batch["target"], batch["target_mask"]
    parts = {"regression": huber((pred[mask] - target[mask]).float()).mean()
             if mask.any() else pred.float().sum() * 0.0}
    loss = C.W_REG * parts["regression"]
    if slope:   # multiscale slope: change over w blocks vs the true change, w = 16, 64, 128
        terms = []
        for w in C.SLOPE_WINDOWS:
            d = (pred[:, w:] - pred[:, :-w]) - (target[:, w:] - target[:, :-w])
            m = mask[:, w:] & mask[:, :-w]
            terms.append(huber(d[m].float()).mean() if m.any() else pred.float().sum() * 0.0)
        parts["slope"] = sum(terms[1:], terms[0]) / len(terms)
        loss = loss + C.W_SLOPE * parts["slope"]
    log_p = F.log_softmax(logits.float(), -1)
    parts["alignment"] = masked_mean(-(batch["target_probs"].float() * log_p).sum(-1), mask)
    loss = loss + C.W_ALIGN * parts["alignment"]
    parts["GR_penalty"] = masked_mean((F.softmax(logits.float(), -1) * batch["gr_penalty"].float()).sum(-1), mask)
    loss = loss + C.W_GR * parts["GR_penalty"]
    return loss, parts


def kd_loss(student_logits, teacher_logits, mask, t=C.KD_TEMPERATURE):
    """tau^2 * KL(teacher || student) over the 400 candidate depths of each valid block."""
    p_t = F.softmax(teacher_logits.float() / t, -1)
    log_p_s = F.log_softmax(student_logits.float() / t, -1)
    kl = (p_t * (p_t.clamp_min(1e-12).log() - log_p_s)).sum(-1)
    return masked_mean(kl * t ** 2, mask)


# -------------------------------------------------------------------------------- evaluation


def expand(bin_pred, meta):
    """Block prediction -> every suffix row (rows beyond 10,000 take the last block), in feet."""
    n = meta["suffix_len"]
    kept = min(n, C.TARGET_LEN)
    out = np.empty(n, np.float32)
    bins = (C.PREFIX_LEN + np.arange(kept)) // C.BLOCK
    out[:kept] = bin_pred[bins] * C.TARGET_STD + C.TARGET_MEAN
    out[kept:] = out[kept - 1]
    return np.float32(meta["tvt0"]) + out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, _ = model(x)
        for p, meta in zip(pred.float().cpu().numpy(), batch["meta"]):
            rows.append(pd.DataFrame({"well_id": meta["well_id"], "submit_index": meta["submit_indices"],
                                      "Z": meta["suffix_z"], "TVT_pred": expand(p, meta),
                                      "TVT": meta["TVT"].astype(np.float32),
                                      "geo_prior_TVT": meta["geo_prior_TVT"]}))
    return pd.concat(rows, ignore_index=True)


def smooth(df):
    """Savitzky-Golay (577 rows, order 1) on the predicted surface TVT + Z, blended 72.6%."""
    raw = df["TVT_pred"].to_numpy(np.float64, copy=True)
    z = df["Z"].to_numpy(np.float64)
    cand = raw.copy()
    for pos in df.groupby("well_id", sort=False).indices.values():
        s = raw[pos] + z[pos]
        w = C.SG_WINDOW if C.SG_WINDOW <= s.size else (s.size if s.size % 2 else s.size - 1)
        cand[pos] = (savgol_filter(s, w, C.SG_ORDER, mode="interp") if s.size >= 3 and w >= 3 else s) - z[pos]
    out = df.copy()
    out["TVT_pred_raw"] = raw.astype(np.float32)
    out["TVT_pred"] = (raw + C.SG_BLEND * (cand - raw)).astype(np.float32)
    return out


def rmse(df, col="TVT_pred"):
    return float(np.sqrt(np.mean(np.square(df["TVT"].to_numpy(np.float64) - df[col].to_numpy(np.float64)))))


def well_rmse(df, col="TVT_pred"):
    v = np.sqrt(df.assign(e=(df["TVT"] - df[col]) ** 2).groupby("well_id")["e"].mean().to_numpy(float))
    return {"mean": float(v.mean()), "median": float(np.median(v)), "q95": float(np.quantile(v, 0.95))}


# ---------------------------------------------------------------------------------- training


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, shuffle, seed, workers, device):
    g = torch.Generator()
    g.manual_seed(seed)
    extra = dict(prefetch_factor=1, persistent_workers=True) if workers > 0 else {}
    return DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=shuffle, num_workers=workers,
                      pin_memory=device.type == "cuda", collate_fn=collate, drop_last=shuffle,
                      worker_init_fn=seed_worker, generator=g, **extra)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = DepthNet(ckpt["encoder"], pretrained=False)
    if ckpt.get("reparameterized"):
        reparameterize(model)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)


def run(role, data_dir, out_dir, seed=1, teacher=None, epochs=C.EPOCHS, workers=1, device="cuda",
        limit=None, log=print):
    """Train the teacher (ConvNeXt-Small + slope loss) or the student (FastViT-SA12 + KD)."""
    device = torch.device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    student = role == "student"
    encoder = C.STUDENT_ENCODER if student else C.TEACHER_ENCODER
    started = time.time()
    seed_everything(seed)

    train_ids, val_ids = split_wells(data_dir)
    if limit:                                     # quick smoke runs only
        train_ids, val_ids = train_ids[:limit], val_ids[:max(2, limit // 4)]
    pd.DataFrame({"well_id": train_ids + val_ids,
                  "split": ["train"] * len(train_ids) + ["holdout"] * len(val_ids)}).to_csv(out / "split.csv", index=False)
    log(f"{role} seed {seed}: {len(train_ids)} train wells, {len(val_ids)} validation wells, encoder {encoder}")
    prior_train, rmse_train = geo_prior(data_dir, train_ids, train_ids, exclude_self=True)
    prior_val, rmse_val = geo_prior(data_dir, train_ids, val_ids, exclude_self=False)
    log(f"geo prior surface RMSE: train {rmse_train:.4f}, validation {rmse_val:.4f}")
    train_loader = make_loader(WellDataset(data_dir, train_ids, prior_train, synthetic=True), True, seed + 1, workers, device)
    val_loader = make_loader(WellDataset(data_dir, val_ids, prior_val, synthetic=False), False, seed + 2, workers, device)

    model = DepthNet(encoder).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    teacher_net = None
    if student:
        teacher_net = load_model(teacher, device).eval()
        if device.type == "cuda":
            teacher_net = teacher_net.to(memory_format=torch.channels_last)
        for p in teacher_net.parameters():
            p.requires_grad_(False)
        log(f"distilling from {teacher} (tau={C.KD_TEMPERATURE}, lambda={C.KD_WEIGHT})")

    steps_per_epoch = math.ceil(len(train_loader) / C.GRAD_ACCUM)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=C.MIN_LR)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    curve, best = [], (math.inf, None, None)
    n_batches = len(train_loader)
    groups = [min(C.GRAD_ACCUM, n_batches - s) for s in range(0, n_batches, C.GRAD_ACCUM)]
    for epoch in range(1, epochs + 1):
        model.train()
        totals = {}
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader, start=1):
            for k in ("image", "target", "target_mask", "target_probs", "gr_penalty"):
                batch[k] = batch[k].to(device, non_blocking=True)
            with torch.autocast(**amp):
                pred, logits = model(batch["image"])
                loss, parts = task_loss(pred, logits, batch, slope=not student)
                if student:
                    with torch.no_grad():
                        _, t_logits = teacher_net(batch["image"])
                    parts["distill"] = kd_loss(logits, t_logits, batch["target_mask"])
                    loss = loss + C.KD_WEIGHT * parts["distill"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {i}")
            (loss / groups[(i - 1) // C.GRAD_ACCUM]).backward()      # equal weight per sample
            if i % C.GRAD_ACCUM == 0 or i == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():                                 # EMA of weights and BN buffers
                    msd = model.state_dict()
                    for k, v in ema.state_dict().items():
                        if torch.is_floating_point(v):
                            v.mul_(C.EMA_DECAY).add_(msd[k].detach(), alpha=1 - C.EMA_DECAY)
                        else:
                            v.copy_(msd[k])
            totals.setdefault("loss", []).append(loss.item())
            for k, v in parts.items():
                totals.setdefault(k, []).append(float(v.detach().float().cpu()))
        if epoch == 1 or epoch % C.EVAL_EVERY == 0 or epoch == epochs:
            val = rmse(predict(ema, val_loader, device))
            curve.append({"epoch": epoch, "val_rmse_raw": val})
            log(f"epoch {epoch}: " + ", ".join(f"{k}={np.mean(v):.4f}" for k, v in totals.items())
                + f", val_rmse_raw={val:.4f}, lr={sched.get_last_lr()[0]:.2e}")
            if val < best[0]:
                best = (val, epoch, {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()})

    # ---- final scoring of the picked checkpoint ------------------------------------------------
    model.load_state_dict(best[2])
    model = model.cpu()
    blocks = 0
    if student:
        blocks = sum(1 for m in model.modules() if type(m).__name__ in ("MobileOneBlock", "RepMixer"))
        reparameterize(model)
        log(f"structural reparameterization merged {blocks} multi-branch blocks")
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    raw_df = predict(model, val_loader, device)
    df = smooth(raw_df)
    model = model.cpu()
    torch.save({"encoder": encoder, "reparameterized": student, "state_dict": model.state_dict(),
                "picked_epoch": best[1]}, out / "model.pt")
    df.to_parquet(out / "holdout_predictions.parquet", index=False)

    epochs_arr = np.array([c["epoch"] for c in curve])
    vals = np.array([c["val_rmse_raw"] for c in curve])
    late = vals[epochs_arr >= C.LATE_FROM]
    metrics = {
        "role": role, "encoder": encoder, "seed": seed, "epochs": epochs,
        "train_wells": len(train_ids), "validation_wells": int(df["well_id"].nunique()),
        "rows_scored": int(len(df)),
        "selected_rmse": rmse(df),                       # smoothed, picked checkpoint (optimistic)
        "selected_rmse_raw": rmse(df, "TVT_pred_raw"),
        "picked_epoch": best[1],
        "last_rmse": float(vals[-1]),                    # raw, final epoch
        "late_average_rmse": float(late.mean()) if late.size else None,   # main metric
        "late_sd": float(late.std()) if late.size else None,
        "geo_prior_baseline_rmse": rmse(df, "geo_prior_TVT"),
        "well_rmse": well_rmse(df),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "reparameterized_blocks": blocks,
        "minutes": round((time.time() - started) / 60, 1),
        "curve": curve,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"selected {metrics['selected_rmse']:.4f} (raw {metrics['selected_rmse_raw']:.4f} @ epoch {best[1]}), "
        f"last {metrics['last_rmse']:.4f}, late average {metrics['late_average_rmse']}, "
        f"geo prior {metrics['geo_prior_baseline_rmse']:.4f}, {metrics['parameters']:,} parameters")
    return metrics
