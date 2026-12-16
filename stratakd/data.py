"""From a well's CSV files to the 16-channel 345 x 400 image, its targets and the GR penalty map."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config as C
from .synthetic import Simulator, augment_item


def well_ids(data_dir):
    return sorted(p.name.split("__")[0] for p in Path(data_dir).glob("*__typewell.csv"))


def split_wells(data_dir):
    ids = well_ids(data_dir)
    n_train = int(np.floor(len(ids) * C.TRAIN_FRAC))
    return ids[:n_train], ids[n_train:]


# ---------------------------------------------------------------------------------- loading


def calibrate_typewell(h_df, tw_df):
    """Pull the typewell GR toward the well's own GR within +/-100 ft of the anchor TVT.

    Known rows near the anchor are grouped by TVT rounded to 0.25 ft and averaged into a
    pseudo-typewell; inside its depth range the calibrated typewell is 0.7 x pseudo + 0.3 x raw.
    """
    seen = h_df[h_df["TVT_input"].notna()]
    tvt0 = seen["TVT_input"].iloc[-1]
    ref = seen[seen["TVT_input"].between(tvt0 - C.CALIBRATION_WINDOW, tvt0 + C.CALIBRATION_WINDOW)
               & seen["GR"].notna()][["TVT_input", "GR"]].copy()
    ref["TVT"] = (ref["TVT_input"] * 4).round(0) / 4
    ref = ref.groupby("TVT")["GR"].mean().reset_index().sort_values("TVT")
    raw = tw_df["GR"].copy()
    out = raw.copy()
    inside = tw_df["TVT"].between(ref["TVT"].min(), ref["TVT"].max())
    pseudo = np.interp(tw_df.loc[inside, "TVT"].values, ref["TVT"].values, ref["GR"].values,
                       left=np.nan, right=np.nan)
    out.loc[inside] = C.CALIBRATION_BLEND * pseudo + 0.3 * raw.loc[inside]
    out[out.isna()] = raw[out.isna()]
    return out.values


def load_well(data_dir, well_id, prior):
    h_df = pd.read_csv(Path(data_dir) / f"{well_id}__horizontal_well.csv",
                       usecols=lambda c: c in {"MD", "X", "Y", "Z", "GR", "TVT_input", "TVT"})
    h = {c: h_df[c].to_numpy(np.float32, copy=True) for c in ("MD", "X", "Y", "Z", "GR", "TVT_input", "TVT")}
    last = last_seen(h)
    s0 = np.float32(h["TVT_input"][last] + h["Z"][last])
    h["geo_s_abs"] = (s0 + prior).astype(np.float32)           # prior surface, absolute
    tw_df = pd.read_csv(Path(data_dir) / f"{well_id}__typewell.csv", usecols=["TVT", "GR"])
    tw_df["GR"] = calibrate_typewell(h_df, tw_df)
    order = np.argsort(tw_df["TVT"].to_numpy(np.float32))
    typewell = {"TVT": tw_df["TVT"].to_numpy(np.float32, copy=True)[order],
                "GR": tw_df["GR"].to_numpy(np.float32, copy=True)[order]}
    return {"well_id": well_id, "horizontal": h, "typewell": typewell}


def last_seen(h):
    return int(np.flatnonzero(np.isfinite(h["TVT_input"]))[-1])


# -------------------------------------------------------------------------- block statistics


def _bins(n):
    b = np.arange(n, dtype=np.int64) // C.BLOCK
    return b[b < C.NUM_BLOCKS]


def block_mean(x, valid):
    out = np.full(C.NUM_BLOCKS, np.nan, np.float32)
    b = _bins(x.shape[0])
    v = valid[:b.size] & np.isfinite(x[:b.size])
    if v.any():
        s = np.bincount(b[v], weights=x[:b.size][v], minlength=C.NUM_BLOCKS)
        n = np.bincount(b[v], minlength=C.NUM_BLOCKS)
        out[n > 0] = (s[n > 0] / n[n > 0]).astype(np.float32)
    return out


def block_rate(x, valid=None, empty=0.0):
    out = np.full(C.NUM_BLOCKS, empty, np.float32)
    b = _bins(x.shape[0])
    vals = x[:b.size].astype(np.float32, copy=False)
    if valid is not None:
        v = valid[:b.size]
        if not v.any():
            return out
        b, vals = b[v], vals[v]
    s = np.bincount(b, weights=vals, minlength=C.NUM_BLOCKS)
    n = np.bincount(b, minlength=C.NUM_BLOCKS)
    out[n > 0] = (s[n > 0] / n[n > 0]).astype(np.float32)
    return out


def block_std(x, valid):
    out = np.full(C.NUM_BLOCKS, np.nan, np.float32)
    b = _bins(x.shape[0])
    v = valid[:b.size] & np.isfinite(x[:b.size])
    if not v.any():
        return out
    vals, vb = x[:b.size][v].astype(np.float64), b[v]
    n = np.bincount(vb, minlength=C.NUM_BLOCKS).astype(np.float64)
    has = n > 0
    m = np.zeros(C.NUM_BLOCKS)
    m2 = np.zeros(C.NUM_BLOCKS)
    m[has] = np.bincount(vb, weights=vals, minlength=C.NUM_BLOCKS)[has] / n[has]
    m2[has] = np.bincount(vb, weights=vals * vals, minlength=C.NUM_BLOCKS)[has] / n[has]
    out[has] = np.sqrt(np.maximum(m2 - m * m, 0.0)[has]).astype(np.float32)
    return out


def block_first_last(x, valid):
    out = np.full(C.NUM_BLOCKS, np.nan, np.float32)
    b = _bins(x.shape[0])
    v = valid[:b.size] & np.isfinite(x[:b.size])
    if v.any():
        vals = x[:b.size][v].astype(np.float32, copy=False)
        ub, first, cnt = np.unique(b[v], return_index=True, return_counts=True)
        out[ub] = vals[first + cnt - 1] - vals[first]
    return out


def block_slope(y, x, valid):
    out = np.full(C.NUM_BLOCKS, np.nan, np.float32)
    b = _bins(y.shape[0])
    v = valid[:b.size] & np.isfinite(y[:b.size]) & np.isfinite(x[:b.size])
    if not v.any():
        return out
    xs, ys, vb = x[:b.size][v].astype(np.float64), y[:b.size][v].astype(np.float64), b[v]
    bc = lambda w=None: np.bincount(vb, weights=w, minlength=C.NUM_BLOCKS)
    n, sx, sy, sxx, sxy = bc().astype(np.float64), bc(xs), bc(ys), bc(xs * xs), bc(xs * ys)
    den = n * sxx - sx * sx
    ok = (n >= 2) & (np.abs(den) > 1e-12)
    out[ok] = ((n[ok] * sxy[ok] - sx[ok] * sy[ok]) / den[ok]).astype(np.float32)
    return out


def block_quadratic(gr, valid):
    """Least-squares quadratic a*x^2 + b*x + c over each block (x scaled to [-1, 1]) and its RMSE."""
    names = ("gr_quadratic_a", "gr_quadratic_b", "gr_quadratic_c", "gr_quadratic_rmse")
    out = {k: np.full(C.NUM_BLOCKS, np.nan, np.float32) for k in names}
    b = _bins(gr.shape[0])
    pos = np.flatnonzero(valid[:b.size] & np.isfinite(gr[:b.size]))
    if pos.size < 6:
        return out
    vb = b[pos]
    ub, start, cnt = np.unique(vb, return_index=True, return_counts=True)
    elig = cnt >= 6
    if not elig.any():
        return out
    rel = (pos % C.BLOCK).astype(np.float64)
    end = start + cnt - 1
    center = (rel[start[elig]] + rel[end[elig]]) / 2.0
    half = (rel[end[elig]] - rel[start[elig]]) / 2.0
    ecnt = cnt[elig]
    pts = np.repeat(elig, cnt)
    fb = vb[pts]
    x = (rel[pts] - np.repeat(center, ecnt)) / np.repeat(half, ecnt)
    y = gr[pos[pts]].astype(np.float64, copy=False)
    x2 = x * x
    bc = lambda w: np.bincount(fb, weights=w, minlength=C.NUM_BLOCKS)
    s1, s2, s3, s4 = bc(x), bc(x2), bc(x2 * x), bc(x2 * x2)
    sy, sxy, sx2y, syy = bc(y), bc(x * y), bc(x2 * y), bc(y * y)
    i = ub[elig]
    n = ecnt.astype(np.float64)
    A = np.stack((np.stack((s4[i], s3[i], s2[i]), -1), np.stack((s3[i], s2[i], s1[i]), -1),
                  np.stack((s2[i], s1[i], n), -1)), 1)
    rhs = np.stack((sx2y[i], sxy[i], sy[i]), -1)
    coef = np.linalg.solve(A, rhs[..., None])[..., 0]
    sse = np.maximum(syy[i] - np.sum(coef * rhs, 1), 0.0)
    for k, name in enumerate(names[:3]):
        out[name][i] = coef[:, k].astype(np.float32)
    out["gr_quadratic_rmse"][i] = np.sqrt(sse / n).astype(np.float32)
    return out


def finish(x):
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# --------------------------------------------------------------------------------- the image


def depth_grid():
    """Candidate offsets from the anchor TVT: -99.75, -99.25, ..., +99.75 ft."""
    return np.linspace(-C.TW_WINDOW + C.TW_WINDOW / C.TW_LEN, C.TW_WINDOW - C.TW_WINDOW / C.TW_LEN,
                       C.TW_LEN, dtype=np.float32)


def raw_window(h, last):
    """Place up to 1,024 known rows and 10,000 unknown rows into a fixed 11,024-row window."""
    names = ("tvt_input_rel", "gr", "z_rel", "md_rel", "target", "tvt", "geo_s_rel", "z_diff")
    raw = {k: np.full(C.RAW_LEN, np.nan, np.float32) for k in names}
    gr_nan = np.ones(C.RAW_LEN, bool)
    has_row = np.zeros(C.RAW_LEN, bool)
    is_suffix = np.zeros(C.RAW_LEN, bool)
    tvt0, z0, md0 = float(h["TVT_input"][last]), float(h["Z"][last]), float(h["MD"][last])
    n = h["MD"].shape[0]
    src = {"tvt_input_rel": h["TVT_input"] - tvt0, "gr": h["GR"], "z_rel": h["Z"] - z0,
           "md_rel": h["MD"] - md0, "geo_s_rel": h["geo_s_abs"] - np.float32(tvt0 + z0)}
    nan_src = ~np.isfinite(h["GR"])
    p0 = max(0, last + 1 - C.PREFIX_LEN)
    pre, suf_end = last + 1 - p0, min(n, last + 1 + C.TARGET_LEN)
    if pre > 0:
        s, d = slice(p0, last + 1), slice(C.PREFIX_LEN - pre, C.PREFIX_LEN)
        for k, v in src.items():
            raw[k][d] = v[s]
        has_row[d], gr_nan[d] = True, nan_src[s]
    if suf_end > last + 1:
        s, d = slice(last + 1, suf_end), slice(C.PREFIX_LEN, C.PREFIX_LEN + suf_end - last - 1)
        for k, v in src.items():
            raw[k][d] = v[s]
        has_row[d], is_suffix[d], gr_nan[d] = True, True, nan_src[s]
        idx = np.arange(last + 1, suf_end)
        raw["z_diff"][d] = h["Z"][idx] - h["Z"][idx - 1]
        raw["target"][d] = h["TVT"][s] - np.float32(tvt0)
        raw["tvt"][d] = h["TVT"][s]
    return raw, gr_nan, has_row, is_suffix, tvt0


def typewell_on_grid(tw, tvt0):
    grid = tvt0 + depth_grid()
    gr = np.full(grid.shape, np.nan, np.float32)
    ok = (grid >= tw["TVT"][0]) & (grid <= tw["TVT"][-1])        # no extrapolation
    if ok.any():
        gr[ok] = np.interp(grid[ok], tw["TVT"], tw["GR"]).astype(np.float32)
    return gr, ~np.isfinite(gr)


def geo_tvt_diff(geo_s_rel, z_diff, suffix):
    """Prior surface increment per row minus the recorded vertical increment (channel 16)."""
    v = np.zeros(geo_s_rel.shape, np.float32)
    idx = np.flatnonzero(suffix & np.isfinite(geo_s_rel))
    if idx.size >= 2:
        gap = np.maximum(idx[1:] - idx[:-1], 1).astype(np.float32) * np.float32(C.BLOCK)
        v[idx[1:]] = ((geo_s_rel[idx[1:]] - geo_s_rel[idx[:-1]]) / gap).astype(np.float32)
    v = v - z_diff.astype(np.float32)
    v[~suffix] = 0.0
    return v


def make_item(well):
    """Build the network input, targets and bookkeeping for one (possibly synthetic) well."""
    h, tw, wid = well["horizontal"], well["typewell"], well["well_id"]
    last = last_seen(h)
    raw, gr_nan, has_row, is_suffix, tvt0 = raw_window(h, last)

    target = block_mean(raw["target"], is_suffix & np.isfinite(raw["target"]))
    target_mask = (block_rate(is_suffix.astype(np.float32)) > 0) & np.isfinite(target)
    target = finish((target - C.TARGET_MEAN) / C.TARGET_STD)
    tvt_target = finish(block_mean(raw["tvt"], is_suffix & np.isfinite(raw["tvt"])))
    suffix_mask = block_rate(is_suffix.astype(np.float32)) > 0
    z_diff = finish(block_mean(raw["z_diff"], is_suffix & np.isfinite(raw["z_diff"])))
    geo_s_rel = finish(block_mean(raw["geo_s_rel"], is_suffix & np.isfinite(raw["geo_s_rel"])))

    # Gaussian target over candidate depths (sigma 1.25 ft), clipped to the window
    axis = depth_grid().astype(np.float64)
    probs = np.zeros((C.NUM_BLOCKS, C.TW_LEN), np.float32)
    valid = target_mask & np.isfinite(tvt_target)
    if valid.any():
        rel = np.clip(tvt_target[valid].astype(np.float64) - float(tvt0), axis[0], axis[-1])
        p = np.exp(-0.5 * np.square((axis[None, :] - rel[:, None]) / C.TARGET_SIGMA))
        probs[np.flatnonzero(valid)] = (p / p.sum(1, keepdims=True)).astype(np.float32)

    # per-block GR statistics
    g = raw["gr"]
    gv = has_row & np.isfinite(g)
    gr = block_mean(g, np.isfinite(g))
    gr_nan_rate = finish(block_rate(gr_nan.astype(np.float32), valid=has_row, empty=1.0))
    seen_tvt = finish(block_mean(raw["tvt_input_rel"], has_row & np.isfinite(raw["tvt_input_rel"])))
    quad = block_quadratic(g, has_row & ~gr_nan)
    tw_gr, tw_nan = typewell_on_grid(tw, tvt0)
    tw_rel = depth_grid()

    def rows(v):  # varies along the well only
        return np.broadcast_to(finish(v)[:, None], (C.NUM_BLOCKS, C.TW_LEN))

    def cols(v):  # varies with candidate depth only
        return np.broadcast_to(finish(v)[None, :], (C.NUM_BLOCKS, C.TW_LEN))

    tw_norm = ((tw_gr - C.TW_GR_MEAN) / C.TW_GR_STD).astype(np.float32)
    tw_norm[tw_nan] = np.nan
    mismatch = np.abs((gr[:, None] - tw_gr[None, :]) / np.float32(C.GR_DIFF_STD))
    mismatch[gr_nan_rate >= 1.0, :] = 0.0
    mismatch[:, tw_nan] = 0.0
    slope = np.clip(block_slope(g, raw["md_rel"], gv & np.isfinite(raw["md_rel"])) * float(C.BLOCK)
                    / C.GR_STD, -C.FEATURE_CLIP, C.FEATURE_CLIP)
    channels = {
        "tw_gr": cols(tw_norm),
        "gr": rows((gr - C.GR_MEAN) / C.GR_STD),
        "gr_abs_diff": finish(mismatch),                        # the matching cost volume
        "gr_isnan_rate": rows(gr_nan_rate),
        "gr_std": rows(block_std(g, gv) / C.GR_STD),
        "gr_first_last_delta": rows(block_first_last(g, gv) / C.GR_STD),
        "gr_slope": rows(slope),
        "tw_gr_is_nan": cols(tw_nan.astype(np.float32)),
        "tw_tvt_rel": cols(tw_rel / C.TVT_REL_STD),
        "seen_tvt_rel": rows((seen_tvt - C.SEEN_TVT_MEAN) / C.SEEN_TVT_STD),
        "tw_seen_tvt_abs_diff": finish(np.clip(np.abs(tw_rel[None, :] - seen_tvt[:, None]),
                                               -C.TVT_DIFF_CLIP, C.TVT_DIFF_CLIP) / C.TVT_REL_STD),
        "geo_tvt_diff": rows(np.where(suffix_mask, (geo_tvt_diff(geo_s_rel, z_diff, suffix_mask)
                                                    - C.GEO_DIFF_MEAN) / C.GEO_DIFF_STD, 0.0)),
    }
    for name, (mean, std) in C.GR_QUADRATIC_STATS.items():
        v = quad[name].astype(np.float32, copy=False)
        v = (v - np.float32(C.GR_MEAN)) / np.float32(C.GR_STD) if name == "gr_quadratic_c" else v / np.float32(C.GR_STD)
        channels[name] = rows(np.clip((v - mean) / std, -C.FEATURE_CLIP, C.FEATURE_CLIP))
    image = np.empty((C.NUM_CHANNELS, C.NUM_BLOCKS, C.TW_LEN), np.float32)
    for i, name in enumerate(C.CHANNELS):
        image[i] = channels[name]

    # GR penalty map: squared GR disagreement, capped at 25 (25 where the typewell has no data)
    pen = np.minimum(np.square(((tw_gr[None, :] - gr[:, None]) / C.GR_DIFF_STD).astype(np.float32)),
                     np.float32(C.GR_PENALTY_CLIP))
    row_ok = np.isfinite(gr) & (gr_nan_rate < 1.0)
    pen[~row_ok, :] = 0.0
    pen[row_ok[:, None] & tw_nan[None, :]] = np.float32(C.GR_PENALTY_CLIP)

    submit = np.arange(last + 1, h["MD"].shape[0], dtype=np.int64)
    meta = {"well_id": wid, "submit_indices": submit, "tvt0": tvt0,
            "suffix_z": h["Z"][submit].astype(np.float32, copy=True),
            "suffix_len": int(h["MD"].shape[0] - last - 1), "TVT": h["TVT"][submit],
            "geo_prior_TVT": (h["geo_s_abs"][submit] - h["Z"][submit]).astype(np.float32)}
    return {"image": image, "target": target, "target_mask": target_mask.astype(bool),
            "target_probs": probs, "gr_penalty": finish(pen), "suffix_mask": suffix_mask.astype(bool),
            "meta": meta}


class WellDataset(Dataset):
    """Training wells pass through the synthetic-well generator; validation wells do not."""

    def __init__(self, data_dir, ids, prior, synthetic):
        self.wells = [load_well(data_dir, w, prior[w]) for w in ids]
        self.sim = Simulator(self.wells) if synthetic else None

    def __len__(self):
        return len(self.wells)

    def __getitem__(self, i):
        well = self.wells[i]
        if self.sim is None:
            return make_item(well)
        return augment_item(make_item(self.sim.process(well)))


def collate(batch):
    out = {k: torch.from_numpy(np.stack([b[k] for b in batch]))
           for k in ("image", "target", "target_mask", "target_probs", "gr_penalty")}
    out["meta"] = [b["meta"] for b in batch]
    return out
