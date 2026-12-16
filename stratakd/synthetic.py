"""Synthetic training wells (Section III-D of the paper) and image augmentations.

The path generator rebuilds a well's unknown TVT path from segments of row-to-row TVT changes
copied from other training wells, keeps the rock surface TVT + Z fixed, shifts the whole well
vertically, and re-renders GR from the typewell plus a structured residual.
"""
import random
from copy import deepcopy

import numpy as np

from . import config as C


def last_seen(h):
    return int(np.flatnonzero(np.isfinite(h["TVT_input"]))[-1])


def _box_smooth(x, window):
    x = np.asarray(x, np.float32)
    window = min(int(window), x.shape[0])
    window = 1 if window <= 1 else window - (window % 2 == 0)
    if window <= 1 or x.shape[0] <= 1:
        return x.copy()
    pad = window // 2
    xp = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.convolve(xp, np.full(window, 1.0 / window, np.float32), mode="valid").astype(np.float32)


def _standardize(x):
    x = np.asarray(x, np.float32)
    s = float(np.std(x))
    return x - float(np.mean(x)) if s <= 1e-6 else ((x - float(np.mean(x))) / s).astype(np.float32)


def _smooth_gaussian(length, window):
    raw = np.random.normal(0.0, 1.0, size=length + window - 1).astype(np.float32)
    return _standardize(np.convolve(raw, np.full(window, 1.0 / window, np.float32), mode="valid"))


def _fill_nan(x):
    x = np.asarray(x, np.float32)
    ok = np.isfinite(x)
    if ok.all():
        return x.copy()
    i = np.arange(x.shape[0], dtype=np.float32)
    return np.interp(i, i[ok], x[ok]).astype(np.float32)


class SegmentSampler:
    """Draws new unknown-part TVT paths from segments of real row-to-row TVT changes."""

    def __init__(self, wells):
        self.pool = []
        for w in wells:
            h = w["horizontal"]
            unknown = np.isnan(h["TVT_input"])
            if unknown.sum() < 1000:
                continue
            d = np.diff(h["TVT"][unknown])
            d = d[np.isfinite(d) & (np.abs(d) < C.JUMP_THR)]
            if d.size:
                self.pool.append(d.astype(np.float32))
        self.weights = np.asarray(C.SEGMENT_WEIGHTS, np.float64) / sum(C.SEGMENT_WEIGHTS)

    def path(self, length):
        n = length - 1
        out = np.empty(n, np.float32)
        pos = 0
        while pos < n:
            want = min(int(np.random.choice(C.SEGMENT_LENGTHS, p=self.weights)), n - pos)
            src = self.pool[random.randint(0, len(self.pool) - 1)]
            use = min(want, src.shape[0], n - pos)
            start = random.randint(0, src.shape[0] - use) if src.shape[0] > use else 0
            block = src[start:start + use].copy()
            if pos > 0:                                   # blend the join over 16 rows
                k = min(C.SEGMENT_JOIN, block.shape[0])
                w = (np.arange(k, dtype=np.float32) + 1.0) / np.float32(k + 1)
                block[:k] = (1.0 - w) * out[pos - 1] + w * block[:k]
            out[pos:pos + use] = block
            pos += use
        path = np.empty(length, np.float32)
        path[0] = 0.0
        path[1:] = np.cumsum(out)
        return path


class Simulator:
    def __init__(self, wells):
        self.sampler = SegmentSampler(wells)

    # -- the path generator -------------------------------------------------------------
    def _gr_residual(self, tvt_sim, matched_gr, tw_tvt, tw_gr):
        """Structured GR residual: GR change from a smooth depth perturbation, rescaled."""
        g = C.GR_NOISE
        matched_gr = np.asarray(matched_gr, np.float32)
        w = np.asarray(g["weights"], np.float32)
        w = w / float(w.sum())
        mix = _standardize(np.sum([np.sqrt(float(wi)) * _smooth_gaussian(tvt_sim.shape[0], win)
                                   for win, wi in zip(g["windows"], w)], 0))
        depth = np.clip(tvt_sim + np.float32(g["tvt_std"]) * mix, float(tw_tvt[0]), float(tw_tvt[-1]))
        out = (np.interp(depth.astype(np.float32), tw_tvt, tw_gr, left=np.nan, right=np.nan)
               .astype(np.float32) - matched_gr).astype(np.float32)
        ok = np.isfinite(out)
        if ok.any():
            p = np.asarray(g["std_weights"], np.float64)
            lo, hi = g["std_ranges"][int(np.random.choice(len(g["std_ranges"]), p=p / p.sum()))]
            target = float(np.random.uniform(lo, hi))
            current = float(np.std(out[ok]))
            if current > 1e-6:
                out = (out * np.float32(target / current)).astype(np.float32)
            out = (out + np.float32(np.random.normal(0.0, g["offset_std"]))).astype(np.float32)
        return np.clip(out, -g["clip"], g["clip"]).astype(np.float32)

    def new_path(self, well):
        h, tw = well["horizontal"], well["typewell"]
        tvt_input, tvt, z, gr = h["TVT_input"], h["TVT"], h["Z"], h["GR"]
        unknown = np.isnan(tvt_input)
        sample = tvt[unknown]
        if random.random() < C.FAULT_PROB and sample.shape[0] > 1:       # extra faults
            k = np.random.randint(0, min(C.FAULT_MAX, sample.shape[0] - 1) + 1)
            if k > 0:
                drift = np.zeros(sample.shape[0], np.float32)
                where = np.random.choice(np.arange(1, sample.shape[0]), size=k, replace=False)
                drift[where] = np.random.laplace(0, C.FAULT_SCALE, size=k)
                sample = sample + np.cumsum(drift)
        sim = sample[0] + self.sampler.path(sample.shape[0])
        jumps = np.diff(sample)
        jumps[np.abs(jumps) < C.JUMP_THR] = 0.0                            # keep real faults
        sim[1:] += np.cumsum(jumps)
        tvt_sim = tvt.copy()
        tvt_sim[unknown] = sim
        z_sim = z.copy()
        z_sim[unknown] = sample + z[unknown] - sim                         # surface unchanged
        # shift the whole well, keeping +/-100 ft around the anchor inside the typewell
        tvt0 = float(tvt_input[np.flatnonzero(np.isfinite(tvt_input))[-1]])
        lo = max(-C.SHIFT_RANGE, tvt0 - (float(tw["TVT"][-1]) - C.TW_WINDOW))
        hi = min(C.SHIFT_RANGE, tvt0 - (float(tw["TVT"][0]) + C.TW_WINDOW))
        shift = float(np.random.uniform(lo, hi)) if lo <= hi else 0.0
        tvt_input_sim = tvt_input
        if shift != 0.0:
            tvt_sim, z_sim = tvt_sim - shift, z_sim + shift
            tvt_input_sim = tvt_input.copy()
            known = np.isfinite(tvt_input_sim)
            tvt_input_sim[known] -= shift
        sim_gr = np.interp(tvt_sim, tw["TVT"], tw["GR"], left=np.nan, right=np.nan)
        noise = gr - np.interp(tvt, tw["TVT"], tw["GR"], left=np.nan, right=np.nan)
        noise[unknown] = self._gr_residual(tvt_sim[unknown], sim_gr[unknown], tw["TVT"], tw["GR"])
        gr_sim = sim_gr + noise
        part = _fill_nan(gr_sim[unknown]) if np.isfinite(gr_sim[unknown]).any() else gr_sim[unknown].copy()
        missing = np.isnan(gr[unknown])                                    # move the missing-value pattern
        if missing.shape[0] > 1:
            missing = missing[(np.arange(missing.shape[0]) + random.randrange(missing.shape[0])) % missing.shape[0]]
        part[missing] = np.nan
        gr_sim[unknown] = part
        if shift == 0.0:
            gr_sim[~unknown] = gr[~unknown]
        h.update(Z=z_sim, TVT=tvt_sim, TVT_input=tvt_input_sim, GR=gr_sim)

    # -- augmentations ----------------------------------------------------------------------
    def typewell_jitter(self, well):
        """Perturb the typewell curve and move the well GR with it, keeping their residual."""
        a = C.AUG["typewell_jitter"]
        h, tw = well["horizontal"], well["typewell"]
        t, g = tw["TVT"].astype(np.float32, copy=False), tw["GR"].astype(np.float32, copy=False)
        new = g.copy()
        ok = np.isfinite(g)
        if ok.any():
            c = np.float32(np.mean(g[ok]))
            gain = np.float32(np.clip(np.float32(1.0 + np.random.normal(0.0, a["gain_std"])), *a["gain_clip"]))
            new = (c + gain * (g - c) + np.float32(np.random.normal(0.0, a["offset_std"]))).astype(np.float32)
            if new.shape[0] > 1:
                d = np.diff(t)
                d = d[np.isfinite(d) & (d > 0.0)]
                step = float(np.median(d)) if d.size else 0.0
                window_ft = float(random.choice(a["drift_window_ft"]))
                rows = max(1, int(round(window_ft / step))) if step > 0.0 else 1
                drift = np.random.normal(0.0, 1.0, size=new.shape[0]).astype(np.float32)
                drift = _box_smooth(drift, rows)
                s = float(np.std(drift))
                if s > 1e-6:
                    drift *= np.float32(a["drift_std"] / s)
                new = (new + drift).astype(np.float32)
            if new.shape[0] > 2 and random.random() < a["smooth_p"]:
                sm = _box_smooth(new, int(random.choice(a["smooth_windows"])))
                b = np.float32(np.random.uniform(*a["smooth_blend"]))
                new = ((np.float32(1.0) - b) * new + b * sm).astype(np.float32)
        tvt, gr = h["TVT"].astype(np.float32, copy=False), h["GR"].astype(np.float32, copy=False)
        old_m = np.interp(tvt, t, g, left=np.nan, right=np.nan).astype(np.float32)
        new_m = np.interp(tvt, t, new, left=np.nan, right=np.nan).astype(np.float32)
        resid = (gr - old_m).astype(np.float32)
        if np.isfinite(resid).any():
            out = (new_m + _fill_nan(resid)).astype(np.float32)
            outside = ~np.isfinite(new_m)
            out[outside] = gr[outside]
            out[~np.isfinite(gr)] = np.nan
            h["GR"] = out
        well["typewell"] = {"TVT": t.copy(), "GR": new.copy()}

    def reverse(self, well):
        """Drill the well backwards from the toe; the first 256 rows become the known part."""
        a = C.AUG["reverse"]
        h = well["horizontal"]
        ti = h["TVT_input"]
        tvt0 = ti[~np.isnan(ti)][-1]
        start = np.where(np.abs(ti - tvt0) > a["head_tvt_bound"])[0][-1] + 1
        for k in h:
            h[k] = h[k][start:][::-1]
        ti = h["TVT"].copy()
        ti[a["head_rows"]:] = np.nan
        h["TVT_input"] = ti
        h["MD"] = np.arange(len(ti), dtype=np.float32)

    def gr_transform(self, well):
        a = C.AUG["gr_transform"]
        g = well["typewell"]["GR"].astype(np.float32, copy=True)
        g = (np.float32(np.random.normal(1.0, a["a_std"])) * g
             + np.float32(np.random.normal(0.0, a["b_std"]))).astype(np.float32)
        r = random.random()
        if r < a["smooth_p"]:
            g = _box_smooth(g, a["window"])
        elif r < a["smooth_p"] + a["sharpen_p"]:
            alpha = np.float32(np.random.uniform(*a["sharpen_alpha"]))
            g = (g + alpha * (g - _box_smooth(g, a["window"]))).astype(np.float32)
        well["typewell"]["GR"] = g

    def typewell_drift(self, well):
        shift = np.float32(np.random.normal(0.0, C.AUG["typewell_drift"]["std"]))
        well["typewell"]["TVT"] = (well["typewell"]["TVT"].astype(np.float32, copy=False) + shift).astype(np.float32)

    def stretch(self, well):
        """Resample the well at 0.7-1.3x its row spacing."""
        h = well["horizontal"]
        r = np.random.uniform(*C.AUG["stretch"]["ratio"])
        md = h["MD"]
        md_new = np.linspace(md[0], md[-1], int(len(md) * r))
        for k in h:
            h[k] = np.interp(md_new, md, h[k], left=np.nan, right=np.nan).astype(np.float32)
        h["MD"] = md_new

    def tail_cut(self, well):
        h = well["horizontal"]
        suffix = h["MD"].shape[0] - last_seen(h) - 1
        if suffix <= 1:
            return
        cut = min(int(suffix * float(np.random.uniform(0.0, C.AUG["tail_cut"]["max_ratio"]))), suffix - 1)
        if cut:
            keep = h["MD"].shape[0] - cut
            for k in h:
                h[k] = h[k][:keep]

    def process(self, well):
        well = deepcopy(well)
        if random.random() < C.SYNTH_PROB:
            self.new_path(well)
        if random.random() < C.AUG["typewell_jitter"]["p"]:
            self.typewell_jitter(well)
        if random.random() < C.AUG["reverse"]["p"]:
            self.reverse(well)
        if random.random() < C.AUG["gr_transform"]["p"]:
            self.gr_transform(well)
        if random.random() < C.AUG["typewell_drift"]["p"]:
            self.typewell_drift(well)
        if random.random() < C.AUG["stretch"]["p"]:
            self.stretch(well)
        if random.random() < C.AUG["tail_cut"]["p"]:
            self.tail_cut(well)
        return well


def augment_item(item):
    """Channel masking (70% of samples, each channel zeroed w.p. 0.1) and sequence masking."""
    a = C.AUG["channel_mask"]
    if random.random() < a["p"]:
        for i in range(item["image"].shape[0]):
            if random.random() < a["channel_p"]:
                item["image"][i] = 0.0
    a = C.AUG["seq_mask"]
    if random.random() < a["p"]:
        idx = np.flatnonzero(item["suffix_mask"])
        if idx.size:
            n = min(idx.size, max(1, int(np.ceil(float(np.random.uniform(0.0, a["max_ratio"])) * idx.size))))
            s = random.randint(0, idx.size - n)
            item["image"][:, int(idx[s]):int(idx[s + n - 1]) + 1, :] = 0.0
    return item
