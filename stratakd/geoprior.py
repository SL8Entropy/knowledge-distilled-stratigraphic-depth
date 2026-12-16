"""Geological prior: the reference surface S = TVT + Z extrapolated from neighbouring wells.

For each query well we take the 12 training wells with the nearest centroids, turn their
known paths into local surface gradients (dS/dx, dS/dy), and for every 32-row bin of the
unknown suffix fit a weighted least-squares tilt over the 112 nearest support points in an
anisotropic metric (inverse squared distance weights, 1% ridge, one Tukey re-weighting).
Accumulating tilt x step along the recorded path gives the predicted surface change.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import GEO


@dataclass(frozen=True)
class Well:
    well_id: str
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    tvt: np.ndarray
    tvt_input: np.ndarray
    suffix_start: int
    centroid: tuple

    @property
    def s(self):
        return self.tvt + self.z

    @property
    def s0(self):
        return float(self.tvt_input[self.suffix_start - 1] + self.z[self.suffix_start - 1])


@dataclass(frozen=True)
class Support:
    xy: np.ndarray        # bin centre
    y: np.ndarray         # unit step dx, dy, dS per unit step, gradient gx, gy
    path_dxy: np.ndarray
    is_query_prefix: np.ndarray


def read_well(path, well_id):
    cols = ("MD", "X", "Y", "Z", "TVT", "TVT_input")
    df = pd.read_csv(Path(path) / f"{well_id}__horizontal_well.csv",
                     usecols=lambda c: c in cols, dtype={c: "float32" for c in cols})
    tvt_input = df["TVT_input"].to_numpy(np.float32)
    return Well(str(well_id), df["X"].to_numpy(np.float32), df["Y"].to_numpy(np.float32),
                df["Z"].to_numpy(np.float32), df["TVT"].to_numpy(np.float32), tvt_input,
                int(np.flatnonzero(~np.isfinite(tvt_input))[0]),
                (float(df["X"].mean()), float(df["Y"].mean())))


def _mean_bins(values, valid, bin_size):
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return np.empty((0, values.shape[1]), np.float32)
    bins = idx // bin_size
    n = int(bins.max()) + 1
    counts = np.bincount(bins, minlength=n).astype(np.float64)
    out = np.stack([np.bincount(bins, weights=values[idx, c], minlength=n)
                    for c in range(values.shape[1])], 1)
    keep = counts > 0
    out[keep] /= counts[keep, None]
    return out[keep].astype(np.float32)


def _support(well, rows, bin_size, s, is_query_prefix):
    """Bin the path's surface steps into support points (position, step, gradient)."""
    n = s.shape[0]
    ds, dx, dy = (np.full(n, np.nan, np.float32) for _ in range(3))
    ds[1:], dx[1:], dy[1:] = s[1:] - s[:-1], well.x[1:] - well.x[:-1], well.y[1:] - well.y[:-1]
    rows = rows & (np.abs(ds) <= np.float32(GEO["filter_ds_thr"]))
    denom = dx * dx + dy * dy
    norm = np.sqrt(denom)
    ok = denom > 1e-10
    unit_dx, unit_dy, unit_ds, gx, gy = (np.full_like(ds, np.nan) for _ in range(5))
    np.divide(dx, norm, out=unit_dx, where=ok)
    np.divide(dy, norm, out=unit_dy, where=ok)
    np.divide(ds, norm, out=unit_ds, where=ok)
    np.divide(ds * dx, denom, out=gx, where=ok)
    np.divide(ds * dy, denom, out=gy, where=ok)
    valid = (rows & np.r_[False, np.ones(n - 1, bool)] & np.isfinite(well.x) & np.isfinite(well.y)
             & np.isfinite(s) & np.isfinite(gx) & np.isfinite(gy) & ok)
    values = np.column_stack([well.x, well.y, unit_dx, unit_dy, unit_ds, gx, gy,
                              unit_dx, unit_dy]).astype(np.float32, copy=False)
    m = _mean_bins(values, valid, bin_size)
    return Support(m[:, :2], m[:, 2:7], m[:, 7:9], np.full(m.shape[0], is_query_prefix))


def suffix_support(well):
    rows = np.zeros(well.x.shape[0], bool)
    rows[well.suffix_start:] = True
    return _support(well, rows, GEO["train_bin_size"], well.s, False)


def prefix_support(well):
    rows = np.zeros(well.x.shape[0], bool)
    rows[max(0, well.suffix_start - GEO["prefix_support_rows"]):well.suffix_start] = True
    return _support(well, rows, GEO["prefix_bin_size"], well.tvt_input + well.z, True)


def _anisotropic(xy):
    theta = math.radians(GEO["anisotropy_angle_deg"])
    c, s = math.cos(theta), math.sin(theta)
    xy = xy.astype(np.float64, copy=False)
    along, cross = xy[:, 0] * c + xy[:, 1] * s, -xy[:, 0] * s + xy[:, 1] * c
    return np.column_stack([along / GEO["anisotropy_ratio"], cross])


def _wls_once(w, dxy, ds, fallback_grad):
    w = w / w.sum(1, keepdims=True)
    fallback = (fallback_grad * w[:, :, None]).sum(1)
    a00 = (w * dxy[:, :, 0] ** 2).sum(1)
    a01 = (w * dxy[:, :, 0] * dxy[:, :, 1]).sum(1)
    a11 = (w * dxy[:, :, 1] ** 2).sum(1)
    b0, b1 = (w * dxy[:, :, 0] * ds).sum(1), (w * dxy[:, :, 1] * ds).sum(1)
    trace = a00 + a11
    ridge = np.maximum(trace * GEO["wls_ridge_frac"], 1e-12)
    m00, m11 = a00 + ridge, a11 + ridge
    det = m00 * m11 - a01 * a01
    beta = fallback.copy()
    ok = (trace > 1e-12) & (np.abs(det) > 1e-18)
    beta[ok, 0] = (m11[ok] * b0[ok] - a01[ok] * b1[ok]) / det[ok]
    beta[ok, 1] = (-a01[ok] * b0[ok] + m00[ok] * b1[ok]) / det[ok]
    disc = np.sqrt(np.maximum((a00 - a11) ** 2 + 4 * a01 * a01, 0.0))
    eig_ratio = 0.5 * (trace - disc) / np.maximum(0.5 * (trace + disc), 1e-12)
    grad_ok = (np.abs(beta[:, 0]) <= GEO["wls_max_grad"]) & (np.abs(beta[:, 1]) <= GEO["wls_max_grad"])
    use = ok & (eig_ratio >= GEO["wls_min_eig_ratio"]) & grad_ok
    beta[~use] = fallback[~use]       # ill-conditioned or too steep: weighted mean gradient
    return beta


def _wls(w, dxy, ds, fallback_grad):
    w = w.astype(np.float64, copy=False)
    w = w / w.sum(1, keepdims=True)
    beta = _wls_once(w, dxy, ds, fallback_grad)
    scale = GEO["wls_robust_scale"]
    for _ in range(GEO["wls_robust_iters"]):          # Tukey bisquare re-weighting
        u = np.abs(ds - (beta[:, None, 0] * dxy[:, :, 0] + beta[:, None, 1] * dxy[:, :, 1])) / scale
        tukey = np.where(u < 1.0, np.square(1.0 - np.square(u)), 0.0)
        rw = w * tukey
        beta = _wls_once(rw / rw.sum(1, keepdims=True), dxy, ds, fallback_grad)
    return beta


def _predict_gradient(support, query_xy):
    k = min(GEO["point_neighbors"], support.xy.shape[0])
    dist, idx = cKDTree(_anisotropic(support.xy)).query(_anisotropic(query_xy), k=k, workers=1)
    w = 1.0 / np.maximum(dist, GEO["distance_eps"]) ** GEO["idw_power"]
    w /= w.sum(1, keepdims=True)
    nb = support.y[idx].astype(np.float64, copy=False)
    return _wls(w, nb[:, :, :2], nb[:, :, 2], nb[:, :, 3:5]).astype(np.float32)


def _prior_for_well(well, support_cache, support_ids, centroids):
    """Surface relative to the anchor, S_prior - S0, for every row of the well."""
    n = well.x.shape[0]
    out = np.full(n, np.nan, np.float32)
    out[:well.suffix_start] = (well.tvt_input[:well.suffix_start] + well.z[:well.suffix_start]
                               - np.float32(well.s0)).astype(np.float32)
    rows = np.arange(well.suffix_start, n, dtype=np.int64)
    if rows.size == 0:
        return out
    bins = (rows - well.suffix_start) // GEO["query_bin_size"]
    nb = int(bins.max()) + 1
    counts = np.bincount(bins, minlength=nb).astype(np.float64)
    query_xy = np.column_stack([np.bincount(bins, weights=well.x[rows], minlength=nb) / counts,
                                np.bincount(bins, weights=well.y[rows], minlength=nb) / counts]
                               ).astype(np.float32)
    bin_pos = (np.bincount(bins, weights=rows, minlength=nb) / counts).astype(np.float32)
    k = min(GEO["neighbor_wells"], len(support_ids))
    _, near = cKDTree(centroids).query(np.asarray([well.centroid], np.float64), k=k)
    parts = [prefix_support(well)] + [support_cache[support_ids[i]]
                                      for i in np.asarray(near).reshape(-1)]
    parts = [p for p in parts if p.xy.shape[0] > 0]
    support = Support(*(np.concatenate([getattr(p, f) for p in parts]).astype(
        bool if f == "is_query_prefix" else np.float32, copy=False)
        for f in ("xy", "y", "path_dxy", "is_query_prefix")))
    grad = _predict_gradient(support, query_xy)
    pos = rows.astype(np.float32)
    row_grad = np.stack([np.interp(pos, bin_pos, grad[:, c]).astype(np.float32) for c in (0, 1)], 1)
    ds = row_grad[:, 0] * (well.x[rows] - well.x[rows - 1])
    ds += row_grad[:, 1] * (well.y[rows] - well.y[rows - 1])
    out[rows] = np.cumsum(ds, dtype=np.float64).astype(np.float32)
    return out


def geo_prior(data_dir, support_ids, query_ids, exclude_self):
    """Return ({well_id: S_rel prior per row}, pooled surface RMSE of the prior on the suffix).

    Training wells use only other training wells (`exclude_self=True`); validation wells
    use all training wells.
    """
    support_ids = [str(w) for w in support_ids]
    wells = {w: read_well(data_dir, w) for w in dict.fromkeys(support_ids + list(query_ids))}
    cache = {w: suffix_support(wells[w]) for w in support_ids}
    prior, sse, n = {}, 0.0, 0
    for q in query_ids:
        ids = [w for w in support_ids if not (exclude_self and w == q)]
        centroids = np.asarray([wells[w].centroid for w in ids], np.float64)
        prior[q] = _prior_for_well(wells[q], cache, ids, centroids)
        well = wells[q]
        err = (well.s0 + prior[q][well.suffix_start:]).astype(np.float64) - well.s[well.suffix_start:]
        sse += float(err @ err)
        n += err.size
    return prior, math.sqrt(sse / n)
