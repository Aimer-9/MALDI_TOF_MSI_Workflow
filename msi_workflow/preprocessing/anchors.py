"""Learn a cohort anchor panel and audit section and spatial mass corrections."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from ..tables import write_table


def nearest_index(sorted_values, query):
    after = np.clip(np.searchsorted(sorted_values, query), 0, len(sorted_values) - 1)
    before = np.maximum(after - 1, 0)
    return np.where(abs(query - sorted_values[before]) <= abs(query - sorted_values[after]),
                    before, after)


def selection(events, acq, isolated_ppm):
    high = (events["snr"] >= 20) & (events["nearest_ppm"] > isolated_ppm)
    peaks = events[high]
    # Spatially interleaved pixels make the evaluation independent of fitting
    # even for the anchors used to estimate the reference m/z.
    discovery = (acq.x + 2 * acq.y) % 4 != 0
    return peaks, discovery[peaks["pixel"]]


def anchor_peaks(discoveries, acquisitions):
    step = float(np.median([a.mass[1] - a.mass[0] for a in acquisitions])) / 3
    lower = min(a.mass[0] for a in acquisitions) - step
    upper = max(a.mass[-1] for a in acquisitions) + step
    size = int((upper - lower) / step) + 2
    rows = []
    for peaks, use in discoveries:
        ticks = np.rint((peaks["mz"][use] - lower) / step).astype(int)
        rows.append(np.bincount(ticks, minlength=size))
    smooth = gaussian_filter1d(np.array(rows, dtype=float), 1.65, axis=1)
    fractions = smooth / np.array([len(a.x) for a in acquisitions])[:, None]
    distance = max(4, round(.060 / step))
    pooled = fractions.mean(0)
    seeds = lower + step * find_peaks(pooled, distance=distance, prominence=.0022)[0]
    if not len(seeds):
        raise ValueError("No stable high-SNR anchor candidates")
    observed = []
    for profile in fractions:
        keys = lower + step * find_peaks(profile, distance=distance, prominence=.0022)[0]
        if not len(keys):
            observed.append(np.full(len(seeds), np.nan))
            continue
        nearest = keys[nearest_index(keys, seeds)]
        expected_back = nearest_index(seeds, nearest)
        tolerance = np.maximum(.034, seeds * 90e-6)
        observed.append(np.where((abs(seeds - nearest) <= tolerance) &
                                 (expected_back == np.arange(len(seeds))), nearest, np.nan))
    replicates = np.array(observed)
    count = np.isfinite(replicates).sum(0)
    passed = count >= int(np.ceil(.80 * len(acquisitions)))
    if passed.sum() < 12:
        raise ValueError(f"Only {passed.sum()} high-SNR anchors were shared across sections")
    centers = np.nanmedian(replicates[:, passed], axis=0)
    ordering = np.argsort(centers)
    return centers[ordering], count[passed][ordering]


def median_groups(values, group):
    order = np.argsort(group)
    separated = np.split(values[order], np.flatnonzero(np.diff(group[order])) + 1)
    keys, counts = np.unique(group, return_counts=True)
    return keys, np.array([np.median(part) for part in separated]), counts


def robust_curve(x, y, degree):
    design = np.vander(x, degree + 1, increasing=True)
    weights = np.ones(len(x))
    for _ in range(7):
        weighted = np.sqrt(weights)
        beta = np.linalg.lstsq(design * weighted[:, None], y * weighted, rcond=None)[0]
        residual = y - design @ beta
        mad = np.median(abs(residual - np.median(residual))) * 1.4826
        weights = np.minimum(1., max(.001, 1.6 * mad) / np.maximum(abs(residual), 1e-12))
    return beta


@dataclass
class Calibration:
    center: float
    scale: float
    bounds: tuple
    section: np.ndarray
    tile: np.ndarray
    tile_yx: np.ndarray
    model: str = "identity"

    def shift(self, mass, pixel, model=None):
        mass, pixel = np.broadcast_arrays(np.asarray(mass, dtype=float), np.asarray(pixel, dtype=int))
        mode = self.model if model is None else model
        u = (np.clip(mass, *self.bounds) - self.center) / self.scale
        if mode == "identity":
            return np.zeros_like(mass)
        offset = np.polynomial.polynomial.polyval(u, self.section)
        if mode == "section_tile":
            cy, cx = self.tile_yx[:, pixel]
            coords = cy.ravel(), cx.ravel()
            intercept = map_coordinates(self.tile[...,0],coords,order=1,mode="nearest").reshape(mass.shape)
            slope = map_coordinates(self.tile[...,1],coords,order=1,mode="nearest").reshape(mass.shape)
            offset += intercept + u*slope
        return offset

    def corrected(self, mass, pixel):
        """Apply the fitted correction to centroids or a full spectrum mass axis."""
        return mass - self.shift(mass, pixel)


def tile_coefficients(acq, train, index, residual, mass, u, tile_size):
    tx = (acq.x - acq.x.min()) / tile_size
    ty = (acq.y - acq.y.min()) / tile_size
    nx, ny = int(tx.max()) + 1, int(ty.max()) + 1
    px = train["pixel"]
    tile_id = ty[px].astype(int) * nx + tx[px].astype(int)
    model = np.zeros((ny, nx, 2))
    support = np.zeros((ny, nx))
    for key in np.unique(tile_id):
        keep = tile_id == key
        ids, values, counts = median_groups(residual[keep], index[keep])
        enough = counts >= 5
        if enough.sum() < 8 or np.ptp(mass[ids[enough]]) < 90:
            continue
        y, x = divmod(int(key), nx)
        model[y, x] = robust_curve(u[ids[enough]], values[enough], 1)
        support[y, x] = 1
    density = gaussian_filter(support, .85)
    blurred = gaussian_filter(model, (.85, .85, 0))
    smoothed = blurred / np.maximum(density[..., None], .20)
    return smoothed, np.stack((ty - .5, tx - .5)), int(support.sum()), int(support.size)


def calibrate_section(acq, high, discovery, anchors, holdout_anchor, tile_size):
    index = nearest_index(anchors, high["mz"])
    offset = high["mz"] - anchors[index]
    matched = abs(offset) <= np.maximum(.034, anchors[index] * 100e-6)
    training = matched & discovery & ~holdout_anchor[index]
    validation = matched & ~discovery & holdout_anchor[index]
    training_id, audit_id = index[training], index[validation]
    keys, location, counts = median_groups(offset[training], training_id)
    supported = counts >= max(8, int(.003 * len(acq.x)))
    keys, location = keys[supported], location[supported]
    enough = len(keys) >= 8 and np.ptp(anchors[keys]) >= 100
    limits = (float(anchors[keys[0]]), float(anchors[keys[-1]])) if enough else (anchors[0], anchors[-1])
    center = float(np.mean(limits))
    scale = max(1., (limits[1] - limits[0]) / 2)
    u = (np.clip(anchors, *limits) - center) / scale
    section = robust_curve(u[keys], location, 2) if enough else np.zeros(3)
    residual = offset[training] - np.polynomial.polynomial.polyval(u[training_id], section)
    tile, yx, n_tiles, total_tiles = tile_coefficients(
        acq, high[training], training_id, residual, anchors, u, tile_size
    )
    model = Calibration(center, scale, limits, section, tile, yx)
    audit = high[validation]
    methods = ("identity", "section", "section_tile")
    reports = []
    for mode in methods:
        residual_ppm = 1e6 * abs(audit["mz"] - model.shift(audit["mz"], audit["pixel"], mode)
                                - anchors[audit_id]) / anchors[audit_id]
        reports.append(np.percentile(residual_ppm, (50, 90)) if len(audit) else (np.nan, np.nan))
    sec_bounded = np.sum(abs(section)) <= .15 and abs(section[1]) + 2*abs(section[2]) < .02*scale
    tile_bounded = np.max(np.sum(abs(tile), axis=-1)) + np.sum(abs(section)) <= .15
    tile_bounded &= np.max(abs(tile[..., 1])) < .02*scale
    if enough and len(np.unique(audit_id)) >= 3 and len(audit) >= 40:
        best = 0
        for i, feasible in ((1, sec_bounded), (2, tile_bounded and n_tiles > 0 and sec_bounded)):
            before = np.array(reports[best])
            after = np.array(reports[i])
            if feasible and after[0] <= 1.02*before[0] and after[1] <= before[1] - max(.20, .02*before[1]):
                best = i
        model.model = methods[best]
    row = (acq.id, model.model, len(keys), int(len(audit)), len(np.unique(audit_id)), n_tiles,
           total_tiles, *np.asarray(reports).ravel())
    return model, row


def fit_calibrations(acquisitions, events, isolation_ppm, tile_size, output):
    high = [selection(e, a, isolation_ppm) for a, e in zip(acquisitions, events)]
    masses, support = anchor_peaks(high, acquisitions)
    hold = np.arange(len(masses)) % 4 == 2
    write_table(output/"anchor_reference.tsv", ("mz","section_support","reserved_for_model_audit"),
                zip(masses, support, hold))
    models, rows = [], []
    directory = output/"calibration"
    directory.mkdir()
    for acq, (data, discovery) in zip(acquisitions, high):
        model, row = calibrate_section(acq, data, discovery, masses, hold, tile_size)
        models.append(model)
        rows.append(row)
        np.savez_compressed(directory/f"{acq.id}.npz", model=model.model, mass_center=model.center,
                            mass_scale=model.scale, mass_bounds=model.bounds, section=model.section,
                            tile=model.tile, tile_yx_by_pixel=model.tile_yx, x=acq.x, y=acq.y)
    write_table(output/"anchor_calibration_qc.tsv",
                ("acquisition","model","training_anchors","held_out_events","held_out_anchors","tiles_fitted",
                 "tiles_total","raw_median_ppm","raw_p90_ppm","section_median_ppm","section_p90_ppm",
                 "section_tile_median_ppm","section_tile_p90_ppm"), rows)
    return models, rows, masses
