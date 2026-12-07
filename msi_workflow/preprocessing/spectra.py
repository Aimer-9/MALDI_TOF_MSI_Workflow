"""Scan profile spectra and quantify peaks."""


import numpy as np
from scipy.signal import find_peaks, peak_widths

SNR_LEVELS = (3, 5, 8)


def scan_profiles(acquisition, roi):
    count = len(acquisition.x)
    tic, median, fraction_zero = (np.zeros(count) for _ in range(3))
    total = np.zeros(acquisition.bins)
    for block, spectra in acquisition.blocks():
        if not np.isfinite(spectra).all():
            raise ValueError(f"{acquisition.id}: nonfinite intensity")
        np.maximum(spectra, 0, out=spectra)
        tic[block] = spectra.sum(axis=1, dtype=np.float64)
        median[block] = np.median(spectra, axis=1)
        fraction_zero[block] = np.mean(spectra == 0, axis=1)
        include = (tic[block] > 0) & (roi[block] != "")
        total += spectra[include].sum(axis=0, dtype=np.float64)
    if not total.sum() > 0:
        raise ValueError(f"{acquisition.id}: empty target ROI")
    return total / total.sum(), tic, median, fraction_zero


def robust_noise(spectrum):
    differences = np.diff(spectrum)
    return max(
        np.median(np.abs(differences - np.median(differences))) * 1.4826 / np.sqrt(2),
        np.finfo(float).eps,
    )


def make_features(acquisitions, spectra, training, max_features):
    lower = max(a.mass[0] for a in acquisitions)
    upper = min(a.mass[-1] for a in acquisitions)
    step = max(a.mass[1] - a.mass[0] for a in acquisitions)
    if upper - lower < 20 * step:
        raise ValueError("Acquisitions do not have a common mass range")
    grid = np.arange(lower, upper, step)
    reference = np.mean(
        [np.interp(grid, a.mass, spectra[a.id][0]) for a in training], axis=0
    )
    peaks, properties = find_peaks(
        reference, prominence=min(SNR_LEVELS) * robust_noise(reference), distance=4
    )
    if not len(peaks):
        raise ValueError("No common peaks detected")
    widths = peak_widths(
        reference, peaks, prominence_data=(
            properties["prominences"], properties["left_bases"], properties["right_bases"]
        )
    )[0] * step
    peaks_mz = grid[peaks]
    prominence = properties["prominences"]
    # Use a group-blind ranking for the resource cap. Limit every integration
    # window using all detected neighbours, including peaks below that cap.
    chosen = np.sort(np.argsort(prominence)[-max_features:])
    mz = peaks_mz[chosen]
    half = np.clip(0.6 * widths[chosen], 1.2 * step, 8 * step)
    closest = np.minimum(np.r_[np.inf, np.diff(peaks_mz)], np.r_[np.diff(peaks_mz), np.inf])
    half = np.minimum(half, 0.45 * closest[chosen])
    return mz, half, prominence[chosen]


def quantify(acquisition, mz, half, mass):
    # Integrate only within each non-overlapping window, with flanking
    # bands for a local baseline and a separate per-pixel detection flag.
    lower = np.searchsorted(mass, mz - half)
    upper = np.searchsorted(mass, mz + half, side="right")
    if np.any(upper <= lower):
        raise ValueError(f"{acquisition.id}: integration window is narrower than the mass grid")
    width = upper - lower
    offsets = np.arange(width.max())
    peak_index = np.minimum(lower[:, None] + offsets, upper[:, None] - 1)
    valid_bins = offsets < width[:, None]
    steps = np.arange(1, 5)
    left = np.clip(lower[:, None] - steps, 0, len(mass)-1)
    right = np.clip(upper[:, None] + steps - 1, 0, len(mass)-1)
    # Exclude channels inside any quantified peak from baseline estimation.
    occupied = np.zeros(len(mass) + 1, dtype=np.int32)
    np.add.at(occupied, lower, 1)
    np.add.at(occupied, upper, -1)
    side = np.column_stack((left, right))
    retain = np.cumsum(occupied)[side] == 0
    valid_flanks = np.sum(retain, axis=1)
    count = len(acquisition.x)
    values = np.empty((count, len(mz)), np.float32)
    detected = np.empty((count, len(mz)), bool)
    for block, spectra in acquisition.blocks():
        np.maximum(spectra, 0, out=spectra)
        window = spectra[:, peak_index]
        flank = spectra[:, side]
        denom = np.maximum(valid_flanks, 1)
        baseline = np.sum(flank * retain, axis=2) / denom
        noise = np.sqrt(np.sum((flank-baseline[:,:,None])**2 * retain, axis=2) / denom)
        values[block] = np.sum(np.maximum(window - baseline[:,:,None], 0) * valid_bins, axis=2)
        detected[block] = (
            np.max(np.where(valid_bins, window, 0), axis=2) > baseline + 3 * noise
        ) & (valid_flanks >= 4)
    return values, detected, valid_flanks
