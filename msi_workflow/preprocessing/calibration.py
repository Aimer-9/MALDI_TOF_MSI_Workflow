"""Relative mass-axis correction with held-out landmarks."""


import numpy as np
from scipy.signal import find_peaks
from scipy.stats import theilslopes

from .spectra import robust_noise


def match_landmarks(acquisitions, spectra, mz, half, mass_axes):
    strengths, residuals = [], []
    for a in acquisitions:
        profile = spectra[a.id][0]
        noise = robust_noise(profile)
        candidates, props = find_peaks(profile, prominence=2 * noise)
        candidate_mz = mass_axes[a.id][candidates]
        if not len(candidate_mz):
            strengths.append(np.zeros(len(mz)))
            residuals.append(np.full(len(mz), np.nan))
            continue
        right = np.clip(np.searchsorted(candidate_mz, mz), 0, len(candidates) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(abs(candidate_mz[left] - mz) <= abs(candidate_mz[right] - mz), left, right)
        delta = candidate_mz[nearest] - mz
        matched = abs(delta) <= half
        strengths.append(np.where(matched, props["prominences"][nearest] / noise, 0))
        residuals.append(np.where(matched, 1e6 * delta / mz, np.nan))
    return np.array(strengths), np.array(residuals)


def align_mass_axes(acquisitions,spectra,mz,width,mass_axes,strength,residual,train_idx,*,require_rmse=False):
    """Propose a small shift using one landmark set and audit a second set."""
    stable = (strength[train_idx] >= 8).mean(0) >= .875
    separated = np.minimum(np.r_[np.inf, np.diff(mz)], np.r_[np.diff(mz), np.inf]) >= .12
    fixed = np.flatnonzero(stable & separated)
    fit, audit = fixed[::2], fixed[1::2]
    adjusted = dict(mass_axes)
    records = []
    for i, acq in enumerate(acquisitions):
        axis = mass_axes[acq.id]
        model = "none"
        intercept = slope = 0.
        candidate_audit = audit[np.isfinite(residual[i, audit])]
        fit_indices = fit[np.isfinite(residual[i, fit])]
        before=after=pre_rmse=post_rmse=np.nan
        candidate = "none"
        if min(len(candidate_audit), len(fit_indices)) >= 20:
            target = mz[fit_indices]
            observed = target * (1 + 1e-6 * residual[i, fit_indices])
            shift = observed - target
            center = float(np.median(observed))
            constant = float(np.median(shift))
            affine = theilslopes(shift, observed-center)
            constant_loss = np.percentile(abs(shift-constant), 90)
            affine_loss = np.percentile(abs(shift-affine.intercept-affine.slope*(observed-center)), 90)
            intercept, slope = constant, 0.
            candidate = "offset"
            if affine_loss < .85 * constant_loss:
                intercept, slope = float(affine.intercept), float(affine.slope)
                candidate = "affine"
            delta = intercept + slope * (axis-center)
            # Keep a corrected grid inside the declared acquisition limits.
            # Taper the offset only close to the ends of the sampled axis.
            def offset(values):
                change=intercept+slope*(values-center)
                if require_rmse:
                    width=max(.25,2*np.max(abs(delta)))
                    edge=np.minimum(values-axis[0],axis[-1]-values)
                    change*=np.clip(edge/width,0,1)
                return change

            trial=axis-offset(axis)
            # Validate the error on the identical held-out landmarks, in Da.
            expected = mz[candidate_audit]
            seen = expected * (1 + 1e-6 * residual[i, candidate_audit])
            before = float(np.percentile(abs(seen-expected), 95))
            error=seen-expected-offset(seen)
            after=float(np.percentile(abs(error),95))
            pre_rmse=float(np.sqrt(np.mean(((seen-expected)*1e6/expected)**2)))
            post_rmse=float(np.sqrt(np.mean((error*1e6/expected)**2)))
            if (np.max(abs(delta)) <= .12 and np.all(np.diff(trial) > 0)
                    and (not require_rmse or (trial[0]>=axis[0] and trial[-1]<=axis[-1]))
                    and after <= .90 * before and before-after>=.003
                    and (not require_rmse or post_rmse<pre_rmse)):
                adjusted[acq.id] = trial
                model = candidate
        row=(acq.id,model,candidate,len(fit_indices),len(candidate_audit),before,after,intercept,slope)
        records.append((*row,pre_rmse,post_rmse) if require_rmse else row)
    corrected_strength, corrected_residual = match_landmarks(acquisitions,spectra,mz,width,adjusted)
    return adjusted, corrected_strength, corrected_residual, records
