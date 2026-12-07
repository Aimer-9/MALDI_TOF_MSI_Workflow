"""Replicate-level contrasts and false discovery rate adjustment."""


import numpy as np
from scipy.stats import t as student_t


def bh(p):
    results = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    ordered = valid[np.argsort(p[valid])]
    rank = np.arange(1, len(ordered) + 1)
    results[ordered] = np.minimum(1, np.minimum.accumulate((p[ordered] * len(rank) / rank)[::-1])[::-1])
    return results


def log_transform(summaries):
    """Apply the feature-wise low-signal offset before taking log2."""
    floor = np.array([np.quantile(col[col > 0], .1) if np.any(col > 0) else 1.
                      for col in summaries.T])
    return np.log2(summaries + floor)


def contrasts(summaries, design, ids, infer):
    groups = sorted({design[aid][1] for aid in ids if design[aid][1]})
    if len(groups) != 2 or any(not design[aid][1] for aid in ids):
        return None
    # Equal weight to sections within a specimen, and one row per specimen.
    specimens = {}
    for aid in ids:
        specimen, condition, batch = design[aid]
        specimens.setdefault((specimen or aid, condition, batch), []).append(summaries[aid])
    keys = sorted(specimens)
    summary = np.stack([np.mean(specimens[key], axis=0) for key in keys])
    exposed = np.array([g == groups[1] for _, g, _ in keys], dtype=float)
    transformed = log_transform(summary)
    effect = transformed[exposed == 1].mean(0) - transformed[exposed == 0].mean(0)
    p = np.full(len(effect), np.nan)
    se = np.full(len(effect), np.nan)
    if infer:
        batches = sorted({b for _, _, b in keys})
        batch_cols = [np.array([b == batch for _, _, b in keys], float) for batch in batches[1:]]
        X = np.column_stack((np.ones(len(keys)), exposed, *batch_cols))
        if min(exposed.sum(), len(exposed) - exposed.sum()) < 3:
            raise ValueError("Inference requires at least 3 independent specimens per condition")
        if np.linalg.matrix_rank(X) < X.shape[1] or X.shape[0] - X.shape[1] < 3:
            raise ValueError("Condition and batch are confounded or leave too few residual degrees of freedom")
        inverse = np.linalg.pinv(X)
        coef = inverse @ transformed
        error = transformed - X @ coef
        hat = np.sum(X * inverse.T, axis=1)
        if np.any(hat >= 1 - 1e-9):
            raise ValueError("Design has high-leverage specimens (for example a singleton batch)")
        # Heteroskedasticity-consistent HC3 standard errors at specimen level.
        se = np.sqrt(np.sum((inverse[1, :, None] * error / (1-hat[:,None]))**2, axis=0))
        effect = coef[1]
        testable = se > 0
        p[testable] = 2 * student_t.sf(abs(effect[testable]/se[testable]), X.shape[0]-X.shape[1])
    return groups, effect, se, p, bh(p)
