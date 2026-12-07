"""Register the MSI sections using metabolite domains and validate on separate ions."""
from dataclasses import dataclass
import argparse

from msi_workflow.cli import path_arguments, resolve_paths, audit_file, qc_pass, apparent_shortlist, read_normalization
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

from msi_workflow.spatial.atlas.nonrigid_atlas import ANGLES, ROTATIONS, apply_affine, area_change, dice, extract_outline, fit_affine, radial_points
from msi_workflow.spatial.atlas.paxinos_coronal import coordinates
from msi_workflow.spatial.domains import SEED, embed, load_slices, slug, spatial_neighbours
from msi_workflow.spatial.photo import read_photo, transfer_points
from msi_workflow.spatial.region_optical import raster_to_image
from msi_workflow.spatial.spatial_regions import COLORS
from msi_workflow.tables import match_key, read_table as table, write_table


@dataclass
class Grid:
    sample: object
    origin: np.ndarray
    local: np.ndarray
    mask: np.ndarray
    outline: object
    anchors: np.ndarray


def make_grid(sample):
    pixels = np.c_[sample.x, sample.y]
    origin = pixels.min(axis=0)
    local = pixels - origin + 3
    w, h = local.max(axis=0) + 4
    mask = np.zeros((h, w), dtype=bool)
    mask[local[:, 1], local[:, 0]] = True
    shape = binary_fill_holes(mask)
    outline = extract_outline(shape)
    anchors = np.array([radial_points(outline, ANGLES + np.deg2rad(a)) for a in ROTATIONS])
    return Grid(sample, origin, local, mask, outline, anchors)


def dense(grid, values, sigma):
    shape = (*grid.mask.shape, values.shape[1])
    result = np.zeros(shape, dtype=np.float32)
    result[grid.local[:, 1], grid.local[:, 0]] = values
    blurred = gaussian_filter(result, sigma=(sigma, sigma, 0))
    support = gaussian_filter(grid.mask.astype(np.float32), sigma)
    return blurred / np.maximum(support[..., None], .025)


def bilinear(image, points, derivatives=False):
    x, y = np.moveaxis(points, -1, 0)
    ix = np.clip(np.floor(x).astype(int), 0, image.shape[1] - 2)
    iy = np.clip(np.floor(y).astype(int), 0, image.shape[0] - 2)
    dx = np.clip(x - ix, 0, 1)[..., None]
    dy = np.clip(y - iy, 0, 1)[..., None]
    a, b, c, d = (image[iy, ix], image[iy, ix + 1], image[iy + 1, ix], image[iy + 1, ix + 1])
    top, bottom = a + dx * (b - a), c + dx * (d - c)
    result = top + dy * (bottom - top)
    if derivatives:
        return result, (1 - dy) * (b - a) + dy * (d - c), bottom - top
    return result


def mask_at(grid, q):
    return bilinear(grid.mask[..., None].astype(np.float32), q)[..., 0]


def establish_frame(grids):
    search = np.ones(len(ANGLES), dtype=bool)
    alternatives = []
    for ref in grids:
        xy = coordinates(ref.mask.shape)
        maps, scores = [], []
        for moving in grids:
            fit, _, _ = fit_affine(ref.anchors[len(ROTATIONS) // 2], moving.anchors,
                                  search, moving.outline.tree)
            absolute = apply_affine(xy, fit)
            maps.append(fit)
            scores.append(dice(ref.mask, mask_at(moving, absolute) > .5))
        alternatives.append((float(np.median(scores)), ref, maps))
    return max(alternatives, key=lambda x: x[0])


def leave_one_out(images, support, i):
    others = np.arange(len(images)) != i
    mask = support[others]
    count = mask.sum(axis=0)
    weighted = (images[others] * mask[..., None]).sum(axis=0)
    return weighted / np.maximum(count[..., None], 1), count


def assignment_features(run, atlas, contrasts, norm_summary=None):
    analysis=read_normalization(run/"summary.json",norm_summary)
    features = [r for r in table(run / "features.tsv") if r["selected"] == "True"]
    quality = {match_key(r["reference_mz"]): qc_pass(r) for r in table(audit_file(atlas))}
    shortlist = {match_key(r["mz"]) for r in table(contrasts) if apparent_shortlist(r)}
    masses = np.array([float(r["mz"]) for r in features])
    eligible = np.array([quality[match_key(m)] and match_key(m) not in shortlist for m in masses])
    slices = load_slices(run, features, analysis)
    coverage = (np.array([s.detected.mean(axis=0) for s in slices]) >= .20).sum(axis=0)
    bins = np.floor(masses / 4).astype(int)
    rng = np.random.default_rng(SEED)
    unique = rng.permutation(np.unique(bins[eligible]))
    first, second = np.split(unique, [round(.15 * len(unique))])  # tuning and remaining blocks
    final, _ = np.split(second, [round(.15 * len(unique))])
    tuning = eligible & np.isin(bins, first) & (coverage >= 8)
    test = eligible & np.isin(bins, final) & (coverage >= 8)
    fit = eligible & ~np.isin(bins, np.r_[first, final])
    if min(tuning.sum(), test.sum()) < 20:
        raise ValueError("Too few robust ions in the independent panels")
    scale = 1e6 if analysis["selected_normalization"] == "tic" else 1.
    train = [i for i, sample in enumerate(slices) if sample.split == "training"]
    latent, used, _, training = embed(slices, train, fit, scale)
    combined = [.5 * (x + spatial_neighbours(s, x)) for s, x in zip(slices, latent)]
    return slices, combined, training, scale, masses, used, tuning, test


def cluster_domains(grids, combined, training, k):
    train = np.concatenate([combined[i][indices] for i, indices in training.items()])
    models = [MiniBatchKMeans(n_clusters=k, batch_size=2048, n_init=5, random_state=s).fit(train)
              for s in (SEED, SEED + 1)]
    labels = [models[0].predict(x) for x in combined]
    order = np.argsort(-np.bincount(np.concatenate([labels[i][j] for i, j in training.items()]),
                                   minlength=k))
    labels = [np.argsort(order)[lb] for lb in labels]
    stability = [adjusted_rand_score(a, models[1].predict(x)) for a, x in zip(labels, combined)]
    densities = [dense(g, np.eye(k)[lb], 1.35) for g, lb in zip(grids, labels)]
    return densities, labels, stability


def cubic_basis(xy, scale, mask):
    nodes = np.arange(-scale, max(mask.shape) + 2 * scale, scale)
    def cardinal(axis, positions):
        d = abs(axis[..., None] - positions) / scale
        return np.where(d < 1, (4 - 6*d*d + 3*d**3) / 6,
                        np.where(d < 2, (2-d)**3 / 6, 0))
    bx = cardinal(xy[..., 0], nodes[nodes <= mask.shape[1] + scale])
    by = cardinal(xy[..., 1], nodes[nodes <= mask.shape[0] + scale])
    basis = (bx[..., None, :] * by[..., :, None]).reshape(*mask.shape, -1)
    taper = np.minimum(distance_transform_edt(mask) / 6, 1)
    active = basis[mask].max(axis=0) > .035
    return basis[..., active] * taper[..., None]


def optimize_field(grid, image, target, fit, base, basis, points, penalty, limit):
    design = basis[points]
    start = base[points]
    expected = target[points]
    moving = np.concatenate((image, grid.mask[..., None]), axis=-1)
    matrix = fit[:2]
    m = len(expected)
    weights = np.r_[np.ones(expected.shape[-1]) / expected.shape[-1], .22]
    expected = np.concatenate((expected, np.ones((m, 1))), axis=1)

    def objective(beta):
        coefs = beta.reshape(-1, 2)
        pos = start + (design @ coefs) @ matrix
        observed, gx, gy = bilinear(moving, pos, derivatives=True)
        difference = observed - expected
        residual = difference * weights
        cost = np.sum(residual * difference) / m + penalty * np.sum(beta**2) / beta.size
        grad = np.c_[np.sum(gx * residual, axis=1), np.sum(gy * residual, axis=1)] @ matrix.T
        grad = (2 * (design.T @ grad / m)).ravel() + 2 * penalty * beta / beta.size
        return cost, grad

    initial = np.zeros(design.shape[1] * 2)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(-limit, limit)] * len(initial), options={"maxiter": 75, "ftol": 1e-9})
    return base + (basis @ result.x.reshape(-1, 2)) @ matrix


def ion_images(grids, selected, scale):
    images = []
    for g in grids:
        signal = np.log1p(g.sample.signal[:, selected] * scale)
        lo, hi = np.percentile(signal, [2, 98], axis=0)
        clipped = np.clip(signal, lo, hi)
        normalized = (clipped - clipped.mean(axis=0)) / np.maximum(clipped.std(axis=0), .1)
        images.append(dense(g, normalized, .85))
    return images


def correlations(predicted, expected, support):
    p, e = predicted[support], expected[support]
    p, e = p - p.mean(axis=0), e - e.mean(axis=0)
    denominator = np.sqrt((p*p).sum(axis=0) * (e*e).sum(axis=0))
    return np.divide((p*e).sum(axis=0), denominator, out=np.zeros_like(denominator),
                     where=denominator > 1e-8)


def domain_loss(image, expected, field, points):
    return float(np.mean((bilinear(image, field[points]) - expected[points]) ** 2))


def information_agreement(predicted,expected,support):
    """Normalized mutual information on fixed-support intensity quantiles."""
    from sklearn.metrics import normalized_mutual_info_score

    def bins(values):
        edges=np.unique(np.quantile(values,np.linspace(0,1,17)))[1:-1]
        return np.searchsorted(edges,values)
    scores=[]
    for a,b in zip(predicted[support].T,expected[support].T):
        if np.ptp(a)>0 and np.ptp(b)>0:
            scores.append(normalized_mutual_info_score(bins(a),bins(b)))
        else:
            scores.append(0.)
    return np.array(scores)


def acceptable(grid, ref, field, linear, delta_from, baseline_dice):
    low, high = area_change(field, linear, ref.mask)
    distance = np.linalg.norm(field[ref.mask] - delta_from[ref.mask], axis=1)
    shift = float(distance.max())
    overlap = dice(ref.mask, mask_at(grid, field) > .5)
    px_y,px_x=np.gradient(field[...,0])
    py_y,py_x=np.gradient(field[...,1])
    determinant=(px_x*py_y-px_y*py_x)[ref.mask]
    good=(low>=.55 and high<=1.85 and shift<=5 and overlap>=max(.85,baseline_dice-.013)
          and np.min(determinant)>.20 and np.max(determinant)<5.)
    return good, low, high, shift, overlap


def evaluate(grids, ref, fits, domain_sets, ions, split):
    xy = coordinates(ref.mask.shape)
    base = [apply_affine(xy, fit) for fit in fits]
    support = np.array([mask_at(g, b) > .96 for g, b in zip(grids, base)])
    inward = distance_transform_edt(ref.mask)
    affine_basis = np.dstack([np.ones(ref.mask.shape), (xy - ref.outline.center) / 25])
    spline_bases={step:cubic_basis(xy,step,ref.mask) for step in (12,16,20)}
    affine_ions = np.array([bilinear(img, b) for img, b in zip(ions, base)])
    affine_domains = {k: np.array([bilinear(img, b) for img, b in zip(domain_sets[k], base)])
                      for k in domain_sets}
    results = []
    for i, (grid, fit, initial) in enumerate(zip(grids, fits, base)):
        expected, count = leave_one_out(affine_ions, support, i)
        evaluation_area = (count >= 5) & (inward >= 3) & support[i]
        fitting_area = evaluation_area & ((xy[..., 0] + xy[..., 1]) % 2 == 0)
        baseline_dice = dice(ref.mask, mask_at(grid, initial) > .5)
        candidates = {"outline_affine": (initial, True, 1., 1., 0., baseline_dice, None)}
        domain_expected = {}
        for k, images in domain_sets.items():
            target, _ = leave_one_out(affine_domains[k], support, i)
            domain_expected[k] = target
            img = images[i]
            linear = optimize_field(grid, img, target, fit, initial, affine_basis, fitting_area, .0030, 2.25)
            qc = acceptable(grid, ref, linear, fit, initial, baseline_dice)
            name = f"{k}_domain_affine"
            l_loss = domain_loss(img, target, linear, fitting_area)
            candidates[name] = (linear, *qc, l_loss)
            if not qc[0]:
                linear = initial
                l_loss = domain_loss(img, target, initial, fitting_area)
            for step,penalty in ((12,.004),(16,.002),(20,.001)):
                nonlinear=optimize_field(grid,img,target,fit,linear,spline_bases[step],fitting_area,penalty,4.25)
                quality=acceptable(grid,ref,nonlinear,fit,linear,baseline_dice)
                n_loss=domain_loss(img,target,nonlinear,fitting_area)
                passed=quality[0] and n_loss<.97*l_loss
                candidates[f"{k}_{step}_domain_spline"]=(nonlinear,passed,*quality[1:],n_loss)

        common = evaluation_area.copy()
        for key, (field, passed, *_) in candidates.items():
            if passed:
                common &= mask_at(grid, field) > .96
        if common.sum() < .88 * evaluation_area.sum():
            raise ValueError(f"{grid.sample.id}: candidate fits share too little evaluation tissue")
        metrics = {}
        for name, (field, passed, *_) in candidates.items():
            valid = common & (mask_at(grid, field) > .96)
            if valid.sum() >= .98 * common.sum():
                metrics[name] = correlations(bilinear(ions[i], field), expected, valid)
        tuning = {key: float(np.median(v[:split])) for key, v in metrics.items()}
        affines = [k for k in candidates if k.endswith("affine") and candidates[k][1]]
        best_affine = max(affines, key=tuning.__getitem__)
        if tuning[best_affine] < tuning["outline_affine"] + .01:
            best_affine = "outline_affine"
        deformable = [k for k in candidates if k.endswith("spline") and candidates[k][1]
                      and tuning[k] >= tuning[best_affine] + .015]
        chosen = max(deformable, key=tuning.__getitem__) if deformable else best_affine
        three=[k for k in deformable if k.startswith("3_")]
        if three and tuning[chosen]-max(tuning[k] for k in three)<.01:
            chosen=max(three,key=tuning.__getitem__)
        baseline_nmi=information_agreement(bilinear(ions[i],candidates[best_affine][0])[...,split:],
                                           expected[...,split:],common)
        scores=np.median(metrics[chosen][split:]-metrics[best_affine][split:])
        selected_nmi=baseline_nmi
        if chosen.endswith("spline"):
            selected_nmi=information_agreement(bilinear(ions[i],candidates[chosen][0])[...,split:],
                                               expected[...,split:],common)
            if scores<=0 or np.median(selected_nmi-baseline_nmi)<=0:
                chosen=best_affine
                selected_nmi=baseline_nmi
                scores=0.
        results.append((candidates,metrics,best_affine,chosen,expected,common,domain_expected,
                        baseline_nmi,selected_nmi))
        print(f"{slug(grid.sample.id)}: {chosen}; independent ion Δr {scores:+.3f}", flush=True)
    return results


def labels_on_photo(raw, registration, grids, labels, ref, results):
    photo, mapping = read_photo(raw, registration)
    fit = np.array(mapping["affine_matrix_centered"])
    center = np.array(mapping["affine_source_center"])
    points, projection = [], []
    cmap = np.array(COLORS)
    for grid, result in zip(grids, results):
        filename, xy, _area, *_ = raster_to_image(grid.sample, raw)
        if filename != mapping["acquisition_photo"]:
            raise ValueError(f"{grid.sample.id}: unexpected acquisition photograph")
        points.append(transfer_points(xy, mapping["source_scale"], tuple(mapping["source_preview_shape"]),
                                      photo.shape[:2], fit, center))
        candidates, _, _, chosen, _, common, expected, *_ = result
        target_labels = expected[3]
        target_mask = common & (target_labels.max(axis=-1) >= .53)
        source_field = candidates[chosen][0][target_mask]
        nearest, indices = cKDTree(source_field).query(grid.local)
        votes = target_labels.argmax(axis=-1)[target_mask][indices]
        projection.append((votes, nearest <= .85))
    fig, axs = plt.subplots(2, 1, figsize=(15.5, 10), layout="constrained")
    for ax, heading in zip(axs, ("Measured metabolic domains in each section",
                                 "Consensus metabolic domains projected into each section")):
        ax.imshow(photo)
        ax.set_axis_off()
        ax.set_title(heading)
    for i, (grid, xy) in enumerate(zip(grids, points)):
        votes, keep = projection[i]
        axs[0].scatter(*xy.T, c=cmap[labels[i]], s=1.75, alpha=.72, lw=0, rasterized=True)
        axs[1].scatter(*xy[keep].T, c=cmap[votes[keep]], s=1.75, alpha=.72, lw=0, rasterized=True)
        for ax in axs:
            ax.text(xy[:,0].mean(), xy[:,1].min()-13, slug(grid.sample.id), color="white", ha="center",
                    va="bottom", fontsize=8,
                    bbox=dict(facecolor="#171821", edgecolor="none", alpha=.75, pad=2))
    fig.suptitle("1_0000.jpg · three-domain MSI registration")
    return fig


def aligned_maps(grids, ref, domains, runs):
    cmap = ListedColormap(COLORS[:3])
    cm_disp = plt.get_cmap("magma")
    fig, axs = plt.subplots(4, len(grids), figsize=(17.5, 7.0), layout="constrained")
    for i, (g, img, result) in enumerate(zip(grids, domains, runs)):
        candidates, _, best_affine, chosen, _, _, targets, *_ = result
        axs[0,i].set_title(slug(g.sample.id), fontsize=9)
        for row, field in enumerate((candidates[best_affine][0], candidates[chosen][0])):
            hits = ref.mask & (mask_at(g, field) > .5)
            native = bilinear(img, field).argmax(axis=-1)
            axs[row,i].imshow(np.ma.masked_where(~hits, native), cmap=cmap, vmin=0, vmax=2,
                              interpolation="nearest")
        expected = targets[3]
        axs[2,i].imshow(np.ma.masked_where((expected.sum(axis=-1) < .9) | ~ref.mask,
                                         expected.argmax(axis=-1)),
                        cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        offset = 100 * np.linalg.norm(candidates[chosen][0] - candidates[best_affine][0], axis=-1)
        heat = axs[3,i].imshow(np.ma.masked_where(~ref.mask, offset), cmap=cm_disp, vmin=0, vmax=500)
    for row, axes in zip(("Affine", "Selected", "Template", "Displacement"), axs):
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0].set_ylabel(row, fontsize=8)
    fig.colorbar(heat, ax=axs[3,:], location="bottom", shrink=.35, pad=.015,
                 label="Selected relative to affine (µm)")
    fig.suptitle("Measured metabolic regions on the common MSI grid")
    return fig


def validation_plot(grids, runs, split):
    fig, ax = plt.subplots(figsize=(9.2, 4.1), layout="constrained")
    x = np.arange(len(runs))
    for label, color, marker, index in (
        ("Contour affine", "#595959", "s", None),
        ("Best affine", "#5581bb", "o", 2),
        ("Selected", "#ad5c26", "D", 3),
    ):
        scores = []
        for run in runs:
            key = "outline_affine" if index is None else run[index]
            scores.append(np.median(run[1][key][split:]))
        ax.plot(x, scores, color=color, marker=marker, label=label, lw=1)
    ax.set_xticks(x, [slug(g.sample.id) for g in grids], rotation=35, ha="right")
    ax.set_ylabel("Median spatial correlation")
    ax.set_title("Independent ion maps compared with the other nine sections")
    ax.legend(frameon=False)
    return fig


def physical_warp(grid,ref,field,support,pitch):
    template=(coordinates(ref.mask.shape)+ref.origin-3)*pitch
    native=(field+grid.origin-3)*pitch
    delta=native-template
    delta[~support]=np.nan
    interpolator=LinearNDInterpolator(native[support],template[support])
    native_grid=(coordinates(grid.mask.shape)+grid.origin-3)*pitch
    forward=interpolator(native_grid)
    forward[~grid.mask]=np.nan
    direct=forward-native_grid
    dx_dy,dx_dx=np.gradient(native[...,0],pitch,pitch)
    dy_dy,dy_dx=np.gradient(native[...,1],pitch,pitch)
    jacobian=(dx_dx*dy_dy-dx_dy*dy_dx)
    jacobian[~support]=np.nan
    points=grid.local.astype(int)
    xy=(points+grid.origin-3)*pitch
    warped=forward[points[:,1],points[:,0]]
    return dict(dx=direct[...,0].astype("f4"),dy=direct[...,1].astype("f4"),
                inv_dx=delta[...,0].astype("f4"),inv_dy=delta[...,1].astype("f4"),
                jacobian_det=jacobian.astype("f4"),origin_x=float(native_grid[0,0,0]),
                origin_y=float(native_grid[0,0,1]),grid_spacing_um=float(pitch),
                native_x=xy[:,0].astype("f4"),native_y=xy[:,1].astype("f4"),
                warped_x=warped[:,0].astype("f4"),warped_y=warped[:,1].astype("f4"))


def save_outputs(args, grids, ref, results, label_sets, densities, mass, fit_mz, tune_mz, test_mz, stability):
    args.out.mkdir(parents=True, exist_ok=False)
    fields = args.out / "warp_fields"
    fields.mkdir()
    split = int(tune_mz.sum())
    independent = mass[test_mz]
    candidate_rows, sample_rows, ion_rows = [], [], []
    pitches={r["acquisition_id"]:(float(r["raster_x_um"]),float(r["raster_y_um"]))
             for r in table(args.run/"manifest.tsv")}
    steps=set(pitches.values())
    if len(steps)!=1 or any(x!=y for x,y in steps):
        raise ValueError("Section registration expects a common square raster pitch")
    pitch=next(iter(steps))[0]
    for grid, run in zip(grids, results):
        candidates,metrics,best_affine,chosen,_,support,_,affine_nmi,selected_nmi=run
        sample = slug(grid.sample.id)
        for name, (field, passed, lo, hi, shift, overlap, loss) in candidates.items():
            scores = metrics.get(name, np.full(split + len(independent), np.nan))
            candidate_rows.append((sample, name, passed, lo, hi, shift*pitch, overlap, loss,
                                   np.median(scores[:split]), np.median(scores[split:]), name == chosen))
        initial = metrics["outline_affine"][split:]
        baseline = metrics[best_affine][split:]
        final = metrics[chosen][split:]
        sample_rows.append((sample, best_affine, chosen, int(support.sum()), np.median(initial),
                            np.median(baseline), np.median(final), np.median(final-baseline),
                            np.median(final-initial)))
        ion_rows.extend((sample,mz,a,b,c,int(support.sum()),c-b,n,m)
                        for mz,a,b,c,n,m in zip(independent,initial,baseline,final,affine_nmi,selected_nmi))
        np.savez_compressed(fields / f"{sample}.npz", native_xy_outline_affine=candidates["outline_affine"][0],
                            native_xy_best_affine=candidates[best_affine][0], native_xy_selected=candidates[chosen][0],
                            native_xy_origin=grid.origin-3, template_xy_origin=ref.origin-3,
                            template_id=ref.sample.id, template_mask=ref.mask, reliable_support=support,
                            selected_method=chosen, outline_affine_method="contour", affine_method=best_affine,
                            **physical_warp(grid,ref,candidates[chosen][0],support,pitch))
    write_table(args.out/"sample_metrics.tsv", ("sample", "best_affine", "selected", "common_pixels",
               "independent_median_r_outline", "independent_median_r_affine", "independent_median_r_selected",
               "median_ionwise_delta_vs_affine", "median_ionwise_delta_vs_outline"), sample_rows)
    write_table(args.out/"candidate_metrics.tsv", ("sample", "method", "geometry_and_fit_passed",
               "min_jacobian_relative_to_outline", "max_jacobian_relative_to_outline", "max_displacement_um",
               "outline_dice", "domain_loss", "tuning_median_r", "independent_median_r", "selected"), candidate_rows)
    write_table(args.out/"independent_ion_metrics.tsv", ("sample", "mz", "outline_affine_r", "best_affine_r",
               "selected_r","common_support_pixels","delta_r_vs_affine","affine_nmi","selected_nmi"),ion_rows)
    write_table(args.out/"feature_partition.tsv", ("mz", "used_for_clustering", "warp_selection", "independent_test"),
                zip(mass, fit_mz, tune_mz, test_mz))
    write_table(args.out/"clustering_stability.tsv", ("sample", "three_domains_ari", "five_domains_ari"),
               ((slug(g.sample.id), a, b) for g, a, b in zip(grids, stability[3], stability[5])))
    with PdfPages(args.out/"metabolic_registration.pdf") as pdf:
        fig = labels_on_photo(args.raw, args.registration, grids, label_sets[3], ref, results)
        fig.savefig(args.out/"metabolic_domains_on_bright_slide.jpg", dpi=145, pil_kwargs={"quality": 90})
        pdf.savefig(fig)
        plt.close(fig)
        fig = aligned_maps(grids, ref, densities[3], results)
        fig.savefig(args.out/"aligned_metabolic_domains.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)
        fig = validation_plot(grids, results, split)
        fig.savefig(args.out/"independent_ion_validation.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)
    payload = {
        "reference_section": slug(ref.sample.id),
        "samples": len(grids),
        "clustering_ions": int(fit_mz.sum()),
        "tuning_ions": split,
        "independent_test_ions": int(test_mz.sum()),
        "spline_selected": sum(r[2].endswith("spline") for r in sample_rows),
        "median_sample_r_outline_affine": float(np.median([r[4] for r in sample_rows])),
        "median_sample_r_best_affine": float(np.median([r[5] for r in sample_rows])),
        "median_sample_r_selected": float(np.median([r[6] for r in sample_rows])),
        "median_seed_ari_3_domains": float(np.median(stability[3])),
        "median_seed_ari_5_domains": float(np.median(stability[5])),
    }
    (args.out/"summary.json").write_text(json.dumps(payload, indent=2)+"\n")
    print(json.dumps(payload, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={'run': '--run', 'atlas': '--audit', 'contrasts': '--shortlist', 'raw': '--raw', 'registration': '--registration', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--norm-summary",type=Path)
    args = resolve_paths(parser,parser.parse_args(argv),fields)
    samples, combined, training, scale, mass, fit_mz, tune_mz, test_mz = assignment_features(
        args.run,args.atlas,args.contrasts,args.norm_summary)
    grids = [make_grid(sample) for sample in samples]
    _, ref, transforms = establish_frame(grids)
    densities, labels, stability = {}, {}, {}
    for k in (3,5):
        densities[k], labels[k], stability[k] = cluster_domains(grids, combined, training, k)
    print(f"Prepared joint segmentations and separate tuning ({tune_mz.sum()}) "
          f"and validation ({test_mz.sum()}) ion panels", flush=True)
    selected = np.r_[np.flatnonzero(tune_mz), np.flatnonzero(test_mz)]
    ions = ion_images(grids, selected, scale)
    results = evaluate(grids, ref, transforms, densities, ions, int(tune_mz.sum()))
    save_outputs(args, grids, ref, results, labels, densities, mass, fit_mz, tune_mz, test_mz, stability)


if __name__ == "__main__":
    main()
