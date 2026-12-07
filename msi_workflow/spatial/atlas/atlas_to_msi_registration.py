"""Fit the coronal atlas on the native metabolic raster and render in fixed slide coordinates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from msi_workflow.spatial.metabolic_registration import (
    acceptable, assignment_features, bilinear, cluster_domains, correlations, cubic_basis, dense,
    ion_images, make_grid, mask_at, optimize_field,
)
from msi_workflow.spatial.atlas.nonrigid_atlas import ANGLES, ROTATIONS, apply_affine, dice, fit_affine
from msi_workflow.spatial.atlas.paxinos_coronal import coordinates, options_for, read_plates
from msi_workflow.tables import read_table, write_table
from msi_workflow.spatial.spatial_regions import COLORS, slug
from msi_workflow.spatial.photo import fixed_photo_coordinates


def local_contrast(image, mask):
    planes = image if image.ndim == 3 else image[..., None]
    use = mask[..., None].astype(np.float32)
    broad = gaussian_filter(planes * use, (4, 4, 0))
    support = gaussian_filter(use, (4, 4, 0))
    residual = (planes - broad / np.maximum(support, .02)) * use
    spread = np.maximum(residual[mask].std(axis=0), 1e-5)
    return np.clip(residual / spread, -3, 3).astype(np.float32)


def intensity_edges(image):
    gy, gx = np.gradient(image, axis=(0, 1))
    return gaussian_filter(np.hypot(gx, gy), (1.1, 1.1, 0))


def make_atlas_edges(plate):
    xy = coordinates(plate.mask.shape) * plate.fine_step + plate.fine_origin
    smooth = gaussian_filter(plate.lines, sigma=plate.fine_step * .9)
    line_density = map_coordinates(smooth, (xy[..., 1], xy[..., 0]), order=1)
    interior = distance_transform_edt(plate.mask) >= 2
    return local_contrast(line_density, interior)


def outline_candidates(g, options):
    xy = coordinates(g.mask.shape)
    use = np.ones(len(ANGLES), dtype=bool)
    anchors = g.anchors[len(ROTATIONS)//2]
    scored = []
    for key, (plate, mask, outline, target) in options.items():
        scale = outline.scale / g.outline.scale
        if scale.min() < .63 or scale.max() > 1.60:
            continue
        try:
            affine, _, _ = fit_affine(anchors, target, use, outline.tree)
        except ValueError:
            continue
        field = apply_affine(xy, affine)
        candidate = SimpleNamespace(mask=mask)
        overlap = dice(g.mask, mask_at(candidate, field) > .5)
        distance = float(outline.tree.query(apply_affine(anchors, affine))[0].mean())
        score = distance + 8 * (1 - overlap) + .6 * np.linalg.norm(np.log(scale))
        scored.append((float(score), key, plate, candidate, affine, field, overlap))
    ranked = sorted(scored, key=lambda row: row[0])
    shortlist = ranked[:10]
    bands = {(int(np.floor(r[2].bregma)), r[1][1]) for r in shortlist}
    for row in ranked[10:]:
        band = int(np.floor(row[2].bregma)), row[1][1]
        if band not in bands and row[6] > .81:
            shortlist.append(row)
            bands.add(band)
    return shortlist


def common_support(native, candidate, fields):
    area = distance_transform_edt(native.mask) >= 4
    for field in fields:
        area &= mask_at(candidate, field) > .96
    if int(area.sum()) < max(700, .65 * int((distance_transform_edt(native.mask) >= 4).sum())):
        raise ValueError("Too little common atlas and MSI interior")
    return area


def edge_scores(atlas, field, images, support):
    predicted = bilinear(atlas, field)
    return correlations(predicted, images, support)


def fit_section(g, domain_map, tuning, held, options, cached_atlas, orientation):
    xy = coordinates(g.mask.shape)
    domain_edge = local_contrast(np.sqrt((intensity_edges(domain_map)**2).mean(axis=-1)), g.mask)
    affine_basis = np.dstack([np.ones(g.mask.shape), (xy - g.outline.center)/25])
    spline_basis = cubic_basis(xy, 16, g.mask)
    trials = []
    oriented_options = {key: opt for key, opt in options.items() if key[1] == orientation}
    for _, key, plate, candidate, affine, initial, dice0 in outline_candidates(g, oriented_options):
        if plate.figure not in cached_atlas:
            cached_atlas[plate.figure] = make_atlas_edges(plate)
        atlas = cached_atlas[plate.figure]
        if key[1] == "ventral_up":
            atlas = atlas[::-1]
        try:
            area = common_support(g, candidate, (initial,))
        except ValueError:
            continue
        fit_area = area & ((xy[...,0] + xy[...,1]) % 2 == 0)
        metabolite_affine = optimize_field(candidate, atlas, domain_edge, affine, initial, affine_basis,
                                          fit_area, .032, 1.5)
        qc = acceptable(candidate, g, metabolite_affine, affine, initial, dice0)
        if not qc[0]:
            metabolite_affine = initial
            qc = (True, 1., 1., 0., dice0)
        try:
            area = common_support(g, candidate, (initial, metabolite_affine))
        except ValueError:
            continue
        tune_r = float(np.median(edge_scores(atlas, metabolite_affine, tuning, area)))
        rating = tune_r + .30 * (qc[-1] - 1)
        trials.append((rating, key, plate, candidate, affine, initial, metabolite_affine, atlas, tune_r, qc))
    if not trials:
        raise ValueError(f"No physically plausible fit for {g.sample.id}")
    trials.sort(key=lambda row: row[0], reverse=True)
    _, key, plate, candidate, affine, initial, linear, atlas, _, linear_qc = trials[0]
    area = common_support(g, candidate, (initial, linear))
    fit_area = area & ((xy[...,0] + xy[...,1]) % 2 == 0)
    proposed = optimize_field(candidate, atlas, domain_edge, affine, linear, spline_basis, fit_area, .022, 4.)
    qc = acceptable(candidate, g, proposed, affine, linear, linear_qc[-1])
    try:
        fair = common_support(g, candidate, (initial, linear, proposed))
    except ValueError:
        fair = area
        qc = (False, *qc[1:])
    affine_domain = float(edge_scores(atlas, linear, domain_edge, fair)[0])
    nonlinear_domain = float(edge_scores(atlas, proposed, domain_edge, fair)[0])
    tune_before = float(np.median(edge_scores(atlas, linear, tuning, fair)))
    tune_after = float(np.median(edge_scores(atlas, proposed, tuning, fair)))
    selected_spline = bool(qc[0] and nonlinear_domain >= affine_domain + .025 and tune_after >= tune_before + .01)
    selected = proposed if selected_spline else linear
    reported_support = fair if qc[0] else area
    metrics = np.column_stack([edge_scores(atlas, field, held, reported_support)
                               for field in (initial, linear, proposed, selected)])
    return SimpleNamespace(plate=plate, orientation=key[1], initial=initial, linear=linear,
                           nonlinear=proposed, selected=selected, spline=selected_spline, qc=qc,
                           affine_domain=affine_domain, nonlinear_domain=nonlinear_domain,
                           tune_before=tune_before, tune_after=tune_after,
                           support=reported_support, scores=metrics, candidates=trials)


def render_overlay(g, xy, photo_shape, fit, field):
    design = np.c_[g.local, np.ones(len(g.local))]
    native_to_photo = np.linalg.lstsq(design, xy, rcond=None)[0]
    mismatch = np.max(np.linalg.norm(design @ native_to_photo - xy, axis=1))
    if mismatch > .05:
        raise ValueError(f"{g.sample.id}: points do not lie on the same optical raster")
    start = np.maximum(np.floor(xy.min(axis=0) - 13).astype(int), 0)
    stop = np.minimum(np.ceil(xy.max(axis=0) + 14).astype(int), np.array(photo_shape[1::-1]))
    shape = tuple((stop - start)[::-1])
    at_photo = coordinates(shape) + start
    at_native = (at_photo - native_to_photo[2]) @ np.linalg.inv(native_to_photo[:2])
    inside = mask_at(g, at_native) > .75
    mapped = bilinear(field, at_native)
    plate = fit.plate
    if fit.orientation == "ventral_up":
        mapped[..., 1] = plate.mask.shape[0] - 1 - mapped[..., 1]
    in_pdf = mapped*plate.fine_step + plate.fine_origin
    strength = map_coordinates(plate.lines, (in_pdf[...,1], in_pdf[...,0]), order=1)
    rgba = np.zeros((*shape, 4), dtype=np.float32)
    rgba[..., :3] = (1, .77, .23)
    rgba[..., 3] = np.minimum(strength*1.8, .91)*inside
    return rgba, start, stop


def draw_atlas(ax, overlay):
    rgba, start, stop = overlay
    ax.imshow(rgba, extent=(start[0]-.5, stop[0]-.5, stop[1]-.5, start[1]-.5),
              interpolation="none")


def overview(output, photo, points, grids, labels, overlays):
    fig, axes = plt.subplots(2, 1, figsize=(15.5, 10), layout="constrained")
    colors = np.asarray(COLORS)
    for ax in axes:
        ax.imshow(photo)
        ax.set_axis_off()
        ax.set_xlim(-.5, photo.shape[1]-.5)
        ax.set_ylim(photo.shape[0]-.5, -.5)
    titles = ("Measured metabolic domains at their original MSI coordinates",
              "Atlas boundaries mapped to the MSI grid")
    for ax, title in zip(axes, titles):
        ax.set_title(title)
    for g, xy, label, overlay in zip(grids, points, labels, overlays):
        axes[0].scatter(*xy.T, c=colors[label], s=1.7, lw=0, alpha=.74, rasterized=True)
        draw_atlas(axes[1], overlay)
        for ax in axes:
            ax.text(xy[:,0].mean(), xy[:,1].min()-13, slug(g.sample.id), color="white", ha="center",
                    va="bottom", fontsize=8,
                    bbox=dict(facecolor="#171821", edgecolor="none", alpha=.75, pad=2))
    fig.suptitle("1_0000.jpg · fixed bright-slide coordinates")
    fig.savefig(output / "atlas_on_fixed_bright_slide.jpg", dpi=140, pil_kwargs={"quality": 91})
    return fig


def report_pages(output, photo, points, grids, labels, results):
    selections = [render_overlay(g, p, photo.shape, r, r.selected) for g, p, r in zip(grids, points, results)]
    with PdfPages(output/"atlas_to_msi_report.pdf") as pdf:
        fig = overview(output, photo, points, grids, labels, selections)
        pdf.savefig(fig)
        plt.close(fig)
        for g, xy, label, r, warped in zip(grids, points, labels, results, selections):
            fig, axs = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
            _, start, stop = warped
            frame = photo[start[1]:stop[1], start[0]:stop[0]]
            image_extent = (start[0]-.5, stop[0]-.5, stop[1]-.5, start[1]-.5)
            for ax in axs:
                ax.imshow(frame, extent=image_extent)
                ax.set_axis_off()
            axs[0].scatter(*xy.T, c=np.asarray(COLORS)[label], s=3, lw=0, alpha=.75, rasterized=True)
            axs[0].set_title("Measured metabolic regions")
            axs[1].set_title("Atlas to MSI affine")
            axs[2].set_title("Atlas to MSI spline" if r.spline else "Selected atlas to MSI affine")
            draw_atlas(axs[1], render_overlay(g, xy, photo.shape, r, r.linear))
            draw_atlas(axs[2], warped)
            for ax in axs:
                ax.set_xlim(image_extent[:2])
                ax.set_ylim(image_extent[2:])
            # Candidate plate orientation is defined on the MSI raster. The
            # photo retains its acquisition orientation in every panel.
            fig.suptitle(f"{slug(g.sample.id)} · Figure {r.plate.figure} · bregma {r.plate.bregma:+.2f} mm")
            pdf.savefig(fig)
            plt.close(fig)


def write_results(out, grids, results, held_masses):
    fields = out/"warp_fields"
    fields.mkdir()
    metrics, candidates, ions = [], [], []
    for g, r in zip(grids, results):
        name = slug(g.sample.id)
        np.savez_compressed(fields/f"{name}.npz",
                            msi_xy_origin=g.origin-3, msi_tissue_mask=g.mask,
                            evaluation_support=r.support, atlas_xy_outline_affine=r.initial,
                            atlas_xy_metabolic_affine=r.linear,
                            atlas_xy_tested_spline=r.nonlinear, atlas_xy_selected=r.selected,
                            atlas_native_vertical_orientation=r.orientation,
                            atlas_grid_height=r.plate.mask.shape[0], plate_pdf_page=r.plate.page,
                            plate_figure=r.plate.figure, atlas_px_origin=r.plate.fine_origin,
                            atlas_px_per_100_um=r.plate.fine_step, spline_selected=r.spline)
        metrics.append((name, r.plate.figure, r.plate.page, r.plate.bregma, r.plate.interaural,
                        r.orientation, "spline" if r.spline else "affine", len(r.candidates),
                        int(r.support.sum()), r.qc[0], *r.qc[1:3], r.qc[3]*100, r.qc[4],
                        r.affine_domain, r.nonlinear_domain, r.tune_before, r.tune_after,
                        *np.median(r.scores, axis=0), np.median(r.scores[:,3]-r.scores[:,1])))
        ions.extend((name, mz, *row) for mz, row in zip(held_masses, r.scores))
        candidates.extend((name, i, plate.figure, plate.page, plate.bregma, plate.interaural, key[1], score,
                           tune, qc[-1]) for i, (score, key, plate, *_rest, tune, qc)
                          in enumerate(r.candidates, 1))
    write_table(out/"atlas_matches.tsv", ("sample", "figure", "pdf_page", "bregma_mm", "interaural_mm",
                "orientation_in_msi_raster", "selected_method", "affine_candidates_compared", "test_pixels",
                "proposed_spline_geometry_passed", "proposed_spline_jacobian_min",
                "proposed_spline_jacobian_max", "proposed_spline_max_displacement_um", "proposed_spline_outline_dice",
                "metabolic_boundary_r_affine", "metabolic_boundary_r_spline", "tuning_r_affine", "tuning_r_spline",
                "held_ion_edge_r_outline_affine", "held_ion_edge_r_metabolic_affine", "held_ion_edge_r_tested_spline",
                "held_ion_edge_r_selected", "held_ion_median_paired_delta_vs_metabolic_affine"), metrics)
    write_table(out/"atlas_candidates.tsv", ("sample", "rank", "figure", "pdf_page", "bregma_mm", "interaural_mm",
                "orientation_in_msi_raster", "affine_ranking_score", "tuning_r", "outline_dice"), candidates)
    write_table(out/"held_ion_edges.tsv", ("sample", "mz", "r_outline_affine", "r_metabolic_affine",
                "r_tested_spline", "r_selected"), ions)
    return metrics


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for argument in ("run", "peak_atlas", "contrasts", "pdf", "raw", "registration", "out"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--slide-dorsal", choices=("up", "down"), default="up",
                        help="Dorsal direction on the fixed bright slide")
    parser.add_argument("--roi-masks",type=Path)
    args=parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    samples, combined, training, scale, mass, _, tune, test = assignment_features(
        args.run, args.peak_atlas, args.contrasts)
    grids = [make_grid(sample) for sample in samples]
    if args.roi_masks:
        labels=[]
        for sample in samples:
            mask={(int(r["x"]),int(r["y"])):r["roi"] for r in read_table(args.roi_masks/f"{sample.id}.tsv")}
            labels.append(np.array([int(mask[int(x),int(y)].removeprefix("domain_"))-1
                                    for x,y in zip(sample.x,sample.y)]))
        k=1+max(int(a.max()) for a in labels)
        if any(np.any(a<0) for a in labels):
            raise ValueError("ROI masks must use positive domain_N labels")
        domains=[dense(g,np.eye(k)[label],1.35) for g,label in zip(grids,labels)]
    else:
        domains,labels,_=cluster_domains(grids,combined,training,3)
    photo, positions, msi_y_down = fixed_photo_coordinates(args.raw, args.registration, grids, args.out)
    print(f"Recorded fixed photo coordinates for {sum(len(p) for p in positions):,} MSI pixels", flush=True)
    with TemporaryDirectory(dir=args.out) as temp:
        plates, failures = read_plates(args.pdf, Path(temp))
    print(f"Extracted {len(plates)} atlas plate outlines", flush=True)
    options = options_for(plates)
    images = ion_images(grids, np.r_[np.flatnonzero(tune), np.flatnonzero(test)], scale)
    split = int(tune.sum())
    results, cache = [], {}
    for g, domain, img, y_down in zip(grids, domains, images, msi_y_down):
        edges = local_contrast(intensity_edges(img), g.mask)
        orientation = "dorsal_up" if y_down == (args.slide_dorsal == "up") else "ventral_up"
        result = fit_section(g, domain, edges[..., :split], edges[..., split:], options, cache,
                             orientation)
        results.append(result)
        print(f"{slug(g.sample.id)}: Figure {result.plate.figure} "
              f"{'spline' if result.spline else 'affine'}; held-out edge Δr "
              f"{np.median(result.scores[:,3]-result.scores[:,1]):+.3f}", flush=True)
    metrics = write_results(args.out, grids, results, mass[test])
    report_pages(args.out, photo, positions, grids, labels, results)
    summary = {
        "sections": len(grids), "fixed_photo_pixels": sum(len(p) for p in positions),
        "dorsal_direction_on_bright_slide": args.slide_dorsal,
        "atlas_plates_extracted": len(plates), "tuning_ions": split, "held_ions": int(test.sum()),
        "selected_spline": int(sum(r.spline for r in results)),
        "median_sample_edge_r_outline_affine": float(np.median([r[18] for r in metrics])),
        "median_sample_edge_r_metabolic_affine": float(np.median([r[19] for r in metrics])),
        "median_sample_edge_r_selected": float(np.median([r[21] for r in metrics])),
    }
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2), flush=True)


if __name__ == "__main__":
    main()
