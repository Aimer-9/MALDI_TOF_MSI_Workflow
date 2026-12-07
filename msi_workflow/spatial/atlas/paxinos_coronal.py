"""Register Paxinos–Franklin fourth-edition coronal plates to the optical MSI slide."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing, binary_dilation, binary_erosion, binary_fill_holes,
    distance_transform_edt, gaussian_filter, label, map_coordinates,
)

from .mouse_atlas_screen import (hemisphere_arguments, hemisphere_array, load_masks, reviewed_hemisphere, slug)
from msi_workflow.spatial.atlas.nonrigid_atlas import ANGLES, ROTATIONS, all_trials, dice, extract_outline, radial_points
from msi_workflow.tables import read_table, write_table
from msi_workflow.spatial.region_optical import raster_to_image
from msi_workflow.spatial.photo import read_photo, transfer_points


@dataclass
class Plate:
    figure: int
    page: int
    bregma: float
    bregma_source: str
    interaural: float | None
    mask: np.ndarray
    lines: np.ndarray
    fine_origin: np.ndarray
    fine_step: float


@dataclass
class Tissue:
    name: str
    mask: np.ndarray
    photo_origin: np.ndarray
    photo_step: float
    threshold_dice: float
    acquisition_dice: float
    contour: object
    anchors: np.ndarray
    possible_cut: np.ndarray


def dominant_component(mask, seed=None):
    islands, n = label(mask)
    counts = np.bincount(islands.ravel() if seed is None else islands[seed], minlength=n + 1)
    counts[0] = 0
    if counts.max() == 0:
        raise ValueError("No foreground component")
    return islands == counts.argmax()


def coordinates(shape):
    y, x = np.indices(shape, dtype=float)
    return np.stack((x, y), axis=-1)


def read_plates(pdf, scratch):
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True).split("\f")
    images = scratch / "plate"
    subprocess.run(["pdftoppm", "-f", "22", "-l", "121", "-scale-to", "1050",
                    "-png", str(pdf), str(images)], check=True)
    plates, failures = [], []
    for figure in range(1, 101):
        page = figure + 21
        page_text = text[page - 1].replace("−", "-")
        if not re.search(rf"\bFigure\s+{figure}\b", page_text):
            raise ValueError(f"PDF page {page} does not contain expected coronal figure {figure}")
        annotation = re.findall(r"Bregma\s+([+-]?\d+\.\d+)\s*mm", page_text)
        interaural_stamps = re.findall(r"Interaural\s+([+-]?\d+\.\d+)\s*mm", page_text)
        interaural = float(interaural_stamps[-1]) if interaural_stamps else None
        if annotation:
            bregma = float(annotation[-1])
            source = "Bregma printed"
        else:
            if interaural is None:
                raise ValueError(f"PDF page {page} does not have a coordinate stamp")
            bregma = round(interaural - 3.79, 2)
            source = "Interaural minus 3.79 mm"
        with Image.open(scratch / f"plate-{page:03}.png") as raster:
            rgb = np.asarray(raster.convert("RGB"), dtype=np.int16)
        try:
            mask, lines, origin, step = extract_plate(rgb)
        except ValueError as exc:
            failures.append((figure, page, bregma, interaural, str(exc)))
            continue
        plates.append(Plate(figure, page, bregma, source, interaural, mask, lines, origin, step))
    return plates, failures


def extract_plate(rgb):
    # The diagrams use cyan for anatomy, neutral gray for the grid and
    # black for the inset and abbreviations.
    height, width = rgb.shape[:2]
    r, g, b = rgb.transpose(2, 0, 1)
    blue = (b - r > 11) & (g - r > 9)
    neutral_dark = (r < 230) & (abs(r - b) < 7)
    ruler_rows = np.flatnonzero(neutral_dark.sum(axis=1) > width * .70)
    if not ruler_rows.size:
        raise ValueError("Could not find the horizontal 10 mm frame")
    ruler_widths = [np.ptp(np.flatnonzero(neutral_dark[row])) for row in ruler_rows]
    step = np.median(ruler_widths) / 100
    if not 8.8 <= step <= 9.8 or height < 740:
        raise ValueError("Unexpected atlas ruler scale")
    # Closed outer boundaries enclose most of the section. A broken arc can
    # otherwise yield a large connected network of thin internal lines.
    for radius in (2, 4, 6, 8):
        silhouette = dominant_component(binary_fill_holes(binary_closing(blue, iterations=radius)))
        area = silhouette.sum()
        yy, xx = np.where(silhouette)
        occupancy = area / ((np.ptp(xx) + 1) * (np.ptp(yy) + 1))
        if .40 <= occupancy and 12000 <= area <= 600000:
            break
    else:
        raise ValueError(f"Incomplete outline (area {area}, bounding-box fill {occupancy:.2f})")
    start = np.array((xx.min(), yy.min())) - 3 * step
    stop = np.array((xx.max(), yy.max())) + 3 * step
    shape = tuple((np.ceil((stop - start) / step).astype(int) + 1)[::-1])
    xy = coordinates(shape) * step + start
    mask = map_coordinates(silhouette, (xy[..., 1], xy[..., 0]), order=0)
    inside = binary_erosion(silhouette, iterations=3)
    # Thin atlas strokes survive the final downsampling with a soft dilation.
    lines = gaussian_filter(binary_dilation(blue & inside, iterations=1).astype(np.float32), .7)
    return mask, lines, start, step


def prepare_tissue(sl, raw, photo, photo_map):
    source_shape = tuple(photo_map["source_preview_shape"])
    source_scale = np.array(photo_map["source_scale"])
    fit = np.array(photo_map["affine_matrix_centered"])
    center = np.array(photo_map["affine_source_center"])
    filename, xy, _, *_ = raster_to_image(sl, raw)
    if filename != photo_map["acquisition_photo"]:
        raise ValueError(f"{sl.id}: unexpected acquisition photograph")
    image_xy = transfer_points(xy, source_scale, source_shape, photo.shape[:2], fit, center)
    raster = np.c_[sl.grid_x, sl.grid_y, np.ones(len(xy))]
    coefficients = np.linalg.lstsq(raster, image_xy, rcond=None)[0]
    photo_step = np.sqrt(abs(np.linalg.det(coefficients[:2])))
    origin = np.floor(image_xy.min(axis=0) - 8 * photo_step)
    extent = np.ceil((image_xy.max(axis=0) + 8 * photo_step - origin) / photo_step).astype(int)
    grid = coordinates(tuple(extent[::-1])) * photo_step + origin
    grid_yx = grid[..., 1], grid[..., 0]
    grid_native = (grid - coefficients[2]) @ np.linalg.inv(coefficients[:2])
    msi_mask = map_coordinates(sl.mask, (grid_native[..., 1], grid_native[..., 0]), order=0)
    optical_gray = photo @ np.array([.299, .587, .114], dtype=np.float32)
    texture = gaussian_filter(optical_gray, sigma=1.35)
    intensity = map_coordinates(texture, grid_yx, order=1)
    inner = distance_transform_edt(msi_mask) >= 5
    distance_out = distance_transform_edt(~msi_mask)
    outer = (distance_out >= 4) & (distance_out <= 7)
    bg, fg = np.median(intensity[outer]), np.median(intensity[inner])
    if fg - bg < 2.2:
        raise ValueError(f"{sl.id}: insufficient optical contrast ({fg-bg:.2f} gray levels)")
    segmentations = []
    for fraction in (.40, .50, .60):
        above = (intensity > bg + fraction * (fg - bg)) & (distance_out <= 6)
        segmentations.append(binary_fill_holes(dominant_component(binary_closing(above), inner)))
    mask = segmentations[1]
    stability = min(dice(mask, other) for other in (segmentations[0], segmentations[2]))
    agreement = dice(mask, msi_mask)
    if stability < .92 or agreement < .82:
        raise ValueError(f"{sl.id}: unreliable optical segmentation ({stability:.3f}, {agreement:.3f})")
    contour = extract_outline(mask)
    anchors = radial_points(contour, ANGLES)
    possible_cut = flat_basal_arc(anchors, contour)
    return Tissue(sl.id, mask, origin, photo_step, stability, agreement, contour, anchors, possible_cut)


def flat_basal_arc(anchors, contour):
    # A long, relatively straight basal edge can be a dissection border.
    # Test its influence on the ranking, even when it might be anatomical.
    lateral = (anchors[:, 0] - contour.center[0]) / contour.scale[0]
    vertical = (anchors[:, 1] - contour.center[1]) / contour.scale[1]
    central_base = (abs(lateral) < .68) & (vertical > .45)
    basal = anchors[central_base]
    if len(basal) < 8:
        return np.zeros(len(anchors), dtype=bool)
    basis = np.c_[basal[:, 0], np.ones(len(basal))]
    line = np.linalg.lstsq(basis, basal[:, 1], rcond=None)[0]
    deviation = abs(basis @ line - basal[:, 1])
    if np.quantile(deviation, .80) > 1.55 or abs(line[0]) > .22:
        return np.zeros(len(anchors), dtype=bool)
    return central_base


def options_for(plates):
    options = {}
    for plate in plates:
        for orientation, mask in (("dorsal_up", plate.mask), ("ventral_up", plate.mask[::-1])):
            try:
                outline = extract_outline(mask)
                anchors = np.array([radial_points(outline, ANGLES + np.deg2rad(angle))
                                    for angle in ROTATIONS])
                options[plate.figure, orientation] = (plate, mask, outline, anchors)
            except ValueError:
                continue
    return options


def screening_score(tissue, option):
    _, _, outline, anchors = option
    scale = outline.scale / tissue.contour.scale
    if np.any((scale < .63) | (scale > 1.60)):
        return float("inf")
    target = tissue.anchors
    centered = target - tissue.contour.center
    predicted = centered * scale + outline.center
    kept = ~tissue.possible_cut
    # Bidirectional silhouette distance penalizes matching one arc to an
    # unrelated nearby arc. Penalize extreme scaling in physical coordinates.
    d_forward = outline.tree.query(predicted[kept])[0].mean()
    reverse = (anchors[len(ROTATIONS)//2] - outline.center) / scale + tissue.contour.center
    d_reverse = tissue.contour.tree.query(reverse[kept])[0].mean()
    return (d_forward + d_reverse) / 2 + 1.5 * np.linalg.norm(np.log(scale))


def fit_options(tissues, options):
    screened = {key: np.array([screening_score(t, opt) for t in tissues])
                for key, opt in options.items()}
    viable = [key for key, scores in screened.items() if np.all(np.isfinite(scores))]
    if len(viable) < 10:
        raise ValueError(f"Only {len(viable)} candidates meet the initial size limits across samples")
    pool = set(sorted(viable, key=lambda key: np.median(screened[key]))[:24])
    for i in range(len(tissues)):
        per_slice = sorted(viable, key=lambda key: screened[key][i])
        pool.update(per_slice[:6])
    # Include neighboring plates so that the result reveals the strength of
    # the preference along the bregma axis.
    pool |= {(figure + sign, ori) for figure, ori in pool for sign in (-1, 1)
             if (figure + sign, ori) in viable}
    detailed = {}
    for key in sorted(pool):
        _, mask, outline, anchors = options[key]
        results = []
        for tissue in tissues:
            try:
                full, full_choice = all_trials(tissue.mask, tissue.contour, tissue.anchors, mask, outline, anchors)
                if tissue.possible_cut.any():
                    trimmed, choice = all_trials(tissue.mask, tissue.contour, tissue.anchors, mask,
                                                 outline, anchors, eligible=~tissue.possible_cut)
                else:
                    trimmed, choice = full, full_choice
            except ValueError:
                break
            results.append((full_choice, trimmed, choice))
        if len(results) == len(tissues):
            detailed[key] = results
    if len(detailed) < 5:
        raise ValueError("Too few candidate plates completed deformation checks")
    return screened, detailed


def rank_options(detailed):
    errors = {key: np.array([chosen.cv_mae for _, _, chosen in results]) * 100
              for key, results in detailed.items()}
    return sorted(errors, key=lambda key: np.median(errors[key])), errors


def overlay_field(tissue, plate, orientation, trial):
    height, width = tissue.mask.shape
    display_shape = (int(np.ceil(height * tissue.photo_step)), int(np.ceil(width * tissue.photo_step)))
    xy = coordinates(display_shape) / tissue.photo_step
    yx = xy[..., 1], xy[..., 0]
    inside = map_coordinates(tissue.mask, yx, order=0)
    atlas_x = map_coordinates(trial.mapped[..., 0], yx, order=1)
    atlas_y = map_coordinates(trial.mapped[..., 1], yx, order=1)
    if orientation == "ventral_up":
        atlas_y = plate.mask.shape[0] - 1 - atlas_y
    fx = plate.fine_origin[0] + atlas_x * plate.fine_step
    fy = plate.fine_origin[1] + atlas_y * plate.fine_step
    lines = map_coordinates(plate.lines, (fy, fx), order=1)
    overlay = np.empty((*display_shape, 4), dtype=np.float32)
    overlay[..., :3] = (1.0, .78, .26)
    overlay[..., 3] = np.clip(lines * 1.7, 0, .90) * inside
    return overlay


def candidate_label(plate, orientation):
    return f"Figure {plate.figure} · bregma {plate.bregma:+.2f} mm · {orientation.replace('_', ' ')}"


def draw_slide(photo, tissues, title, overlays=None):
    fig, ax = plt.subplots(figsize=(16, 5.9), layout="constrained")
    ax.imshow(photo)
    for index, tissue in enumerate(tissues):
        if overlays is not None:
            rgba = overlays[index]
            x, y = tissue.photo_origin - .5
            h, w = rgba.shape[:2]
            ax.imshow(rgba, extent=(x, x + w, y + h, y), interpolation="none")
        outline = tissue.contour.points * tissue.photo_step + tissue.photo_origin
        ax.plot(*outline.T, linewidth=.45, color="white", alpha=.85)
        x = outline[:, 0].mean()
        y = outline[:, 1].min() - 14
        ax.text(x, y, slug(tissue.name), color="white", ha="center", va="bottom", fontsize=8,
                bbox=dict(facecolor="#191b24", edgecolor="none", pad=2, alpha=.8))
        if overlays is None and tissue.possible_cut.any():
            basal = tissue.anchors[tissue.possible_cut] * tissue.photo_step + tissue.photo_origin
            ax.plot(*basal.T, color="#82e4fd", lw=1.1)
    ax.set_xlim(-.5, photo.shape[1] - .5)
    ax.set_ylim(photo.shape[0] - .5, -.5)
    ax.set_axis_off()
    fig.suptitle(title, fontsize=14)
    return fig


def contrast_preview(photo):
    gray = photo @ np.array([.299, .587, .114], dtype=np.float32)
    lo, hi = np.percentile(gray, [10, 94])
    return np.clip((gray - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def plot_rank(out, options, detailed, rank, errors, best):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    color = {"dorsal_up": "#177d91", "ventral_up": "#c06e2d"}
    for orient in color:
        keys = [k for k in rank if k[1] == orient]
        if not keys:
            continue
        xs = [options[k][0].bregma for k in keys]
        ys = [np.median(errors[k]) for k in keys]
        full = [100 * np.median([trial.cv_mae for trial, _, _ in detailed[k]]) for k in keys]
        ax.scatter(xs, full, facecolor="none", edgecolor=color[orient], s=22, alpha=.65)
        ax.scatter(xs, ys, color=color[orient], s=22, label=orient.replace("_", " "))
    plate, _, _, _ = options[best]
    ax.scatter(plate.bregma, np.median(errors[best]), s=110, marker="o",
               facecolor="none", edgecolor="black")
    ax.set_ylabel("Median held-out contour distance (µm)")
    ax.set_xlabel("Paxinos–Franklin bregma coordinate (mm)")
    ax.set_title("Coronal plate fit across the ten sections")
    ax.legend(title="Filled points omit flagged basal arcs", frameon=False)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def save_results(out, pdf, photo, tissues, plates, failures, options, screened, detailed):
    rank, errors = rank_options(detailed)
    best = rank[0]
    best_plate = options[best][0]
    alternative = next((key for key in rank[1:] if key[1] != best[1]
                        or abs(options[key][0].bregma - best_plate.bregma) >= .45), None)
    full_winner = min(rank, key=lambda key: np.median([r.cv_mae for r, _, _ in detailed[key]]))
    full_plate = options[full_winner][0]
    jackknife = [min(rank, key=lambda key: float(np.median(np.delete(errors[key], i))))
                 for i in range(len(tissues))]
    write_table(out / "atlas_plate_extraction.tsv", ("figure", "pdf_page", "bregma_mm", "interaural_mm", "status"),
                sorted([(p.figure, p.page, p.bregma, p.interaural, "extracted") for p in plates] + failures))
    write_table(out / "optical_masks_qc.tsv",
                ("acquisition", "optical_grid_points", "photo_px_per_100_um", "threshold_stability_dice",
                 "optical_vs_msi_footprint_dice", "basal_samples_excluded_of_96"),
                [(t.name, t.mask.sum(), t.photo_step, t.threshold_dice, t.acquisition_dice,
                  t.possible_cut.sum()) for t in tissues])
    write_table(out / "plate_ranking.tsv",
                ("rank", "figure", "pdf_page", "bregma_mm", "interaural_mm", "bregma_source", "orientation",
                 "median_affine_held_um", "median_selected_held_um", "median_full_contour_held_um",
                 "median_selected_dice", "sections_using_tps", "leave_one_out_cohort_wins"),
                [(i, options[key][0].figure, options[key][0].page, options[key][0].bregma,
                  options[key][0].interaural, options[key][0].bregma_source, key[1],
                  np.median([trials[0].cv_mae * 100 for _, trials, _ in detailed[key]]),
                  np.median(errors[key]), np.median([full.cv_mae * 100 for full, _, _ in detailed[key]]),
                  np.median([chosen.dice for _, _, chosen in detailed[key]]),
                  sum(c.method != "affine" for _, _, c in detailed[key]), jackknife.count(key))
                 for i, key in enumerate(rank, 1)])
    write_table(out / "plate_screening.tsv",
                ("figure", "orientation", "bregma_mm", "mean_screen_cost", "sections_with_valid_scale",
                 "deformation_evaluated"),
                [(key[0], key[1], options[key][0].bregma, float(np.mean(scores)),
                  int(np.isfinite(scores).sum()), key in detailed)
                 for key, scores in sorted(screened.items())])
    write_table(out / "per_section_fits.tsv",
                ("acquisition", "figure", "orientation", "bregma_mm", "method", "held_mean_um",
                 "held_p95_um", "outline_dice", "min_jacobian_ratio", "max_jacobian_ratio",
                 "max_displacement_um", "passed_deformation_bounds", "selected"),
                [(t.name, key[0], key[1], options[key][0].bregma, trial.method,
                  trial.cv_mae * 100, trial.cv_p95 * 100, trial.dice, trial.min_jacobian,
                  trial.max_jacobian, trial.max_shift * 100, trial.passed, trial is chosen)
                 for key in rank for t, (_, trials, chosen) in zip(tissues, detailed[key])
                 for trial in trials])
    independent = [min(rank, key=lambda key: errors[key][i]) for i in range(len(tissues))]
    write_table(out / "section_best_plates.tsv",
                ("acquisition", "figure", "bregma_mm", "interaural_mm", "orientation", "method", "held_error_um",
                 "shared_plate_held_error_um"),
                [(tissue.name, key[0], options[key][0].bregma, options[key][0].interaural, key[1], detailed[key][i][2].method,
                  errors[key][i], errors[best][i])
                 for i, (tissue, key) in enumerate(zip(tissues, independent))])
    plot_rank(out / "plate_ranking.png", options, detailed, rank, errors, best)
    contrasted = np.repeat(contrast_preview(photo)[..., None], 3, axis=2)
    warp_dir = out / "warp_fields"
    warp_dir.mkdir()
    with PdfPages(out / "paxinos_bright_slide_registration.pdf") as report:
        fig = draw_slide(contrasted, tissues, "1_0000.jpg · optical boundaries and flagged basal arcs")
        report.savefig(fig)
        plt.close(fig)
        for key in [best] + ([alternative] if alternative is not None else []):
            plate, _, _, _ = options[key]
            fits = detailed[key]
            for index, method in ((1, "affine"), (2, "QC-selected warp")):
                selected = [row[1][0] if index == 1 else row[2] for row in fits]
                overlays = [overlay_field(t, plate, key[1], trial) for t, trial in zip(tissues, selected)]
                caption = f"1_0000.jpg · {candidate_label(plate, key[1])} · {method}"
                if index == 2:
                    caption += f" ({sum(t.method != 'affine' for t in selected)}/{len(tissues)} thin-plate splines)"
                fig = draw_slide(photo, tissues, caption, overlays)
                report.savefig(fig)
                if index == 2:
                    if key == best:
                        fig.savefig(out / "paxinos_best_plate_overlay.jpg", dpi=160, pil_kwargs={"quality": 90})
                    for t, (_, affine, trial) in zip(tissues, fits):
                        np.savez_compressed(
                            warp_dir / f"figure{plate.figure}_{key[1]}_{slug(t.name)}.npz",
                            atlas_xy_affine=affine[0].mapped, atlas_xy_selected=trial.mapped,
                            photo_origin=t.photo_origin, photo_step=t.photo_step, optical_mask=t.mask,
                            plate_origin=plate.fine_origin, plate_step=plate.fine_step,
                            plate_height=plate.mask.shape[0], orientation=key[1], method=trial.method,
                            pdf_page=plate.page,
                        )
                plt.close(fig)
        panels = [overlay_field(t, options[key][0], key[1], detailed[key][i][2])
                  for i, (t, key) in enumerate(zip(tissues, independent))]
        fig = draw_slide(photo, tissues, "1_0000.jpg · best contour fit per acquisition", panels)
        report.savefig(fig)
        plt.close(fig)
    summary = {
        "input_pdf": str(pdf), "photo": "1_0000.jpg", "sections": len(tissues),
        "coronal_figures_in_pdf": 100, "outlines_extracted": len(plates),
        "plate_orientation_pairs_deformation_tested": len(rank),
        "sections_with_flagged_basal_arc": sum(t.possible_cut.any().item() for t in tissues),
        "best_common_figure": best[0], "best_pdf_page": best_plate.page, "best_bregma_mm": best_plate.bregma,
        "best_interaural_mm": best_plate.interaural,
        "best_orientation": best[1], "best_median_held_error_um": float(np.median(errors[best])),
        "best_median_affine_held_error_um": float(np.median([r[1][0].cv_mae * 100 for r in detailed[best]])),
        "best_sections_using_tps": sum(r[2].method != "affine" for r in detailed[best]),
        "best_leave_one_out_wins": jackknife.count(best),
        "full_outline_best_figure": full_winner[0], "full_outline_best_bregma_mm": full_plate.bregma,
        "full_outline_best_interaural_mm": full_plate.interaural,
        "full_outline_best_orientation": full_winner[1],
    }
    if alternative is not None:
        summary.update(alternative_figure=alternative[0], alternative_bregma_mm=options[alternative][0].bregma,
                       alternative_interaural_mm=options[alternative][0].interaural,
                       alternative_orientation=alternative[1],
                       alternative_median_held_error_um=float(np.median(errors[alternative])))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def serial_ranking(out,manifest,tissues,options,detailed,section_step_um):
    rows=read_table(manifest)
    positions={slug(r["acquisition_id"]):float(r["section_order"]) for r in rows if r.get("section_order")}
    if len(positions)!=len(tissues) or any(t.name not in positions for t in tissues):
        raise ValueError("Serial ranking requires explicitly verified section_order for every acquisition")
    ordered=sorted(range(len(tissues)),key=lambda i:positions[tissues[i].name])
    order=[positions[tissues[i].name] for i in ordered]
    if len(set(order))!=len(order):
        raise ValueError("Serial section_order must be unique")
    keys=list(detailed)
    levels=np.array([options[key][0].bregma for key in keys])
    paths=[]
    for direction in (1,-1):
        change=direction*(levels[None,:]-levels[:,None])
        consistent=np.array([[a[1]==b[1] for b in keys] for a in keys])
        cost=np.array([detailed[key][ordered[0]][2].cv_mae*100 for key in keys])
        previous=[]
        for j,i in enumerate(ordered[1:],1):
            expected=section_step_um*(order[j]-order[j-1])/1000
            transitions=np.where((change>=0)&consistent,100*abs(change-expected),np.inf)
            candidates=cost[:,None]+transitions
            previous.append(np.argmin(candidates,axis=0))
            cost=candidates.min(axis=0)+np.array([detailed[k][i][2].cv_mae*100 for k in keys])
        last=int(cost.argmin())
        path=[last]
        for back in reversed(previous):
            path.append(int(back[path[-1]]))
        paths.append((float(cost[last]),list(reversed(path))))
    _,best=min(paths,key=lambda item:item[0])
    write_table(out/"serial_plate_ranking.tsv",
                ("acquisition_id","section_order","figure","bregma_mm","interaural_mm","dv_orientation","heldout_contour_error_um"),
                ((tissues[i].name,order[j],keys[k][0],levels[k],options[keys[k]][0].interaural,keys[k][1],
                  detailed[keys[k]][i][2].cv_mae*100) for j,(i,k) in enumerate(zip(ordered,best))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pdf", "raw", "roi_masks", "photo_registration", "output"):
        parser.add_argument(name, type=Path)
    hemisphere_arguments(parser)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--section-step-um",type=float)
    args = parser.parse_args(argv)
    if args.section_step_um is not None and (not args.manifest or not np.isfinite(args.section_step_um) or args.section_step_um<=0):
        parser.error("Serial section spacing requires a manifest and a positive step")
    mode=reviewed_hemisphere(args)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as temp:
        plates, failures = read_plates(args.pdf, Path(temp))
    print(f"Extracted {len(plates)} of 100 coronal outlines", flush=True)
    photo, mapping = read_photo(args.raw, args.photo_registration)
    tissues = [prepare_tissue(s, args.raw, photo, mapping) for s in load_masks(args.roi_masks)]
    print(f"Validated {len(tissues)} optical tissue masks", flush=True)
    plates=[replace(p,mask=hemisphere_array(p.mask,mode),lines=hemisphere_array(p.lines,mode)) for p in plates]
    options = options_for(plates)
    screened, detailed = fit_options(tissues, options)
    print(f"Compared {len(detailed)} plate/orientation pairs with contour holdouts", flush=True)
    save_results(args.output,args.pdf,photo,tissues,plates,failures,options,screened,detailed)
    if args.section_step_um is not None:
        manifest=read_table(args.manifest)
        if all(r.get("section_order") for r in manifest):
            serial_ranking(args.output,args.manifest,tissues,options,detailed,args.section_step_um)
        else:
            print("Serial ranking unavailable: manifest has no verified section_order",flush=True)


if __name__ == "__main__":
    main()
