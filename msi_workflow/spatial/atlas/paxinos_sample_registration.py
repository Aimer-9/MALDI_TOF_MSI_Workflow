"""Crop and independently register each optical section to the PDF coronal series."""
from __future__ import annotations

import argparse
from dataclasses import replace
from .mouse_atlas_screen import hemisphere_arguments, hemisphere_array, reviewed_hemisphere
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from msi_workflow.spatial.atlas.mouse_atlas_screen import load_masks, slug
from msi_workflow.spatial.atlas.nonrigid_atlas import all_trials
from msi_workflow.spatial.atlas.paxinos_coronal import (
    candidate_label, contrast_preview, coordinates, options_for, prepare_tissue,
    read_photo, read_plates, screening_score,
)
from msi_workflow.tables import write_table


def rank_sample(tissue, options):
    trials, screening = {}, []
    for key, option in sorted(options.items()):
        plate, atlas_mask, outline, anchors = option
        score = screening_score(tissue, option)
        if not np.isfinite(score):
            screening.append((key, plate, score, "outside size bounds"))
            continue
        try:
            full, full_choice = all_trials(tissue.mask, tissue.contour, tissue.anchors,
                                          atlas_mask, outline, anchors)
            if tissue.possible_cut.any():
                current, choice = all_trials(tissue.mask, tissue.contour, tissue.anchors,
                                            atlas_mask, outline, anchors, eligible=~tissue.possible_cut)
            else:
                current, choice = full, full_choice
        except ValueError as exc:
            screening.append((key, plate, score, str(exc)))
            continue
        trials[key] = (plate, current, choice, full_choice)
        screening.append((key, plate, score, "fit"))
    if len(trials) < 2:
        raise ValueError(f"{tissue.name}: fewer than two atlas candidates passed the fit checks")
    order = sorted(trials, key=lambda k: (trials[k][2].cv_mae, trials[k][2].cv_p95))
    full_best = min(order, key=lambda k: trials[k][3].cv_mae)
    return trials, order, full_best, screening


def overview_to_image(xy, scale):
    return (xy + .5) * scale - .5


def crop_photo(photo, tissue, half_scale):
    outline = tissue.contour.points * tissue.photo_step + tissue.photo_origin
    padded_min = overview_to_image(outline.min(axis=0) - 9, half_scale)
    padded_max = overview_to_image(outline.max(axis=0) + 9, half_scale)
    start = np.maximum(np.floor(padded_min).astype(int), 0)
    stop = np.minimum(np.ceil(padded_max).astype(int) + 1, np.array(photo.size))
    box = tuple(int(v) for v in np.r_[start, stop])
    return photo.crop(box), box


def render_crop(crop, box, half_scale, tissue, plate, orientation, field):
    xy = (coordinates((crop.height, crop.width)) + np.array(box[:2]) + .5) / half_scale - .5
    raster = (xy - tissue.photo_origin) / tissue.photo_step
    yx = raster[..., 1], raster[..., 0]
    inside = map_coordinates(tissue.mask, yx, order=0)
    atlas_x = map_coordinates(field[..., 0], yx, order=1)
    atlas_y = map_coordinates(field[..., 1], yx, order=1)
    if orientation == "ventral_up":
        atlas_y = plate.mask.shape[0] - 1 - atlas_y
    fx = plate.fine_origin[0] + atlas_x * plate.fine_step
    fy = plate.fine_origin[1] + atlas_y * plate.fine_step
    tone = map_coordinates(plate.lines, (fy, fx), order=1)
    strength = np.clip(tone * 1.55, 0, .84) * inside
    photo = np.asarray(crop, dtype=np.float32)
    color = np.array([255, 197, 64], dtype=np.float32)
    rendered = Image.fromarray(np.clip(photo + strength[..., None] * (color - photo),
                                       0, 255).astype(np.uint8))
    outline = overview_to_image(tissue.contour.points * tissue.photo_step + tissue.photo_origin,
                                half_scale) - np.array(box[:2])
    ImageDraw.Draw(rendered).line([tuple(p) for p in outline], fill="#dddce1", width=2)
    return rendered


def compare(pdf, tissue, crop, affine_image, selected_image, plate, orientation, affine, choice):
    fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.8), layout="constrained")
    selected_label = "Thin-plate spline" if choice.method != "affine" else "QC-selected affine"
    for ax, im, label in zip(
        axs, (contrast_preview(np.asarray(crop)), affine_image, selected_image),
        ("Optical crop · enhanced contrast", f"Affine · {100 * affine.cv_mae:.0f} µm",
         f"{selected_label} · {100 * choice.cv_mae:.0f} µm"),
    ):
        if isinstance(im, np.ndarray):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(im)
        ax.set_title(label, fontsize=9)
        ax.set_axis_off()
    fig.suptitle(f"{slug(tissue.name)} · {candidate_label(plate, orientation)}")
    pdf.savefig(fig, dpi=125)
    plt.close(fig)


def save_samples(out, tissues, options, photograph, preview_shape):
    for name in ("crops", "overlays", "warp_fields"):
        (out / name).mkdir()
    summaries, candidates, screening_rows, crops = [], [], [], []
    saved_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = 330_000_000
    try:
        with Image.open(photograph, formats=["JPEG"]) as photo:
            native_size = np.array(photo.size)
            if int(np.prod(native_size)) > 330_000_000:
                raise ValueError(f"Unexpected image size for {photograph}")
            photo.draft("RGB", tuple(native_size // 2))
            half_scale = np.array(photo.size) / np.array(preview_shape[:2][::-1])
            with PdfPages(out / "sample_registration.pdf") as pdf:
                for tissue in tissues:
                    name = slug(tissue.name)
                    results, order, full_best, screening = rank_sample(tissue, options)
                    best, second = order[:2]
                    plate, trials, selected, _ = results[best]
                    affine = trials[0]
                    full_plate = results[full_best][0]
                    crop, box = crop_photo(photo, tissue, half_scale)
                    crop.save(out / "crops" / f"{name}.jpg", quality=93, optimize=True)
                    affine_view = render_crop(crop, box, half_scale, tissue, plate, best[1], affine.mapped)
                    selected_view = render_crop(crop, box, half_scale, tissue, plate, best[1], selected.mapped)
                    selected_view.save(out / "overlays" / f"{name}.jpg", quality=94, optimize=True)
                    compare(pdf, tissue, crop, affine_view, selected_view, plate, best[1], affine, selected)
                    np.savez_compressed(
                        out / "warp_fields" / f"{name}.npz", atlas_xy_affine=affine.mapped,
                        atlas_xy_selected=selected.mapped, optical_mask=tissue.mask,
                        overview_xy_origin=tissue.photo_origin, overview_px_per_100_um=tissue.photo_step,
                        crop_box_xyxy=box, crop_source_px_per_overview_px=half_scale,
                        crop_source_size=photo.size,
                        original_photo_size=native_size, atlas_px_origin=plate.fine_origin,
                        atlas_px_per_100_um=plate.fine_step, atlas_grid_height=plate.mask.shape[0],
                        atlas_orientation=best[1], pdf_figure=plate.figure, pdf_page=plate.page,
                        bregma_mm=plate.bregma, interaural_mm=plate.interaural, method=selected.method,
                    )
                    summaries.append((
                        name, plate.figure, plate.page, plate.bregma, plate.interaural, best[1],
                        selected.method, 100 * affine.cv_mae, 100 * selected.cv_mae, 100 * selected.cv_p95,
                        selected.dice, selected.min_jacobian, selected.max_jacobian, 100 * selected.max_shift,
                        len(order), second[0], results[second][0].bregma, 100 * results[second][2].cv_mae,
                        int(tissue.possible_cut.sum()), full_best[0], full_plate.bregma,
                        full_plate.interaural, full_best[1], 100 * results[full_best][3].cv_mae,
                    ))
                    candidates.extend(
                        (name, rank, p.figure, p.page, p.bregma, p.interaural, key[1], trial.method,
                         100 * trial.cv_mae, 100 * trial.cv_p95, trial.dice, trial.min_jacobian,
                         trial.max_jacobian, 100 * trial.max_shift, trial.passed, trial is choice,
                         full_choice.method, 100 * full_choice.cv_mae)
                        for rank, key in enumerate(order, 1)
                        for p, tested, choice, full_choice in (results[key],)
                        for trial in tested
                    )
                    screening_rows.extend((name, p.figure, key[1], p.bregma, cost, reason)
                                          for key, p, cost, reason in screening)
                    crops.append((name, *box, *crop.size, *photo.size, *native_size))
                    print(f"{name}: Figure {plate.figure}, {plate.bregma:+.2f} mm, "
                          f"{selected.method}, {selected.cv_mae * 100:.1f} µm, {len(order)} fits",
                          flush=True)
    finally:
        Image.MAX_IMAGE_PIXELS = saved_limit

    write_table(out / "sample_matches.tsv", (
        "sample", "figure", "pdf_page", "bregma_mm", "interaural_mm", "orientation", "selected_method",
        "affine_held_mean_um", "selected_held_mean_um", "selected_held_p95_um", "outline_dice",
        "jacobian_min_ratio", "jacobian_max_ratio", "max_displacement_um",
        "candidate_pairs_fitted", "second_figure", "second_bregma_mm", "second_held_mean_um",
        "basal_arc_points_omitted", "full_outline_figure", "full_outline_bregma_mm",
        "full_outline_interaural_mm", "full_outline_orientation", "full_outline_held_mean_um",
    ), summaries)
    write_table(out / "candidate_fits.tsv", (
        "sample", "plate_rank", "figure", "pdf_page", "bregma_mm", "interaural_mm", "orientation",
        "method", "held_mean_um", "held_p95_um", "outline_dice", "jacobian_min_ratio",
        "jacobian_max_ratio", "max_displacement_um", "passed_deformation_bounds", "selected_for_plate",
        "full_outline_method", "full_outline_held_mean_um",
    ), candidates)
    write_table(out / "candidate_screen.tsv",
                ("sample", "figure", "orientation", "bregma_mm", "screen_cost", "status"), screening_rows)
    write_table(out / "crop_boxes.tsv", (
        "sample", "crop_x0", "crop_y0", "crop_x1_exclusive", "crop_y1_exclusive", "width", "height",
        "decoded_slide_width", "decoded_slide_height", "original_slide_width", "original_slide_height",
    ), crops)
    payload = {
        "photo": str(photograph),
        "sample_count": len(summaries),
        "plate_orientation_pairs_fitted": sum(row[14] for row in summaries),
        "samples_with_selected_spline": sum(row[6] != "affine" for row in summaries),
        "median_affine_held_um": float(np.median([row[7] for row in summaries])),
        "median_selected_held_um": float(np.median([row[8] for row in summaries])),
        "samples_where_full_outline_changes_best_plate": sum(
            (row[1], row[5]) != (row[19], row[22]) for row in summaries
        ),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pdf", "raw", "roi_masks", "photo_registration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--samples", nargs="+", help="Acquisition names such as IFNa-1")
    hemisphere_arguments(parser)
    args=parser.parse_args(argv)
    mode=reviewed_hemisphere(args)
    acquisitions = load_masks(args.roi_masks)
    if args.samples:
        requested = set(args.samples)
        acquisitions = [s for s in acquisitions if slug(s.id) in requested]
        if {slug(s.id) for s in acquisitions} != requested:
            parser.error("One or more requested acquisitions do not have MSI masks")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as temp:
        plates, failures = read_plates(args.pdf, Path(temp))
    if failures:
        print(f"Skipped {len(failures)} plates with unreadable outlines", flush=True)
    plates=[replace(p,mask=hemisphere_array(p.mask,mode),lines=hemisphere_array(p.lines,mode)) for p in plates]
    options = options_for(plates)
    print(f"Prepared {len(options)} plate and orientation pairs", flush=True)
    photo, mapping = read_photo(args.raw, args.photo_registration)
    tissues = [prepare_tissue(s, args.raw, photo, mapping) for s in acquisitions]
    save_samples(args.output, tissues, options, args.raw / "1_0000.jpg", photo.shape)


if __name__ == "__main__":
    main()
