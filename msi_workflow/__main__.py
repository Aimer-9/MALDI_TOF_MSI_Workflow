"""Command-line stages for the MSI workflow."""
import argparse
from importlib import import_module
import sys


STAGES = {
    "preprocess": ("msi_workflow.preprocessing.pipeline", "Read spectra and build the pixel × ion matrix"),
    "extract-centroids": ("msi_workflow.preprocessing.centroids", "Cache low-SNR pixel centroids and isolation distances"),
    "search-matrix-ions": ("msi_workflow.preprocessing.matrix_search", "Screen a MALDI matrix-ion catalog against pixel centroids"),
    "adaptive-align": ("msi_workflow.preprocessing.adaptive.run_pipeline", "Chemical-anchor calibration, adaptive KDE and shifted-decoy diagnostics"),
    "progressive-align": ("msi_workflow.preprocessing.progressive", "Calibrate with isolated anchors and sweep SNR thresholds"),
    "compare-preprocessing": ("msi_workflow.preprocessing.compare_trials", "Compare preprocessing and relative mass-axis runs"),
    "audit-peaks": ("msi_workflow.preprocessing.peak_alignment_atlas", "Review mass-window alignment and nearby peaks"),
    "review-ion-strength": ("msi_workflow.preprocessing.peak_group_strength", "Review detection and signal variation by acquisition"),
    "normalize": ("msi_workflow.preprocessing.normalization", "Benchmark pixel scaling methods"),
    "adapt-matrix": ("msi_workflow.preprocessing.matrix_adapter", "Bridge centroid matrices to native-raster run inputs"),
    "annotate": ("msi_workflow.annotation.mass_match", "Generate tentative exact-mass compound candidates"),
    "pair-photo": ("msi_workflow.spatial.photo", "Pair native MSI coordinates with the same-section photo"),
    "segment": ("msi_workflow.spatial.spatial_regions", "Discover shared metabolic domains on the native MSI raster"),
    "register-sections": ("msi_workflow.spatial.metabolic_registration", "Compare between-section metabolic warps"),
    "differential-pathways": ("msi_workflow.statistics.differential", "Run acquisition contrasts and mouse KEGG screening"),
    "screen-pathways": ("msi_workflow.statistics.pathways", "Re-screen saved differential permutation statistics"),
    "integrate-multiomics": ("msi_workflow.spatial.multiomics", "Aggregate registered MSI pixels onto transcriptomics spots"),
    "atlas-screen": ("msi_workflow.spatial.atlas.mouse_atlas_screen", "Screen Allen atlas coronal levels"),
    "atlas-review-orientation": ("msi_workflow.spatial.atlas.coronal_orientation_review", "Plot candidate coronal orientations"),
    "atlas-nonrigid": ("msi_workflow.spatial.atlas.nonrigid_atlas", "Compare affine and deformable atlas fits"),
    "atlas-oblique": ("msi_workflow.spatial.atlas.oblique_atlas", "Compare flat and tilted atlas sections"),
    "atlas-paxinos-coronal": ("msi_workflow.spatial.atlas.paxinos_coronal", "Rank Paxinos coronal plates and orientations"),
    "atlas-paxinos-samples": ("msi_workflow.spatial.atlas.paxinos_sample_registration", "Register Paxinos plates per acquisition"),
    "atlas-to-msi": ("msi_workflow.spatial.atlas.atlas_to_msi_registration", "Register atlas sections to clustered MSI regions"),
    "atlas-overlay": ("msi_workflow.spatial.atlas.whole_slide_overlay", "Render saved atlas fits on the whole-slide photograph"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="python -m msi_workflow", description=__doc__)
    stages = parser.add_subparsers(dest="stage", metavar="STAGE", required=True)
    for stage, (_, help_text) in STAGES.items():
        stages.add_parser(stage, help=help_text, add_help=False)
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return
    stage = parser.parse_args(args[:1]).stage
    module, _ = STAGES[stage]
    import_module(module).main(args[1:])


if __name__ == "__main__":
    main()
