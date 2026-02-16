#!/usr/bin/env python3
"""
make_cast.py – CLI entrypoint for arm-cast generation.

Converts a 3D arm scan (open / non-watertight) into a printable watertight
cast shell STL with breathable perforations.

Usage
-----
    python make_cast.py --input arm_scan.stl --out cast.stl --view --debug_dir debug/

Pipeline
--------
    Load → Clean → Poisson proxy → Voxel shell → Perforate → Export

Install
-------
    pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import logging
import sys

from mesh_pipeline import CastConfig, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Convert a 3D arm scan to a printable cast shell with perforations."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- I/O ---
    p.add_argument("--input", required=True, help="Path to input mesh (STL/OBJ/PLY)")
    p.add_argument("--out", default="cast.stl", help="Output STL path")
    p.add_argument("--debug_dir", default=None, help="Directory for intermediate STLs")
    p.add_argument(
        "--view",
        action="store_true",
        help="Open interactive 3D viewer at each checkpoint",
    )
    p.add_argument(
        "--units",
        choices=["mm", "m"],
        default="mm",
        help="Input mesh units (m → converted to mm)",
    )

    # --- Poisson reconstruction ---
    p.add_argument(
        "--poisson_depth",
        type=int,
        default=9,
        help="Octree depth for Poisson reconstruction (6–12, higher = finer)",
    )
    p.add_argument(
        "--crop_threshold",
        type=float,
        default=8.0,
        help="Max distance (mm) from original points to keep Poisson vertices",
    )

    # --- Shell geometry ---
    p.add_argument(
        "--voxel_size",
        type=float,
        default=0.8,
        help="Voxel size in mm (smaller = higher quality, more memory)",
    )
    p.add_argument(
        "--clearance",
        type=float,
        default=3.0,
        help="Gap between skin and cast interior (mm)",
    )
    p.add_argument(
        "--thickness",
        type=float,
        default=4.0,
        help="Cast wall thickness (mm)",
    )

    # --- Perforations ---
    p.add_argument(
        "--perf_spacing",
        type=float,
        default=12.0,
        help="Center-to-center Voronoi cell spacing (mm)",
    )
    p.add_argument(
        "--rib_width",
        type=float,
        default=2.5,
        help="Voronoi rib width (mm)",
    )
    p.add_argument(
        "--rim_band",
        type=float,
        default=15.0,
        help="No-perforation band at top/bottom rims (mm)",
    )
    p.add_argument(
        "--seam_band",
        type=float,
        default=20.0,
        help="No-perforation band along seam line (mm)",
    )

    # --- Split & zip-tie nubs ---
    p.add_argument(
        "--split",
        action="store_true",
        help="Split cast into two halves with zip-tie nubs",
    )
    p.add_argument(
        "--out_top",
        default="cast_top.stl",
        help="Output STL path for top half (when --split)",
    )
    p.add_argument(
        "--out_bottom",
        default="cast_bottom.stl",
        help="Output STL path for bottom half (when --split)",
    )
    p.add_argument(
        "--nub_count",
        type=int,
        default=6,
        help="Number of zip-tie nubs per split edge",
    )
    p.add_argument(
        "--nub_width",
        type=float,
        default=12.0,
        help="Zip-tie nub tab width along arm axis (mm)",
    )
    p.add_argument(
        "--nub_height",
        type=float,
        default=8.0,
        help="Zip-tie nub tab height (mm)",
    )
    p.add_argument(
        "--nub_hole_width",
        type=float,
        default=4.0,
        help="Zip-tie through-hole width (mm)",
    )
    p.add_argument(
        "--nub_hole_height",
        type=float,
        default=6.0,
        help="Zip-tie through-hole height (mm)",
    )

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger(__name__)

    # Map CLI args → config
    config = CastConfig(
        input_path=args.input,
        output_path=args.out,
        units=args.units,
        debug_dir=args.debug_dir,
        view=args.view,
        poisson_depth=args.poisson_depth,
        crop_threshold_mm=args.crop_threshold,
        voxel_size_mm=args.voxel_size,
        clearance_mm=args.clearance,
        thickness_mm=args.thickness,
        perf_spacing_mm=args.perf_spacing,
        rib_width_mm=args.rib_width,
        rim_band_mm=args.rim_band,
        seam_band_mm=args.seam_band,
        split_cast=args.split,
        output_path_top=args.out_top,
        output_path_bottom=args.out_bottom,
        nub_count_per_edge=args.nub_count,
        nub_width_mm=args.nub_width,
        nub_height_mm=args.nub_height,
        nub_hole_width_mm=args.nub_hole_width,
        nub_hole_height_mm=args.nub_hole_height,
    )

    log.info("=" * 60)
    log.info("  ARM CAST GENERATOR")
    log.info("=" * 60)
    log.info(f"  Input:      {config.input_path}")
    log.info(f"  Output:     {config.output_path}")
    log.info(f"  Units:      {config.units}")
    log.info(f"  View:       {config.view}")
    log.info(f"  Debug dir:  {config.debug_dir or '(none)'}")
    log.info(f"  Poisson:    depth={config.poisson_depth}  crop={config.crop_threshold_mm} mm")
    log.info(
        f"  Shell:      voxel={config.voxel_size_mm} mm  "
        f"clearance={config.clearance_mm} mm  thickness={config.thickness_mm} mm"
    )
    log.info(
        f"  Lattice:    spacing={config.perf_spacing_mm} mm  "
        f"rib_width={config.rib_width_mm} mm  "
        f"rim={config.rim_band_mm} mm  seam={config.seam_band_mm} mm"
    )
    if config.split_cast:
        log.info(f"  Split:      enabled")
        log.info(f"  Output top: {config.output_path_top}")
        log.info(f"  Output bot: {config.output_path_bottom}")
        log.info(
            f"  Nubs:       {config.nub_count_per_edge}/edge  "
            f"{config.nub_width_mm}x{config.nub_height_mm} mm  "
            f"hole {config.nub_hole_width_mm}x{config.nub_hole_height_mm} mm"
        )
    log.info("")

    try:
        meshes = run_pipeline(config)

        # Open viewer with all stages if --view
        if config.view:
            log.info("Opening interactive viewer …")
            try:
                from viewer import show_stages

                show_stages(meshes)
            except Exception as e:
                log.warning(f"Viewer failed: {e}")

        log.info("")
        log.info("Pipeline completed successfully.")
        return 0

    except Exception as e:
        log.error(f"Pipeline failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
