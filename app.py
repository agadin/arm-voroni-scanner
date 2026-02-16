"""
app.py – Gradio UI for the arm-cast pipeline (Hugging Face Spaces).

Upload a 3D arm scan → get a printable cast STL with Voronoi perforations.
"""

from __future__ import annotations

import logging
import os
import tempfile
import zipfile

import gradio as gr

from mesh_pipeline import CastConfig, run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def process_scan(
    input_file: str,
    units: str,
    voxel_size: float,
    clearance: float,
    thickness: float,
    perf_spacing: float,
    rib_width: float,
    rim_band: float,
    seam_band: float,
    split: bool,
    poisson_depth: int,
    progress=gr.Progress(track_tqdm=False),
) -> str:
    """Run the cast pipeline and return path to the output file."""
    if input_file is None:
        raise gr.Error("Please upload a mesh file (STL, OBJ, or PLY).")

    voxel_size = max(voxel_size, 0.5)  # prevent OOM from tiny voxels

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "cast.stl")
        top_path = os.path.join(tmpdir, "cast_top.stl")
        bottom_path = os.path.join(tmpdir, "cast_bottom.stl")

        config = CastConfig(
            input_path=input_file,
            output_path=output_path,
            output_path_top=top_path,
            output_path_bottom=bottom_path,
            units=units,
            debug_dir=None,
            view=False,
            poisson_depth=poisson_depth,
            voxel_size_mm=voxel_size,
            clearance_mm=clearance,
            thickness_mm=thickness,
            perf_spacing_mm=perf_spacing,
            rib_width_mm=rib_width,
            rim_band_mm=rim_band,
            seam_band_mm=seam_band,
            split_cast=split,
        )

        progress(0.0, desc="Starting pipeline...")
        log.info("Processing: %s", input_file)

        try:
            run_pipeline(config)
        except Exception as e:
            log.exception("Pipeline failed")
            raise gr.Error(f"Pipeline failed: {e}")

        # Copy result out of tmpdir (Gradio needs a persistent path)
        result_dir = tempfile.mkdtemp()

        if split:
            zip_path = os.path.join(result_dir, "cast_split.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(top_path, "cast_top.stl")
                zf.write(bottom_path, "cast_bottom.stl")
            return zip_path
        else:
            final_path = os.path.join(result_dir, "cast.stl")
            os.rename(output_path, final_path)
            return final_path


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Arm Cast Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Arm Cast Generator
        Upload a 3D arm scan (STL, OBJ, or PLY) and generate a printable cast
        with breathable Voronoi perforations.

        **How it works:** Your scan goes through a 6-stage pipeline —
        cleaning, Poisson reconstruction, voxel shelling, Voronoi perforation,
        smoothing, and export. Processing typically takes 3-5 minutes.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_file = gr.File(
                label="Upload 3D scan",
                file_types=[".stl", ".obj", ".ply"],
                type="filepath",
            )

            with gr.Accordion("Settings", open=False):
                units = gr.Dropdown(
                    choices=["mm", "m"],
                    value="mm",
                    label="Input units",
                )
                split = gr.Checkbox(
                    value=False,
                    label="Split into two halves (with zip-tie nubs)",
                )

                gr.Markdown("**Shell geometry**")
                voxel_size = gr.Slider(
                    0.5, 2.0, value=0.8, step=0.1,
                    label="Voxel size (mm) — smaller = higher quality, slower",
                )
                clearance = gr.Slider(
                    1.0, 8.0, value=3.0, step=0.5,
                    label="Clearance gap (mm)",
                )
                thickness = gr.Slider(
                    2.0, 8.0, value=4.0, step=0.5,
                    label="Wall thickness (mm)",
                )

                gr.Markdown("**Perforation pattern**")
                perf_spacing = gr.Slider(
                    6.0, 25.0, value=12.0, step=1.0,
                    label="Cell spacing (mm)",
                )
                rib_width = gr.Slider(
                    1.0, 5.0, value=2.5, step=0.5,
                    label="Rib width (mm)",
                )
                rim_band = gr.Slider(
                    5.0, 30.0, value=15.0, step=1.0,
                    label="Rim band — no perforations near edges (mm)",
                )
                seam_band = gr.Slider(
                    5.0, 40.0, value=20.0, step=1.0,
                    label="Seam band — no perforations along seam (mm)",
                )

                gr.Markdown("**Advanced**")
                poisson_depth = gr.Slider(
                    6, 12, value=9, step=1,
                    label="Poisson depth (higher = finer reconstruction)",
                )

            run_btn = gr.Button("Generate Cast", variant="primary", size="lg")

        with gr.Column(scale=1):
            output_file = gr.File(label="Download result")

    run_btn.click(
        fn=process_scan,
        inputs=[
            input_file, units, voxel_size, clearance, thickness,
            perf_spacing, rib_width, rim_band, seam_band, split,
            poisson_depth,
        ],
        outputs=output_file,
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
