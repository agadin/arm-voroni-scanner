"""
server.py – Lightweight Flask API wrapping the arm-cast pipeline.

Endpoints
---------
    GET  /health   → {"status": "ok"}
    POST /process  → upload STL, receive processed cast STL (or ZIP if split)
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
import zipfile

from flask import Flask, jsonify, request, send_file

from mesh_pipeline import CastConfig, run_pipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload limit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def _form_float(name: str, default: float, min_val: float | None = None) -> float:
    """Extract a float from form data with optional minimum."""
    val = float(request.form.get(name, default))
    if min_val is not None and val < min_val:
        val = min_val
    return val


def _form_int(name: str, default: int) -> int:
    return int(request.form.get(name, default))


def _form_bool(name: str, default: bool = False) -> bool:
    return request.form.get(name, str(default)).lower() in ("true", "1", "yes")


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/process", methods=["POST"])
def process():
    if "file" not in request.files:
        return jsonify(error="No file uploaded. Send a 'file' field with your STL."), 400

    uploaded = request.files["file"]
    if uploaded.filename == "":
        return jsonify(error="Empty filename."), 400

    split = _form_bool("split")

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.stl")
        output_path = os.path.join(tmpdir, "cast.stl")
        top_path = os.path.join(tmpdir, "cast_top.stl")
        bottom_path = os.path.join(tmpdir, "cast_bottom.stl")

        uploaded.save(input_path)

        config = CastConfig(
            input_path=input_path,
            output_path=output_path,
            output_path_top=top_path,
            output_path_bottom=bottom_path,
            units=request.form.get("units", "mm"),
            debug_dir=None,
            view=False,
            poisson_depth=_form_int("poisson_depth", 9),
            crop_threshold_mm=_form_float("crop_threshold", 8.0),
            voxel_size_mm=_form_float("voxel_size", 0.8, min_val=0.5),
            clearance_mm=_form_float("clearance", 3.0),
            thickness_mm=_form_float("thickness", 4.0),
            perf_spacing_mm=_form_float("perf_spacing", 12.0),
            rib_width_mm=_form_float("rib_width", 2.5),
            rim_band_mm=_form_float("rim_band", 15.0),
            seam_band_mm=_form_float("seam_band", 20.0),
            split_cast=split,
            nub_count_per_edge=_form_int("nub_count", 6),
            nub_width_mm=_form_float("nub_width", 12.0),
            nub_height_mm=_form_float("nub_height", 8.0),
            nub_hole_width_mm=_form_float("nub_hole_width", 4.0),
            nub_hole_height_mm=_form_float("nub_hole_height", 6.0),
        )

        log.info("Starting pipeline for uploaded file: %s", uploaded.filename)

        try:
            run_pipeline(config)
        except Exception:
            log.exception("Pipeline failed")
            return jsonify(error="Pipeline processing failed."), 500

        if split:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(top_path, "cast_top.stl")
                zf.write(bottom_path, "cast_bottom.stl")
            buf.seek(0)
            return send_file(
                buf,
                mimetype="application/zip",
                as_attachment=True,
                download_name="cast_split.zip",
            )

        return send_file(
            output_path,
            mimetype="application/octet-stream",
            as_attachment=True,
            download_name="cast.stl",
        )
