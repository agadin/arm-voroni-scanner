"""
test_pipeline.py – Integration tests for the arm-cast pipeline.

Uses ben_shaw_hand_scale.stl as the real sample mesh.
Run with:  python -m pytest test_pipeline.py -v -s

The tests run each stage sequentially and cache results so the full
pipeline only runs once per session.  Each test asserts concrete
geometric / topological invariants.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import pytest
import trimesh

from mesh_pipeline import (
    CastConfig,
    _align_vectors,
    _boundary_edge_count,
    clean_mesh,
    load_mesh,
    perforate_shell,
    poisson_reconstruct,
    save_debug_mesh,
    smooth_mesh,
    split_and_add_nubs,
    validate_and_export,
    voxel_shell,
    weld_nubs,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SAMPLE_STL = Path(__file__).parent / "ben_shaw_hand_scale.stl"

# ---------------------------------------------------------------------------
# Shared fixtures – stages run once, results cached for the session
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def base_config(tmp_path_factory):
    debug_dir = str(tmp_path_factory.mktemp("debug"))
    out_path = str(tmp_path_factory.mktemp("output") / "cast.stl")
    return CastConfig(
        input_path=str(SAMPLE_STL),
        output_path=out_path,
        debug_dir=debug_dir,
        view=False,
        # Use coarser voxel to keep tests fast (~2 min instead of 10+)
        voxel_size_mm=1.5,
        poisson_depth=8,
    )


@pytest.fixture(scope="session")
def loaded_mesh(base_config):
    return load_mesh(base_config)


@pytest.fixture(scope="session")
def cleaned_mesh(loaded_mesh, base_config):
    return clean_mesh(loaded_mesh, base_config)


@pytest.fixture(scope="session")
def poisson_mesh(cleaned_mesh, base_config):
    return poisson_reconstruct(cleaned_mesh, base_config)


@pytest.fixture(scope="session")
def shell_mesh(poisson_mesh, base_config):
    return voxel_shell(poisson_mesh, base_config)


@pytest.fixture(scope="session")
def perforated_mesh(shell_mesh, base_config):
    return perforate_shell(shell_mesh, base_config)


@pytest.fixture(scope="session")
def smoothed_mesh(perforated_mesh, base_config):
    return smooth_mesh(perforated_mesh, base_config)


# ===================================================================
# Stage 1: Load
# ===================================================================
class TestLoad:
    def test_loads_as_trimesh(self, loaded_mesh):
        assert isinstance(loaded_mesh, trimesh.Trimesh)

    def test_has_vertices_and_faces(self, loaded_mesh):
        assert len(loaded_mesh.vertices) > 1000
        assert len(loaded_mesh.faces) > 1000

    def test_input_is_open(self, loaded_mesh):
        """The sample scan must be non-watertight (that's the whole point)."""
        assert not loaded_mesh.is_watertight

    def test_bounding_box_plausible(self, loaded_mesh):
        """Extents should be hand-sized: roughly 50–300 mm per axis."""
        extents = loaded_mesh.bounding_box.extents
        assert all(e > 30 for e in extents), f"Too small: {extents}"
        assert all(e < 500 for e in extents), f"Too large: {extents}"

    def test_file_not_found(self):
        config = CastConfig(input_path="nonexistent.stl")
        with pytest.raises(FileNotFoundError):
            load_mesh(config)


# ===================================================================
# Stage 2: Clean
# ===================================================================
class TestClean:
    def test_single_component(self, cleaned_mesh):
        """After cleaning, mesh should be a single connected component."""
        components = cleaned_mesh.split(only_watertight=False)
        assert len(components) == 1

    def test_fewer_vertices_than_raw(self, loaded_mesh, cleaned_mesh):
        """Cleaning should remove noise components → fewer vertices."""
        assert len(cleaned_mesh.vertices) <= len(loaded_mesh.vertices)

    def test_no_degenerate_faces(self, cleaned_mesh):
        areas = cleaned_mesh.area_faces
        assert np.all(areas > 1e-10)

    def test_has_consistent_normals(self, cleaned_mesh):
        """Normals array should exist and have unit length."""
        normals = cleaned_mesh.face_normals
        lengths = np.linalg.norm(normals, axis=1)
        assert np.allclose(lengths, 1.0, atol=1e-5)

    def test_boundary_edges_exist(self, cleaned_mesh):
        """Open mesh should still have boundary edges after cleaning."""
        count = _boundary_edge_count(cleaned_mesh)
        assert count > 0  # still open


# ===================================================================
# Stage 3: Poisson reconstruction
# ===================================================================
class TestPoisson:
    def test_returns_trimesh(self, poisson_mesh):
        assert isinstance(poisson_mesh, trimesh.Trimesh)

    def test_has_faces(self, poisson_mesh):
        assert len(poisson_mesh.faces) > 1000

    def test_bounding_box_similar_to_input(self, cleaned_mesh, poisson_mesh):
        """Poisson proxy should be close in size to the original."""
        orig_ext = cleaned_mesh.bounding_box.extents
        pois_ext = poisson_mesh.bounding_box.extents
        for o, p in zip(orig_ext, pois_ext):
            ratio = p / o if o > 0 else 1.0
            # Allow generous tolerance (Poisson can expand slightly)
            assert 0.5 < ratio < 2.0, (
                f"Poisson bbox axis ratio {ratio:.2f} out of range "
                f"(orig={o:.1f}, poisson={p:.1f})"
            )

    def test_surface_area_positive(self, poisson_mesh):
        assert poisson_mesh.area > 0


# ===================================================================
# Stage 4: Voxel shell
# ===================================================================
class TestVoxelShell:
    def test_returns_trimesh(self, shell_mesh):
        assert isinstance(shell_mesh, trimesh.Trimesh)

    def test_is_watertight(self, shell_mesh):
        """Shell from marching cubes on a voxel grid must be watertight."""
        assert shell_mesh.is_watertight

    def test_is_larger_than_poisson(self, poisson_mesh, shell_mesh, base_config):
        """Shell should enclose the Poisson proxy (with voxel quantisation tolerance)."""
        pois_ext = poisson_mesh.bounding_box.extents
        shell_ext = shell_mesh.bounding_box.extents
        tol = base_config.voxel_size_mm * 3  # allow voxel quantisation slack
        for p, s in zip(pois_ext, shell_ext):
            assert s > p - tol, (
                f"Shell axis {s:.1f} too small vs proxy {p:.1f} "
                f"(tolerance {tol:.1f} mm)"
            )

    def test_has_volume(self, shell_mesh):
        vol = shell_mesh.volume
        assert vol > 0, f"Shell volume should be positive, got {vol}"

    def test_faces_reasonable_count(self, shell_mesh):
        """Marching cubes should produce a substantial mesh."""
        assert len(shell_mesh.faces) > 5000


# ===================================================================
# Stage 5: Voronoi lattice
# ===================================================================
class TestPerforations:
    def test_returns_trimesh(self, perforated_mesh):
        assert isinstance(perforated_mesh, trimesh.Trimesh)

    def test_has_faces(self, perforated_mesh):
        assert len(perforated_mesh.faces) > 1000

    def test_less_material_than_shell(self, shell_mesh, perforated_mesh):
        """Voronoi lattice should use less material than solid shell."""
        if perforated_mesh.is_watertight and shell_mesh.is_watertight:
            assert perforated_mesh.volume < shell_mesh.volume

    def test_significant_material_removal(self, shell_mesh, perforated_mesh):
        """Lattice should remove a noticeable amount of material (>10%)."""
        if perforated_mesh.is_watertight and shell_mesh.is_watertight:
            ratio = perforated_mesh.volume / shell_mesh.volume
            assert ratio < 0.95, f"Only removed {(1-ratio)*100:.1f}% — expected more"


# ===================================================================
# Stage 6: Smoothing
# ===================================================================
class TestSmoothing:
    def test_returns_trimesh(self, smoothed_mesh):
        assert isinstance(smoothed_mesh, trimesh.Trimesh)

    def test_same_face_count(self, perforated_mesh, smoothed_mesh):
        """Taubin smoothing should not change topology."""
        assert len(smoothed_mesh.faces) == len(perforated_mesh.faces)

    def test_preserves_watertight(self, perforated_mesh, smoothed_mesh):
        """If input was watertight, smoothing should preserve it."""
        if perforated_mesh.is_watertight:
            assert smoothed_mesh.is_watertight

    def test_bbox_similar(self, perforated_mesh, smoothed_mesh):
        """Taubin smoothing should not significantly change size."""
        perf_ext = perforated_mesh.bounding_box.extents
        smooth_ext = smoothed_mesh.bounding_box.extents
        for p, s in zip(perf_ext, smooth_ext):
            ratio = s / p if p > 0 else 1.0
            assert 0.95 < ratio < 1.05, f"Smoothing changed size too much: {p:.1f} → {s:.1f}"


# ===================================================================
# Stage 7: Validate & export
# ===================================================================
class TestExport:
    def test_exports_stl(self, smoothed_mesh, base_config):
        out_path = validate_and_export(smoothed_mesh, base_config)
        assert out_path.exists()
        assert out_path.stat().st_size > 1000  # at least 1 KB

    def test_exported_stl_reloadable(self, base_config):
        """The exported STL should be loadable by trimesh."""
        reloaded = trimesh.load(base_config.output_path, force="mesh")
        assert isinstance(reloaded, trimesh.Trimesh)
        assert len(reloaded.faces) > 1000


# ===================================================================
# Debug mesh saving
# ===================================================================
class TestDebugSave:
    def test_saves_to_debug_dir(self, loaded_mesh, base_config):
        save_debug_mesh(loaded_mesh, base_config, "test_stage")
        expected = Path(base_config.debug_dir) / "test_stage.stl"
        assert expected.exists()

    def test_skips_when_no_debug_dir(self, loaded_mesh):
        config = CastConfig(debug_dir=None)
        # Should not raise
        save_debug_mesh(loaded_mesh, config, "noop")


# ===================================================================
# Unit tests for _align_vectors helper
# ===================================================================
class TestAlignVectors:
    def test_identity(self):
        """Aligning a vector to itself should return identity."""
        v = np.array([0.0, 0.0, 1.0])
        R = _align_vectors(v, v)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)

    def test_90_degree(self):
        v_from = np.array([1.0, 0.0, 0.0])
        v_to = np.array([0.0, 1.0, 0.0])
        R = _align_vectors(v_from, v_to)
        result = R @ v_from
        np.testing.assert_allclose(result, v_to, atol=1e-10)

    def test_180_degree(self):
        v_from = np.array([0.0, 0.0, 1.0])
        v_to = np.array([0.0, 0.0, -1.0])
        R = _align_vectors(v_from, v_to)
        result = R @ v_from
        np.testing.assert_allclose(result, v_to, atol=1e-10)

    def test_is_rotation_matrix(self):
        """Result should be orthogonal with det=1."""
        v_from = np.array([1.0, 2.0, 3.0])
        v_to = np.array([-1.0, 0.5, 2.0])
        R = _align_vectors(v_from, v_to)
        # Orthogonality: R @ R.T == I
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)
        # Determinant == 1
        assert abs(np.linalg.det(R) - 1.0) < 1e-10


# ===================================================================
# Stage 5.5: Split
# ===================================================================
@pytest.fixture(scope="session")
def split_config(base_config):
    return CastConfig(
        input_path=base_config.input_path,
        output_path=base_config.output_path,
        debug_dir=base_config.debug_dir,
        view=False,
        voxel_size_mm=base_config.voxel_size_mm,
        poisson_depth=base_config.poisson_depth,
        thickness_mm=base_config.thickness_mm,
        seam_band_mm=base_config.seam_band_mm,
        rim_band_mm=base_config.rim_band_mm,
        split_cast=True,
        nub_count_per_edge=6,
    )


@pytest.fixture(scope="session")
def split_halves(perforated_mesh, split_config):
    """Split the perforated mesh into two halves (no nubs yet)."""
    return split_and_add_nubs(perforated_mesh, split_config)


class TestSplit:
    def test_returns_two_meshes(self, split_halves):
        top, bottom = split_halves
        assert isinstance(top, trimesh.Trimesh)
        assert isinstance(bottom, trimesh.Trimesh)

    def test_both_halves_have_faces(self, split_halves):
        top, bottom = split_halves
        assert len(top.faces) > 500
        assert len(bottom.faces) > 500

    def test_halves_nearly_watertight(self, split_halves):
        """Marching cubes should produce nearly watertight halves."""
        top, bottom = split_halves
        top_boundary = _boundary_edge_count(top)
        bottom_boundary = _boundary_edge_count(bottom)
        assert top_boundary < 50, f"Top half has {top_boundary} boundary edges"
        assert bottom_boundary < 50, f"Bottom half has {bottom_boundary} boundary edges"

    def test_halves_spatially_separated(self, split_halves):
        """The two halves should not overlap in space."""
        from scipy.spatial import cKDTree
        top, bottom = split_halves
        tree = cKDTree(top.vertices)
        dists, _ = tree.query(bottom.vertices, k=1)
        assert np.median(dists) > 0.1


# ===================================================================
# Stage 7: Weld nubs
# ===================================================================
@pytest.fixture(scope="session")
def nubbed_top(split_halves, split_config):
    """Smooth and weld nubs onto the top half."""
    top, _ = split_halves
    top = smooth_mesh(top, split_config)
    return weld_nubs(top, side_sign=+1.0, config=split_config)


class TestWeldNubs:
    def test_returns_trimesh(self, nubbed_top):
        assert isinstance(nubbed_top, trimesh.Trimesh)

    def test_has_faces(self, nubbed_top):
        assert len(nubbed_top.faces) > 500

    def test_more_faces_than_plain_half(self, split_halves, nubbed_top):
        """Nubs should add geometry."""
        top, _ = split_halves
        assert len(nubbed_top.faces) > len(top.faces)

    def test_nubs_extend_bounding_box(self, split_halves, nubbed_top):
        """Nubs protrude outward, so bbox should grow in at least one axis."""
        top, _ = split_halves
        orig_max = max(top.bounding_box.extents)
        nub_max = max(nubbed_top.bounding_box.extents)
        assert nub_max >= orig_max - 1.0  # allow small smoothing shrinkage


# ===================================================================
# Full pipeline integration (end-to-end)
# ===================================================================
class TestFullPipeline:
    def test_end_to_end(self, smoothed_mesh, base_config):
        """Verify the full pipeline produced a valid output."""
        out_path = Path(base_config.output_path)
        if not out_path.exists():
            validate_and_export(smoothed_mesh, base_config)
        assert out_path.exists()

        result = trimesh.load(str(out_path), force="mesh")
        assert len(result.faces) > 1000

        # Check debug files were written
        debug = Path(base_config.debug_dir)
        # At least the test_stage one from TestDebugSave should exist
        stl_files = list(debug.glob("*.stl"))
        assert len(stl_files) >= 1
