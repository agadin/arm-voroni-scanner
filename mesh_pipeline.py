"""
mesh_pipeline.py – All pipeline stages for arm-cast generation.

Pipeline: Load → Clean → Poisson Proxy → Voxel Shell → Perforate → Validate/Export

Why Poisson → Voxel Shelling?
  Arm scans are open meshes. Poisson reconstruction converts noisy point data
  into a smooth watertight surface. Voxel morphology (dilation/erosion on a
  binary 3D grid) then creates a shell with *guaranteed* watertightness — no
  self-intersections possible. Marching cubes extracts the final surface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class CastConfig:
    """All tunable parameters for the cast-generation pipeline."""

    # I/O
    input_path: str = ""
    output_path: str = "cast.stl"
    units: str = "mm"
    debug_dir: Optional[str] = None
    view: bool = False

    # Stage 3 – Poisson reconstruction
    poisson_depth: int = 9
    poisson_samples: int = 200_000
    poisson_knn: int = 30
    poisson_orient_k: int = 100
    crop_threshold_mm: float = 8.0

    # Stage 4 – Voxel shell
    voxel_size_mm: float = 0.8
    clearance_mm: float = 3.0
    thickness_mm: float = 4.0
    shell_smooth_iterations: int = 3
    shell_smooth_lambda: float = 0.5

    # Stage 5 – Voronoi lattice
    perf_spacing_mm: float = 12.0
    rib_width_mm: float = 2.5
    rim_band_mm: float = 15.0
    seam_band_mm: float = 20.0

    # Stage 5.5 – Split & zip-tie nubs
    split_cast: bool = False
    nub_count_per_edge: int = 6
    nub_width_mm: float = 12.0
    nub_height_mm: float = 8.0
    nub_hole_width_mm: float = 4.0
    nub_hole_height_mm: float = 6.0
    output_path_top: str = "cast_top.stl"
    output_path_bottom: str = "cast_bottom.stl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _print_diagnostics(mesh: trimesh.Trimesh, label: str) -> None:
    """Log mesh diagnostics."""
    bb = mesh.bounding_box.extents
    log.info(
        f"[{label}] verts={len(mesh.vertices):,}  faces={len(mesh.faces):,}  "
        f"bbox={bb[0]:.1f}×{bb[1]:.1f}×{bb[2]:.1f} mm  "
        f"watertight={mesh.is_watertight}"
    )


def _boundary_edge_count(mesh: trimesh.Trimesh) -> int:
    """Count edges that belong to exactly one face (boundary edges)."""
    edges_sorted = np.sort(mesh.edges, axis=1)
    # Group identical edges
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    return int(np.sum(counts == 1))


def save_debug_mesh(
    mesh: trimesh.Trimesh, config: CastConfig, stage_name: str
) -> None:
    """Save intermediate mesh to debug directory if configured."""
    if config.debug_dir is None:
        return
    debug_path = Path(config.debug_dir)
    debug_path.mkdir(parents=True, exist_ok=True)
    filename = debug_path / f"{stage_name}.stl"
    mesh.export(str(filename), file_type="stl")
    log.info(f"  → debug mesh saved: {filename}")


# ---------------------------------------------------------------------------
# Stage 1: Load
# ---------------------------------------------------------------------------
def load_mesh(config: CastConfig) -> trimesh.Trimesh:
    """Load a 3D mesh from file and normalise to millimetres."""
    path = Path(config.input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input mesh not found: {path}")

    log.info(f"Loading mesh from {path} …")
    mesh = trimesh.load(str(path), force="mesh")

    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(
            f"Could not load {path} as a single triangle mesh "
            f"(got {type(mesh).__name__})."
        )

    if config.units == "m":
        log.info("  Converting from metres to millimetres (×1000).")
        mesh.vertices *= 1000.0

    _print_diagnostics(mesh, "loaded")
    return mesh


# ---------------------------------------------------------------------------
# Stage 2: Clean
# ---------------------------------------------------------------------------
def clean_mesh(mesh: trimesh.Trimesh, config: CastConfig) -> trimesh.Trimesh:
    """Keep largest component, merge vertices, remove degenerates, fix normals."""
    log.info("Cleaning mesh …")

    # Keep largest connected component
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        components.sort(key=lambda c: len(c.faces), reverse=True)
        log.info(
            f"  Found {len(components)} components – keeping largest "
            f"({len(components[0].faces):,} faces)."
        )
        mesh = components[0]

    # Merge close vertices
    mesh.merge_vertices()

    # Remove degenerate (zero-area) faces
    face_areas = mesh.area_faces
    degenerate_mask = face_areas < 1e-10
    if degenerate_mask.any():
        log.info(f"  Removing {degenerate_mask.sum():,} degenerate faces.")
        mesh.update_faces(~degenerate_mask)

    # Fix normals (consistent winding + outward-facing)
    mesh.fix_normals()

    boundary_edges = _boundary_edge_count(mesh)
    log.info(f"  Boundary edges: {boundary_edges:,}")

    # --- detect scan gap direction for robust split plane ---
    # Boundary edges mark the opening in the partial arm scan.
    # The average direction from mesh centroid to boundary vertices
    # points toward the gap — this becomes seam_dir for splitting.
    if boundary_edges > 0:
        edges_sorted = np.sort(mesh.edges, axis=1)
        _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
        unique_edges = np.unique(edges_sorted, axis=0)
        boundary_mask = counts == 1
        boundary_vert_ids = np.unique(unique_edges[boundary_mask])
        boundary_verts = mesh.vertices[boundary_vert_ids]

        gap_center = boundary_verts.mean(axis=0)
        gap_vec = gap_center - mesh.centroid
        # Remove arm-axis component (PCA longest axis) so seam_dir
        # is perpendicular to the arm axis.
        coords = mesh.vertices - mesh.centroid
        cov = np.cov(coords.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        arm_axis = eigenvectors[:, np.argmax(eigenvalues)]
        arm_axis = arm_axis / np.linalg.norm(arm_axis)
        gap_vec = gap_vec - np.dot(gap_vec, arm_axis) * arm_axis
        gap_norm = np.linalg.norm(gap_vec)
        if gap_norm > 1e-6:
            gap_dir = gap_vec / gap_norm
            mesh.metadata["_gap_dir"] = gap_dir
            log.info(
                f"  Gap direction: [{gap_dir[0]:.3f}, {gap_dir[1]:.3f}, {gap_dir[2]:.3f}]"
            )

    _print_diagnostics(mesh, "cleaned")
    return mesh


# ---------------------------------------------------------------------------
# Stage 3: Poisson watertight proxy
# ---------------------------------------------------------------------------
def poisson_reconstruct(
    mesh: trimesh.Trimesh, config: CastConfig
) -> trimesh.Trimesh:
    """Create a watertight proxy mesh via Poisson Surface Reconstruction."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    log.info("Running Poisson surface reconstruction …")

    # --- sample points from the input mesh surface ---
    n_samples = min(config.poisson_samples, len(mesh.vertices) * 10)
    n_samples = max(n_samples, 50_000)
    points, _ = trimesh.sample.sample_surface(mesh, count=n_samples)
    log.info(f"  Sampled {len(points):,} surface points.")

    # --- build Open3D point cloud with normals ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=config.poisson_knn)
    )

    # Orient normals consistently (Riemannian graph – works for tubular shapes)
    pcd.orient_normals_consistent_tangent_plane(k=config.poisson_orient_k)

    # --- Poisson reconstruction ---
    log.info(f"  Poisson depth={config.poisson_depth} …")
    poisson_mesh, densities = (
        o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=config.poisson_depth
        )
    )
    log.info(
        f"  Poisson result: {len(poisson_mesh.vertices):,} verts, "
        f"{len(poisson_mesh.triangles):,} faces."
    )

    # --- crop balloon artifacts ---
    log.info(
        f"  Cropping balloon artifacts (threshold={config.crop_threshold_mm} mm) …"
    )
    original_tree = cKDTree(points)
    poisson_verts = np.asarray(poisson_mesh.vertices)
    distances, _ = original_tree.query(poisson_verts)

    keep_mask = distances <= config.crop_threshold_mm
    # Use Open3D vertex removal (handles face re-indexing)
    remove_mask = ~keep_mask
    poisson_mesh.remove_vertices_by_mask(remove_mask)
    log.info(
        f"  After cropping: {len(poisson_mesh.vertices):,} verts, "
        f"{len(poisson_mesh.triangles):,} faces."
    )

    # --- convert to trimesh ---
    result = trimesh.Trimesh(
        vertices=np.asarray(poisson_mesh.vertices),
        faces=np.asarray(poisson_mesh.triangles),
        process=True,
    )

    # Attempt to close any holes left by cropping
    if not result.is_watertight:
        log.warning("  Poisson proxy is not watertight after cropping – attempting hole fill …")
        trimesh.repair.fill_holes(result)
        trimesh.repair.fix_winding(result)
        trimesh.repair.fix_normals(result)
        if result.is_watertight:
            log.info("  Hole fill succeeded – mesh is now watertight.")
        else:
            log.warning(
                "  Proxy still not watertight. "
                "Voxel shelling will handle this."
            )

    # If Poisson produced an inverted mesh (negative volume), flip it
    if result.is_watertight and result.volume < 0:
        result.invert()
        log.info("  Flipped inverted normals.")

    # Forward gap direction from cleaned mesh
    if "_gap_dir" in mesh.metadata:
        result.metadata["_gap_dir"] = mesh.metadata["_gap_dir"]

    _print_diagnostics(result, "poisson_proxy")
    return result


# ---------------------------------------------------------------------------
# Stage 4: Voxel shell
# ---------------------------------------------------------------------------
def voxel_shell(mesh: trimesh.Trimesh, config: CastConfig) -> trimesh.Trimesh:
    """Create a hollow shell that expands only *outward* from the scan surface.

    Works with open/partial scans (e.g. 80 % wrap around an arm, open at
    both ends).  Uses vertex normals from the Poisson proxy to determine
    the outward direction, so the inner wall of the cast sits snug against
    the original arm surface and material is only added outward.
    """
    from scipy.ndimage import binary_dilation
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    from skimage.morphology import ball

    log.info("Creating voxel shell …")
    pitch = config.voxel_size_mm
    log.info(f"  Voxel size: {pitch} mm")

    # --- voxelise the proxy mesh (surface voxels only) ---
    log.info("  Voxelising surface …")
    vox = mesh.voxelized(pitch)
    surface = vox.matrix  # 3D boolean array – surface voxels only
    log.info(
        f"  Voxel grid shape: {surface.shape}  "
        f"({surface.sum():,} surface voxels)"
    )

    # --- structuring element radii ---
    clearance_r = max(1, int(round(config.clearance_mm / pitch)))
    thickness_r = max(1, int(round(config.thickness_mm / pitch)))
    total_r = clearance_r + thickness_r
    log.info(
        f"  Clearance radius: {clearance_r} voxels ({clearance_r * pitch:.1f} mm)  "
        f"Thickness radius: {thickness_r} voxels ({thickness_r * pitch:.1f} mm)"
    )

    # --- dilate to get full candidate envelope ---
    log.info("  Dilating for candidate envelope …")
    full_dilated = binary_dilation(surface, structure=ball(total_r))

    # --- classify each dilated voxel as inward or outward ---
    # Use signed distance: positive = outward (normal side), negative = inward
    log.info("  Computing signed distances (outward-only expansion) …")
    origin = np.array(vox.transform[:3, 3])

    all_idx = np.argwhere(full_dilated)
    all_coords = (all_idx * pitch + origin).astype(np.float64)

    mesh_tree = cKDTree(mesh.vertices)
    all_dists, all_nearest = mesh_tree.query(all_coords)

    # Signed distance via dot product with vertex normal
    displacement = all_coords - mesh.vertices[all_nearest]
    normals = mesh.vertex_normals[all_nearest]
    dots = np.sum(displacement * normals, axis=1)
    signed_dist = np.where(dots >= 0, all_dists, -all_dists)

    # --- shell = outward voxels in [clearance, clearance + thickness] ---
    shell_mask = (
        (signed_dist >= config.clearance_mm)
        & (signed_dist <= config.clearance_mm + config.thickness_mm)
    )
    log.info(f"  Shell voxels: {shell_mask.sum():,}")

    shell_vol = np.zeros_like(surface)
    shell_indices = all_idx[shell_mask]
    shell_vol[shell_indices[:, 0], shell_indices[:, 1], shell_indices[:, 2]] = True

    # --- extract mesh from voxel grid ---
    shell_mesh = _voxels_to_mesh(shell_vol, origin, pitch, config)
    _print_diagnostics(shell_mesh, "shell")

    # Store voxel data as metadata so perforate_shell can reuse it
    shell_mesh.metadata["_shell_vol"] = shell_vol
    shell_mesh.metadata["_voxel_origin"] = origin
    shell_mesh.metadata["_voxel_pitch"] = pitch

    # Forward gap direction from earlier stages
    if "_gap_dir" in mesh.metadata:
        shell_mesh.metadata["_gap_dir"] = mesh.metadata["_gap_dir"]

    return shell_mesh


def _voxels_to_mesh(
    vol: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    config: CastConfig,
) -> trimesh.Trimesh:
    """Convert a boolean voxel grid to a smoothed trimesh via marching cubes."""
    from skimage.measure import marching_cubes

    # Pad with zeros so marching cubes closes the surface
    padded = np.pad(vol, pad_width=1, mode="constant", constant_values=False)

    verts, faces, _, _ = marching_cubes(
        padded.astype(np.float32),
        level=0.5,
        spacing=(pitch, pitch, pitch),
    )
    # Transform back to world coordinates (subtract 1 voxel for padding)
    verts = verts + origin - pitch

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    mesh.fix_normals()

    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()

    # Laplacian smoothing to reduce staircase artefacts
    if config.shell_smooth_iterations > 0:
        trimesh.smoothing.filter_laplacian(
            mesh,
            iterations=config.shell_smooth_iterations,
            lamb=config.shell_smooth_lambda,
        )
        mesh.fix_normals()

    return mesh


# ---------------------------------------------------------------------------
# Stage 5: Perforations
# ---------------------------------------------------------------------------
def perforate_shell(
    shell: trimesh.Trimesh, config: CastConfig
) -> trimesh.Trimesh:
    """Create organic Voronoi structural ribbing on the shell.

    Instead of punching holes through a solid shell, this works in voxel
    space to carve out Voronoi cells — keeping only the cell *boundaries*
    as thickened ribs.  The result is an organic lattice where the ribs ARE
    the cast material and the cell interiors are open, similar to
    nTopology-style structural ribbing.

    Rim bands at the proximal/distal ends remain solid for structural
    integrity and comfortable edges.
    """
    from scipy.spatial import cKDTree

    log.info("Generating Voronoi lattice ribbing …")

    # --- determine arm axis via PCA (for rim / seam exclusion) ---
    centroid = shell.centroid
    coords = shell.vertices - centroid
    cov = np.cov(coords.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    arm_axis = eigenvectors[:, np.argmax(eigenvalues)]
    arm_axis = arm_axis / np.linalg.norm(arm_axis)
    log.info(f"  Arm axis: [{arm_axis[0]:.3f}, {arm_axis[1]:.3f}, {arm_axis[2]:.3f}]")

    # Arm-axis projections for rim exclusion
    projections_along = coords @ arm_axis
    z_min, z_max = projections_along.min(), projections_along.max()
    z_safe_min = z_min + config.rim_band_mm
    z_safe_max = z_max - config.rim_band_mm
    arm_length = z_max - z_min
    log.info(f"  Arm length: {arm_length:.1f} mm, safe zone: [{z_safe_min:.1f}, {z_safe_max:.1f}]")

    # Seam plane direction: use the detected scan gap if available,
    # otherwise fall back to an arbitrary perpendicular.
    gap_dir = shell.metadata.get("_gap_dir")
    if gap_dir is not None:
        gap_dir = np.asarray(gap_dir, dtype=np.float64)
        # Ensure it's perpendicular to arm_axis
        gap_dir = gap_dir - np.dot(gap_dir, arm_axis) * arm_axis
        gap_norm = np.linalg.norm(gap_dir)
        if gap_norm > 1e-6:
            seam_dir = gap_dir / gap_norm
            log.info(f"  Seam dir from scan gap: [{seam_dir[0]:.3f}, {seam_dir[1]:.3f}, {seam_dir[2]:.3f}]")
        else:
            log.warning("  Gap direction degenerate — using arbitrary seam dir.")
            arbitrary = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(arm_axis, arbitrary)) > 0.9:
                arbitrary = np.array([0.0, 1.0, 0.0])
            seam_dir = np.cross(arm_axis, arbitrary)
            seam_dir = seam_dir / np.linalg.norm(seam_dir)
    else:
        log.warning("  No gap direction detected — using arbitrary seam dir.")
        arbitrary = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(arm_axis, arbitrary)) > 0.9:
            arbitrary = np.array([0.0, 1.0, 0.0])
        seam_dir = np.cross(arm_axis, arbitrary)
        seam_dir = seam_dir / np.linalg.norm(seam_dir)

    # --- retrieve shell voxel grid from voxel_shell() metadata ---
    pitch = config.voxel_size_mm
    shell_vol = shell.metadata.get("_shell_vol")
    origin = shell.metadata.get("_voxel_origin")

    if shell_vol is None or origin is None:
        log.warning("  No voxel data in shell metadata — cannot create lattice.")
        log.warning("  Returning shell unchanged.")
        return shell

    origin = np.asarray(origin)
    log.info(f"  Shell voxel grid: {shell_vol.shape}, {shell_vol.sum():,} voxels")

    # Get coordinates of all occupied voxels
    shell_idx = np.argwhere(shell_vol)
    shell_coords = (shell_idx * pitch + origin).astype(np.float64)
    log.info(f"  Shell voxel coords: {len(shell_coords):,}")

    # --- estimate how many seed points we need ---
    surface_area = shell.area
    cell_area = config.perf_spacing_mm ** 2 * np.sqrt(3) / 2.0  # hex cell
    n_seeds = max(20, int(surface_area / cell_area * 1.2))
    log.info(f"  Surface area: {surface_area:.0f} mm²,  seed count: {n_seeds}")

    # --- sample seed points on the shell surface ---
    seed_points, _ = trimesh.sample.sample_surface(shell, count=n_seeds)

    # --- Lloyd relaxation for even spacing ---
    log.info("  Lloyd relaxation (5 iterations) …")
    n_ref = max(n_seeds * 10, 50_000)
    ref_points, _ = trimesh.sample.sample_surface(shell, count=n_ref)
    ref_tree = cKDTree(ref_points)

    for iteration in range(5):
        _, labels = cKDTree(seed_points).query(ref_points)
        new_seeds = np.empty_like(seed_points)
        for i in range(len(seed_points)):
            mask = labels == i
            if mask.any():
                new_seeds[i] = ref_points[mask].mean(axis=0)
            else:
                new_seeds[i] = seed_points[i]
        _, snap_idx = ref_tree.query(new_seeds)
        seed_points = ref_points[snap_idx]

    log.info(f"  Relaxed {len(seed_points)} seed points on surface.")

    # --- assign each shell voxel to its nearest Voronoi seed ---
    log.info("  Computing Voronoi cell assignments …")
    seed_tree = cKDTree(seed_points)
    dist_1st, label_1st = seed_tree.query(shell_coords, k=1)
    # Also get distance to 2nd-nearest seed (for boundary detection)
    dist_both, _ = seed_tree.query(shell_coords, k=2)
    dist_2nd = dist_both[:, 1]

    # A voxel is on a Voronoi boundary when it's roughly equidistant from
    # its two nearest seeds.  The "boundary width" in 3D corresponds to
    # rib_width_mm / 2 on each side.
    half_rib = config.rib_width_mm / 2.0
    # Boundary criterion: difference between 2nd and 1st nearest seed < rib_width
    # This creates thickened ribs along every Voronoi edge.
    boundary_diff = dist_2nd - dist_1st
    is_rib = boundary_diff < config.rib_width_mm

    log.info(f"  Rib voxels (boundary): {is_rib.sum():,} / {len(shell_coords):,}")

    # --- determine which voxels are in the solid rim bands ---
    voxel_offsets = shell_coords - centroid
    voxel_z = voxel_offsets @ arm_axis
    voxel_seam = voxel_offsets @ seam_dir
    seam_half_width = config.seam_band_mm / 2.0

    is_rim = (voxel_z < z_safe_min) | (voxel_z > z_safe_max)
    is_seam = np.abs(voxel_seam) < seam_half_width

    # Keep voxel if: it's a rib boundary OR it's in a rim/seam band
    keep_voxel = is_rib | is_rim | is_seam
    log.info(
        f"  Keeping: {keep_voxel.sum():,} voxels "
        f"(ribs={is_rib.sum():,}, rims={is_rim.sum():,}, seam={is_seam.sum():,})"
    )

    # --- build output voxel volume ---
    lattice_vol = np.zeros_like(shell_vol, dtype=bool)
    kept_idx = shell_idx[keep_voxel]
    lattice_vol[kept_idx[:, 0], kept_idx[:, 1], kept_idx[:, 2]] = True

    log.info(f"  Lattice voxels: {lattice_vol.sum():,} / {shell_vol.sum():,} shell voxels")

    # --- extract mesh ---
    result = _voxels_to_mesh(lattice_vol, origin, pitch, config)

    _print_diagnostics(result, "lattice")

    # Store voxel/geometry data for the split stage
    result.metadata["_lattice_vol"] = lattice_vol
    result.metadata["_voxel_origin"] = origin
    result.metadata["_voxel_pitch"] = pitch
    result.metadata["_centroid"] = centroid
    result.metadata["_arm_axis"] = arm_axis
    result.metadata["_seam_dir"] = seam_dir
    result.metadata["_z_safe_min"] = z_safe_min
    result.metadata["_z_safe_max"] = z_safe_max

    return result


# ---------------------------------------------------------------------------
# Stage 5.5: Split & zip-tie nubs
# ---------------------------------------------------------------------------
def _add_oriented_box_voxels(
    vol: np.ndarray,
    center: np.ndarray,
    axes: np.ndarray,
    half_extents: np.ndarray,
    origin: np.ndarray,
    pitch: float,
    value: bool = True,
) -> None:
    """Set/clear voxels inside an arbitrarily oriented box.

    Parameters
    ----------
    vol : 3D boolean array (modified in-place)
    center : (3,) world-space centre of the box
    axes : (3, 3) – rows are orthogonal unit directions
    half_extents : (3,) – half-size along each axis (mm)
    origin : voxel grid origin in world coords
    pitch : voxel size in mm
    value : True to fill, False to carve
    """
    # Compute 8 corners of the oriented box
    corners = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = (center
                     + sx * half_extents[0] * axes[0]
                     + sy * half_extents[1] * axes[1]
                     + sz * half_extents[2] * axes[2])
                corners.append(c)
    corners = np.array(corners)

    # Axis-aligned bounding box in voxel indices
    vox_corners = ((corners - origin) / pitch).astype(int)
    ijk_min = np.maximum(vox_corners.min(axis=0), 0)
    ijk_max = np.minimum(vox_corners.max(axis=0), np.array(vol.shape) - 1)

    # Generate candidate voxels in that AABB
    ii = np.arange(ijk_min[0], ijk_max[0] + 1)
    jj = np.arange(ijk_min[1], ijk_max[1] + 1)
    kk = np.arange(ijk_min[2], ijk_max[2] + 1)
    if len(ii) == 0 or len(jj) == 0 or len(kk) == 0:
        return
    gi, gj, gk = np.meshgrid(ii, jj, kk, indexing="ij")
    candidates = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=-1)

    # World coordinates of candidate voxel centres
    world = candidates * pitch + origin

    # Test containment: project onto each box axis
    offsets = world - center
    mask = np.ones(len(offsets), dtype=bool)
    for ax_idx in range(3):
        proj = np.abs(offsets @ axes[ax_idx])
        mask &= proj <= half_extents[ax_idx]

    inside_idx = candidates[mask]
    if len(inside_idx) > 0:
        vol[inside_idx[:, 0], inside_idx[:, 1], inside_idx[:, 2]] = value


def split_and_add_nubs(
    lattice_mesh: trimesh.Trimesh, config: CastConfig
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Split the lattice cast into two clamshell halves.

    Operates in voxel space for clean topology.  Nubs are added later
    (after smoothing) by ``weld_nubs`` so they sit flush against the
    actual cast surface.

    Returns (top_half_mesh, bottom_half_mesh).
    """
    log.info("Splitting cast into two halves …")

    # --- retrieve voxel/geometry data from perforate_shell ---
    lattice_vol = lattice_mesh.metadata.get("_lattice_vol")
    origin = lattice_mesh.metadata.get("_voxel_origin")
    pitch = lattice_mesh.metadata.get("_voxel_pitch")
    centroid = lattice_mesh.metadata.get("_centroid")
    arm_axis = lattice_mesh.metadata.get("_arm_axis")
    seam_dir = lattice_mesh.metadata.get("_seam_dir")
    z_safe_min = lattice_mesh.metadata.get("_z_safe_min")
    z_safe_max = lattice_mesh.metadata.get("_z_safe_max")

    if lattice_vol is None or origin is None:
        raise RuntimeError(
            "Cannot split: no voxel data in lattice mesh metadata. "
            "Run perforate_shell() first."
        )

    origin = np.asarray(origin, dtype=np.float64)
    centroid = np.asarray(centroid, dtype=np.float64)
    arm_axis = np.asarray(arm_axis, dtype=np.float64)
    seam_dir = np.asarray(seam_dir, dtype=np.float64)

    log.info(f"  Lattice voxels: {lattice_vol.sum():,}")

    # --- classify occupied voxels by side of seam plane ---
    occ_idx = np.argwhere(lattice_vol)
    occ_coords = (occ_idx * pitch + origin).astype(np.float64)
    occ_seam = (occ_coords - centroid) @ seam_dir

    mask_a = occ_seam >= 0
    mask_b = occ_seam < 0

    half_a_vol = np.zeros_like(lattice_vol)
    half_b_vol = np.zeros_like(lattice_vol)

    idx_a = occ_idx[mask_a]
    idx_b = occ_idx[mask_b]
    half_a_vol[idx_a[:, 0], idx_a[:, 1], idx_a[:, 2]] = True
    half_b_vol[idx_b[:, 0], idx_b[:, 1], idx_b[:, 2]] = True

    log.info(f"  Half A voxels: {half_a_vol.sum():,}")
    log.info(f"  Half B voxels: {half_b_vol.sum():,}")

    # --- convert each half to mesh ---
    log.info("  Extracting half A mesh …")
    mesh_a = _voxels_to_mesh(half_a_vol, origin, pitch, config)
    _print_diagnostics(mesh_a, "split_half_A")

    log.info("  Extracting half B mesh …")
    mesh_b = _voxels_to_mesh(half_b_vol, origin, pitch, config)
    _print_diagnostics(mesh_b, "split_half_B")

    # Pass geometry vectors through metadata for weld_nubs
    for m in (mesh_a, mesh_b):
        m.metadata["_centroid"] = centroid
        m.metadata["_arm_axis"] = arm_axis
        m.metadata["_seam_dir"] = seam_dir
        m.metadata["_z_safe_min"] = z_safe_min
        m.metadata["_z_safe_max"] = z_safe_max

    return mesh_a, mesh_b


def _make_nub_box(
    width: float, height: float, depth: float,
    hole_w: float, hole_h: float,
) -> trimesh.Trimesh:
    """Create a rectangular nub with a through-hole, centred at origin.

    The nub extends along X (width), Y (depth/protrusion), Z (height).
    The through-hole runs along Y (through the full depth).
    """
    # Outer box
    outer = trimesh.creation.box(extents=[width, depth, height])
    # Inner hole (slightly longer than depth to ensure clean cut)
    hole = trimesh.creation.box(extents=[hole_w, depth * 1.5, hole_h])
    try:
        nub = trimesh.boolean.difference([outer, hole], engine="manifold")
        if nub is None or not hasattr(nub, "faces") or len(nub.faces) == 0:
            raise ValueError("Empty boolean result")
        if not isinstance(nub, trimesh.Trimesh):
            parts = list(nub.dump()) if hasattr(nub, "dump") else []
            nub = parts[0] if parts else outer
    except Exception as e:
        log.warning(f"  Nub hole boolean failed ({e}) — using solid nub.")
        nub = outer
    return nub


def weld_nubs(
    half_mesh: trimesh.Trimesh,
    side_sign: float,
    config: CastConfig,
) -> trimesh.Trimesh:
    """Place nub tabs at the cut edge of each cast half, flush with the
    split plane, then boolean-union them to the half.

    Each nub sits with one face on the split plane and protrudes outward
    (away from the other half) in the ``side_sign * seam_dir`` direction.

    Parameters
    ----------
    half_mesh : one cast half (already smoothed)
    side_sign : +1.0 for half A (positive seam side),
                -1.0 for half B (negative seam side)
    config : pipeline configuration
    """
    from scipy.spatial import cKDTree

    centroid = np.asarray(half_mesh.metadata["_centroid"], dtype=np.float64)
    arm_axis = np.asarray(half_mesh.metadata["_arm_axis"], dtype=np.float64)
    seam_dir = np.asarray(half_mesh.metadata["_seam_dir"], dtype=np.float64)
    z_safe_min = half_mesh.metadata["_z_safe_min"]
    z_safe_max = half_mesh.metadata["_z_safe_max"]

    tangent_dir = np.cross(arm_axis, seam_dir)
    tangent_dir = tangent_dir / np.linalg.norm(tangent_dir)

    n_nubs = config.nub_count_per_edge
    # Extra inset so outermost nubs don't hang off the cast edge.
    nub_inset = config.nub_width_mm * 1.5
    nub_zone_min = z_safe_min + nub_inset
    nub_zone_max = z_safe_max - nub_inset

    if nub_zone_max <= nub_zone_min or n_nubs < 1:
        log.warning("  Not enough space for nubs — skipping.")
        return half_mesh

    nub_z_positions = np.linspace(nub_zone_min, nub_zone_max, n_nubs)
    nub_depth = config.thickness_mm  # protrusion depth

    # --- find the split-plane edge vertices ---
    # These are vertices closest to the seam plane (seam_dist ≈ 0).
    verts = half_mesh.vertices
    offsets = verts - centroid
    seam_dists = offsets @ seam_dir         # distance from split plane
    arm_dists = offsets @ arm_axis          # position along arm axis
    tangent_dists = offsets @ tangent_dir   # position around circumference

    # Edge vertices: those within a thin band near the split plane.
    # The cut plane is at seam_dist=0; this half has seam_dist >= 0 (or < 0).
    # Edge vertices are the ones closest to 0.
    abs_seam = np.abs(seam_dists)
    # Use a band of ~2× voxel size to catch the cut edge
    edge_band = config.voxel_size_mm * 3.0
    edge_mask = abs_seam < edge_band

    edge_verts = verts[edge_mask]
    edge_arm = arm_dists[edge_mask]
    edge_tangent = tangent_dists[edge_mask]

    if len(edge_verts) < 10:
        log.warning("  Too few edge vertices found — skipping nubs.")
        return half_mesh

    log.info(f"  Found {len(edge_verts)} edge vertices near split plane.")

    # The cast has two edges (left and right side of the opening).
    # Separate them by sign of tangent_dir projection.
    edge_sides = [
        ("left",  edge_tangent >= 0),
        ("right", edge_tangent < 0),
    ]

    all_nubs = []
    protrude_dir = side_sign * seam_dir  # nubs protrude away from other half

    # Build a KDTree of face centroids for local normal queries
    face_centroids = half_mesh.triangles_center
    face_normals = half_mesh.face_normals
    face_tree = cKDTree(face_centroids)

    for side_label, side_mask in edge_sides:
        side_verts = edge_verts[side_mask]
        side_arm = edge_arm[side_mask]

        if len(side_verts) < 5:
            log.warning(f"  Too few {side_label} edge vertices — skipping.")
            continue

        # For each side, determine the outward tangent sign:
        # "left" (tangent >= 0) → outermost = max tangent
        # "right" (tangent < 0) → outermost = min tangent (most negative)
        side_tangent = edge_tangent[side_mask]
        tangent_sign = 1.0 if side_label == "left" else -1.0

        for z_pos in nub_z_positions:
            # Find edge vertices near this arm-axis position
            z_band = config.nub_width_mm / 2.0
            local_mask = np.abs(side_arm - z_pos) < z_band
            local_verts = side_verts[local_mask]
            local_tangent = side_tangent[local_mask]

            if len(local_verts) < 3:
                log.warning(
                    f"  No {side_label} edge verts at z={z_pos:.1f} — skipping."
                )
                continue

            # Pick the outermost vertex (furthest out in tangent direction)
            # and use a small cluster around it for a stable position.
            signed_t = local_tangent * tangent_sign  # positive = more outward
            # Top 20% most-outward vertices for a stable average
            threshold = np.percentile(signed_t, 80)
            outer_mask = signed_t >= threshold
            outer_verts = local_verts[outer_mask]
            edge_center = outer_verts.mean(axis=0)

            # --- compute local surface normal at this edge location ---
            # Use only the closest few faces (k=8) to avoid averaging
            # across the curvature from distant faces on the other side.
            base_outward = tangent_dir * tangent_sign
            _, nearby_idx = face_tree.query(edge_center, k=min(8, len(face_centroids)))
            if not isinstance(nearby_idx, np.ndarray):
                nearby_idx = np.array([nearby_idx])
            nearby_normals = face_normals[nearby_idx]
            # Only keep faces whose normal agrees with the outward side
            dots_with_outward = nearby_normals @ base_outward
            agree_mask = dots_with_outward > 0
            if agree_mask.any():
                local_normal = nearby_normals[agree_mask].mean(axis=0)
            else:
                local_normal = base_outward.copy()
            ln_norm = np.linalg.norm(local_normal)
            if ln_norm > 1e-8:
                local_normal = local_normal / ln_norm
            else:
                local_normal = base_outward

            # Clamp the tilt angle to max 25 degrees from base_outward.
            max_angle_rad = np.radians(25.0)
            cos_angle = np.clip(np.dot(local_normal, base_outward), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            if angle > max_angle_rad:
                # Interpolate: rotate base_outward toward local_normal
                # but only up to max_angle_rad.
                t = max_angle_rad / angle
                blended = (1.0 - t) * base_outward + t * local_normal
                blended_norm = np.linalg.norm(blended)
                if blended_norm > 1e-8:
                    local_normal = blended / blended_norm
                else:
                    local_normal = base_outward

            # Build an orthonormal frame for the nub that rotates to
            # follow the surface curvature but keeps the through-hole
            # opening in the protrude_dir (zip-tie access from outside).
            #
            # nub_y = protrude_dir  (fixed: always along seam, hole opens here)
            # nub_z = local_normal projected perpendicular to nub_y
            #         (tilts outward to follow surface curvature)
            # nub_x = completes frame (roughly along arm axis)
            nub_y = protrude_dir

            # Project local_normal perpendicular to nub_y
            nub_z = local_normal - np.dot(local_normal, nub_y) * nub_y
            nz_norm = np.linalg.norm(nub_z)
            if nz_norm > 1e-8:
                nub_z = nub_z / nz_norm
            else:
                nub_z = base_outward

            # nub_x completes the right-handed frame
            nub_x = np.cross(nub_y, nub_z)
            nub_x = nub_x / np.linalg.norm(nub_x)

            # --- position the nub at the split-plane edge ---
            # Project edge_center onto the split plane, offset by half
            # nub depth outward (away from other half).
            # Nub stays centred on the cut edge — no height offset.
            edge_offset = edge_center - centroid
            seam_component = np.dot(edge_offset, seam_dir) * seam_dir
            on_plane = edge_center - seam_component  # project onto split plane
            nub_center = on_plane + (nub_depth / 2.0) * protrude_dir

            # Create oriented nub mesh
            nub = _make_nub_box(
                config.nub_width_mm,
                config.nub_height_mm,
                nub_depth,
                config.nub_hole_width_mm,
                config.nub_hole_height_mm,
            )

            # Build 4×4 transform using orthonormal frame:
            # local X → nub_x (nub width, roughly along arm axis)
            # local Y → nub_y (nub depth = protrude_dir, hole opens here)
            # local Z → nub_z (nub height, tilted to follow surface)
            R = np.eye(4)
            R[:3, 0] = nub_x
            R[:3, 1] = nub_y
            R[:3, 2] = nub_z
            R[:3, 3] = nub_center
            nub.apply_transform(R)

            all_nubs.append(nub)
            log.info(
                f"  Placed {side_label} nub at z={z_pos:.1f}, "
                f"center=[{nub_center[0]:.1f}, {nub_center[1]:.1f}, {nub_center[2]:.1f}]"
            )

    if not all_nubs:
        log.warning("  No nubs placed — returning half unchanged.")
        return half_mesh

    log.info(f"  Welding {len(all_nubs)} nubs to cast half …")

    # Boolean union: merge all nubs with the half mesh
    try:
        result = trimesh.boolean.union(
            [half_mesh] + all_nubs, engine="manifold"
        )
        if result is None or not hasattr(result, "faces") or len(result.faces) == 0:
            raise ValueError("Union returned empty mesh")
        if not isinstance(result, trimesh.Trimesh):
            parts = list(result.dump()) if hasattr(result, "dump") else []
            result = parts[0] if parts else half_mesh
        _print_diagnostics(result, "half+nubs")
        return result
    except Exception as e:
        log.warning(f"  Boolean union failed ({e}) — concatenating instead.")
        result = trimesh.util.concatenate([half_mesh] + all_nubs)
        _print_diagnostics(result, "half+nubs(concat)")
        return result


def _align_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Rotation matrix that aligns v_from to v_to (Rodrigues' formula)."""
    v_from = v_from / np.linalg.norm(v_from)
    v_to = v_to / np.linalg.norm(v_to)
    cross = np.cross(v_from, v_to)
    dot = np.dot(v_from, v_to)

    if np.linalg.norm(cross) < 1e-8:
        if dot > 0:
            return np.eye(3)
        else:
            # 180° rotation – pick arbitrary perpendicular axis
            perp = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(v_from, perp)) > 0.9:
                perp = np.array([0.0, 1.0, 0.0])
            perp = perp - np.dot(perp, v_from) * v_from
            perp = perp / np.linalg.norm(perp)
            # Rotation by π around perp
            return 2.0 * np.outer(perp, perp) - np.eye(3)

    skew = np.array(
        [
            [0, -cross[2], cross[1]],
            [cross[2], 0, -cross[0]],
            [-cross[1], cross[0], 0],
        ]
    )
    rotation = np.eye(3) + skew + skew @ skew * (1.0 / (1.0 + dot))
    return rotation


# ---------------------------------------------------------------------------
# Stage 6: Subdivide
# ---------------------------------------------------------------------------
def smooth_mesh(mesh: trimesh.Trimesh, config: CastConfig) -> trimesh.Trimesh:
    """Final smoothing pass for 3D-print quality.

    Applies Taubin smoothing (shrink-free variant of Laplacian) to reduce
    voxel staircase artifacts without changing topology or shrinking the
    mesh.  Preserves watertightness.
    """
    log.info("Smoothing mesh for 3D printing …")
    log.info(f"  Before: {len(mesh.vertices):,} verts, {len(mesh.faces):,} faces")

    trimesh.smoothing.filter_taubin(mesh, iterations=10, lamb=0.5, nu=-0.53)
    mesh.fix_normals()

    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()

    _print_diagnostics(mesh, "smoothed")
    return mesh


# ---------------------------------------------------------------------------
# Stage 7: Validate & export
# ---------------------------------------------------------------------------
def validate_and_export(
    mesh: trimesh.Trimesh, config: CastConfig
) -> Path:
    """Final validation and STL export."""
    log.info("Validating and exporting …")

    # Attempt repairs if needed
    if not mesh.is_watertight:
        log.warning("  Mesh is not watertight – attempting repairs …")
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_winding(mesh)
        trimesh.repair.fix_normals(mesh)

        if not mesh.is_watertight:
            # Try pymeshfix as last resort
            try:
                import pymeshfix

                log.info("  Trying pymeshfix …")
                fixer = pymeshfix.MeshFix(mesh.vertices, mesh.faces)
                fixer.repair(verbose=False)
                mesh = trimesh.Trimesh(
                    vertices=fixer.v, faces=fixer.f, process=True
                )
                log.info(f"  pymeshfix result: watertight={mesh.is_watertight}")
            except ImportError:
                log.warning("  pymeshfix not installed – skipping.")
            except Exception as e:
                log.warning(f"  pymeshfix failed: {e}")

    mesh.fix_normals()

    # Final diagnostics
    _print_diagnostics(mesh, "FINAL")
    if mesh.is_watertight:
        vol_cm3 = mesh.volume / 1000.0  # mm³ → cm³
        log.info(f"  Volume: {vol_cm3:.1f} cm³")
    else:
        log.warning("  ⚠ Final mesh is NOT watertight.")

    # Export
    out_path = Path(config.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_path), file_type="stl")
    size_kb = out_path.stat().st_size / 1024
    log.info(f"  Exported: {out_path}  ({size_kb:.0f} KB)")
    return out_path


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------
def run_pipeline(config: CastConfig) -> dict[str, trimesh.Trimesh]:
    """Execute the full cast-generation pipeline. Returns dict of stage meshes."""
    stages = [
        ("1_original", lambda _: load_mesh(config)),
        ("2_cleaned", lambda m: clean_mesh(m, config)),
        ("3_poisson", lambda m: poisson_reconstruct(m, config)),
        ("4_shell", lambda m: voxel_shell(m, config)),
        ("5_perforated", lambda m: perforate_shell(m, config)),
    ]

    meshes: dict[str, trimesh.Trimesh] = {}
    current: Optional[trimesh.Trimesh] = None

    for stage_name, stage_fn in stages:
        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: {stage_name}")
        log.info(f"{'='*60}")
        try:
            current = stage_fn(current)
            meshes[stage_name] = current
            save_debug_mesh(current, config, stage_name)
        except Exception as e:
            log.error(f"Stage {stage_name} FAILED: {e}", exc_info=True)
            if current is not None:
                log.warning("Continuing with output from previous stage.")
                meshes[stage_name] = current
            else:
                raise RuntimeError(
                    f"Pipeline failed at {stage_name}: {e}"
                ) from e

    assert current is not None

    if config.split_cast:
        # Stage 5.5: Split into halves
        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: 5b_split")
        log.info(f"{'='*60}")
        mesh_top, mesh_bottom = split_and_add_nubs(current, config)
        meshes["5b_split_top"] = mesh_top
        meshes["5b_split_bottom"] = mesh_bottom
        save_debug_mesh(mesh_top, config, "5b_split_top")
        save_debug_mesh(mesh_bottom, config, "5b_split_bottom")

        # Stage 6: Smooth each half
        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: 6_smoothed (top)")
        log.info(f"{'='*60}")
        mesh_top = smooth_mesh(mesh_top, config)
        meshes["6_smoothed_top"] = mesh_top
        save_debug_mesh(mesh_top, config, "6_smoothed_top")

        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: 6_smoothed (bottom)")
        log.info(f"{'='*60}")
        mesh_bottom = smooth_mesh(mesh_bottom, config)
        meshes["6_smoothed_bottom"] = mesh_bottom
        save_debug_mesh(mesh_bottom, config, "6_smoothed_bottom")

        # Stage 7: Weld nubs onto smoothed halves
        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: 7_nubs (top)")
        log.info(f"{'='*60}")
        mesh_top = weld_nubs(mesh_top, side_sign=+1.0, config=config)
        meshes["7_nubs_top"] = mesh_top
        save_debug_mesh(mesh_top, config, "7_nubs_top")

        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: 7_nubs (bottom)")
        log.info(f"{'='*60}")
        mesh_bottom = weld_nubs(mesh_bottom, side_sign=-1.0, config=config)
        meshes["7_nubs_bottom"] = mesh_bottom
        save_debug_mesh(mesh_bottom, config, "7_nubs_bottom")

        # Validate and export each half
        original_output = config.output_path
        config.output_path = config.output_path_top
        validate_and_export(mesh_top, config)
        config.output_path = config.output_path_bottom
        validate_and_export(mesh_bottom, config)
        config.output_path = original_output
    else:
        # Original single-mesh path
        log.info(f"\n{'='*60}")
        log.info(f"  STAGE: 6_smoothed")
        log.info(f"{'='*60}")
        current = smooth_mesh(current, config)
        meshes["6_smoothed"] = current
        save_debug_mesh(current, config, "6_smoothed")
        validate_and_export(current, config)

    return meshes
