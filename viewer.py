"""
viewer.py – Interactive 3D viewer for cast-pipeline stages.

Uses PyVista to display meshes with keyboard toggles (1–5) to switch
between pipeline stages. Falls back gracefully if no display is available.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import trimesh

log = logging.getLogger(__name__)

STAGE_COLORS = [
    "lightblue",      # 1 – original
    "lightgreen",     # 2 – cleaned
    "gold",           # 3 – poisson proxy
    "coral",          # 4 – shell
    "mediumpurple",   # 5 – perforated
]


def trimesh_to_pyvista(tm_mesh: trimesh.Trimesh):
    """Convert a trimesh.Trimesh to a pyvista.PolyData."""
    import pyvista as pv

    faces = tm_mesh.faces
    # PyVista needs face array as [3, v0, v1, v2, 3, v0, v1, v2, …]
    pv_faces = np.column_stack(
        [np.full(len(faces), 3, dtype=np.int32), faces]
    ).ravel()
    return pv.PolyData(np.asarray(tm_mesh.vertices, dtype=np.float64), pv_faces)


def _mesh_info(name: str, mesh: trimesh.Trimesh) -> str:
    """One-line diagnostic string for a mesh."""
    wt = "watertight" if mesh.is_watertight else "OPEN"
    return (
        f"{name}  |  verts: {len(mesh.vertices):,}  "
        f"faces: {len(mesh.faces):,}  [{wt}]"
    )


def show_stages(meshes: dict[str, trimesh.Trimesh]) -> None:
    """
    Open an interactive viewer showing all pipeline stages.

    Parameters
    ----------
    meshes : dict[str, trimesh.Trimesh]
        Ordered mapping of stage name → mesh, e.g.
        {"1_original": mesh, "2_cleaned": mesh, …}.

    Keys 1–5 toggle visibility of each stage.
    """
    try:
        import pyvista as pv
    except ImportError:
        log.warning("PyVista not installed – skipping viewer.")
        return

    if len(meshes) == 0:
        log.warning("No meshes to display.")
        return

    try:
        plotter = pv.Plotter(
            title="Arm Cast Pipeline Viewer",
            window_size=(1400, 900),
        )
    except Exception as e:
        log.warning(f"Could not create PyVista plotter (headless?): {e}")
        return

    stage_names = list(meshes.keys())
    stage_meshes = list(meshes.values())
    actors = []

    for i, (name, tm_mesh) in enumerate(meshes.items()):
        pv_mesh = trimesh_to_pyvista(tm_mesh)
        color = STAGE_COLORS[i % len(STAGE_COLORS)]
        actor = plotter.add_mesh(
            pv_mesh,
            color=color,
            show_edges=False,
            smooth_shading=True,
            label=name,
        )
        # Only first stage visible initially
        actor.SetVisibility(i == 0)
        actors.append(actor)

    # Text overlay
    info_text = _mesh_info(stage_names[0], stage_meshes[0])
    plotter.add_text(
        info_text,
        position="upper_left",
        font_size=11,
        name="stage_label",
    )
    plotter.add_text(
        "Keys 1-5: switch stage  |  R: reset camera  |  Q: quit",
        position="lower_left",
        font_size=9,
        name="help_label",
        color="gray",
    )

    # --- keyboard callbacks ---
    current_idx = [0]  # mutable for closure

    def _make_switch(index: int):
        def _switch(*_args):
            if index >= len(actors):
                return
            for j, a in enumerate(actors):
                a.SetVisibility(j == index)
            current_idx[0] = index
            info = _mesh_info(stage_names[index], stage_meshes[index])
            plotter.add_text(
                info,
                position="upper_left",
                font_size=11,
                name="stage_label",
            )
            plotter.render()

        return _switch

    for i in range(min(len(actors), 9)):
        plotter.add_key_event(str(i + 1), _make_switch(i))

    try:
        plotter.show()
    except Exception as e:
        log.warning(f"Viewer display failed: {e}")


def show_checkpoint(
    meshes: dict[str, trimesh.Trimesh],
    active_stage: Optional[str] = None,
) -> None:
    """
    Quick checkpoint viewer – shows all accumulated stages, jumps to active_stage.

    This is called between pipeline stages when --view is set.
    """
    if active_stage and active_stage in meshes:
        # Re-order so active stage is shown first
        reordered = {}
        for name, m in meshes.items():
            reordered[name] = m
        show_stages(reordered)
    else:
        show_stages(meshes)
