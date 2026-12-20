# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Visual meshes of the kitchen: the repository's STL files converted to USD, for looks only.

Split between looks and physics (keep it this way):

* **Visuals** are the components' own STL files (``components/<part>/<part>_v<N>.stl``, mm), converted 1:1 to metres
  by :func:`write_visual_mesh_usd`. They carry **no** collision API.
* **Collisions** are simplified boxes generated in :mod:`layout` (tables, board, adapter, container, mixer). They are
  invisible when the visual meshes are on. The container is hollow and the mixer has an open chute: PhysX needs convex
  shapes for moving bodies, and a convex hull / decomposition of these meshes would close the cavity and the chute.
  The boxes follow the real walls to the millimetre and are much cheaper with hundreds of beans per environment.

The converted files are content-addressed (hash of the STL and the settings) in a temp folder, so each STL is
converted once. The spawned prims reference them as instanceable prims, so 1024 environments share one copy.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from .layout import hestia_sim_root

_CONVERTER_VERSION = "1"

# component STL (relative to the repository root) per visual part, and its colour. One table mesh per table version
# of the U layout (u_layout_v3.TABLE_VERSION): the side tables are v1, the bottom table v3 (v2 with its wooden board,
# no back sheet, plus a mast; draft); layout.kitchen_statics_usda picks "table_<version>" per table.
TABLE_STL = {
    "v1": "components/aluprofil_table/alu_table_no_brace_v1.stl",
    "v3": "components/aluprofil_table/alu_table_no_brace_v3.stl",
}
BOARD_STL = "components/wooden_board/wooden_board_v1_nov26.stl"
ADAPTER_STL = "components/panda_adapter/panda_adapter_v1.stl"
CONTAINER_STL = "components/container02/container02_v2.stl"
VISUAL_PARTS = {
    **{f"table_{version}": (stl, (0.75, 0.77, 0.80)) for version, stl in TABLE_STL.items()},
    "board": (BOARD_STL, (0.93, 0.93, 0.90)),
    "adapter": (ADAPTER_STL, (0.35, 0.35, 0.38)),
    "container": (CONTAINER_STL, (0.30, 0.55, 0.85)),
}


def write_visual_mesh_usd(
    stl_path: str | os.PathLike,
    color: tuple[float, float, float],
    directory: str | os.PathLike | None = None,
) -> str:
    """Convert an STL in mm (origin and axes kept) to a USD mesh in metres and return the file's path.

    Flat shaded (one normal per triangle), one display colour, no physics. The USD's default prim is an Xform with
    the mesh as its child, so it can be referenced as an instanceable prim."""
    import numpy as np  # noqa: PLC0415
    import trimesh  # noqa: PLC0415
    from pxr import Gf, Usd, UsdGeom, Vt  # noqa: PLC0415

    stl_path = Path(stl_path)
    data = stl_path.read_bytes()
    key = hashlib.sha256(data + repr((tuple(color), _CONVERTER_VERSION)).encode()).hexdigest()[:12]
    folder = Path(directory) if directory is not None else Path(tempfile.gettempdir()) / "hestia_kitchen_pour"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stl_path.stem}_{key}.usdc"
    if path.is_file():
        return str(path)

    mesh = trimesh.load(stl_path, force="mesh", process=False)
    triangles = np.asarray(mesh.triangles, dtype=np.float64).reshape(-1, 3) * 0.001  # mm -> m
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    n_faces = normals.shape[0]

    tmp = folder / f".{path.stem}.{os.getpid()}.usdc"
    stage = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Visual")
    stage.SetDefaultPrim(root.GetPrim())
    geom = UsdGeom.Mesh.Define(stage, "/Visual/mesh")
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(triangles.astype(np.float32)))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray([3] * n_faces))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(3 * n_faces, dtype=np.int32)))
    geom.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    geom.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    geom.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    lo, hi = triangles.min(axis=0), triangles.max(axis=0)
    geom.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]))
    stage.GetRootLayer().customLayerData = {"source": str(stl_path.name), "units": "converted from mm to m"}
    stage.GetRootLayer().Save()
    del stage
    os.replace(tmp, path)
    return str(path)


def visual_mesh_paths(directory: str | os.PathLike | None = None) -> dict[str, str]:
    """``{part: USD path}`` of all visual meshes of the kitchen (converted once, then cached)."""
    root = hestia_sim_root()
    return {name: write_visual_mesh_usd(root / stl, color, directory) for name, (stl, color) in VISUAL_PARTS.items()}
