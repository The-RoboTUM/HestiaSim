# HestiaSimulation (RoboTUM), author: Jeffrey

"""Turn a received CAD / mesh file (STEP, STP, STL, OBJ, ...) into a mesh for the components and the simulators.

Reads the file, scales it to the output unit, optionally turns a Y-up model to Z-up, moves the origin (default: the
bottom centre of the bounding box; or a point you give, e.g. a mounting point), optionally turns it about z, writes
it, and prints a check (size, volume, centre of mass, closed or not).

STEP needs a CAD kernel (``cascadio``), pulled in with ``uv run --with``. Note: for STEP the kernel already returns
metres, whatever unit the file was drawn in; ``--unit`` is then only the unit of ``--origin`` (the drawing's unit).

.. code-block:: bash

    # a component STL in mm (repo rule), origin at a given point of the drawing, from a Y-up STEP
    uv run --no-project --with trimesh --with cascadio --with scipy python cad_to_mesh.py \\
        part_v1.stp part_v2.stl --unit mm --out-unit mm --y-up --origin 0 0 0
    # a metre OBJ for Isaac Lab's mesh converter (the original use)
    uv run --no-project --with trimesh --with cascadio --with scipy python cad_to_mesh.py \\
        ~/Downloads/table.step meshes/downloaded_table.obj --unit mm
"""

import argparse
import os

import numpy as np
import trimesh

UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}  # metres per unit
STEP_EXT = (".step", ".stp")


def main():
    parser = argparse.ArgumentParser(description="Convert a CAD file to a Z-up mesh with a chosen origin and unit.")
    parser.add_argument("input", type=str, help="Input CAD/mesh file (.step, .stp, .stl, .obj, .glb, ...).")
    parser.add_argument("output", type=str, help="Output mesh file (.stl for components, .obj for Isaac Lab, ...).")
    parser.add_argument("--unit", choices=list(UNIT_SCALE), default="mm",
                        help="Unit the input is drawn in (for STEP: only the unit of --origin, see above).")
    parser.add_argument("--out-unit", choices=list(UNIT_SCALE), default="m",
                        help="Unit of the output (components: mm; default m, as before).")
    parser.add_argument("--y-up", action="store_true", help="Turn a Y-up model to Z-up (+90 deg about x).")
    parser.add_argument("--origin", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Point of the input drawing (its own coordinates, in --unit, before --y-up) that becomes "
                             "the new origin. Default: bottom centre of the bounding box.")
    parser.add_argument("--yaw", type=float, default=0.0, help="Turn about z by this many degrees at the end.")
    parser.add_argument("--no-recenter", action="store_true", help="Keep the original origin.")
    parser.add_argument("--tol", type=float, default=None,
                        help="STEP only: linear tessellation tolerance passed to cascadio (default: cascadio's).")
    args = parser.parse_args()

    is_step = args.input.lower().endswith(STEP_EXT)
    load_kw = {"tol_linear": args.tol} if (is_step and args.tol is not None) else {}
    scene = trimesh.load(args.input, force="scene", **load_kw)
    mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    mesh.merge_vertices()  # STEP faces come as separate patches; merged, a closed solid reads as closed
    print(f"[INFO] Loaded {args.input}: {len(scene.geometry)} bodies, {len(mesh.faces)} faces")

    # to metres: the CAD kernel already gives metres for STEP (checked 2026-12-13: a 235 mm part loads as 0.235)
    mesh.apply_scale(1.0 if is_step else UNIT_SCALE[args.unit])
    rot = trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)) if args.y_up else np.eye(4)
    mesh.apply_transform(rot)
    if args.origin is not None:
        p = rot[:3, :3] @ (np.asarray(args.origin, float) * UNIT_SCALE[args.unit])  # the point, turned like the mesh
        mesh.apply_translation(-p)
    elif not args.no_recenter:
        lo, hi = mesh.bounds
        mesh.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    if args.yaw:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(args.yaw), (0, 0, 1)))

    out = UNIT_SCALE[args.out_unit]
    mesh.apply_scale(1.0 / out)
    lo, hi = mesh.bounds
    u, u3 = args.out_unit, f"{args.out_unit}^3"
    print(f"[INFO] Size [{u}]: x={mesh.extents[0]:.4g} y={mesh.extents[1]:.4g} z={mesh.extents[2]:.4g}  "
          f"(x {lo[0]:.4g}..{hi[0]:.4g}, y {lo[1]:.4g}..{hi[1]:.4g}, z {lo[2]:.4g}..{hi[2]:.4g})")
    closed = mesh.is_watertight
    print(f"[INFO] Volume [{u3}]: {mesh.volume:.6g}; centre of mass [{u}]: {np.round(mesh.center_mass, 4).tolist()}; "
          f"{'closed solid' if closed else 'NOT closed: volume and centre of mass are only approximate'}")
    size_m = mesh.extents.max() * out
    if size_m > 10 or size_m < 0.005:
        print("[WARN] Size looks off - check --unit / --out-unit.")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    mesh.export(args.output)
    print(f"[INFO] Wrote {args.output} ({len(mesh.faces)} triangles, {args.out_unit})")


if __name__ == "__main__":
    main()
