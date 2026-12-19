"""Export the U kitchen to USD for Isaac Sim / Isaac Lab (step 1: geometry only, no physics, no ontology data yet).

Reads the same sources as the MuJoCo preview (preview_kitchen.py), without changing or importing it:
  scene.yaml (what stands where), the module files through module/scripts/module_rules.py + module_view.py (pure
  Python), u_layout.py (tables, adapter plate, robot pose) and components/ (STL / USD geometry).
Writes text USD (.usda, metres, Z up) into isaac/usd/ (git-ignored, regenerate after a YAML change):
  meshes/<name>_<hash>.usda   one mesh per component (mm -> m), content-addressed
  kitchen_static.usda         the three tables + the Panda adapter plate (world frame)
  <module>.usda               one file per module, in the module's own frame (members, parts, items, board)
  scene_view.usda             open this one: references everything above at the scene.yaml poses, plus a light,
                              a floor and NVIDIA's Panda USD (Isaac Lab's asset) on the adapter plate
Robot: Isaac uses NVIDIA's Panda USD, referenced from Isaac's asset server, never the MuJoCo Menagerie copy
(components/franka_panda/README.md). It shows in its own default pose (joint values come with the physics step).
Mixer head: the mixer USD/STL has the head baked into the body, so only `mixer_top: closed` can be shown; another
state is exported as closed with a warning.

    # lab PC (Isaac Lab env has pxr):
    ~/Projects/RoboTUM/HestiaSim/training/hestia_beans_pour/.venv/bin/python scenes/u_table_layout/isaac/export_usd.py
    # anywhere else (no GPU needed):
    uv run --no-project --with usd-core --with numpy --with pyyaml python scenes/u_table_layout/isaac/export_usd.py
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE_DIR = os.path.dirname(HERE)  # scenes/u_table_layout
REPO = os.path.dirname(os.path.dirname(SCENE_DIR))
sys.path.insert(0, SCENE_DIR)
sys.path.insert(0, os.path.join(REPO, "module", "scripts"))
import module_rules as mr  # noqa: E402  (the module format and its rules)
import module_view as vw  # noqa: E402  (which parts have a body of their own, where their mesh goes)
import u_layout_v2 as u_layout  # noqa: E402  (tables, adapter plate, robot pose; v2: bottom table with board)

sys.path.insert(0, u_layout.FRANKA_DIR)
import franka_cfg  # noqa: E402  (the Panda's settings, incl. Track 3's finger extensions)

OUT_DIR = os.path.join(HERE, "usd")
SCENE_FILE = os.path.join(SCENE_DIR, "scene.yaml")
ADAPTER_STL = os.path.join(u_layout.ADAPTER_DIR, "panda_adapter_v1.stl")
# Isaac Lab's Panda (isaaclab_assets FRANKA_PANDA_CFG): ISAACLAB_NUCLEUS_DIR + Robots/FrankaEmika/franka_panda.usda,
# for Isaac Sim 6.2 (asset root from Isaac Lab's apps/*.kit). Variants as in components/franka_panda/franka_cfg.py.
PANDA_USD = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/"
             "Robots/FrankaEmika/franka_panda.usda")
PANDA_VARIANTS = {"Physics": "physx", "Colliders": "convex_hulls"}
# where the hand's fingers are inside NVIDIA's Panda USD (checked 2026-12-13 in its payloads/base.usda: the same frames
# as MuJoCo Menagerie's left_finger / right_finger; the finger prims are not instanceable, so a child can be added)
PANDA_HAND = "Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/panda_link5/panda_link6/panda_link7/panda_hand"
# display colours (as in the MuJoCo preview)
COLOURS = dict(table=(0.72, 0.74, 0.78), wood=(0.80, 0.66, 0.46), adapter=(0.62, 0.64, 0.68), member=(0.85, 0.85, 0.88),
               part=(0.86, 0.86, 0.90), board=(0.78, 0.78, 0.75), item=(0.30, 0.55, 0.85), floor=(0.28, 0.30, 0.33))


# ---------------------------------------------------------------- placement (own copy of preview_kitchen.py's)
def load_scene(path=SCENE_FILE):
    with open(path) as f:
        sc = yaml.load(f, Loader=mr.Yaml12Loader) or {}
    return list(sc.get("modules") or []), list(sc.get("components") or [])


def place(entry, places):
    """World (x, y, yaw) of a scene.yaml entry: on a table (table frame) or on the floor (world frame)."""
    x, y = (list(entry.get("at") or [0.0, 0.0]) + [0.0, 0.0])[:2]
    yaw = float(entry.get("yaw", 0.0))
    if entry.get("on", "floor") == "floor":
        return float(x), float(y), yaw
    return u_layout.on_table(places, entry["on"], float(x), float(y), yaw)


def module_frame(m, entry, places):
    """The module frame in the world: placed by scene.yaml, its lowest member standing on the table top."""
    x, y, yaw = place(entry, places)
    members = m["desc"].get("members") or {}
    zmin = min([mem["pose"][2] for mem in members.values() if "pose" in (mem or {})] + [0.0])
    top = 0.0 if entry.get("on", "floor") == "floor" else u_layout.table_top(entry["on"])
    return mr.Frame(x, y, top + mr.frame_height(m) - zmin, yaw)


# ---------------------------------------------------------------- USD helpers
def new_stage(path, root):
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    prim = UsdGeom.Xform.Define(stage, f"/{root}").GetPrim()
    stage.SetDefaultPrim(prim)
    return stage, prim


def ident(name):
    """A valid USD prim name from any label ('container v3' -> 'container_v3')."""
    s = "".join(c if c.isalnum() or c == "_" else "_" for c in str(name))
    return s if s and not s[0].isdigit() else f"_{s}"


def xform(stage, path, pos=(0.0, 0.0, 0.0), yaw=0.0):
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    x.AddRotateZOp().Set(float(yaw))
    return x.GetPrim()


def mesh_file(name, tris, colour):
    """Write the triangles (n, 3, 3, metres, component origin) as meshes/<name>_<hash>.usda once; return the path
    relative to usd/. Vertices are merged, normals per face (flat), one display colour, no physics."""
    tris = np.asarray(tris, np.float64)
    key = hashlib.sha256(tris.astype(np.float32).tobytes() + repr(colour).encode()).hexdigest()[:10]
    rel = f"meshes/{ident(name)}_{key}.usda"
    path = os.path.join(OUT_DIR, rel)
    if os.path.isfile(path):
        return rel
    pts, idx = np.unique(np.round(tris.reshape(-1, 3), 7), axis=0, return_inverse=True)
    stage, root = new_stage(path, "Visual")
    mesh = UsdGeom.Mesh.Define(stage, "/Visual/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tris)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    mesh.CreateExtentAttr([Gf.Vec3f(*pts.min(axis=0)), Gf.Vec3f(*pts.max(axis=0))])
    stage.GetRootLayer().customLayerData = {"source": name, "units": "metres (converted from the component file)"}
    stage.GetRootLayer().Save()
    return rel


def visual(stage, path, name, tris, colour, pos=(0.0, 0.0, 0.0), yaw=0.0):
    """An Xform at (pos, yaw) that references the mesh file of `tris`."""
    prim = xform(stage, path, pos, yaw)
    prim.GetReferences().AddReference(f"./{mesh_file(name, tris, colour)}")
    return prim


# ---------------------------------------------------------------- ontology data (step 2)
# The module YAML is copied onto the prims as it is, without interpreting it: every field becomes a custom attribute
# `hestia:<key>` (nested keys joined with ':'), so a new YAML field shows up in Isaac without changing this script.
# Links are USD relationships named hestia:<x>_prim (owner_prim, part_of_prim, home_prim, at_prim, holds_prim, ...),
# so they never collide with the copied text values. `hestia:yaml` says where in the YAML it came from, and
# `hestia:category` what the exporter made the prim for (module, member, part, item, port, feature, home, boundary);
# the YAML's own `kind` stays `hestia:kind`.
MARKER_COLOURS = dict(port=(0.0, 0.62, 0.45), feature=(0.34, 0.71, 0.91), home=(0.90, 0.62, 0.0))
PORT_CLOSED = (0.84, 0.37, 0.0)  # a closed port's marker (open = MARKER_COLOURS["port"]), Okabe-Ito as in the viewer


def set_attr(prim, name, value):
    """One YAML value as a custom attribute (str, bool, int, float, list of str / numbers; anything else as text)."""
    if value is None:
        return
    if isinstance(value, bool):
        t = Sdf.ValueTypeNames.Bool
    elif isinstance(value, int):
        t = Sdf.ValueTypeNames.Int
    elif isinstance(value, float):
        t = Sdf.ValueTypeNames.Double
    elif isinstance(value, str):
        t = Sdf.ValueTypeNames.String
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        t = Sdf.ValueTypeNames.StringArray
    elif isinstance(value, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        t, value = Sdf.ValueTypeNames.DoubleArray, [float(v) for v in value]
    else:  # mixed lists, lists of dicts: keep the YAML text
        t, value = Sdf.ValueTypeNames.String, yaml.safe_dump(value, default_flow_style=True).strip()
    prim.CreateAttribute(name, t, custom=True).Set(value)


def copy_yaml(prim, data, prefix="hestia", skip=()):
    """Every field of a YAML mapping as hestia:<key>[:<subkey>...] attributes on the prim."""
    for key, value in (data or {}).items():
        if key in skip:
            continue
        name = f"{prefix}:{ident(key)}"
        if isinstance(value, dict):
            copy_yaml(prim, value, name)
        else:
            set_attr(prim, name, value)


def link(prim, name, target_path):
    """A relationship hestia:<name> -> another prim (e.g. a port's owner)."""
    prim.CreateRelationship(f"hestia:{name}", custom=True).SetTargets([Sdf.Path(target_path)])


def marker(stage, path, kind, pos, yaw, size=None):
    """A small visible shape for a port / feature / home (no physics): a flat box with the port's size (corner at
    pos), else a sphere (ports, features) or a cross (homes)."""
    prim = xform(stage, path, pos, yaw)
    colour = [Gf.Vec3f(*MARKER_COLOURS[kind])]
    if size:
        box = UsdGeom.Cube.Define(stage, f"{path}/shape")
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(size[0] / 2, size[1] / 2, 0.002))
        box.AddScaleOp().Set(Gf.Vec3f(size[0], size[1], 0.004))
        box.CreateDisplayColorAttr(colour)
        box.CreateDisplayOpacityAttr([0.45])
    elif kind == "home":
        for axis, scale in (("x", (0.06, 0.006, 0.006)), ("y", (0.006, 0.06, 0.006)), ("z", (0.006, 0.006, 0.06))):
            bar = UsdGeom.Cube.Define(stage, f"{path}/{axis}")
            bar.CreateSizeAttr(1.0)
            bar.AddScaleOp().Set(Gf.Vec3f(*scale))
            bar.CreateDisplayColorAttr(colour)
    else:
        ball = UsdGeom.Sphere.Define(stage, f"{path}/shape")
        ball.CreateRadiusAttr(0.015)
        ball.CreateDisplayColorAttr(colour)
    prim.CreateAttribute("hestia:category", Sdf.ValueTypeNames.String, custom=True).Set(kind)
    set_attr(prim, "hestia:guide", "marker")
    return prim


# Guides: helper drawings the state panel's View tab shows / hides (prims with hestia:guide = boundary | box | marker). Thin lines (BasisCurves), no physics. Boxes as in the MuJoCo viewer: the component's bounding box.
GUIDE_COLOURS = dict(boundary=(0.62, 0.62, 0.60), member=(0.34, 0.71, 0.91), item=(0.0, 0.45, 0.70))
LINE_WIDTH = 0.004  # m


def lines(stage, path, segments, colour, guide, visible=True):
    """Line segments [(p0, p1), ...] as one BasisCurves prim tagged hestia:guide = <guide>."""
    curves = UsdGeom.BasisCurves.Define(stage, path)
    curves.CreateTypeAttr(UsdGeom.Tokens.linear)
    curves.CreateCurveVertexCountsAttr([2] * len(segments))
    curves.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for seg in segments for p in seg])
    curves.CreateWidthsAttr([LINE_WIDTH])
    curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curves.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    prim = curves.GetPrim()
    set_attr(prim, "hestia:guide", guide)
    if not visible:
        curves.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return prim


def box_lines(stage, path, lo, hi, colour, guide="box"):
    """The 12 edges of an axis-aligned box (lo, hi) in the parent prim's frame."""
    c = [np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    edges = [(a, b) for i, a in enumerate(c) for b in c[i + 1:] if np.count_nonzero(np.abs(a - b) > 1e-12) == 1]
    return lines(stage, path, edges, colour, guide)


def bounds(tris):
    flat = np.asarray(tris).reshape(-1, 3)
    return flat.min(axis=0), flat.max(axis=0)


# ---------------------------------------------------------------- mock head (copied from module/scripts/preview_module.py)
# The mixer model has the head baked into the body, so the MuJoCo viewer cuts it out of the mesh and swings it about a
# guessed hinge (its "mock arm", a throwaway until a model with a separate head exists). Same cut and hinge here, so
# both viewers show the same thing; keep the numbers in step with preview_module.MOCK_ARM.
MOCK_HEAD = dict(component="mixer v2", head_z=0.285, lid_z=0.222, column_front_x=-0.125, hinge=(-0.21, 0.285))


def mock_head(mem):
    """(part name, {state: hinge angle deg}) of the first part with a `hinge:` on a member whose mesh can be cut."""
    if (mem or {}).get("component") != MOCK_HEAD["component"]:
        return None
    for pname, part in (mem.get("parts") or {}).items():
        if isinstance(part, dict) and isinstance(part.get("hinge"), dict):
            return pname, {k: float(v) for k, v in part["hinge"].items()}
    return None


def split_head(tris):
    """(base, head) triangles; the head relative to the hinge (hinge axis at its origin), as preview_module.split_arm."""
    c = tris.mean(axis=1)
    head = (c[:, 2] > MOCK_HEAD["head_z"]) | ((c[:, 2] > MOCK_HEAD["lid_z"]) & (c[:, 0] > MOCK_HEAD["column_front_x"]))
    hx, hz = MOCK_HEAD["hinge"]
    return tris[~head], tris[head] - np.array([hx, 0.0, hz])


def report(label, pos, yaw):
    print(f"  {label:34s} x={pos[0]:+.3f} y={pos[1]:+.3f} z={pos[2]:+.3f}  yaw={yaw:+7.1f} deg")


# ---------------------------------------------------------------- the files
def write_static(places):
    """Tables + adapter plate, world frame."""
    stage, _ = new_stage(os.path.join(OUT_DIR, "kitchen_static.usda"), "KitchenStatic")
    for name, x, y, yaw in places:  # per place the table version of u_layout.TABLE_VERSION (v2 = with the board)
        version = u_layout.TABLE_VERSION.get(name, "v1")
        tris = mr.read_stl(u_layout.table_stl(name)) * 0.001
        t = u_layout.TABLE_BOARD.get(version, 0.0)  # colour the wooden board on its own (display only)
        z = tris[:, :, 2]
        board = np.all((z > u_layout.TABLE_TOP - 1e-6) & (z < u_layout.TABLE_TOP + t + 1e-6), axis=1) if t > 0 else \
            np.zeros(len(tris), bool)
        xform(stage, f"/KitchenStatic/{name}", (x, y, 0.0), yaw)
        visual(stage, f"/KitchenStatic/{name}/frame", f"alu_table_{version}", tris[~board], COLOURS["table"])
        if board.any():
            visual(stage, f"/KitchenStatic/{name}/board", f"alu_table_{version}_board", tris[board], COLOURS["wood"])
        report(f"{name} (table {version}, top {u_layout.table_top(name) * 1000:.0f} mm)", (x, y, 0.0), yaw)
    ax, ay, ayaw = u_layout.adapter_pose(places)
    visual(stage, "/KitchenStatic/PandaAdapter", "panda_adapter", mr.read_stl(ADAPTER_STL) * 0.001,
           COLOURS["adapter"], (ax, ay, u_layout.table_top(u_layout.ADAPTER_TABLE)), ayaw)
    report("PandaAdapter", (ax, ay, u_layout.table_top(u_layout.ADAPTER_TABLE)), ayaw)
    stage.GetRootLayer().Save()


def write_module(m, fr, warnings):
    """One module in its own frame (scene_view.usda places it). Same geometry as preview_module.module_parts(), plus
    the module's YAML on the prims (step 2) and markers for ports, features and homes."""
    name = m["name"]
    stage, root_prim = new_stage(os.path.join(OUT_DIR, f"{name}.usda"), ident(name))
    root, desc, state = f"/{ident(name)}", m["desc"], m["state"]
    members = desc.get("members") or {}
    state_members = state.get("members") or {}

    def world(pose):  # for the printout only: module frame -> world
        return fr.point(pose[:3]), fr.yaw + pose[3]

    # the module itself: top-level fields of the description, the plan, where it came from
    set_attr(root_prim, "hestia:category", "module")
    set_attr(root_prim, "hestia:yaml", f"module/{name}/{name}.module.yaml")
    copy_yaml(root_prim, desc, skip=("members", "ports", "boundary"))
    set_attr(root_prim, "hestia:plan", [yaml.safe_dump(step, default_flow_style=True).strip() for step in m["plan"]])
    sources = {}
    for kind in ("module", "state", "plan"):
        path = os.path.join(mr.MODULE_ROOT, name, f"{name}.{kind}.yaml")
        if os.path.isfile(path):
            with open(path, "rb") as f:
                sources[f"{kind}_sha256"] = hashlib.sha256(f.read()).hexdigest()[:12]
    root_prim.SetCustomDataByKey("hestia_sources", sources)
    root_prim.SetCustomDataByKey("hestia_repo", REPO)  # where state_panel.py finds module/scripts and the YAML

    b, helper = mr.boundary(m), mr._get(desc, "boundary", "shown_as")
    if b and helper in mr.COMPONENTS and os.path.isfile(mr.component_file(helper) or ""):  # display only (the board)
        pose = (b["centre"][0], b["centre"][1], -mr.frame_height(m), 0.0)
        prim = visual(stage, f"{root}/boundary_{ident(b['name'])}", helper, mr.component_tris(helper),
                      COLOURS["board"], pose[:3], 0.0)
        set_attr(prim, "hestia:category", "boundary")
        set_attr(prim, "hestia:yaml", "boundary")
        copy_yaml(prim, desc.get("boundary"))
        report(f"{name}: {b['name']} ({helper})", *world(pose))
    xform(stage, f"{root}/guides")  # boundary outline (shown / hidden by the panel's View tab); the module frame's axes:
    # select the module prim, Isaac's own gizmo shows them
    if b:  # the area's outline on its top (z = 0 of the module frame)
        (cx, cy), (hx, hy) = b["centre"], b["half"]
        corners = [(cx - hx, cy - hy, 0.001), (cx + hx, cy - hy, 0.001), (cx + hx, cy + hy, 0.001),
                   (cx - hx, cy + hy, 0.001)]
        lines(stage, f"{root}/guides/boundary", list(zip(corners, corners[1:] + corners[:1])), GUIDE_COLOURS["boundary"],
              "boundary")

    body_parts = vw.part_bodies(m)  # parts with a body of their own (the bowl): cut out of the member's mesh
    for mname, mem in (desc.get("members") or {}).items():
        comp = (mem or {}).get("component")
        if comp not in mr.COMPONENTS or "pose" not in mem:
            continue
        tris = mr.component_tris(comp)
        for pm_, pn, _ in body_parts:
            cut = vw.PART_IN_MESH.get((comp, pn)) if pm_ == mname else None
            if cut:
                c = tris.mean(axis=1)
                tris = tris[~np.all((c > cut["lo"]) & (c < cut["hi"]), axis=1)]
        pose = mr.component_pose(mem)
        mesh_name = f"{comp} body" if body_parts else comp
        head = mock_head(mem)
        if head:  # the head as a prim of its own that turns about the (guessed) hinge: <member>/body + <member>/<part>
            pname, hinge = head
            base, arm = split_head(tris)
            prim = xform(stage, f"{root}/{ident(mname)}", pose[:3], pose[3])
            visual(stage, f"{root}/{ident(mname)}/body", f"{mesh_name} base", base, COLOURS["member"])
            hx, hz = MOCK_HEAD["hinge"]
            hprim = xform(stage, f"{root}/{ident(mname)}/{ident(pname)}", (hx, 0.0, hz))
            value = (state_members.get(mname) or {}).get(pname, (mem["parts"][pname].get("states") or [None])[0])
            hprim.GetAttribute("xformOp:rotateZ").Set(0.0)
            rot = UsdGeom.Xformable(hprim).AddRotateYOp(opSuffix="hinge")  # about -y = opening (as in MuJoCo)
            rot.Set(-float(hinge.get(value, 0.0)))
            visual(stage, f"{root}/{ident(mname)}/{ident(pname)}/mesh", f"{mesh_name} head", arm, COLOURS["member"])
            set_attr(hprim, "hestia:category", "part")
            set_attr(hprim, "hestia:yaml", f"members.{mname}.parts.{pname}")
            copy_yaml(hprim, mem["parts"][pname])
            if value not in hinge:
                warnings.append(f"{name}: {mname}.{pname} is '{value}', which has no hinge angle: shown at 0 deg")
        else:
            prim = visual(stage, f"{root}/{ident(mname)}", mesh_name, tris, COLOURS["member"], pose[:3], pose[3])
        set_attr(prim, "hestia:category", "member")
        set_attr(prim, "hestia:yaml", f"members.{mname}")
        copy_yaml(prim, mem, skip=("features",))  # features get marker prims of their own (below)
        copy_yaml(prim, {k: v for k, v in (state_members.get(mname) or {}).items() if not isinstance(v, dict)},
                  "hestia:state")  # dict values (e.g. the bowl's contents) belong to that part's prim
        box_lines(stage, f"{root}/{ident(mname)}/bbox", *bounds(mr.component_tris(comp)), GUIDE_COLOURS["member"])
        report(f"{name}: {mname} ({comp})", *world(pose))

    for mname, mem in members.items():  # features: markers at their pose, with their YAML and current state
        for fname, feat in ((mem or {}).get("features") or {}).items():
            pose = mr.feature_pose(m, mname, fname)
            if pose is None:
                continue
            prim = marker(stage, f"{root}/features/{ident(mname)}_{ident(fname)}", "feature", pose[:3], pose[3])
            set_attr(prim, "hestia:yaml", f"members.{mname}.features.{fname}")
            copy_yaml(prim, feat)
            set_attr(prim, "hestia:state", (state_members.get(mname) or {}).get(fname))
            link(prim, "member_prim", f"{root}/{ident(mname)}")
            report(f"{name}: feature {mname}.{fname}", *world(pose))

    for mname, pname, comp in body_parts:
        pose = vw.part_mesh_pose(m, mname, pname)
        part = members[mname]["parts"][pname]
        prim = visual(stage, f"{root}/{ident(mname)}_{ident(pname)}", comp, mr.component_tris(comp),
                      COLOURS["part"], pose[:3], pose[3])
        set_attr(prim, "hestia:category", "part")
        set_attr(prim, "hestia:yaml", f"members.{mname}.parts.{pname}")
        copy_yaml(prim, part)
        copy_yaml(prim, (state_members.get(mname) or {}).get(pname), "hestia:state")
        link(prim, "part_of_prim", f"{root}/{ident(mname)}")
        home = mr.in_member_frame(members[mname], part["home"])  # the home's pose in the module frame
        home_path = f"{root}/homes/{ident(mname)}_{ident(pname)}"
        hprim = marker(stage, home_path, "home", home[:3], home[3])
        set_attr(hprim, "hestia:yaml", f"members.{mname}.parts.{pname}.home")
        link(hprim, "part_prim", prim.GetPath().pathString)
        link(prim, "home_prim", home_path)
        box_lines(stage, f"{prim.GetPath()}/bbox", *bounds(mr.component_tris(comp)), GUIDE_COLOURS["item"])
        report(f"{name}: {mname}.{pname} ({comp})", *world(pose))
        report(f"{name}: home of {mname}.{pname}", *world(home))

    for pname, port in (desc.get("ports") or {}).items():  # ports: markers (a box for a zone with a size)
        pose = mr.port_pose(m, pname)
        size = port.get("size") if isinstance(port.get("size"), list) and len(port["size"]) >= 2 else None
        prim = marker(stage, f"{root}/ports/{ident(pname)}", "port", pose[:3], pose[3], size)
        if not mr.port_open(m, pname):
            UsdGeom.Gprim(stage.GetPrimAtPath(f"{root}/ports/{ident(pname)}/shape")).CreateDisplayColorAttr(
                [Gf.Vec3f(*PORT_CLOSED)])
        set_attr(prim, "hestia:yaml", f"ports.{pname}")
        copy_yaml(prim, port)
        copy_yaml(prim, (state.get("ports") or {}).get(pname), "hestia:state")
        owner = port.get("owner")
        link(prim, "owner_prim", root if owner in (None, name) else f"{root}/{ident(owner)}")
        held = mr.port_holds(m, pname)
        if held:
            link(prim, "holds_prim", f"{root}/items/{ident(held)}")
        report(f"{name}: port {pname}", *world(pose))

    for iname, item in (state.get("items") or {}).items():
        comp = item.get("component")
        if comp not in mr.COMPONENTS or "pose" not in item or item.get("part_of"):  # part_of: exported as the part
            continue
        pose = mr.component_pose(item)
        prim = visual(stage, f"{root}/items/{ident(iname)}", comp, mr.component_tris(comp), COLOURS["item"],
                      pose[:3], pose[3])
        set_attr(prim, "hestia:category", "item")
        set_attr(prim, "hestia:yaml", f"{name}.state.yaml items.{iname}")
        copy_yaml(prim, item)
        kind, where = mr.item_holder(m, iname)
        if kind == "port":
            link(prim, "at_prim", f"{root}/ports/{ident(where)}")
        elif kind == "member":
            link(prim, "on_prim", f"{root}/{ident(where)}")
        box_lines(stage, f"{prim.GetPath()}/bbox", *bounds(mr.component_tris(comp)), GUIDE_COLOURS["item"])
        report(f"{name}: item {iname} ({comp})", *world(pose))
    stage.GetRootLayer().Save()


def write_view(places, placed, components, robot):
    """scene_view.usda: everything at its world pose + light + floor (+ the Panda)."""
    stage, _ = new_stage(os.path.join(OUT_DIR, "scene_view.usda"), "World")
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(800.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2500.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 25.0, 0.0))
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.5, -0.005))
    floor.AddScaleOp().Set(Gf.Vec3f(6.0, 6.0, 0.01))
    floor.CreateDisplayColorAttr([Gf.Vec3f(*COLOURS["floor"])])

    xform(stage, "/World/KitchenStatic").GetReferences().AddReference("./kitchen_static.usda")
    for name, fr in placed:
        xform(stage, f"/World/{ident(name)}", fr.p, fr.yaw).GetReferences().AddReference(f"./{name}.usda")
    for i, entry in enumerate(components):  # plain components of scene.yaml (geometry only)
        comp = entry.get("component")
        if comp not in mr.COMPONENTS:
            continue
        x, y, yaw = place(entry, places)
        z = 0.0 if entry.get("on", "floor") == "floor" else u_layout.table_top(entry["on"])
        label = entry.get("name") or f"{comp} {i + 1}"
        visual(stage, f"/World/components/{ident(label)}", comp, mr.component_tris(comp), COLOURS["member"],
               (x, y, z), yaw)
        report(f"component {label} ({comp})", (x, y, z), yaw)
    ext = getattr(franka_cfg, "FINGER_EXTENSION", None) if robot else None
    ext_mesh = None
    if ext and os.path.isfile(os.path.join(REPO, ext["file"])):
        ext_mesh = mesh_file(os.path.splitext(os.path.basename(ext["file"]))[0], mr.read_stl(os.path.join(REPO, ext["file"])) * 0.001, (0.15, 0.45, 0.85))
    if robot:
        x, y, z, yaw = u_layout.robot_pose(places, u_layout.table_top(u_layout.ADAPTER_TABLE))
        xform(stage, "/World/Panda", (x, y, z), yaw)
        report("Panda (NVIDIA USD, joint 1 axis)", (x, y, z), yaw)
    path = stage.GetRootLayer().realPath
    stage.GetRootLayer().Save()
    del stage
    if robot:
        # The https reference is added on the layer only (no stage open): plain pxr cannot open https assets and would
        # warn on every recomposition; Isaac Sim's resolver loads it.
        layer = Sdf.Layer.FindOrOpen(path)
        spec = layer.GetPrimAtPath("/World/Panda")
        spec.referenceList.Prepend(Sdf.Reference(PANDA_USD))
        for vset, choice in PANDA_VARIANTS.items():
            spec.variantSelections[vset] = choice
        if ext_mesh:  # Track 3's finger extensions as children of both fingers (visual only), at franka_cfg's pose
            w, qx, qy, qz = ext["quat"]
            for finger in ("panda_leftfinger", "panda_rightfinger"):
                prim = Sdf.CreatePrimInLayer(layer, f"/World/Panda/{PANDA_HAND}/{finger}/finger_extension")
                prim.specifier, prim.typeName = Sdf.SpecifierDef, "Xform"
                prim.referenceList.Prepend(Sdf.Reference(f"./{ext_mesh}"))
                Sdf.AttributeSpec(prim, "xformOp:translate", Sdf.ValueTypeNames.Double3).default = Gf.Vec3d(*ext["pos"])
                Sdf.AttributeSpec(prim, "xformOp:orient", Sdf.ValueTypeNames.Quatd).default = Gf.Quatd(w, qx, qy, qz)
                Sdf.AttributeSpec(prim, "xformOpOrder", Sdf.ValueTypeNames.TokenArray,
                                  Sdf.VariabilityUniform).default = ["xformOp:translate", "xformOp:orient"]
            print(f"  finger extensions ({ext['file']}) on panda_leftfinger + panda_rightfinger")
        layer.Save()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default=SCENE_FILE, help="scene file (default: scene.yaml of u_table_layout)")
    p.add_argument("--no-robot", action="store_true", help="leave the Panda out of scene_view.usda")
    args = p.parse_args()
    os.makedirs(os.path.join(OUT_DIR, "meshes"), exist_ok=True)
    for f in os.listdir(OUT_DIR):  # the stage files are rewritten each run; meshes are reused by content
        if f.endswith(".usda"):
            os.remove(os.path.join(OUT_DIR, f))
    places = u_layout.placements()
    modules, components = load_scene(args.scene)
    print(f"[INFO] USD {'.'.join(map(str, Usd.GetVersion()))}; world poses (compare with preview_kitchen.py):")
    write_static(places)
    placed, warnings = [], []
    for entry in modules:
        name = entry.get("module")
        if not name or name not in mr.module_names():
            warnings.append(f"module '{name}': no module/{name}/{name}.module.yaml, skipped")
            continue
        m = mr.load_module(name)
        fr = module_frame(m, entry, places)
        report(f"{name}: module frame", fr.p, fr.yaw)
        write_module(m, fr, warnings)
        placed.append((name, fr))
    write_view(places, placed, components, robot=not args.no_robot)
    for w in warnings:
        print("[WARN]", w)
    print(f"[INFO] wrote {OUT_DIR}/scene_view.usda (+ kitchen_static.usda, {len(placed)} module file(s), meshes/)")


if __name__ == "__main__":
    main()
