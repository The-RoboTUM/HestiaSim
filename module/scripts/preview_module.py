"""MuJoCo preview of one Hestia module, alone in its own frame. Needs only this repo: module/<name>/*.yaml and the
component meshes in components/. Dependencies: mujoco, pyyaml (numpy and glfw come with mujoco).

    cd module/scripts
    uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station
    uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station --set mixer.arm=open
    MUJOCO_GL=egl uv run --no-project --with mujoco --with pyyaml --with pillow python preview_module.py mixer_station --snapshot out.png

Window (module_viewer_mujoco.py, our own MuJoCo window): Tab opens / closes the left panel with the module's controls:
    View     markers (task space, ports, items, labels), frame (members turn see-through)
    Members  one row per state the YAML lists (e.g. mixer.knob O | snail | 1-5 | M, mixer.mixer_top closed | open)
    Ports    open / closed (from open_when), accepts    Items, Module (task space, homes, features, keep_out), Plan
    Reload YAML, Camera, Reset (start state)
Mouse: left drag = rotate, right drag = move, scroll = zoom. Backspace = back to the start state. Esc = close.
Editing a YAML file while the preview runs also reloads the markers and the panel. Click a section header to fold it.

Mock arm (mixer v2 only, bootstrap): the mixer mesh is cut into base + arm and the arm turns on a real hinge joint.
The cut and the hinge axis are guesses, not measured; a real version needs the features (lever, knob) and the
operable parts designed in the module YAML first. --no-mock-arm turns it off.
"""

import argparse
import collections
import copy
import math
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import module_viewer_mujoco as mv  # noqa: E402
import module_rules as mr  # noqa: E402
import module_view as vw  # noqa: E402
import mujoco  # noqa: E402

# MOCK arm: which part swings, and its angles per state, come from the module YAML (the part with a `hinge:` entry).
# Only the mesh cut lives here, because the YAML holds no geometry for it. For "mixer v2": in the mixer frame with
# z = 0 at its bottom, +x = front, metres. Read off the mixer's collision boxes in training/.../kitchen_pour/layout.py:
# swinging piece = head above the column + everything above the bowl rim in front of the column; hinge along the
# mixer's y axis at the middle of the column top (GUESS).
MOCK_ARM = dict(component="mixer v2", head_z=0.285, lid_z=0.222, column_front_x=-0.125, hinge=(-0.21, 0.285))


# ---------------------------------------------------------------- meshes (no trimesh: plain numpy)
read_stl = mr.read_stl  # STL reading lives in module_rules (also used for member frames); kept here for preview_kitchen


def stl_bytes(tris):
    """Binary STL (MuJoCo reads binary STL only)."""
    tris = np.asarray(tris, np.float32)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tris
    return b"\0" * 80 + struct.pack("<I", len(tris)) + rec.tobytes()


component_tris = mr.component_tris


def mock_arm_member(m):
    """(member, part, hinge angles) of the first part with a `hinge:` entry on a member whose mesh can be cut,
    else (None, None, None). The part name is whatever the YAML calls it."""
    for mname, mem in (m["desc"].get("members") or {}).items():
        if mem.get("component") != MOCK_ARM["component"]:
            continue
        for pname, part in (mem.get("parts") or {}).items():
            if isinstance(part, dict) and isinstance(part.get("hinge"), dict):
                return mname, pname, part["hinge"]
    return None, None, None


def split_arm(tris):
    c = tris.mean(axis=1)
    arm = (c[:, 2] > MOCK_ARM["head_z"]) | ((c[:, 2] > MOCK_ARM["lid_z"]) & (c[:, 0] > MOCK_ARM["column_front_x"]))
    hx, hz = MOCK_ARM["hinge"]
    return tris[~arm], tris[arm] - np.array([hx, 0.0, hz])  # arm: hinge axis at its origin


# ---------------------------------------------------------------- model
def _f(v):
    return " ".join(f"{x:.6g}" for x in v)


def _quat_yaw(deg):
    h = math.radians(deg) / 2
    return (math.cos(h), 0.0, 0.0, math.sin(h))


def load_with_overrides(name, overrides=(), state_path=None):
    """Load a module and apply `member.state=value` overrides (e.g. from --set)."""
    m = mr.load_module(name, state_path)
    for kv in overrides:
        key, val = kv.split("=", 1)
        mname, k = key.split(".", 1)
        m["state"].setdefault("members", {}).setdefault(mname, {})[k] = val
    return m


def module_parts(m, fr, prefix="", mock_arm=True):
    """MJCF pieces for one module placed at frame `fr` (members + items from components/, mock arm).
    Names start with `prefix`, so several modules can share one scene (kitchen preview)."""
    desc, state = m["desc"], m["state"]
    members = desc.get("members") or {}
    out = dict(assets={}, meshes=[], world=[], actuators=[], member_boxes={}, item_boxes={}, see_through=[],
               arm_member=None, arm_part=None, hinge=None, prefix=prefix)
    arm_member, arm_part, hinge = mock_arm_member(m) if mock_arm else (None, None, None)
    out["arm_member"], out["arm_part"], out["hinge"] = arm_member, arm_part, hinge

    def add_mesh(name, tris):
        out["assets"][f"{name}.stl"] = stl_bytes(tris)
        out["meshes"].append(f'<mesh name="{name}" file="{name}.stl"/>')

    for mname, mem in members.items():
        comp = mem.get("component")
        if comp not in mr.COMPONENTS or "pose" not in mem:
            continue
        tris = component_tris(comp)
        if mem.get("class") != "surface":  # bounds for the member box (description pose: mock arm closed)
            flat = tris.reshape(-1, 3)
            out["member_boxes"][mname] = (flat.min(axis=0), flat.max(axis=0))
        x, y, z, yaw = mr.component_pose(mem)  # mesh origin; the member frame may sit elsewhere (`origin:`)
        wp, wyaw = fr.point((x, y, z)), fr.yaw + yaw
        rgba = "0.78 0.78 0.75 1" if mem.get("class") == "surface" else "0.85 0.85 0.88 1"  # board toned down (glare)
        g = f"{prefix}{mname}"
        if mem.get("class") != "surface":
            out["see_through"].append(g)
        for pm_, pn, _ in vw.part_bodies(m):  # parts with a mesh of their own are drawn as moving bodies, not here
            cut = vw.PART_IN_MESH.get((comp, pn)) if pm_ == mname else None
            if cut:
                c = tris.mean(axis=1)
                tris = tris[~np.all((c > cut["lo"]) & (c < cut["hi"]), axis=1)]
        if mname == arm_member:
            base, arm = split_arm(tris)
            add_mesh(g, base)
            add_mesh(f"{g}_arm", arm)
            hx, hz = MOCK_ARM["hinge"]
            hp = wp + mr.rot_z(wyaw) @ np.array([hx, 0.0, hz])
            hi = math.radians(max(hinge.values()))
            out["world"].append(
                f'<body name="{g}_arm" pos="{_f(hp)}" quat="{_f(_quat_yaw(wyaw))}" gravcomp="1">'
                f'<inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>'
                f'<joint name="{g}_arm_hinge" type="hinge" axis="0 -1 0" range="0 {hi + 0.1:.4f}" damping="3"/>'
                f'<geom name="{g}_arm" type="mesh" mesh="{g}_arm" rgba="0.78 0.80 0.86 1" contype="0" conaffinity="0"/></body>')
            out["see_through"].append(f"{g}_arm")
            out["actuators"].append(f'<position name="{g}.arm" joint="{g}_arm_hinge" kp="20" ctrlrange="0 {hi:.4f}"/>')
        else:
            add_mesh(g, tris)
        out["world"].append(f'<geom name="{g}" type="mesh" mesh="{g}" pos="{_f(wp)}" quat="{_f(_quat_yaw(wyaw))}" '
                            f'rgba="{rgba}" contype="0" conaffinity="0"/>')

    out["part_bodies"] = []
    for mname, pname, comp in vw.part_bodies(m):  # e.g. the bowl: a mocap body, moved by sync_parts()
        g = f"{prefix}part_{mname}_{pname}"
        tris = component_tris(comp)
        add_mesh(g, tris)
        flat = tris.reshape(-1, 3)
        out["item_boxes"][pname] = (flat.min(axis=0), flat.max(axis=0))  # used while it is an item (named like the part)
        out["world"].append(f'<body name="{g}" mocap="true"><geom name="{g}" type="mesh" mesh="{g}" '
                            f'rgba="0.86 0.86 0.90 1" contype="0" conaffinity="0"/></body>')
        out["part_bodies"].append((mname, pname, g))

    b, helper = mr.boundary(m), mr._get(desc, "boundary", "shown_as")
    if b and helper in mr.COMPONENTS and os.path.isfile(mr.component_file(helper)):  # display only (the board)
        g = f"{prefix}boundary_{helper.replace(' ', '_')}"
        add_mesh(g, component_tris(helper))
        wp = fr.point((b["centre"][0], b["centre"][1], -mr.frame_height(m)))  # its bottom centre on the table
        out["world"].append(f'<geom name="{g}" type="mesh" mesh="{g}" pos="{_f(wp)}" quat="{_f(_quat_yaw(fr.yaw))}" '
                            f'rgba="0.78 0.78 0.75 1" contype="0" conaffinity="0"/>')

    for iname, item in (state.get("items") or {}).items():
        comp = item.get("component")
        if comp not in mr.COMPONENTS or "pose" not in item or item.get("part_of"):  # part_of: drawn as a part body
            continue
        tris = component_tris(comp)
        flat = tris.reshape(-1, 3)
        out["item_boxes"][iname] = (flat.min(axis=0), flat.max(axis=0))
        g = f"{prefix}item_{iname}"
        add_mesh(g, tris)
        x, y, z, yaw = mr.component_pose(item)  # mesh origin; the item frame may be its corner (`origin:`)
        # a mocap body, so the mesh follows the live state (sync_parts), e.g. when the Panda takes the container
        out["world"].append(f'<body name="{g}" mocap="true" pos="{_f(fr.point((x, y, z)))}" '
                            f'quat="{_f(_quat_yaw(fr.yaw + yaw))}"><geom name="{g}" type="mesh" mesh="{g}" '
                            f'rgba="0.30 0.55 0.85 1" contype="0" conaffinity="0"/></body>')
        out.setdefault("item_bodies", []).append((iname, g))
    return out


def scene_xml(name, parts_list, extra_world="", floor_half=2.0):
    """One MJCF scene (look, lights, floor) holding the given module parts (+ extra world geoms)."""
    meshes = "".join("".join(p["meshes"]) for p in parts_list)
    world = "".join("".join(p["world"]) for p in parts_list)
    actuators = "".join("".join(p["actuators"]) for p in parts_list)
    assets = {k: v for p in parts_list for k, v in p["assets"].items()}
    xml = f"""<mujoco model="{name}">
  <compiler angle="radian" inertiafromgeom="false"/>
  <option timestep="0.002"/>
  <visual>
    <global offwidth="1600" offheight="1000"/>
    <headlight ambient="0.25 0.25 0.27" diffuse="0.3 0.3 0.3" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map shadowclip="1.5" shadowscale="0.6" haze="0.4" znear="0.02"/>
    <rgba haze="0.16 0.18 0.22 1"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.32 0.36 0.42" rgb2="0.08 0.09 0.11" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" mark="edge" rgb1=".30 .32 .35" rgb2=".26 .28 .31" markrgb=".45 .47 .5" width="300" height="300"/>
    <material name="floor" texture="grid" texuniform="true" texrepeat="4 4" reflectance="0.04"/>
    {meshes}
  </asset>
  <worldbody>
    <light pos="1 -1 3" dir="-0.3 0.3 -1" directional="true" castshadow="true" diffuse="0.5 0.5 0.48" specular="0.2 0.2 0.2"/>
    <light pos="-1.5 1.5 2.5" dir="0.5 -0.5 -1" directional="true" castshadow="false" diffuse="0.25 0.27 0.3" specular="0 0 0"/>
    <geom name="floor" type="plane" size="{floor_half} {floor_half} 0.1" material="floor"/>
    {world}{extra_world}
  </worldbody>
  <actuator>{actuators}</actuator>
</mujoco>"""
    return xml, assets


def module_ctx(m, fr, parts, model, data, view, args=None):
    """Context of one module inside a compiled scene (what the panel, markers and state functions use)."""
    p = parts["prefix"]
    ctx = dict(m=m, fr=fr, model=model, data=data, item_boxes=parts["item_boxes"], member_boxes=parts["member_boxes"],
               arm_member=parts["arm_member"], arm_part=parts["arm_part"], hinge=parts["hinge"], args=args,
               see_through=[model.geom(g).id for g in parts["see_through"]], frame_shown=None, view=view,
               start_state=copy.deepcopy(m["state"]))
    if parts["arm_member"]:
        ctx["arm_act"] = model.actuator(f"{p}{parts['arm_member']}.arm").id
        ctx["arm_qadr"] = model.jnt_qposadr[model.joint(f"{p}{parts['arm_member']}_arm_hinge").id]
    ctx["part_bodies"] = [(mn, pn, model.body(g).mocapid[0]) for mn, pn, g in parts.get("part_bodies", [])]
    ctx["item_bodies"] = [(i, model.body(g).mocapid[0]) for i, g in parts.get("item_bodies", [])]
    sync_arm(ctx, snap=True)
    sync_parts(ctx)
    set_see_through(ctx, True)
    return ctx


def build(args):
    m = load_with_overrides(args.module, args.set, args.state)
    members = m["desc"].get("members") or {}
    zmin = min([mem["pose"][2] for mem in members.values() if "pose" in mem] + [0.0])
    fr = mr.Frame(0.0, 0.0, mr.frame_height(m) - zmin, 0.0)  # module alone: the floor stands for the table; frame = world
    parts = module_parts(m, fr, "", args.mock_arm)
    xml, assets = scene_xml(m["name"], [parts])
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    return module_ctx(m, fr, parts, model, data, dict(module_view=True, frame=True, boundary=True), args)


# ---------------------------------------------------------------- state
def is_arm(ctx, mname, key):
    return mname == ctx["arm_member"] and key == ctx["arm_part"]


def sync_arm(ctx, snap=False):
    """Mock arm motor target = the arm state (snap: put the joint there at once)."""
    if not ctx["arm_member"]:
        return
    val = mr.current(ctx["m"]["state"], ctx["arm_member"], ctx["arm_part"])
    target = math.radians(ctx["hinge"].get(val, 0))
    ctx["data"].ctrl[ctx["arm_act"]] = target
    if snap:
        ctx["data"].qpos[ctx["arm_qadr"]] = target
    mujoco.mj_forward(ctx["model"], ctx["data"])


def sync_parts(ctx):
    """Put each part body (e.g. the bowl) and item body (e.g. the container) where the live state says."""
    for iname, mid in ctx.get("item_bodies", []):
        item = (ctx["m"]["state"].get("items") or {}).get(iname)
        if item and "pose" in item:
            pose = mr.component_pose(item)
            ctx["data"].mocap_pos[mid] = ctx["fr"].point(pose[:3])
            ctx["data"].mocap_quat[mid] = _quat_yaw(ctx["fr"].yaw + pose[3])
    for mname, pname, mid in ctx.get("part_bodies", []):
        pose = mv.safe(lambda: vw.part_mesh_pose(ctx["m"], mname, pname), None)
        if pose is None:
            continue
        ctx["data"].mocap_pos[mid] = ctx["fr"].point(pose[:3])
        ctx["data"].mocap_quat[mid] = _quat_yaw(ctx["fr"].yaw + pose[3])
    mujoco.mj_forward(ctx["model"], ctx["data"])


# Panel only: shorter texts for state values in rows with many buttons (the YAML value stays the same).
SHORT_VALUES = {"snail": "@"}   # the knob's slow fold-in position; @ looks like a snail


# Demo poses for a part with a home (module frame): the viewer reports them through mr.place_part(), which decides
# part / item by the tolerance in the module file. ("rel", offset from the home) or ("abs", pose).
# "pouring": the bowl held by the Panda 18 cm above the container's bottom centre (the container is 7 cm high), to
# pour into it; then back home. Leaving the home makes it an item at once; the pickup zone is not involved (it only
# matters for handing items to / from another module).
PART_MOVES = {"home": (("rel", (0, 0, 0)), None), "+5 mm": (("rel", (0.005, 0, 0)), None),
              "pouring": (("above", ("container", 0.18)), ("carried_by", "panda"))}
# Items that start at a port: put back there, or taken away by the Panda (lifted 30 cm, out of the zone).
ITEM_MOVES = ("in zone", "taken by Panda")


def move_part(ctx, mname, pname, label):
    m = ctx["m"]
    mem, part = m["desc"]["members"][mname], m["desc"]["members"][mname]["parts"][pname]
    hx, hy, hz, hyaw = mr.in_member_frame(mem, part["home"])
    (kind, v), holder = PART_MOVES[label]
    if kind == "above":  # above an item's mesh origin (its bottom centre)
        target, dz = v
        if target not in (m["state"].get("items") or {}):
            log_event(ctx, f"{mname}.{pname}: {label} refused, no item `{target}`")
            return
        cx, cy, cz, _ = mr.component_pose(m["state"]["items"][target])
        pose = [cx, cy, cz + dz, hyaw]
    else:
        pose = [hx + v[0], hy + v[1], hz + v[2], hyaw]
    before = "item" if mr.parts_away(m).get((mname, pname)) else "part"
    now, dist, _, why = mr.place_part(m, f"{mname}.{pname}", pose, holder)
    if now == "blocked":
        log_event(ctx, f"{mname}.{pname}: {label} refused, {why}")
        print(f"[INFO] {mname}.{pname}: {label} refused ({why})")
        return
    ctx.setdefault("part_moves", {})[(mname, pname)] = label
    log_event(ctx, f"{mname}.{pname}: {label} ({dist * 1000:.0f} mm from home) -> {now}"
                   + (f" (was {before})" if now != before else ""))
    sync_parts(ctx)


def start_port_items(ctx):
    """[(item, port, start pose)] for items that start at a port with a capacity (e.g. the container)."""
    start = (ctx.get("start_state") or {}).get("items") or {}
    ports = ctx["m"]["desc"].get("ports") or {}
    return [(i, it["at"], it["pose"]) for i, it in start.items()
            if it.get("at") in ports and "capacity" in ports[it["at"]] and "pose" in it and not it.get("part_of")]


def move_start_item(ctx, iname, port, start_pose, label):
    x, y, z, yaw = start_pose
    pose, holder = ((start_pose, ("at", port)) if label == "in zone"
                    else ([x, y, z + 0.30, yaw], ("carried_by", "panda")))
    now, why = mr.move_item(ctx["m"], iname, pose, holder)
    if now == "blocked":
        log_event(ctx, f"{iname}: {label} refused, {why}")
        print(f"[INFO] {iname}: {label} refused ({why})")
        return
    log_event(ctx, f"{iname}: {label}")
    sync_parts(ctx)


def log_event(ctx, text):
    ctx.setdefault("events", collections.deque(maxlen=14)).appendleft(
        (time.strftime("%H:%M:%S"), ctx.get("event_prefix", "") + text))  # prefix = module name in the kitchen


def set_state(ctx, mname, key, val):
    old = mr.current(ctx["m"]["state"], mname, key)
    before = dict((ctx["m"]["state"].get("members") or {}).get(mname) or {})
    ok, why = mr.change_state(ctx["m"], mname, key, val)  # the module file's rules (knob steps, enter_when, driven_by)
    if not ok:
        log_event(ctx, f"{mname}.{key}: {old} -> {val} refused, {why}")
        print(f"[INFO] {mname}.{key}: {val} refused ({why})")
        return
    if old != val:
        held = " (only while held: springs back when let go)" if val in mr.momentary(ctx["m"]["desc"], mname, key) else ""
        log_event(ctx, f"{mname}.{key}: {old} -> {val}{held}")
    after = (ctx["m"]["state"].get("members") or {}).get(mname) or {}
    for k2, v2 in after.items():  # states that moved along (driven_by), e.g. mixer_top with the lever
        if k2 != key and before.get(k2) != v2:
            log_event(ctx, f"  {mname}.{k2}: {before.get(k2)} -> {v2} (moves with {key})")
    sync_arm(ctx)  # the mock head follows mixer_top, whichever state moved it
    print(f"[INFO] {mname}.{key} = {val}")


def state_choice(ctx, m, mname, key, vals):
    """Panel row for one state. A knob (`kind: knob`) gets  <  value  >  (one step left / right, the current position
    in the middle); other states get one button per value."""
    if mr._get(m["desc"], "members", mname, "features", key, "kind") == "knob":
        def step(opt, mn=mname, k=key):
            if opt == "value":  # the middle box only shows the position
                return
            nxt = mr.turn(m, mn, k, -1 if opt == "<" else 1)
            if nxt is None:
                log_event(ctx, f"{mn}.{k}: already at the end of the ring")
            else:
                set_state(ctx, mn, k, nxt)

        def shown(opt, mn=mname, k=key):
            if opt != "value":
                return opt
            cur = str(mr.current(m["state"], mn, k))
            return SHORT_VALUES.get(cur, cur)
        return mv.Choice(f"{mname}.{key}", ["<", "value", ">"], lambda: "value", step, display=shown)
    label = f"{mname}.{key}" + (" (mock)" if is_arm(ctx, mname, key) else "")
    many = len(vals) > 4  # many values: narrower label, short texts
    return mv.Choice(label, vals, lambda mn=mname, k=key: mr.current(m["state"], mn, k),
                     lambda val, mn=mname, k=key: set_state(ctx, mn, k, val),
                     label_frac=0.3 if many else 0.5, display=SHORT_VALUES if many else None)


def reset_state(ctx):
    ctx["m"]["state"] = copy.deepcopy(ctx["start_state"])
    ctx.pop("part_moves", None)
    log_event(ctx, "reset to the start state")
    sync_arm(ctx, snap=True)
    sync_parts(ctx)


def set_see_through(ctx, on):  # members see-through while the frame is shown (the origin is under them)
    if ctx["frame_shown"] == on:
        return
    ctx["frame_shown"] = on
    for g in ctx["see_through"]:
        ctx["model"].geom_rgba[g, 3] = 0.25 if on else 1.0


# ---------------------------------------------------------------- markers -> mjvScene
def draw(scn, marks):
    for mk in marks:
        if scn.ngeom >= scn.maxgeom:
            return
        g, kind = scn.geoms[scn.ngeom], mk[0]
        eye = np.eye(3).flatten()
        if kind in ("arrow", "capsule"):
            _, a, b, w, rgba = mk
            t = mujoco.mjtGeom.mjGEOM_ARROW if kind == "arrow" else mujoco.mjtGeom.mjGEOM_CAPSULE
            mujoco.mjv_initGeom(g, t, np.zeros(3), np.zeros(3), eye, np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, t, w, np.asarray(a, float), np.asarray(b, float))
        elif kind == "sphere":
            _, p, r, rgba = mk
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r] * 3), np.asarray(p, float), eye,
                                np.asarray(rgba, np.float32))
        elif kind in ("box", "linebox"):
            _, p, half, R, rgba = mk
            t = mujoco.mjtGeom.mjGEOM_BOX if kind == "box" else mujoco.mjtGeom.mjGEOM_LINEBOX
            mujoco.mjv_initGeom(g, t, np.asarray(half, float), np.asarray(p, float), np.asarray(R).flatten(),
                                np.asarray(rgba, np.float32))
        elif kind == "label":
            _, p, text = mk
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.array([0.02] * 3), np.asarray(p, float), eye,
                                np.ones(4, np.float32))
            g.label = text[:99]
        g.castshadow = 0  # markers are annotation: no shadows on the floor
        scn.ngeom += 1


def module_mtime(name):
    folder = os.path.join(mr.MODULE_ROOT, name)
    return max(os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(".yaml"))


def reload_module(ctx):
    """Re-read the YAML. A broken file keeps the last good version (and says so) instead of crashing."""
    try:
        fresh = mr.load_module(ctx["m"]["name"], getattr(ctx.get("args"), "state", "") or None)
    except Exception as e:  # noqa: BLE001  (half-edited YAML, unknown structure, ...)
        print(f"[WARN] could not reload {ctx['m']['name']}: {type(e).__name__}: {e} (keeping the last good version)")
        return
    ctx["m"].update(desc=fresh["desc"], plan=fresh["plan"], problems=fresh["problems"])
    sync_parts(ctx)  # a changed home moves the part body at once
    ctx["rebuild_panel"] = True
    log_event(ctx, "reloaded the YAML")
    print(f"[INFO] reloaded {ctx['m']['name']} (meshes keep their places)")


def home_camera(ctx, cam):
    members = ctx["m"]["desc"].get("members") or {}
    focus = next((mr.component_pose(mem)[:3] for mem in members.values() if mem.get("class") != "surface" and "pose" in mem),
                 (0, 0, 0))
    cam.lookat[:] = ctx["fr"].point(focus) + (0, 0, 0.12)
    # Isometric start view (Jeffrey, 2026-12-03, from his screenshot; turned with the frame 2026-12-06): azimuth 45 deg
    # = looking along module (+x, +y), so station_origin is in front (x to the lower right, y to the lower left);
    # elevation -35.26 deg = the true isometric angle atan(1/sqrt(2)). In the U layout (station +x = north,
    # +y = west) the camera stands at the station's south-east corner, inside the U, and looks north-west.
    cam.distance, cam.azimuth, cam.elevation = 1.35, 45, -35.26


HELP = ("Tab\nShift+Tab\nmouse", "panel on / off\nstate monitor on / off\nleft = rotate, right = move, scroll = zoom")


def panel_items(ctx, cam_reset):
    """The Tab panel: everything the module files say, in sections that fold (click the header)."""
    m, v = ctx["m"], ctx["view"]
    col_open, col_closed = vw.COL["open"][:3], vw.COL["closed"][:3]

    def toggle(key, label):
        return mv.Check(label, lambda: v[key], lambda on: v.__setitem__(key, on))

    items = [mv.Title(m["name"]),
             mv.Buttons([("Reload", lambda: reload_module(ctx)), ("Camera", cam_reset), ("Reset", lambda: reset_state(ctx))]),
             mv.Section("View"), toggle("boundary", "boundary"), toggle("module_view", "markers"),
             toggle("frame", f"frame {m['desc'].get('frame', '')}")]

    items.append(mv.Section("Members"))
    for mname, key, vals in mv.safe(lambda: mr.switchable_states(m["desc"]), []):
        items.append(state_choice(ctx, m, mname, key, vals))

    for mname, pname, _ in ctx.get("part_bodies", []):  # parts with a home: report a pose, the rule decides
        items.append(mv.Choice(f"{mname}.{pname} at", list(PART_MOVES),
                               lambda mn=mname, pn=pname: ctx.get("part_moves", {}).get(
                                   (mn, pn), "pouring" if mr.parts_away(m).get((mn, pn)) else "home"),
                               lambda val, mn=mname, pn=pname: move_part(ctx, mn, pn, val)))

    for iname, port, pose in start_port_items(ctx):  # items handed over at a port: in it, or taken away
        items.append(mv.Choice(iname, list(ITEM_MOVES),
                               lambda i=iname, p=port: "in zone" if (m["state"].get("items") or {}).get(i, {}).get("at") == p
                               else "taken by Panda",
                               lambda val, i=iname, p=port, ps=pose: move_start_item(ctx, i, p, ps, val)))

    items.append(mv.Section("Ports"))
    for pname in mv.safe(lambda: vw.port_names(m), []):
        items.append(mv.Info(pname, lambda p=pname: (lambda t, o: (t, col_open if o else col_closed))(*vw.port_status(m, p))))
        for i, (label, _) in enumerate(mv.safe(lambda p=pname: vw.port_rows(m, p), [])):
            items.append(mv.Info(label, lambda p=pname, i=i: vw.port_rows(m, p)[i][1], indent=True))

    items.append(mv.Section("Items"))
    for iname in mv.safe(lambda: vw.item_names(m), []):
        items.append(mv.Info(iname, lambda i=iname: vw.item_rows(m, i)[0]))
        for j, (label, _) in enumerate(mv.safe(lambda i=iname: vw.item_rows(m, i)[1], [])):
            items.append(mv.Info(label, lambda i=iname, j=j: vw.item_rows(m, i)[1][j][1], indent=True))

    items.append(mv.Section("Module"))
    for i, (label, _) in enumerate(mv.safe(lambda: vw.module_rows(m), [])):
        items.append(mv.Info(label, lambda i=i: vw.module_rows(m)[i][1]))

    items.append(mv.Section("Plan"))
    for i, _ in enumerate(mv.safe(lambda: vw.plan_rows(m), [])):
        items.append(mv.Info(f"{i + 1}", lambda i=i: vw.plan_rows(m)[i], label_frac=0.1))

    others = mv.safe(lambda: vw.other_fields(m), [])  # fields the viewer does not draw yet: shown so new YAML fields are visible at once
    items.append(mv.Section(f"Other fields in the module file ({len(others)})"))
    for i, (path, _) in enumerate(others):
        items.append(mv.Info(path, lambda i=i: vw.other_fields(m)[i][1], label_frac=0.7))

    return items


def watch_ports(ctx):
    """Log port changes (they follow from the member states through open_when)."""
    m, prev = ctx["m"], ctx.setdefault("port_prev", {})
    for p in mv.safe(lambda: vw.port_names(m), []):
        now = mv.safe(lambda p=p: mr.port_open(m, p), None)
        if p in prev and prev[p] != now:
            log_event(ctx, f"port {p}: {'CLOSED' if now else 'OPEN'} -> {'OPEN' if now else 'CLOSED'}")
        prev[p] = now


def monitor_items(ctx):
    """Right panel (Shift+Tab): the live state by kind (members, ports, items), * = differs from the state file;
    then recent events."""
    m = ctx["m"]
    items = [mv.Title("State monitor  (* = changed)")]
    for title, rows in mv.safe(lambda: vw.state_groups(m), []):
        items.append(mv.Section(f"{title} ({len(rows)})"))
        for path, val, changed in rows:
            items.append(mv.Info(path, (lambda v=val, c=changed: (v + "  *", mv.ACTIVE_TEXT) if c else v), label_frac=0.55))
    items.append(mv.Section("Events"))
    for t, text in list(ctx.get("events") or []) or [("", "no changes yet")]:
        items.append(mv.Info(t, lambda x=text: x, label_frac=0.22))
    return items


def overlays(ctx):
    return [(mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, *HELP)]


def draw_markers(ctx, scn):
    v = ctx["view"]
    set_see_through(ctx, v["frame"])
    try:
        marks = vw.markers(ctx["m"], ctx["fr"], ctx["item_boxes"], v["frame"], v["module_view"], v["boundary"],
                           ctx["member_boxes"])
    except Exception as e:  # noqa: BLE001  (a field the markers expect is missing or has another shape)
        if ctx.get("marker_error") != str(e):
            print(f"[WARN] markers: {type(e).__name__}: {e} (markers skipped until the YAML fits again)")
            ctx["marker_error"] = str(e)
        return
    ctx.pop("marker_error", None)
    draw(scn, marks)


# ---------------------------------------------------------------- run
def viewer(ctx, panel=True):
    model, data, m = ctx["model"], ctx["data"], ctx["m"]
    win = None

    def cam_reset():
        home_camera(ctx, win.cam)

    win = mv.Viewer(model, data, panel_items(ctx, cam_reset), title=f"Hestia module: {m['name']}", panel=panel,
                    right_items=lambda: monitor_items(ctx))
    win.on_reset = lambda: reset_state(ctx)
    cam_reset()
    mtime = [module_mtime(m["name"])]
    n_sub = max(1, round((1 / 60) / model.opt.timestep))

    def step():
        if module_mtime(m["name"]) != mtime[0]:
            mtime[0] = module_mtime(m["name"])
            reload_module(ctx)
        if ctx.pop("rebuild_panel", False):  # the YAML may have new ports, items, states or fields
            folded = {it.title.split(" (")[0] for it in win.panel.items if isinstance(it, mv.Section) and not it.open}
            win.panel.items = panel_items(ctx, cam_reset)
            for it in win.panel.items:
                if isinstance(it, mv.Section) and it.title.split(" (")[0] in folded:
                    it.open = False
        watch_ports(ctx)
        mujoco.mj_step(model, data, nstep=n_sub)

    win.run(step=step, draw_extra=lambda scn: draw_markers(ctx, scn), overlays=lambda: overlays(ctx))


def snapshot(ctx, path, panel=True):
    from PIL import Image  # only needed here

    cam = mujoco.MjvCamera()
    home_camera(ctx, cam)
    items = panel_items(ctx, lambda: None)
    rgb = mv.render_offscreen(ctx["model"], ctx["data"], items, cam, lambda scn: draw_markers(ctx, scn),
                              lambda: overlays(ctx), panel=panel,
                              right_items=monitor_items(ctx) if ctx["args"].monitor else None)
    Image.fromarray(rgb).save(path)
    print("saved", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("module", nargs="?", default="mixer_station",
                   help=f"module folder in module/ ({', '.join(mr.module_names())})")
    p.add_argument("--set", action="append", default=[], metavar="MEMBER.STATE=VALUE",
                   help="start with this state, e.g. mixer.arm=open")
    p.add_argument("--state", default="", help="read the state from this file instead (e.g. a mock-up)")
    p.add_argument("--no-mock-arm", dest="mock_arm", action="store_false", help="mixer as one rigid mesh")
    p.add_argument("--snapshot", default="", help="render this PNG and exit (needs pillow)")
    p.add_argument("--no-panel", action="store_true", help="start with the panel closed (Tab opens it)")
    p.add_argument("--monitor", action="store_true", help="--snapshot only: include the state monitor (right panel)")
    args = p.parse_args()
    ctx = build(args)
    print(f"[INFO] module {args.module} loaded; to check its files: python check_modules.py {args.module}")
    if args.snapshot:
        snapshot(ctx, args.snapshot, panel=not args.no_panel)
    else:
        viewer(ctx, panel=not args.no_panel)


if __name__ == "__main__":
    main()
