"""MuJoCo preview of one Hestia module, alone in its own frame. Needs only this repo: module/<name>/*.yaml and the
component meshes in components/. Dependencies: mujoco, pyyaml (numpy and glfw come with mujoco).

    cd module/scripts
    uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station
    uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station --set mixer.arm=open
    MUJOCO_GL=egl uv run --no-project --with mujoco --with pyyaml --with pillow python preview_module.py mixer_station --snapshot out.png

Window (module_viewer_mujoco.py, our own MuJoCo window): Tab opens / closes the left panel with the module's controls:
    View     markers (task space, ports, items, labels), frame (members turn see-through)
    Members  one row per state the YAML lists (e.g. mixer.power off | on, mixer.arm closed | open)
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
import re
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import module_viewer_mujoco as mv  # noqa: E402
import module_lib as ml  # noqa: E402
import mujoco  # noqa: E402

# MOCK arm for "mixer v2": in the mixer frame with z = 0 at its bottom, +x = front, metres. Read off the mixer's
# collision boxes in training/.../kitchen_pour/layout.py: arm = head above the column + everything above the bowl rim
# in front of the column; hinge along the mixer's y axis at the middle of the column top (GUESS).
MOCK_ARM = dict(component="mixer v2", part="arm", head_z=0.285, lid_z=0.222, column_front_x=-0.125,
                hinge=(-0.21, 0.285))


# ---------------------------------------------------------------- meshes (no trimesh: plain numpy)
def read_stl(path):
    """Triangles (n, 3, 3) from a binary or ASCII STL."""
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) >= 84:
        n = struct.unpack("<I", raw[80:84])[0]
        if len(raw) == 84 + 50 * n:  # binary
            rec = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
            return rec["v"].astype(float)
    nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw)
    return np.array(nums, dtype=float).reshape(-1, 3, 3)


def stl_bytes(tris):
    """Binary STL (MuJoCo reads binary STL only)."""
    tris = np.asarray(tris, np.float32)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tris
    return b"\0" * 80 + struct.pack("<I", len(tris)) + rec.tobytes()


def component_tris(name):
    """Triangles in metres, origin where the module README puts it (bottom of the object)."""
    c = ml.COMPONENTS[name]
    return read_stl(ml.component_file(name)) * c["scale"] + np.array([0.0, 0.0, c["lift"]])


def mock_arm_member(m):
    for mname, mem in (m["desc"].get("members") or {}).items():
        part = (mem.get("parts") or {}).get(MOCK_ARM["part"])
        if mem.get("component") == MOCK_ARM["component"] and part and "hinge" in part:
            return mname, part["hinge"]
    return None, None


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


def load_with_overrides(name, overrides=()):
    """Load a module and apply `member.state=value` overrides (e.g. from --set)."""
    m = ml.load_module(name)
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
               arm_member=None, hinge=None, prefix=prefix)
    arm_member, hinge = mock_arm_member(m) if mock_arm else (None, None)
    out["arm_member"], out["hinge"] = arm_member, hinge

    def add_mesh(name, tris):
        out["assets"][f"{name}.stl"] = stl_bytes(tris)
        out["meshes"].append(f'<mesh name="{name}" file="{name}.stl"/>')

    for mname, mem in members.items():
        comp = mem.get("component")
        if comp not in ml.COMPONENTS or "pose" not in mem:
            continue
        tris = component_tris(comp)
        if mem.get("class") != "surface":  # bounds for the member box (description pose: mock arm closed)
            flat = tris.reshape(-1, 3)
            out["member_boxes"][mname] = (flat.min(axis=0), flat.max(axis=0))
        x, y, z, yaw = mem["pose"]
        wp, wyaw = fr.point((x, y, z)), fr.yaw + yaw
        rgba = "0.78 0.78 0.75 1" if mem.get("class") == "surface" else "0.85 0.85 0.88 1"  # board toned down (glare)
        g = f"{prefix}{mname}"
        if mem.get("class") != "surface":
            out["see_through"].append(g)
        if mname == arm_member:
            base, arm = split_arm(tris)
            add_mesh(g, base)
            add_mesh(f"{g}_arm", arm)
            hx, hz = MOCK_ARM["hinge"]
            hp = wp + ml.rot_z(wyaw) @ np.array([hx, 0.0, hz])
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

    for iname, item in (state.get("items") or {}).items():
        comp = item.get("component")
        if comp not in ml.COMPONENTS or "pose" not in item:
            continue
        tris = component_tris(comp)
        flat = tris.reshape(-1, 3)
        out["item_boxes"][iname] = (flat.min(axis=0), flat.max(axis=0))
        g = f"{prefix}item_{iname}"
        add_mesh(g, tris)
        x, y, z, yaw = item["pose"]
        out["world"].append(f'<geom name="{g}" type="mesh" mesh="{g}" pos="{_f(fr.point((x, y, z)))}" '
                            f'quat="{_f(_quat_yaw(fr.yaw + yaw))}" rgba="0.30 0.55 0.85 1" contype="0" conaffinity="0"/>')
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
               arm_member=parts["arm_member"], hinge=parts["hinge"], args=args,
               see_through=[model.geom(g).id for g in parts["see_through"]], frame_shown=None, view=view,
               start_state=copy.deepcopy(m["state"]))
    if parts["arm_member"]:
        ctx["arm_act"] = model.actuator(f"{p}{parts['arm_member']}.arm").id
        ctx["arm_qadr"] = model.jnt_qposadr[model.joint(f"{p}{parts['arm_member']}_arm_hinge").id]
    sync_arm(ctx, snap=True)
    set_see_through(ctx, True)
    return ctx


def build(args):
    m = load_with_overrides(args.module, args.set)
    members = m["desc"].get("members") or {}
    zmin = min([mem["pose"][2] for mem in members.values() if "pose" in mem] + [0.0])
    fr = ml.Frame(0.0, 0.0, -zmin, 0.0)  # the lowest member rests on the floor; frame axes = world axes
    parts = module_parts(m, fr, "", args.mock_arm)
    xml, assets = scene_xml(m["name"], [parts])
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    return module_ctx(m, fr, parts, model, data, dict(module_view=True, frame=True, boundary=True), args)


# ---------------------------------------------------------------- state
def is_arm(ctx, mname, key):
    return mname == ctx["arm_member"] and key == MOCK_ARM["part"]


def sync_arm(ctx, snap=False):
    """Mock arm motor target = the arm state (snap: put the joint there at once)."""
    if not ctx["arm_member"]:
        return
    val = ml.current(ctx["m"]["state"], ctx["arm_member"], MOCK_ARM["part"])
    target = math.radians(ctx["hinge"].get(val, 0))
    ctx["data"].ctrl[ctx["arm_act"]] = target
    if snap:
        ctx["data"].qpos[ctx["arm_qadr"]] = target
    mujoco.mj_forward(ctx["model"], ctx["data"])


def log_event(ctx, text):
    ctx.setdefault("events", collections.deque(maxlen=14)).appendleft(
        (time.strftime("%H:%M:%S"), ctx.get("event_prefix", "") + text))  # prefix = module name in the kitchen


def set_state(ctx, mname, key, val):
    old = ml.current(ctx["m"]["state"], mname, key)
    ctx["m"]["state"].setdefault("members", {}).setdefault(mname, {})[key] = val
    if old != val:
        log_event(ctx, f"{mname}.{key}: {old} -> {val}")
    if is_arm(ctx, mname, key):
        sync_arm(ctx)
    print(f"[INFO] {mname}.{key} = {val}")


def reset_state(ctx):
    ctx["m"]["state"] = copy.deepcopy(ctx["start_state"])
    log_event(ctx, "reset to the start state")
    sync_arm(ctx, snap=True)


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
    folder = os.path.join(ml.MODULE_ROOT, name)
    return max(os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(".yaml"))


def reload_module(ctx):
    """Re-read the YAML. A broken file keeps the last good version (and says so) instead of crashing."""
    try:
        fresh = ml.load_module(ctx["m"]["name"])
    except Exception as e:  # noqa: BLE001  (half-edited YAML, unknown structure, ...)
        print(f"[WARN] could not reload {ctx['m']['name']}: {type(e).__name__}: {e} (keeping the last good version)")
        return
    ctx["m"].update(desc=fresh["desc"], plan=fresh["plan"], problems=fresh["problems"])
    ctx["rebuild_panel"] = True
    log_event(ctx, "reloaded the YAML")
    print(f"[INFO] reloaded {ctx['m']['name']} (meshes keep their places)")


def home_camera(ctx, cam):
    members = ctx["m"]["desc"].get("members") or {}
    focus = next((mem["pose"][:3] for mem in members.values() if mem.get("class") != "surface" and "pose" in mem),
                 (0, 0, 0))
    cam.lookat[:] = ctx["fr"].point(focus) + (0, 0, 0.12)
    # Isometric start view (Jeffrey, 2026-12-03, from his screenshot): azimuth 225 deg = looking along module
    # (-x, -y), so +x and +y both point towards the viewer (x to the lower left, y to the lower right); elevation
    # -35.26 deg = the true isometric angle atan(1/sqrt(2)). In the U layout (station +x = south, +y = east) the
    # camera stands at the station's south-east corner and looks north-west.
    cam.distance, cam.azimuth, cam.elevation = 1.35, 225, -35.26


HELP = ("Tab\nShift+Tab\nmouse", "panel on / off\nstate monitor on / off\nleft = rotate, right = move, scroll = zoom")


def panel_items(ctx, cam_reset):
    """The Tab panel: everything the module files say, in sections that fold (click the header)."""
    m, v = ctx["m"], ctx["view"]
    col_open, col_closed = ml.COL["open"][:3], ml.COL["closed"][:3]

    def toggle(key, label):
        return mv.Check(label, lambda: v[key], lambda on: v.__setitem__(key, on))

    items = [mv.Title(m["name"]),
             mv.Buttons([("Reload", lambda: reload_module(ctx)), ("Camera", cam_reset), ("Reset", lambda: reset_state(ctx))]),
             mv.Section("View"), toggle("boundary", "boundary"), toggle("module_view", "markers"),
             toggle("frame", f"frame {m['desc'].get('frame', '')}")]

    items.append(mv.Section("Members"))
    for mname, key, vals in mv.safe(lambda: ml.switchable_states(m["desc"]), []):
        label = f"{mname}.{key}" + (" (mock)" if is_arm(ctx, mname, key) else "")
        items.append(mv.Choice(label, vals, lambda mn=mname, k=key: ml.current(m["state"], mn, k),
                               lambda val, mn=mname, k=key: set_state(ctx, mn, k, val)))

    items.append(mv.Section("Ports"))
    for pname in mv.safe(lambda: ml.port_names(m), []):
        items.append(mv.Info(pname, lambda p=pname: (lambda t, o: (t, col_open if o else col_closed))(*ml.port_status(m, p))))
        for i, (label, _) in enumerate(mv.safe(lambda p=pname: ml.port_rows(m, p), [])):
            items.append(mv.Info(label, lambda p=pname, i=i: ml.port_rows(m, p)[i][1], indent=True))

    items.append(mv.Section("Items"))
    for iname in mv.safe(lambda: ml.item_names(m), []):
        items.append(mv.Info(iname, lambda i=iname: ml.item_rows(m, i)[0]))
        for j, (label, _) in enumerate(mv.safe(lambda i=iname: ml.item_rows(m, i)[1], [])):
            items.append(mv.Info(label, lambda i=iname, j=j: ml.item_rows(m, i)[1][j][1], indent=True))

    items.append(mv.Section("Module"))
    for i, (label, _) in enumerate(mv.safe(lambda: ml.module_rows(m), [])):
        items.append(mv.Info(label, lambda i=i: ml.module_rows(m)[i][1]))

    items.append(mv.Section("Plan"))
    for i, _ in enumerate(mv.safe(lambda: ml.plan_rows(m), [])):
        items.append(mv.Info(f"{i + 1}", lambda i=i: ml.plan_rows(m)[i], label_frac=0.1))

    others = mv.safe(lambda: ml.other_fields(m), [])  # fields the viewer does not draw yet: shown so new YAML fields are visible at once
    items.append(mv.Section(f"Other fields in the module file ({len(others)})"))
    for i, (path, _) in enumerate(others):
        items.append(mv.Info(path, lambda i=i: ml.other_fields(m)[i][1], label_frac=0.7))

    return items


def watch_ports(ctx):
    """Log port changes (they follow from the member states through open_when)."""
    m, prev = ctx["m"], ctx.setdefault("port_prev", {})
    for p in mv.safe(lambda: ml.port_names(m), []):
        now = mv.safe(lambda p=p: ml.port_open(m, p), None)
        if p in prev and prev[p] != now:
            log_event(ctx, f"port {p}: {'CLOSED' if now else 'OPEN'} -> {'OPEN' if now else 'CLOSED'}")
        prev[p] = now


def monitor_items(ctx):
    """Right panel (Shift+Tab): the live state by kind (members, ports, items), * = differs from the state file;
    then recent events."""
    m = ctx["m"]
    items = [mv.Title("State monitor  (* = changed)")]
    for title, rows in mv.safe(lambda: ml.state_groups(m), []):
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
        marks = ml.markers(ctx["m"], ctx["fr"], ctx["item_boxes"], v["frame"], v["module_view"], v["boundary"],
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
                   help=f"module folder in module/ ({', '.join(ml.module_names())})")
    p.add_argument("--set", action="append", default=[], metavar="MEMBER.STATE=VALUE",
                   help="start with this state, e.g. mixer.arm=open")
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
