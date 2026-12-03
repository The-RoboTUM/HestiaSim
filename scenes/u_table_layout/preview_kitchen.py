"""Kitchen preview: the U layout with everything of scene.yaml: modules (with their semantic markers and state) and
plain components (geometry only).

Overview level (all modules in the kitchen); module/scripts/preview_module.py is the detail level (one module alone).
Geometry: the aluprofil table component (components/aluprofil_table, its STL, the type u_layout.py uses) at the
three U placements; members and items from components/ through the module code (module/scripts). What stands where: scene.yaml. No robot yet: the MuJoCo Panda is not in this repo
(open point). Dependencies: mujoco, pyyaml.

    cd scenes/u_table_layout
    uv run --no-project --with mujoco --with pyyaml python preview_kitchen.py
    MUJOCO_GL=egl uv run --no-project --with mujoco --with pyyaml --with pillow python preview_kitchen.py --snapshot out.png

Window: Tab = panel (one section per module: ports, items, states, plan), Shift+Tab = state monitor of all modules,
mouse as in MuJoCo, Esc = close. "Go to <module>" = focus mode: camera to that module, its full panel (as in
module/scripts/preview_module.py, with "Back to kitchen" on top), only its markers and its state monitor. Editing a module's YAML reloads its markers and panel rows.
"""

import argparse
import collections
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
MODULE_SCRIPTS = os.path.join(REPO, "module", "scripts")
if not os.path.isdir(MODULE_SCRIPTS):  # e.g. a sparse checkout with only components/ + scenes/
    sys.exit("module/ is missing in this checkout; the kitchen preview needs it: git sparse-checkout add module")
sys.path.insert(0, MODULE_SCRIPTS)
import u_layout  # noqa: E402  (this scene's pure-Python layout)
import module_lib as ml  # noqa: E402
import module_viewer_mujoco as mv  # noqa: E402
import preview_module as pm  # noqa: E402  (module parts, markers, state handling)
import mujoco  # noqa: E402

SCENE_FILE = os.path.join(HERE, "scene.yaml")
TABLE_RGBA = "0.72 0.74 0.78 1"
# The table component's ready-made STL (mm, origin on the floor at the table centre, front at +y = u_layout's
# table frame); same type as u_layout.TABLE_TYPE. Read with the module code's STL reader: no extra packages.
TABLE_STL = os.path.join(REPO, "components", "aluprofil_table", f"alu_table_{u_layout.TABLE_TYPE}_v1.stl")


def load_scene(path=SCENE_FILE):
    """(modules, components) from a scene file (default scene.yaml): lists of placement entries."""
    with open(path) as f:
        sc = yaml.load(f, Loader=ml.Yaml12Loader) or {}
    return list(sc.get("modules") or []), list(sc.get("components") or [])


def place(entry, places):
    """World (x, y, yaw) of an entry: on a table (table frame) or on the floor (world frame)."""
    x, y = (list(entry.get("at") or [0.0, 0.0]) + [0.0, 0.0])[:2]
    yaw = float(entry.get("yaw", 0.0))
    if entry.get("on", "floor") == "floor":
        return float(x), float(y), yaw
    return u_layout.on_table(places, entry["on"], float(x), float(y), yaw)


def on_height(entry):
    return 0.0 if entry.get("on", "floor") == "floor" else u_layout.TABLE_TOP


def module_frame(m, entry, places):
    """The module frame in the world: placed by scene.yaml, its lowest member standing on the table top."""
    x, y, yaw = place(entry, places)
    members = m["desc"].get("members") or {}
    zmin = min([mem["pose"][2] for mem in members.values() if "pose" in (mem or {})] + [0.0])
    return ml.Frame(x, y, on_height(entry) - zmin, yaw)


def component_parts(components, places, notes):
    """Plain components (geometry only): one mesh per component type, one geom per entry. Returns (parts, labels)."""
    out = dict(assets={}, meshes=[], world=[], actuators=[])
    labels, done = [], set()
    for i, entry in enumerate(components):
        comp = entry.get("component")
        name = entry.get("name") or f"{comp} #{i + 1}"
        if comp not in ml.COMPONENTS or not os.path.isfile(ml.component_file(comp) or ""):
            notes.append(f"component '{name}': '{comp}' not found (add it to module_lib.COMPONENTS)")
            continue
        try:
            x, y, yaw = place(entry, places)
        except StopIteration:
            notes.append(f"component '{name}': table '{entry.get('on')}' not in this layout")
            continue
        mesh = "comp_" + comp.replace(" ", "_")
        tris = pm.component_tris(comp)
        if mesh not in done:
            out["assets"][f"{mesh}.stl"] = pm.stl_bytes(tris)
            out["meshes"].append(f'<mesh name="{mesh}" file="{mesh}.stl"/>')
            done.add(mesh)
        z = on_height(entry)
        out["world"].append(f'<geom name="component_{i}" type="mesh" mesh="{mesh}" pos="{x} {y} {z}" '
                            f'quat="{pm._f(pm._quat_yaw(yaw))}" rgba="0.80 0.80 0.82 1" contype="0" conaffinity="0"/>')
        top = float(tris.reshape(-1, 3)[:, 2].max())
        labels.append(dict(name=name, component=comp, on=entry.get("on", "floor"), pos=(x, y, z + top + 0.04)))
    return out, labels


def table_parts(places):
    """The three tables as MJCF pieces (one mesh asset, one geom per placement), in module_parts()'s format."""
    tris = pm.read_stl(TABLE_STL) * 0.001  # mm -> m
    out = dict(assets={"alu_table.stl": pm.stl_bytes(tris)}, meshes=['<mesh name="alu_table" file="alu_table.stl"/>'],
               world=[], actuators=[])
    for name, x, y, yaw in places:
        out["world"].append(f'<geom name="{name}" type="mesh" mesh="alu_table" pos="{x} {y} 0" '
                            f'quat="{pm._f(pm._quat_yaw(yaw))}" rgba="{TABLE_RGBA}" contype="0" conaffinity="0"/>')
    return out


def build(args):
    places = u_layout.placements()
    view = dict(module_view=True, frame=False, boundary=True)
    modules, components = load_scene(args.scene)
    notes, entries, parts_list = [], [], []
    for entry in modules:
        name = entry.get("module")
        if not name or not os.path.isfile(os.path.join(ml.MODULE_ROOT, str(name), f"{name}.module.yaml")):
            notes.append(f"module '{name}': no module/{name}/{name}.module.yaml, skipped")
            continue
        m = pm.load_with_overrides(name)
        try:
            fr = module_frame(m, entry, places)
        except StopIteration:
            notes.append(f"module '{name}': table '{entry.get('on')}' not in this layout, skipped")
            continue
        parts = pm.module_parts(m, fr, prefix=f"{name}/", mock_arm=args.mock_arm)
        entries.append((m, fr, parts))
        parts_list.append(parts)
    if not entries:
        notes.append("no module placed (add one under modules: in scene.yaml)")
    comp_parts, comp_labels = component_parts(components, places, notes)
    xml, assets = pm.scene_xml("u_kitchen", [table_parts(places), comp_parts] + parts_list, floor_half=3.0)
    model = mujoco.MjModel.from_xml_string(xml, assets)
    data = mujoco.MjData(model)
    events = collections.deque(maxlen=20)
    ctxs = []
    for m, fr, parts in entries:
        c = pm.module_ctx(m, fr, parts, model, data, view, args)
        c["events"], c["event_prefix"] = events, f"{m['name']}: "
        c["mtime"] = pm.module_mtime(m["name"])
        set_see_through_off(c)
        ctxs.append(c)
    for n in notes:
        print("[NOTE]", n)
    return dict(model=model, data=data, view=view, ctxs=ctxs, events=events, args=args,
                components=comp_labels, notes=notes)


def set_see_through_off(c):
    c["frame_shown"] = None
    pm.set_see_through(c, False)


# ---------------------------------------------------------------- camera
def home_camera(cam):
    """Whole U, isometric, from the south-east like the module preview (camera at the opening's east side)."""
    cam.lookat[:] = (0.0, 0.45, 0.35)
    cam.distance, cam.azimuth, cam.elevation = 6.0, 315, -35.26


def go_to(cam, c):
    """Same isometric view as preview_module.py, at this module's place in the kitchen."""
    members = c["m"]["desc"].get("members") or {}
    focus = next((mem["pose"][:3] for mem in members.values() if mem.get("class") != "surface" and "pose" in mem),
                 (0, 0, 0))
    cam.lookat[:] = c["fr"].point(focus) + (0, 0, 0.12)
    cam.distance, cam.azimuth, cam.elevation = 1.35, c["fr"].yaw + 225, -35.26


# ---------------------------------------------------------------- panels
def panel_items(k, win):
    v = k["view"]

    def toggle(key, label):
        return mv.Check(label, lambda: v[key], lambda on: v.__setitem__(key, on))

    items = [mv.Title("U kitchen"),
             mv.Buttons([("Reload", lambda: [pm.reload_module(c) for c in k["ctxs"]]),
                         ("Kitchen", lambda: home_camera(win.cam)),
                         ("Reset", lambda: [pm.reset_state(c) for c in k["ctxs"]])]),
             mv.Section("View"), toggle("boundary", "boundaries"), toggle("module_view", "markers"),
             toggle("frame", "module frames")]
    if k["notes"]:
        items.append(mv.Section(f"Notes ({len(k['notes'])})"))
        for n in k["notes"]:
            items.append(mv.Info("", lambda n=n: n, label_frac=0.02))
    items.append(mv.Section(f"Components ({len(k['components'])}, layout only)"))
    for cl in k["components"] or [dict(name="none", component="", on="")]:
        items.append(mv.Info(cl["name"], lambda cl=cl: f"{cl['component']}, on {cl['on']}" if cl["component"]
                             else "placed in scene.yaml under components:"))
    for c in k["ctxs"]:
        m = c["m"]
        items.append(mv.Section(m["name"]))
        items.append(mv.Buttons([(f"Go to {m['name']}", lambda c=c: focus(k, win, c))]))
        for p in mv.safe(lambda: ml.port_names(m), []):
            items.append(mv.Info(f"port {p}", lambda p=p, m=m: (lambda t, o: (t, ml.COL["open"][:3] if o else ml.COL["closed"][:3]))(
                *ml.port_status(m, p))))
        for i in mv.safe(lambda: ml.item_names(m), []):
            items.append(mv.Info(f"item {i}", lambda i=i, m=m: f"{ml.item_rows(m, i)[0]}, {ml.item_where(m, i, with_module=False)}"))
        for mname, key, vals in mv.safe(lambda: ml.switchable_states(m["desc"]), []):
            label = f"{mname}.{key}" + (" (mock)" if pm.is_arm(c, mname, key) else "")
            items.append(mv.Choice(label, vals, lambda mn=mname, kk=key, m=m: ml.current(m["state"], mn, kk),
                                   lambda val, mn=mname, kk=key, c=c: pm.set_state(c, mn, kk, val)))
        rows = mv.safe(lambda: ml.plan_rows(m), [])
        if rows:
            items.append(mv.Info("plan", lambda m=m: "; ".join(ml.plan_rows(m))))
    return items


# ---------------------------------------------------------------- focus mode (one module's detail in the kitchen)
def focus(k, win, c):
    """Detail of one module: camera to it, its full panel (as in preview_module.py), other modules' markers hidden."""
    k["focus"] = c
    go_to(win.cam, c)
    win.panel.items = focus_items(k, win, c)
    win.panel.offset = 0


def back_to_kitchen(k, win):
    k["focus"] = None
    home_camera(win.cam)
    win.panel.items = panel_items(k, win)
    win.panel.offset = 0


def focus_items(k, win, c):
    return ([mv.Buttons([("<  Back to kitchen", lambda: back_to_kitchen(k, win))])]
            + pm.panel_items(c, lambda: go_to(win.cam, c)))


def current_panel(k, win):
    return focus_items(k, win, k["focus"]) if k.get("focus") else panel_items(k, win)


def monitor_items(k):
    if k.get("focus"):  # focus mode: only that module's state and events
        return pm.monitor_items(k["focus"])
    items = [mv.Title("State monitor  (* = changed)")]
    for c in k["ctxs"]:
        for title, rows in mv.safe(lambda: ml.state_groups(c["m"]), []):
            items.append(mv.Section(f"{c['m']['name']}: {title} ({len(rows)})"))
            for path, val, changed in rows:
                items.append(mv.Info(path, (lambda v=val, ch=changed: (v + "  *", mv.ACTIVE_TEXT) if ch else v),
                                     label_frac=0.55))
    items.append(mv.Section("Events"))
    for t, text in list(k["events"]) or [("", "no changes yet")]:
        items.append(mv.Info(t, lambda x=text: x, label_frac=0.22))
    return items


def draw_all(k, scn):
    if k["view"].get("module_view") and not k.get("focus"):  # plain components: just their name
        pm.draw(scn, [("label", cl["pos"], f"{cl['name']} [component]") for cl in k["components"]])
    for c in k["ctxs"]:
        if k.get("focus") and c is not k["focus"]:
            continue  # focus mode: only the focused module's markers
        pm.draw_markers(c, scn)


def overlays(k):
    return [(mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "Tab\nShift+Tab\nmouse",
             "panel on / off\nstate monitor on / off\nleft = rotate, right = move, scroll = zoom")]


# ---------------------------------------------------------------- run
def viewer(k):
    model, data = k["model"], k["data"]
    win = mv.Viewer(model, data, [], title="Hestia kitchen (U layout)", right_items=lambda: monitor_items(k))
    win.panel.items = panel_items(k, win)
    home_camera(win.cam)
    k["focus"] = None
    if k["args"].focus:
        focus(k, win, next(c for c in k["ctxs"] if c["m"]["name"] == k["args"].focus))
    n_sub = max(1, round((1 / 60) / model.opt.timestep))

    def step():
        rebuild = False
        for c in k["ctxs"]:
            t = pm.module_mtime(c["m"]["name"])
            if t != c["mtime"]:
                c["mtime"] = t
                pm.reload_module(c)
            rebuild |= bool(c.pop("rebuild_panel", False))
            pm.watch_ports(c)
        if rebuild:
            win.panel.items = current_panel(k, win)
        mujoco.mj_step(model, data, nstep=n_sub)

    win.run(step=step, draw_extra=lambda scn: draw_all(k, scn), overlays=lambda: overlays(k))


def snapshot(k, path):
    from PIL import Image

    cam = mujoco.MjvCamera()
    home_camera(cam)

    class _Win:  # panel buttons need a window with a camera; a stand-in is enough for a picture
        pass

    w = _Win()
    w.cam = cam
    w.panel = mv.PanelRenderer([])
    if k["args"].focus:
        focus(k, w, next(c for c in k["ctxs"] if c["m"]["name"] == k["args"].focus))
    else:
        w.panel.items = panel_items(k, w)
    rgb = mv.render_offscreen(k["model"], k["data"], w.panel.items, cam, lambda scn: draw_all(k, scn),
                              lambda: overlays(k), panel=not k["args"].no_panel,
                              right_items=monitor_items(k) if k["args"].monitor else None)
    Image.fromarray(rgb).save(path)
    print("saved", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", default="", help="render this PNG and exit (needs pillow)")
    p.add_argument("--no-panel", action="store_true", help="--snapshot without the panel")
    p.add_argument("--no-mock-arm", dest="mock_arm", action="store_false", help="mixers as one rigid mesh")
    p.add_argument("--scene", default=SCENE_FILE, help="scene file to load (default: scene.yaml next to this script)")
    p.add_argument("--focus", default="", help="start in focus mode on this module (e.g. mixer_station)")
    p.add_argument("--monitor", action="store_true", help="--snapshot only: include the state monitor")
    args = p.parse_args()
    k = build(args)
    print(f"[INFO] kitchen from scene.yaml: modules {', '.join(c['m']['name'] for c in k['ctxs']) or '-'}; "
          f"{len(k['components'])} plain component(s); no robot (MuJoCo Panda not in this repo yet)")
    if args.snapshot:
        snapshot(k, args.snapshot)
    else:
        viewer(k)


if __name__ == "__main__":
    main()
