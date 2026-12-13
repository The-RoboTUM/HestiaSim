"""Hestia states: a panel inside Isaac Sim to change module states, like the MuJoCo viewer's Tab panel.

Run it inside Isaac Sim with the exported kitchen open:
  1. File > Open... scenes/u_table_layout/isaac/usd/scene_view.usda   (made by export_usd.py)
  2. Window > Script Editor, then File > Open this file (state_panel.py) and Run (Ctrl+Enter)
A window "Hestia states" opens as a tab next to Stage, with three tabs of its own:
  States   per module and member the states the module file lists (buttons; a knob turns one step with < >), the
           ports (OPEN / CLOSED), the items, the plan and Reset. Click a name to select and frame it in the viewport.
  Monitor  as the MuJoCo viewer's Shift+Tab: every value of the live state (* = differs from the state file).
  Events   what changed, newest first (e.g. mixer.lever: down -> up, mixer_top moving with it).
  View     show / hide the helper drawings: the module's area, member / item boxes, markers.

The rules are module/scripts/module_rules.py, the same as in the MuJoCo viewer: lever up opens mixer_top and the other
way round, a knob turns one step at a time, a port is open when its `open_when` holds. A click changes what you see
only: the edits go to Isaac's session layer (not saved), so scene_view.usda and the YAML files stay as they are.
Reset = back to <module>.state.yaml. Moving the bowl / container: from code with the `hestia` commands (see
HestiaCommands below and demo_moves.py), e.g. hestia.place("mixer.bowl", hestia.home("mixer.bowl")).
"""

import collections
import importlib
import sys
import time

import omni.ui as ui
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

TITLE = "Hestia states"
PORT_OPEN, PORT_CLOSED = (0.0, 0.62, 0.45), (0.84, 0.37, 0.0)  # marker colours, as export_usd.py
# omni.ui colours are 0xAABBGGRR
SELECTED = {"background_color": 0xFFB07A3A}
TEXT_OPEN, TEXT_CLOSED, TEXT_DIM = {"color": 0xFF73A000}, {"color": 0xFF005ED6}, {"color": 0xFF9A9A9A}
SELECTED_TEXT = {"color": 0xFFE9B456}  # a changed value in the state monitor (sky blue)
NAME = {"background_color": 0x00000000, "color": 0xFFE0E0E0}  # a name button: looks like a label, selects its prim
VALUE = {"color": 0xFFFFFFFF}
LABEL_W = 150
TABS = (("states", "States"), ("monitor", "Monitor"), ("events", "Events"), ("view", "View"))
# View tab: helper drawings made by export_usd.py (prims with hestia:guide = <key>), as the MuJoCo viewer's View section
GUIDES = (("boundary", "boundary (the module's area)"), ("box", "member / item boxes"),
          ("marker", "markers (ports, features, homes)"))  # module frame: select the module, Isaac's gizmo shows it
# item fields that describe the item (they do not change when it moves): the monitor folds them into one grey line
ITEM_DESCRIPTIVE = ("class", "component", "origin")


def ident(name):
    """Prim name of a YAML name (the same rule as export_usd.ident)."""
    s = "".join(c if c.isalnum() or c == "_" else "_" for c in str(name))
    return s if s and not s[0].isdigit() else f"_{s}"


def module_prims(stage):
    return [p for p in stage.Traverse()
            if p.GetAttribute("hestia:category") and p.GetAttribute("hestia:category").Get() == "module"]


class StatePanel:
    def __init__(self, stage):
        self.stage = stage
        prims = module_prims(stage)
        if not prims:
            raise RuntimeError("no Hestia module in the open stage: open isaac/usd/scene_view.usda first")
        repo = prims[0].GetCustomDataByKey("hestia_repo")
        if f"{repo}/module/scripts" not in sys.path:
            sys.path.insert(0, f"{repo}/module/scripts")
        import module_rules
        import module_view
        self.mr, self.vw = importlib.reload(module_rules), importlib.reload(module_view)  # fresh on every Run
        self.modules = {}  # name -> (prim path, module dict)
        for p in prims:
            name = p.GetAttribute("hestia:module").Get()
            self.modules[name] = (p.GetPath().pathString, self.mr.load_module(name))
        self.guides = {key: [p.GetPath().pathString for p in stage.Traverse()
                             if p.GetAttribute("hestia:guide") and p.GetAttribute("hestia:guide").Get() == key]
                       for key, _ in GUIDES}
        self.events = collections.deque(maxlen=14)  # (time, text), newest first, as the MuJoCo viewer's log_event
        self.message = "click a state to change it (shown only, nothing is saved)"
        self.tab = "states"
        self.window = ui.Window(TITLE, width=430, height=640)
        self.window.frame.set_build_fn(self.build)
        self.window.deferred_dock_in("Stage", ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)  # a tab next to Stage
        for name in self.modules:
            self.apply(name)

    # ------------------------------------------------------------ clicks
    def log_event(self, name, text):
        self.events.appendleft((time.strftime("%H:%M:%S"), f"{name}: {text}" if len(self.modules) > 1 else text))

    def set_state(self, name, member, key, value):
        """Same rules and event texts as preview_module.set_state() in the MuJoCo viewer."""
        m, mr = self.modules[name][1], self.mr
        old = mr.current(m["state"], member, key)
        before = dict((m["state"].get("members") or {}).get(member) or {})
        ok, why = mr.change_state(m, member, key, value)
        if not ok:
            self.log_event(name, f"{member}.{key}: {old} -> {value} refused, {why}")
            self.message = f"refused: {member}.{key} -> {value}: {why}"
        else:
            if old != value:
                held = " (only while held: springs back when let go)" if value in mr.momentary(m["desc"], member, key) else ""
                self.log_event(name, f"{member}.{key}: {old} -> {value}{held}")
            after = (m["state"].get("members") or {}).get(member) or {}
            for k2, v2 in after.items():  # states that moved along (driven_by), e.g. mixer_top with the lever
                if k2 != key and before.get(k2) != v2:
                    self.log_event(name, f"  {member}.{k2}: {before.get(k2)} -> {v2} (moves with {key})")
            self.message = f"{member}.{key} = {value}"
            self.apply(name)
        self.window.frame.rebuild()

    def turn(self, name, member, key, step):
        value = self.mr.turn(self.modules[name][1], member, key, step)
        if value is None:
            self.message = f"{member}.{key}: end of the ring"
            self.window.frame.rebuild()
        else:
            self.set_state(name, member, key, value)

    def reset(self, name):
        path, _ = self.modules[name]
        self.modules[name] = (path, self.mr.load_module(name))
        self.message = f"{name}: back to {name}.state.yaml"
        self.log_event(name, "reset to the state file")
        self.apply(name)
        self.window.frame.rebuild()

    # ------------------------------------------------------------ the stage
    def _set_text(self, prim, attr, value):
        if prim and prim.IsValid() and value is not None and not isinstance(value, (dict, list)):
            prim.CreateAttribute(attr, Sdf.ValueTypeNames.String, custom=True).Set(str(value))

    def apply(self, name):
        """Show the module's current state in the stage (session layer): head hinge, hestia:state attributes, port
        marker colours."""
        root, m = self.modules[name]
        mr, stage = self.mr, self.stage
        smembers = m["state"].get("members") or {}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for mname, mem in (m["desc"].get("members") or {}).items():
                mprim = stage.GetPrimAtPath(f"{root}/{ident(mname)}")
                for key, value in (smembers.get(mname) or {}).items():
                    self._set_text(mprim, f"hestia:state:{ident(key)}", value)
                for pname, part in ((mem or {}).get("parts") or {}).items():
                    hinge = (part or {}).get("hinge") if isinstance(part, dict) else None
                    pprim = stage.GetPrimAtPath(f"{root}/{ident(mname)}/{ident(pname)}")  # only the head has one
                    op = pprim.GetAttribute("xformOp:rotateY:hinge") if pprim and pprim.IsValid() else None
                    if isinstance(hinge, dict) and op:
                        value = mr.current(m["state"], mname, pname)
                        op.Set(-float(hinge.get(value, 0.0)))  # about -y = opening (as export_usd / MuJoCo)
                for fname in ((mem or {}).get("features") or {}):
                    fprim = stage.GetPrimAtPath(f"{root}/features/{ident(mname)}_{ident(fname)}")
                    self._set_text(fprim, "hestia:state", mr.current(m["state"], mname, fname))
            for pname in (m["desc"].get("ports") or {}):
                is_open = mr.port_open(m, pname)
                pprim = stage.GetPrimAtPath(f"{root}/ports/{ident(pname)}")
                self._set_text(pprim, "hestia:state:open", "yes" if is_open else "no")
                shape = stage.GetPrimAtPath(f"{root}/ports/{ident(pname)}/shape")
                if shape and shape.IsValid():
                    UsdGeom.Gprim(shape).GetDisplayColorAttr().Set([Gf.Vec3f(*(PORT_OPEN if is_open else PORT_CLOSED))])
            for mname, pname, _ in self.vw.part_bodies(m):  # parts with a body (the bowl): on their home or as items
                self._set_pose(stage.GetPrimAtPath(f"{root}/{ident(mname)}_{ident(pname)}"),
                               self.vw.part_mesh_pose(m, mname, pname))
            for iname, item in (m["state"].get("items") or {}).items():
                if "pose" in (item or {}) and not item.get("part_of"):  # part_of: moved as its part body above
                    self._set_pose(stage.GetPrimAtPath(f"{root}/items/{ident(iname)}"), mr.component_pose(item))

    def _set_pose(self, prim, pose):
        """Move an exported prim (translate + rotateZ ops, module frame) to pose (x, y, z, yaw deg)."""
        if prim and prim.IsValid() and prim.GetAttribute("xformOp:translate"):
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, pose[:3])))
            prim.GetAttribute("xformOp:rotateZ").Set(float(pose[3]))

    # ------------------------------------------------------------ the window
    def select(self, path):
        """Select a prim in Isaac (Stage + Property show it) and frame it in the viewport."""
        omni.usd.get_context().get_selection().set_selected_prim_paths([path], True)
        try:
            from omni.kit.viewport.utility import frame_viewport_selection
            frame_viewport_selection()
        except Exception:  # noqa: BLE001  (no viewport: selecting is enough)
            pass

    def show_tab(self, tab):
        self.tab = tab
        self.window.frame.rebuild()

    def build(self):
        with ui.VStack(spacing=4):
            with ui.HStack(height=28, spacing=2):  # the tabs
                for tab, label in TABS:
                    ui.Button(label, style=SELECTED if self.tab == tab else {},
                              clicked_fn=lambda t=tab: self.show_tab(t))
            with ui.ScrollingFrame():
                with ui.VStack(height=0, spacing=3):
                    if self.tab == "monitor":
                        self.build_monitor()
                    elif self.tab == "events":
                        self.build_events()
                    elif self.tab == "view":
                        self.build_view()
                    else:
                        for name, (root, m) in self.modules.items():
                            with ui.CollapsableFrame(name):
                                with ui.VStack(height=0, spacing=3):
                                    self.build_states(name, root, m)
            ui.Label(self.message, height=36, word_wrap=True, style=TEXT_DIM)

    def name_button(self, text, path, width=LABEL_W):
        """A name that selects its prim when clicked (if the prim exists)."""
        if path and self.stage.GetPrimAtPath(path).IsValid():
            ui.Button(text, width=width, style=NAME, clicked_fn=lambda p=path: self.select(p))
        else:
            ui.Label(text, width=width)

    def build_states(self, name, root, m):
        """States tab: per member its states as buttons (a knob: < value >), then ports, items, plan, Reset."""
        mr, vw = self.mr, self.vw
        by_member = collections.OrderedDict()
        for mname, key, vals in mr.switchable_states(m["desc"]):
            by_member.setdefault(mname, []).append((key, vals))
        for mname, rows in by_member.items():
            self.name_button(mname, f"{root}/{ident(mname)}")
            for key, vals in rows:
                cur = mr.current(m["state"], mname, key)
                feat = mr._get(m["desc"], "members", mname, "features", key, default={}) or {}
                with ui.HStack(height=26, spacing=3):
                    ui.Spacer(width=14)
                    path = (f"{root}/features/{ident(mname)}_{ident(key)}" if isinstance(feat, dict) and feat
                            else f"{root}/{ident(mname)}/{ident(key)}")
                    self.name_button(key, path, LABEL_W - 14)
                    if isinstance(feat, dict) and feat.get("kind") == "knob":
                        ui.Button("<", width=34, clicked_fn=lambda n=name, a=mname, k=key: self.turn(n, a, k, -1))
                        ui.Label(str(cur), width=60, alignment=ui.Alignment.CENTER, style=VALUE)
                        ui.Button(">", width=34, clicked_fn=lambda n=name, a=mname, k=key: self.turn(n, a, k, +1))
                    else:
                        for v in vals:
                            ui.Button(str(v), style=SELECTED if v == cur else {},
                                      clicked_fn=lambda n=name, a=mname, k=key, v=v: self.set_state(n, a, k, v))
        ui.Spacer(height=4)
        ui.Label("Ports", style=TEXT_DIM)
        for pname in vw.port_names(m):
            text, is_open = vw.port_status(m, pname)
            with ui.HStack(height=22):
                self.name_button(pname, f"{root}/ports/{ident(pname)}")
                ui.Label(("\u25cf " if is_open else "\u25cb ") + text, style=TEXT_OPEN if is_open else TEXT_CLOSED)
        ui.Label("Items", style=TEXT_DIM)
        for iname in vw.item_names(m):
            value, rows = vw.item_rows(m, iname)
            with ui.HStack(height=22):
                self.name_button(iname, f"{root}/items/{ident(iname)}")
                ui.Label(f"{value}, " + ", ".join(f"{k} {v}" for k, v in rows), word_wrap=True)
        rows = vw.plan_rows(m)
        if rows:
            ui.Label("Plan", style=TEXT_DIM)
            for row in rows:
                ui.Label(f"  {row}", word_wrap=True)
        ui.Spacer(height=4)
        ui.Button("Reset (back to state.yaml)", height=28, clicked_fn=lambda n=name: self.reset(n))

    def guide_visible(self, key):
        paths = self.guides.get(key) or []
        return bool(paths) and UsdGeom.Imageable(self.stage.GetPrimAtPath(paths[0])).ComputeVisibility() != \
            UsdGeom.Tokens.invisible

    def toggle_guide(self, key):
        show = not self.guide_visible(key)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):  # shown only, never saved
            for path in self.guides.get(key) or []:
                UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).CreateVisibilityAttr().Set(
                    UsdGeom.Tokens.inherited if show else UsdGeom.Tokens.invisible)
        self.message = f"{'showing' if show else 'hiding'} {dict(GUIDES)[key]}"
        self.window.frame.rebuild()

    def build_view(self):
        """View tab: show / hide the helper drawings (as the MuJoCo viewer's View section)."""
        ui.Label("Show", style=TEXT_DIM)
        for key, label in GUIDES:
            n = len(self.guides.get(key) or [])
            on = self.guide_visible(key)
            ui.Button(f"[{'x' if on else ' '}]  {label}  ({n})", height=26, style=SELECTED if on else {},
                      enabled=n > 0, clicked_fn=lambda k=key: self.toggle_guide(k))
        ui.Spacer(height=4)
        ui.Label("Boxes: the component's bounding box, as in the MuJoCo viewer (the mixer's in its closed pose). "
                 "Not saved: re-export or Reset keeps the defaults.", word_wrap=True, style=TEXT_DIM)

    def build_events(self):
        """Events tab: what changed, newest first (the texts of the MuJoCo viewer's event log)."""
        ui.Label("Events (newest first)", style=TEXT_DIM)
        for t, text in list(self.events) or [("", "no changes yet: click a state in the States tab")]:
            with ui.HStack(height=20):
                ui.Label(t, width=70, style=TEXT_DIM)
                ui.Label(text, word_wrap=True)

    def build_monitor(self):
        """Monitor tab, as the MuJoCo viewer's Shift+Tab: the live state by kind (* = differs from the state file,
        highlighted); item fields that only describe the item fold into one grey line."""
        for name, (_, m) in self.modules.items():
            ui.Label(f"Live state: {name}  (* = changed)", style=TEXT_DIM)
            for title, rows in self.vw.state_groups(m):
                ui.Label(f"{title} ({len(rows)})", style=TEXT_DIM)
                folded = []
                for path, val, changed in rows:
                    if title == "Items" and not changed and path.split(".")[-1] in ITEM_DESCRIPTIVE:
                        folded.append(f"{path.split('.')[-1]} {val}")
                        continue
                    with ui.HStack(height=20):
                        ui.Label(f"  {path}", width=LABEL_W + 50)
                        ui.Label(f"{val}  *" if changed else str(val), style=SELECTED_TEXT if changed else {})
                if folded:
                    ui.Label("  (" + "; ".join(folded) + ")", word_wrap=True, style=TEXT_DIM)


class HestiaCommands:
    """Commands to change the scene from code (Script Editor, demo_moves.py, later a Kitchen OS). Poses are in the
    module frame: [x, y, z, yaw] in m and deg, the numbers of the module YAML. The rules are module_rules.py's (a part
    off its home becomes an item; crossing the home needs e.g. mixer_top open; a port has a capacity). Every command
    updates the stage, the panel and the events, and returns what happened. Shown only: nothing is saved.

        hestia.set("mixer.lever", "up")
        hestia.place("mixer.bowl", [0.29, 0.36, 0.30, 0], carried_by="panda")
        hestia.place("mixer.bowl", hestia.home("mixer.bowl"))
        hestia.move("container", [0.40, 0.10, 0.25, 0], carried_by="panda")
        hestia.move("container", hestia.port("pickup_zone"), at="pickup_zone")
        hestia.pose("container"); hestia.reset()
    With several modules, pass module="<name>" (default: the first one)."""

    def __init__(self, panel):
        self.panel = panel

    def _module(self, module=None):
        name = module or next(iter(self.panel.modules))
        return name, self.panel.modules[name][1]

    def _done(self, name, text):
        self.panel.log_event(name, text)
        self.panel.message = text
        self.panel.apply(name)
        self.panel.window.frame.rebuild()
        print(f"[hestia] {text}")
        return text

    @staticmethod
    def _holder(kw):
        given = [(k, v) for k, v in kw.items() if k in ("carried_by", "on", "at") and v]
        if len(given) > 1:
            raise ValueError(f"give one holder (carried_by=, on= or at=), not {given}")
        return given[0] if given else None

    def set(self, path, value, module=None):
        """A member / part / feature state, e.g. set("mixer.lever", "up")."""
        name, _ = self._module(module)
        member, key = path.split(".", 1)
        self.panel.set_state(name, member, key, value)
        return self.panel.message

    def place(self, path, pose, module=None, **holder):
        """Move a part with a home, e.g. place("mixer.bowl", pose, carried_by="panda"): near its home it is the
        member's part, farther away an item."""
        name, m = self._module(module)
        kind, dist, dyaw, why = self.panel.mr.place_part(m, path, list(pose), self._holder(holder))
        if kind == "blocked":
            return self._done(name, f"{path}: move refused, {why}")
        return self._done(name, f"{path}: placed, now {'an' if kind == 'item' else 'a'} {kind} ({dist * 1000:.0f} mm, {dyaw:.0f} deg from its home)")

    def move(self, item, pose, module=None, **holder):
        """Move an item with its new holder, e.g. move("container", pose, at="pickup_zone")."""
        name, m = self._module(module)
        h = self._holder(holder)
        if h is None:
            raise ValueError("say who holds it now: carried_by=..., on=... or at=...")
        kind, why = self.panel.mr.move_item(m, item, list(pose), h)
        if kind == "blocked":
            return self._done(name, f"{item}: move refused, {why}")
        return self._done(name, f"{item}: moved, {h[0]} {h[1]}")

    def pose(self, what, module=None):
        """Current pose of an item, a part ("mixer.bowl") or a member, module frame."""
        _, m = self._module(module)
        items = m["state"].get("items") or {}
        if what in items and "pose" in items[what]:
            return list(items[what]["pose"])
        if "." in what:
            away = self.panel.mr.parts_away(m).get(tuple(what.split(".", 1)))
            return list(items[away]["pose"]) if away else self.home(what, module)
        return list(m["desc"]["members"][what]["pose"])

    def home(self, path, module=None):
        """A part's home pose, module frame."""
        _, m = self._module(module)
        mname, pname = path.split(".", 1)
        mem = m["desc"]["members"][mname]
        return [round(v, 4) for v in self.panel.mr.in_member_frame(mem, mem["parts"][pname]["home"])]

    def port(self, pname, module=None):
        """A port's centre pose (a zone: the middle of its area), module frame."""
        _, m = self._module(module)
        return [round(v, 4) for v in self.panel.mr.port_centre(m, pname)]

    def reset(self, module=None):
        name, _ = self._module(module)
        self.panel.reset(name)
        return self.panel.message


# one panel at a time: running the script again replaces the old window
try:
    _hestia_state_panel.window.destroy()  # noqa: F821  (left over from an earlier Run)
except Exception:
    pass
_hestia_state_panel = StatePanel(omni.usd.get_context().get_stage())
hestia = HestiaCommands(_hestia_state_panel)
import builtins  # noqa: E402

builtins.hestia = hestia  # other scripts (demo_moves.py, the Script Editor) find it as `hestia`
