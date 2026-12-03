"""Hestia module files -> checked data -> plain markers. No MuJoCo or Isaac imports (numpy + PyYAML only).

Used by preview_module.py (MuJoCo) and check_modules.py; an Isaac Lab back end could draw the same markers.
"""

import copy
import math
import os
import re

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
HESTIA = os.path.dirname(os.path.dirname(HERE))   # repo root: module/scripts/ -> module/ -> HestiaSim/
MODULE_ROOT = os.path.join(HESTIA, "module")

KNOWN_VERSIONS = {"hestia/v0.9-draft"}

# component name in the YAML ("<folder> v<N>") -> mesh file, units, and how to put its origin where the module
# README says it is. Needed because the names cannot be resolved mechanically yet: wooden_board_v1_nov26.stl breaks
# the <part>_v<N> naming rule, and the mixer STL's origin is 0.233 m above its bottom (component README).
COMPONENTS = {
    "wooden_board v1": dict(file="components/wooden_board/wooden_board_v1_nov26.stl", scale=0.001, lift=0.0),
    "mixer v2": dict(file="components/mixer/mum8_chute_v2.stl", scale=0.001, lift=0.233),
    "container v3": dict(file="components/container/container01_v3.stl", scale=0.001, lift=0.0),
}

# Colours: state in Okabe-Ito bluish-green / vermilion plus shape; categories in the ontology's figure
# colours; structure neutral.
def _hex(h, a=1.0):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (a,)


COL = dict(open=_hex("#009E73"), closed=_hex("#D55E00"), item=_hex("#E69F00"), member=_hex("#0072B2"),
           space=_hex("#444444"), boundary=_hex("#3A3A3A"), carried=_hex("#CC79A7"), x=(1, 0, 0, 1), y=(0, 1, 0, 1), z=(0, 0, 1, 1),
           white=(1, 1, 1, 1))
FRAME_LEN = 0.12
LABEL_DZ = {"port": 0.10, "item": 0.05, "member": 0.46}


# ---------------------------------------------------------------- loading
class Yaml12Loader(yaml.SafeLoader):
    """YAML 1.2 booleans: only true / false. PyYAML's default (1.1) turns `on`, `off`, `yes`, `no` into booleans,
    the key `on:` included."""


Yaml12Loader.yaml_implicit_resolvers = {k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:bool"]
                                        for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
Yaml12Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), list("tf"))


def module_names():
    return sorted(d for d in os.listdir(MODULE_ROOT)
                  if os.path.isfile(os.path.join(MODULE_ROOT, d, f"{d}.module.yaml")))


def load_module(name):
    """{'name', 'desc', 'state', 'plan', 'problems'}; state is a copy that a viewer may change."""
    folder = os.path.join(MODULE_ROOT, name)

    def read(kind, default):
        path = os.path.join(folder, f"{name}.{kind}.yaml")
        if not os.path.isfile(path):
            return default
        with open(path) as f:
            return yaml.load(f, Loader=Yaml12Loader) or default

    m = dict(name=name, desc=read("module", {}), state=read("state", {}), plan=read("plan", []))
    m["state_file"] = copy.deepcopy(m["state"])
    m["problems"] = check(m)
    return m


def component_file(name):
    c = COMPONENTS.get(name)
    return None if c is None else os.path.join(HESTIA, c["file"])


# ---------------------------------------------------------------- checks
def switchable_states(desc):
    """[(member, key, [values])]: every state the description lists with its possible values (parts included)."""
    out = []
    for mname, mem in (desc.get("members") or {}).items():
        for key, vals in (mem.get("states") or {}).items():
            if isinstance(vals, list):
                out.append((mname, key, vals))
        for pname, part in (mem.get("parts") or {}).items():
            vals = (part or {}).get("states")
            if isinstance(vals, list):
                out.append((mname, pname, vals))
    return out


def current(state, member, key):
    return ((state.get("members") or {}).get(member) or {}).get(key)


def check(m):
    """List of problems (strings). Read-only."""
    desc, state, plan = m["desc"], m["state"], m["plan"]
    probs = []
    if desc.get("ontology") not in KNOWN_VERSIONS:
        probs.append(f"no known `ontology:` version field (expected one of {sorted(KNOWN_VERSIONS)})")
    members = desc.get("members") or {}
    for mname, mem in members.items():
        comp = mem.get("component")
        if comp and component_file(comp) is None:
            probs.append(f"{mname}: component `{comp}` not in the lookup table")
        elif comp and not os.path.isfile(component_file(comp)):
            probs.append(f"{mname}: file for `{comp}` missing ({COMPONENTS[comp]['file']})")
        if mem.get("on") and mem["on"] not in members:
            probs.append(f"{mname}: on `{mem['on']}`, which is not a member")
        for pname, part in (mem.get("parts") or {}).items():
            st = (part or {}).get("states")
            if isinstance(st, dict) and "contents" in st:
                probs.append(f"{mname}.{pname}: has `contents`, so it can be carried away -> an item with a home "
                             f"(ontology v0.9 p.3), not a part")
    allowed = {(mn, k): v for mn, k, v in switchable_states(desc)}
    for mname, vals in (state.get("members") or {}).items():
        if mname not in members:
            probs.append(f"state: member `{mname}` is not in the description")
            continue
        for k, v in (vals or {}).items():
            if (mname, k) in allowed and v not in allowed[(mname, k)]:
                probs.append(f"state: {mname}.{k} = {v!r}, allowed {allowed[(mname, k)]}")
    for pname, port in (desc.get("ports") or {}).items():
        owner = port.get("owner")
        if owner not in members:
            probs.append(f"port {pname}: owner `{owner}` is not a member")
        for k, v in (port.get("open_when") or {}).items():
            if (owner, k) not in allowed:
                probs.append(f"port {pname}: open_when `{k}` is not a state of `{owner}`")
            elif v not in allowed[(owner, k)]:
                probs.append(f"port {pname}: open_when {k} = {v!r}, allowed {allowed[(owner, k)]}")
        sp = (state.get("ports") or {}).get(pname)
        if sp and "open" in sp and port.get("open_when"):
            probs.append(f"port {pname}: `open` is stored in the state file but follows from open_when (derived)")
    for iname, item in (state.get("items") or {}).items():
        if item.get("on") and item["on"] not in members:
            probs.append(f"item {iname}: on `{item['on']}`, which is not a member")
        comp = item.get("component")
        if comp and component_file(comp) is None:
            probs.append(f"item {iname}: component `{comp}` not in the lookup table")
    for step in plan:
        for path in step:
            mname = path.split(".")[0]
            if mname not in members:
                probs.append(f"plan: `{path}` does not start with a member")
    return probs


# ---------------------------------------------------------------- logic
def port_holds(m, pname):
    """What a port holds now: the state's `holds` (ontology p.17), else an item whose `at:` is this port, else None."""
    sp = (m["state"].get("ports") or {}).get(pname) or {}
    if sp.get("holds"):
        return sp["holds"]
    for iname, item in (m["state"].get("items") or {}).items():
        if item.get("at") == pname:
            return iname
    return None


def item_holder(m, iname):
    """Where an item is right now: ('member', name) for `on:`, ('port', name) for `at:`, ('carried', by) for
    `carried_by:`, or (None, None). Items are not bounded to a module; this is only where it is now."""
    item = (m["state"].get("items") or {}).get(iname) or {}
    if item.get("at"):
        return "port", item["at"]
    if item.get("carried_by"):
        return "carried", item["carried_by"]
    if item.get("on"):
        return "member", item["on"]
    return None, None


def item_where(m, iname, with_module=True):
    kind, name = item_holder(m, iname)
    where = {"member": f"on {name}", "port": f"at port {name}", "carried": f"carried by {name}"}.get(kind, "?")
    return f"@ {m['name']}, {where}" if with_module else where


def port_open(m, pname):
    port = m["desc"]["ports"][pname]
    return all(current(m["state"], port.get("owner"), k) == v for k, v in (port.get("open_when") or {}).items())


def plan_rows(m):
    rows = []
    for step in m["plan"]:
        for path, want in step.items():
            node = m["state"].get("members") or {}
            for k in path.split("."):
                node = node.get(k, {}) if isinstance(node, dict) else {}
            done = isinstance(node, dict) and all(node.get(k) == v for k, v in want.items())
            what = ", ".join(f"{k} = {', '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in want.items())
            rows.append(f"[{'x' if done else ' '}] {path}: {what}")
    return rows


# ---------------------------------------------------------------- frame + markers
class Frame:
    """The module frame in the world: position + yaw (deg)."""

    def __init__(self, x=0.0, y=0.0, z=0.0, yaw_deg=0.0):
        self.p, self.yaw = np.array([x, y, z], float), yaw_deg
        self.R = rot_z(yaw_deg)

    def point(self, xyz):
        return self.p + self.R @ np.asarray(xyz, float)


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def boundary(m):
    """The module's boundary as the viewer draws it: the footprint of its `surface` member (viewer convention,
    2026-12-03; the ontology has no boundary field). {'member', 'centre' (x, y), 'half' (hx, hy), 'yaw'} or None."""
    for mname, mem in (m["desc"].get("members") or {}).items():
        if mem.get("class") == "surface" and "pose" in mem and "size" in mem:
            x, y, _, yaw = mem["pose"]
            sx, sy = mem["size"][:2]
            return dict(member=mname, centre=(x, y), half=(sx / 2, sy / 2), yaw=yaw)
    return None


def _rect_corners(fr, centre, half, yaw, z):
    R = rot_z(yaw)[:2, :2]
    pts = [np.array(centre) + R @ np.array([sx * half[0], sy * half[1]]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return [fr.point((p[0], p[1], z)) for p in pts]


def box_edges(centre, half, R, width, rgba):
    """The 12 edges of a box as thin capsules (MuJoCo line boxes are only 1 px wide)."""
    c = np.asarray(centre, float)
    corners = {(sx, sy, sz): c + R @ (np.array([sx, sy, sz]) * np.asarray(half, float))
               for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)}
    edges = [(a, b) for a in corners for b in corners if a < b and sum(x != y for x, y in zip(a, b)) == 1]
    return [("capsule", corners[a], corners[b], width, rgba) for a, b in edges]


def markers(m, fr, item_boxes=None, show_frame=True, overlay=True, show_boundary=True, member_boxes=None):
    """Plain markers, world coordinates. member_boxes / item_boxes: {name: (lo, hi)} mesh bounds in the object's
    own frame (members: outline only, blue; items: translucent, orange / green / purple by holder). Kinds:
    ('arrow'|'capsule', a, b, width, rgba) ('sphere', pos, radius, rgba) ('box'|'linebox', pos, half, R, rgba)
    ('label', pos, text). item_boxes: {item: (lo, hi)} bounds of the item mesh in its own frame."""
    desc, state = m["desc"], m["state"]
    out = []
    if show_frame:
        o = fr.point((0, 0, 0.003))
        for i, name in enumerate("xyz"):
            e = np.zeros(3)
            e[i] = FRAME_LEN
            out.append(("arrow", o, fr.point(e + (0, 0, 0.003)), 0.011, COL[name]))
            out.append(("label", fr.point(e * 1.15 + (0, 0, 0.003)), name))
        out.append(("label", o, desc.get("frame", "frame")))
    b = boundary(m)
    if b and show_boundary:  # fixed region of the module: faint fill + outline + name
        R = fr.R @ rot_z(b["yaw"])
        c = fr.point((b["centre"][0], b["centre"][1], 0.002))
        out.append(("box", c, (b["half"][0], b["half"][1], 0.001), R, (0.85, 0.86, 0.88, 0.25)))  # light fill, dark outline
        cs = _rect_corners(fr, b["centre"], b["half"], b["yaw"], 0.005)
        out += [("capsule", a, q, 0.006, COL["boundary"]) for a, q in zip(cs, cs[1:] + cs[:1])]
        out.append(("label", cs[2] + (0, 0, 0.03), f"{m['name']} (boundary)"))  # front corner (+x, +y) in the isometric start view

    if not overlay:
        return out

    ws = _get(desc, "task_space", "workspace", default={})
    ws = ws if isinstance(ws, dict) else {}
    lo, hi = ws.get("min"), ws.get("max")
    lo, hi = (lo, hi) if isinstance(lo, list) and isinstance(hi, list) and len(lo) >= 2 and len(hi) >= 2 else (None, None)
    same_as_boundary = bool(b and lo and hi) and np.allclose(
        [lo[0], lo[1], hi[0], hi[1]],
        [b["centre"][0] - b["half"][0], b["centre"][1] - b["half"][1], b["centre"][0] + b["half"][0],
         b["centre"][1] + b["half"][1]], atol=1e-3) and b["yaw"] % 180 == 0
    if lo and hi and not (same_as_boundary and show_boundary):  # draw the task space only where it adds something
        cs = [fr.point((x, y, 0.004)) for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
        out += [("capsule", a, b, 0.004, COL["space"]) for a, b in zip(cs, cs[1:] + cs[:1])]
        out.append(("label", fr.point((hi[0], lo[1], 0.01)), "task space"))

    for pname, port in (desc.get("ports") or {}).items():
        pp = fr.point(port["pose"][:3])
        is_open = port_open(m, pname)
        col = COL["open"] if is_open else COL["closed"]
        out.append(("sphere", pp, 0.022, col))
        if is_open:
            out.append(("arrow", pp + (0, 0, 0.16), pp + (0, 0, 0.03), 0.010, col))
        else:
            for d in ((1, 1), (1, -1)):
                v = fr.R @ np.array([d[0], d[1], 0.0]) * 0.035
                out.append(("capsule", pp + (0, 0, 0.03) - v, pp + (0, 0, 0.03) + v, 0.007, col))
        holds = port_holds(m, pname)
        out.append(("label", pp + (0, 0, LABEL_DZ["port"]), f"{pname} [port]" + (f" holds {holds}" if holds else "")))
        owner = (desc.get("members") or {}).get(port.get("owner")) or {}
        if "pose" in owner:  # thin grey line from the port to its owner member's label
            out.append(("capsule", pp + (0, 0, 0.03), fr.point(owner["pose"][:3]) + (0, 0, LABEL_DZ["member"] - 0.02),
                        0.002, COL["space"]))

    for iname, item in (state.get("items") or {}).items():  # items: not bounded; shown with where they are now
        if "pose" not in item or not item_boxes or iname not in item_boxes:
            continue
        ix, iy, iz, iyaw = item["pose"]
        blo, bhi = (np.asarray(v, float) for v in item_boxes[iname])
        R = rot_z(fr.yaw + iyaw)
        ip = fr.point((ix, iy, iz)) + R @ ((blo + bhi) / 2)
        half = (bhi - blo) / 2 + 0.005
        kind, holder = item_holder(m, iname)
        col = {"port": COL["open"], "carried": COL["carried"]}.get(kind, COL["item"])
        out.append(("box", ip, half, R, col[:3] + (0.35,)))
        out.append(("linebox", ip, half, R, col))
        top = ip + (0, 0, half[2])
        out.append(("label", top + (0, 0, LABEL_DZ["item"]), f"{iname} [item] {item_where(m, iname, with_module=False)}"))
        target = None  # thin line from the item to its holder
        if kind == "port" and holder in (desc.get("ports") or {}):
            target = fr.point(desc["ports"][holder]["pose"][:3])
        elif kind == "member" and holder in (desc.get("members") or {}):
            hp = (desc["members"][holder].get("pose") or [0, 0, 0])[:3]
            target = fr.point((hp[0], hp[1], 0.006))  # the holder's origin on the board surface
        if target is not None:
            out.append(("capsule", top, target, 0.0025, col))

    for mname, mem in (desc.get("members") or {}).items():  # members: fixed, part of the module -> blue outline box
        if mem.get("class") == "surface":   # the surface member is the boundary already
            continue
        if member_boxes and mname in member_boxes and "pose" in mem:
            blo, bhi = (np.asarray(v, float) for v in member_boxes[mname])
            blo, bhi = blo + (-0.003, -0.003, 0.004), bhi + 0.003  # bottom edges just above the surface, not inside it
            R = rot_z(fr.yaw + mem["pose"][3])
            out += box_edges(fr.point(mem["pose"][:3]) + R @ ((blo + bhi) / 2), (bhi - blo) / 2, R,
                             0.003, COL["member"])
        out.append(("label", fr.point(mem["pose"][:3]) + (0, 0, LABEL_DZ["member"]), f"{mname} [member]"))
    return out


# ---------------------------------------------------------------- panel rows (all format knowledge stays in this file)
# When the YAML structure changes, adapt the functions below (and markers()); preview_module.py only shows the rows.
MISSING = "-"  # plain ASCII: MuJoCo fonts have no long dash


def _get(d, *path, default=None):
    """Nested get that never raises: _get(desc, 'ports', 'chute', 'owner')."""
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _join(v):
    if v is None or v == [] or v == {}:
        return MISSING
    if isinstance(v, (list, tuple)):
        return ", ".join(map(str, v))
    if isinstance(v, dict):
        return ", ".join(f"{k}: {x}" for k, x in v.items())
    return str(v)


def port_names(m):
    ports = _get(m["desc"], "ports", default={})
    return list(ports) if isinstance(ports, dict) else []


def port_rows(m, pname):
    """[(label, value)] under the port's status row."""
    p = _get(m["desc"], "ports", pname, default={}) or {}
    return [("owner", _join(p.get("owner"))), ("holds", port_holds(m, pname) or "empty"),
            ("accepts", _join(p.get("accepts"))), ("needs", _join(p.get("open_when")))]


def port_status(m, pname):
    """(text, is_open) for the port's status row."""
    d = _get(m["desc"], "ports", pname, "direction", default="?")
    is_open = port_open(m, pname)
    return f"{'OPEN' if is_open else 'CLOSED'} ({d})", is_open


def item_names(m):
    items = _get(m["state"], "items", default={})
    return list(items) if isinstance(items, dict) else []


def item_rows(m, iname):
    """(value of the item's own row, [(label, value)] under it)."""
    it = _get(m["state"], "items", iname, default={}) or {}
    return _join(it.get("contents")) if it.get("contents") else "empty", [("where", item_where(m, iname, with_module=False))]


def module_rows(m):
    d = m["desc"]
    ts = _get(d, "task_space", default={})
    ts = ts if isinstance(ts, dict) else {}
    hi = _get(ts, "workspace", "max", default=[]) or []
    hi = hi if isinstance(hi, list) else []
    feats = [f"{mn}.{f}" for mn, mem in (_get(d, "members", default={}) or {}).items()
             for f in ((mem or {}).get("features") or {})]
    b = boundary(m)
    return [("boundary", f"{b['member']}, {2 * b['half'][0] * 1000:.0f} x {2 * b['half'][1] * 1000:.0f} mm" if b
             else "none (no surface member)"),
            ("task space", "board area, height open" if len(hi) == 3 and hi[2] is None else ("set" if ts else "open")),
            ("homes", _join(list(d["homes"])) if d.get("homes") else "none"),
            ("features", ", ".join(feats) if feats else "none yet (deferred)"),
            ("keep_out", f"{len(ts['keep_out'])} box(es)" if ts.get("keep_out") else "open")]


# Paths of the module file the viewer draws or lists ('*' = any key); everything else shows under "Other fields".
# (State paths: the state monitor shows every state value, so they are not filtered here.)
USED = {
    "desc": ["module", "frame", "members.*.class", "members.*.component", "members.*.pose", "members.*.size",
             "members.*.on", "members.*.parts.*.hinge", "members.*.parts.*.fixed_to", "members.*.features", "homes", "task_space.workspace.*", "task_space.keep_out",
             "ports.*.owner", "ports.*.kind", "ports.*.direction", "ports.*.accepts", "ports.*.pose",
             "ports.*.open_when.*", "ontology"],
    "state": ["module", "items.*.class", "items.*.component", "items.*.contents", "items.*.on",
              "items.*.at", "items.*.carried_by", "items.*.pose", "ports.*.open", "ports.*.holds"],
}


def _leaves(d, prefix=""):
    if isinstance(d, dict) and d:
        for k, v in d.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix, d


def _matches(path, pattern):
    p, q = path.split("."), pattern.split(".")
    if len(p) < len(q):
        return False
    return all(b == "*" or a == b for a, b in zip(p, q))


def other_fields(m):
    """[(path, value)] of every leaf in the module file (description) that the viewer does not draw or list yet.
    State values are not listed here: the state monitor (Shift+Tab) shows all of them."""
    out = []
    # member states are 'used' only where the panel has a row for them (a list of values to switch between)
    rows = switchable_states(m["desc"])
    used_desc = {f"members.{mn}.states.{k}" for mn, k, _ in rows} | {f"members.{mn}.parts.{k}.states" for mn, k, _ in rows}
    for path, val in _leaves(m.get("desc") or {}):
        if path and not any(_matches(path, pat) for pat in USED["desc"] + sorted(used_desc)):
            out.append((path, _join(val)))
    return out


def state_rows(m):
    """[(path, value, changed)] of every value in the live state; changed = differs from the state file."""
    file_vals = dict(_leaves(m.get("state_file") or {}))
    out = []
    for path, val in _leaves(m.get("state") or {}):
        if path:
            out.append((path, _join(val), path not in file_vals or file_vals[path] != val))
    return out


STATE_GROUPS = (("members", "Members"), ("ports", "Ports"), ("items", "Items"))


def state_groups(m):
    """The live state split by kind: [(title, [(path without the group prefix, value, changed)])].
    Anything outside members / ports / items goes to 'Module'."""
    groups = {key: [] for key, _ in STATE_GROUPS}
    rest = []
    for path, val, changed in state_rows(m):
        head, _, tail = path.partition(".")
        if head in groups and tail:
            groups[head].append((tail, val, changed))
        elif path != "module":  # the module name is the panel title already
            rest.append((path, val, changed))
    out = [(title, groups[key]) for key, title in STATE_GROUPS]
    return out + ([("Module", rest)] if rest else [])
