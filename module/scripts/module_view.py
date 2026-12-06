"""Viewer side of the Hestia modules: markers (frames, boxes, zones, labels), colours and the panel rows.

Reads the module through module_rules.py (the format and its rules) and turns it into plain markers and text rows.
No MuJoCo or Isaac imports: preview_module.py / preview_kitchen.py (MuJoCo) draw them, an Isaac back end could too.
"""

import math

import numpy as np

from module_rules import feature_pose, current  # noqa: F401
from module_rules import (  # noqa: F401  (the rules the viewer needs)
    COMPONENTS, _get, boundary, component_pose, frame_height, in_member_frame,
    item_holder, items_at, member_homes, parts_away, port_centre, port_holds,
    port_open, port_pose, rot_z, switchable_states,
)


# Where a part sits inside its member's mesh (component's own coordinates, metres), so the viewer can hide it there
# while the part is away from its home (then it is an item, drawn on its own). Box read off the USD bowl mesh.
PART_IN_MESH = {("mixer v2", "bowl"): dict(lo=(-0.125, -0.15, 0.055), hi=(0.125, 0.15, 0.226))}


# Colours: state in Okabe-Ito bluish-green / vermilion plus shape; categories in the ontology's figure
# colours; structure neutral.
def _hex(h, a=1.0):
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (a,)


COL = dict(feature=_hex("#56B4E9"), open=_hex("#009E73"), closed=_hex("#D55E00"), item=_hex("#E69F00"), member=_hex("#0072B2"),
           space=_hex("#444444"), boundary=_hex("#3A3A3A"), carried=_hex("#CC79A7"), x=(1, 0, 0, 1), y=(0, 1, 0, 1), z=(0, 0, 1, 1),
           white=(1, 1, 1, 1))


FRAME_LEN = 0.12


MEMBER_FRAME_LEN = 0.08


HOME_FRAME_LEN = 0.05


LABEL_DZ = {"port": 0.10, "item": 0.05, "member": 0.46}


def part_bodies(m):
    """[(member, part, component)] of parts with a home and a geometry of their own: the viewer draws them as
    bodies that move (on their home, or where the item is)."""
    return [(mn, pn, part["component"]) for mn, mem in (m["desc"].get("members") or {}).items()
            for pn, part in ((mem or {}).get("parts") or {}).items()
            if isinstance(part, dict) and "home" in part and part.get("component") in COMPONENTS]


def part_mesh_pose(m, mname, pname):
    """(x, y, z, yaw) in the module frame where the part's mesh goes now: at the item's pose while it is an item,
    else on its home in the member frame."""
    iname = parts_away(m).get((mname, pname))
    if iname:
        return component_pose(m["state"]["items"][iname])
    mem = m["desc"]["members"][mname]
    part = mem["parts"][pname]
    x, y, z, yaw = in_member_frame(mem, part["home"])
    return x, y, z, yaw + (part.get("component_yaw") or 0)


def item_where(m, iname, with_module=True):
    kind, name = item_holder(m, iname)
    where = {"member": f"on {name}", "port": f"at port {name}", "carried": f"carried by {name}"}.get(kind, "?")
    return f"@ {m['name']}, {where}" if with_module else where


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


def _axes(fr, pose, length, width):
    """Three arrows (x red, y green, z blue) of a frame at `pose` [x, y, z, yaw] in the module frame."""
    o = fr.point(pose[:3]) + (0, 0, 0.006)
    R = fr.R @ rot_z(pose[3])
    return [("arrow", o, o + R @ (length * np.eye(3)[i]), width, COL[n]) for i, n in enumerate("xyz")]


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
        out.append(("label", cs[3] + (0, 0, 0.03), f"{m['name']} (boundary: {b['name']})"))  # corner (0, +y): left in the start view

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
        pp = fr.point(port_centre(m, pname)[:3])
        is_open = port_open(m, pname)
        col = COL["open"] if is_open else COL["closed"]
        size = port.get("size")
        if isinstance(size, list) and len(size) >= 2:  # a zone: its area on the surface, outline + faint fill
            x0, y0, z0, zyaw = port_pose(m, pname)
            Rz = rot_z(zyaw)
            cs = [fr.point(np.array([x0, y0, z0 + 0.004]) + Rz @ np.array([a, b, 0.0]))
                  for a, b in ((0, 0), (size[0], 0), (size[0], size[1]), (0, size[1]))]
            out += [("capsule", a, b, 0.005, col) for a, b in zip(cs, cs[1:] + cs[:1])]
            out.append(("box", pp + (0, 0, 0.002),
                        (size[0] / 2, size[1] / 2, 0.001), fr.R @ Rz, col[:3] + (0.18,)))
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
            out.append(("capsule", pp + (0, 0, 0.03), fr.point(component_pose(owner)[:3]) + (0, 0, LABEL_DZ["member"] - 0.02),
                        0.002, COL["space"]))

    for iname, item in (state.get("items") or {}).items():  # items: not bounded; shown with where they are now
        if "pose" not in item or not item_boxes or iname not in item_boxes:
            continue
        ix, iy, iz, iyaw = component_pose(item)  # mesh origin; the item frame may be its corner (`origin:`)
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
            target = fr.point(port_centre(m, holder)[:3])
        elif kind == "member" and holder in (desc.get("members") or {}):
            hm = desc["members"][holder]
            hp = component_pose(hm)[:3] if "pose" in hm else (0, 0, 0)
            target = fr.point((hp[0], hp[1], 0.006))  # the holder's origin on the board surface
        if target is not None:
            out.append(("capsule", top, target, 0.0025, col))
        if show_frame:  # the item's own frame (its `pose`, the bounding-box corner for `origin: corner`)
            out += _axes(fr, item["pose"], MEMBER_FRAME_LEN, 0.007) + [("label", fr.point(item["pose"][:3]) + (0, 0, 0.026), f"{iname} frame")]

    for mname, pname, _, hp in member_homes(m):  # homes: short axes + name, in the member's frame
        o = fr.point(hp[:3]) + (0, 0, 0.004)
        R = fr.R @ rot_z(hp[3])
        for i, name in enumerate("xyz"):
            e = np.zeros(3)
            e[i] = HOME_FRAME_LEN
            out.append(("arrow", o, o + R @ e, 0.005, COL[name]))
        away = parts_away(m).get((mname, pname))
        out.append(("label", o + (0, 0, 0.015), f"{mname}.{pname}.home" + (f" (empty: {away} is an item)" if away else "")))

    for mname, mem in (desc.get("members") or {}).items():  # features: a disk on its axis + name and current state
        for fname in ((mem or {}).get("features") or {}):
            fp = feature_pose(m, mname, fname)
            if fp is None:
                continue
            o = fr.point(fp[:3])
            R = fr.R @ rot_z(fp[3])
            axis = R @ np.array([1.0, 0.0, 0.0])
            if _get(mem, "features", fname, "kind") == "lever":  # a lever: a bar along its x (where it points), tilted
                ang = math.radians({"up": 25, "down": -25}.get(str(current(state, mname, fname)), 0))  # up / down
                d = axis * math.cos(ang) + np.array([0.0, 0.0, math.sin(ang)])
                out.append(("capsule", o, o + d * 0.045, 0.008, COL["feature"]))
                out.append(("arrow", o + d * 0.045, o + d * 0.085, 0.004, COL["feature"]))
            else:  # a knob (and anything else): a disk on its turn axis, arrow out of the face
                out.append(("capsule", o, o + axis * 0.012, 0.022, COL["feature"]))
                out.append(("arrow", o + axis * 0.012, o + axis * 0.06, 0.004, COL["feature"]))
            val = current(state, mname, fname)
            out.append(("label", o + axis * 0.07 + (0, 0, 0.03), f"{fname} [feature]" + (f": {val}" if val is not None else "")))

    for mname, mem in (desc.get("members") or {}).items():  # members: fixed, part of the module -> blue outline box
        if mem.get("class") == "surface":   # the surface member is the boundary already
            continue
        if "pose" not in mem:
            continue
        cp = component_pose(mem)
        if member_boxes and mname in member_boxes:
            blo, bhi = (np.asarray(v, float) for v in member_boxes[mname])
            blo, bhi = blo + (-0.003, -0.003, 0.004), bhi + 0.003  # bottom edges just above the surface, not inside it
            R = rot_z(fr.yaw + cp[3])
            out += box_edges(fr.point(cp[:3]) + R @ ((blo + bhi) / 2), (bhi - blo) / 2, R,
                             0.003, COL["member"])
        out.append(("label", fr.point(cp[:3]) + (0, 0, LABEL_DZ["member"]), f"{mname} [member]"))
        if show_frame:  # the member's own frame (its `pose`): short axes + name
            o = fr.point(mem["pose"][:3]) + (0, 0, 0.006)
            R = fr.R @ rot_z(mem["pose"][3])
            for i, name in enumerate("xyz"):
                e = np.zeros(3)
                e[i] = MEMBER_FRAME_LEN
                out.append(("arrow", o, o + R @ e, 0.007, COL[name]))
            out.append(("label", o + (0, 0, 0.02), f"{mname} frame"))
    return out


# When the YAML structure changes, adapt the functions below (and markers()); preview_module.py only shows the rows.
MISSING = "-"  # plain ASCII: MuJoCo fonts have no long dash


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
    rows = [("owner", _join(p.get("owner"))), ("holds", port_holds(m, pname) or "empty"),
            ("accepts", _join(p.get("accepts"))), ("needs", _join(p.get("open_when")))]
    if "capacity" in p:
        rows.append(("capacity", f"{len(items_at(m, pname))} of {p['capacity']}"))
    return rows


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
    return [("boundary", f"{b['name']}, {2 * b['half'][0] * 1000:.0f} x {2 * b['half'][1] * 1000:.0f} mm, "
             f"+{frame_height(m) * 1000:.0f} mm" if b else "none (no boundary:)"),
            ("task space", "board area, height open" if len(hi) == 3 and hi[2] is None else ("set" if ts else "open")),
            ("homes", ", ".join(f"{mn}.{pn}" for mn, pn, *_ in member_homes(m)) or "none"),
            ("features", ", ".join(feats) if feats else "none yet (deferred)"),
            ("keep_out", f"{len(ts['keep_out'])} box(es)" if ts.get("keep_out") else "open")]


# Paths of the module file the viewer draws or lists ('*' = any key); everything else shows under "Other fields".
# (State paths: the state monitor shows every state value, so they are not filtered here.)
USED = {
    "desc": ["module", "frame", "members.*.class", "members.*.component", "members.*.pose", "members.*.size",
             "members.*.on", "members.*.origin", "members.*.component_yaw", "members.*.parts.*.hinge", "members.*.parts.*.enter_when", "members.*.parts.*.driven_by", "members.*.parts.*.fixed_to", "members.*.parts.*.home",
             "members.*.parts.*.component", "members.*.parts.*.component_yaw", "members.*.parts.*.home_tolerance", "members.*.parts.*.home_access_when", "members.*.features", "homes", "task_space.workspace.*", "task_space.keep_out",
             "boundary.*", "task_space", "ports.*.owner", "ports.*.frame", "ports.*.kind", "ports.*.capacity", "ports.*.size", "ports.*.direction", "ports.*.accepts", "ports.*.pose",
             "ports.*.open_when.*", "ontology"],
    "state": ["module", "items.*.class", "items.*.component", "items.*.contents", "items.*.on",
              "items.*.at", "items.*.carried_by", "items.*.pose", "items.*.origin", "items.*.component_yaw", "items.*.part_of", "ports.*.open", "ports.*.holds"],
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
