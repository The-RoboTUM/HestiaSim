"""Hestia module format and its rules: load the module files, frames, the rules behind each YAML key, checks.

The meaning of every key in <module>.module.yaml / <module>.state.yaml lives here, once for all modules (the YAML
says which rules apply and with which numbers). No drawing and no MuJoCo / Isaac imports (numpy + PyYAML only), so
a simulation, perception or the Kitchen OS can import it too. Drawing: module_view.py.
"""

import copy
import math
import os
import re
import struct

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
    "container02 v2": dict(file="components/container02/container02_v2.stl", scale=0.001, lift=0.0),
    # the mixer's bowl as a body of its own (only the USD has it separately; the STL has it baked in). Its points are
    # relative to the mum8 prim (raised 0.233 m); the bowl's bottom is 0.06 m above the mixer's bottom, so lift
    # 0.233 - 0.06 puts its origin at the centre of its bottom (the bowl's frame, see mixer_station.module.yaml)
    "mixer v2 bowl": dict(file="components/mixer/mum8_chute_v2.usda", usd_mesh="bowl", scale=1.0, lift=0.173),
}


class Yaml12Loader(yaml.SafeLoader):
    """YAML 1.2 booleans: only true / false. PyYAML's default (1.1) turns `on`, `off`, `yes`, `no` into booleans,
    the key `on:` included."""


Yaml12Loader.yaml_implicit_resolvers = {k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:bool"]
                                        for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
Yaml12Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), list("tf"))


def module_names():
    return sorted(d for d in os.listdir(MODULE_ROOT)
                  if os.path.isfile(os.path.join(MODULE_ROOT, d, f"{d}.module.yaml")))


def load_module(name, state_path=None):
    """{'name', 'desc', 'state', 'plan', 'problems'}; state is a copy that a viewer may change.
    state_path: read the state from this file instead of <name>.state.yaml (e.g. a mock-up)."""
    folder = os.path.join(MODULE_ROOT, name)

    def read(kind, default):
        path = state_path if (kind == "state" and state_path) else os.path.join(folder, f"{name}.{kind}.yaml")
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


def read_usda_mesh(path, mesh):
    """Triangles (n, 3, 3) of one `def Mesh "<mesh>"` in an ASCII USD file (triangle faces only, no transforms)."""
    with open(path) as f:
        s = f.read()
    i = s.index(f'def Mesh "{mesh}"')
    body = s[i:s.index("\n        }", i)]
    pts = np.array(re.findall(r"\(([-\d.e]+), ([-\d.e]+), ([-\d.e]+)\)", body.split("points = [", 1)[1].split("]")[0]), float)
    idx = np.array(re.findall(r"-?\d+", body.split("faceVertexIndices = [", 1)[1].split("]")[0]), int)
    return pts[idx.reshape(-1, 3)]


def component_tris(name):
    """Triangles in metres, around the component's origin (the one in its README, lifted to its bottom)."""
    c = COMPONENTS[name]
    raw = read_usda_mesh(component_file(name), c["usd_mesh"]) if c.get("usd_mesh") else read_stl(component_file(name))
    return raw * c["scale"] + np.array([0.0, 0.0, c["lift"]])


_BOUNDS = {}


def component_bounds(name):
    """(lo, hi) of the component mesh around its origin, metres. Cached."""
    if name not in _BOUNDS:
        flat = component_tris(name).reshape(-1, 3)
        _BOUNDS[name] = (flat.min(axis=0), flat.max(axis=0))
    return _BOUNDS[name]


# A member's or item's `pose` places its own frame in the module frame. Which point that frame is:
#   no `origin:`     -> the component's origin (its README)
#   `origin: corner` -> the bottom corner of the component's bounding box at min x, min y in the member frame's axes,
#                       so every point of it has x, y, z >= 0 (decision 2026-12-06: members and items)
# `component_yaw` (deg, default 0): how the component (its CAD axes) is turned inside the member frame.
def member_origin_offset(mem):
    """Where the component's origin is, seen from the member frame (member axes), metres."""
    comp = (mem or {}).get("component")
    if (mem or {}).get("origin") == "corner" and comp in COMPONENTS and os.path.isfile(component_file(comp)):
        lo, hi = component_bounds(comp)
        R = rot_z(mem.get("component_yaw") or 0)
        corners = np.array([R @ (x, y, lo[2]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
        return -corners.min(axis=0)  # bounding box in the member axes (exact for multiples of 90 deg)
    return np.zeros(3)


def component_pose(mem):
    """(x, y, z, yaw) of the component's origin in the module frame (where its mesh goes)."""
    x, y, z, yaw = mem["pose"]
    p = np.array([x, y, z], float) + rot_z(yaw) @ member_origin_offset(mem)
    return float(p[0]), float(p[1]), float(p[2]), yaw + (mem.get("component_yaw") or 0)


def in_member_frame(mem, local):
    """A pose [x, y, z, yaw] given in a member's frame -> the same pose in the module frame."""
    x, y, z, yaw = mem["pose"]
    p = np.array([x, y, z], float) + rot_z(yaw) @ np.asarray(local[:3], float)
    return float(p[0]), float(p[1]), float(p[2]), yaw + local[3]


def port_pose(m, pname):
    """Pose of a port in the module frame. `frame: <member>` = its pose is written in that member's frame (fixed to
    the member, 11.28 meeting); without `frame:` it is in the module frame."""
    port = m["desc"]["ports"][pname]
    mem = (m["desc"].get("members") or {}).get(port.get("frame"))
    return in_member_frame(mem, port["pose"]) if mem and "pose" in mem else tuple(port["pose"])


def parts_away(m):
    """{(member, part): item name} for parts that are items right now (`part_of: <member>.<part>` in the state).
    11.28 meeting: a part on its home belongs to its member; off its home it is an item."""
    out = {}
    for iname, item in (m["state"].get("items") or {}).items():
        po = (item or {}).get("part_of")
        if isinstance(po, str) and "." in po:
            out[tuple(po.split(".", 1))] = iname
    return out


def place_part(m, path, pose, holder=None):
    """Report a new pose (module frame) for a part with a home, e.g. place_part(m, "mixer.bowl", [...]), and apply
    the rule (11.28 meeting): within `home_tolerance` of its home it is a part of its member (state under the member,
    no pose); farther away it is an item (state under `items` with `part_of` and the pose). Changes m["state"].
    holder: optional (key, name), e.g. ("carried_by", "panda") or ("on", "counter_top"), for the item.
    Leaving or reaching the home needs the part's `home_access_when` states (e.g. {mixer_top: open}), and a port
    holder (("at", port)) needs room in the port (`capacity`); otherwise nothing changes.
    Returns ("part" | "item" | "blocked", distance to home in m, yaw difference in deg, reason or None)."""
    mname, pname = path.split(".", 1)
    mem = m["desc"]["members"][mname]
    part = mem["parts"][pname]
    home = in_member_frame(mem, part["home"])
    tol = part.get("home_tolerance") or {}
    dist = float(np.linalg.norm(np.subtract(pose[:3], home[:3])))
    dyaw = abs((pose[3] - home[3] + 180) % 360 - 180)
    members = m["state"].setdefault("members", {})
    items = m["state"].setdefault("items", {})
    iname = next((i for i, it in items.items() if (it or {}).get("part_of") == path), None)
    state_keys = set(part.get("states") or {})
    at_home = dist <= tol.get("position", 0.01) and dyaw <= tol.get("yaw", 5)
    was_home = iname is None
    if at_home != was_home and not home_access(m, mname, pname)[0]:  # crossing the home boundary needs access
        need = ", ".join(f"{k} {v}" for k, v in home_access(m, mname, pname)[1].items())
        return "blocked", dist, dyaw, f"needs {need}"
    if not at_home and holder and holder[0] == "at":
        full = port_full(m, holder[1], ignore=iname)
        if full:
            return "blocked", dist, dyaw, full
    if at_home:  # on its home -> part
        item = items.pop(iname) if iname else {}
        mstate = members.setdefault(mname, {})
        mstate[pname] = {**(mstate.get(pname) or {}), **{k: v for k, v in item.items() if k in state_keys}}
        return "part", dist, dyaw, None
    pstate = (members.get(mname) or {}).pop(pname, None) or {}  # left its home -> item
    if iname is None:
        iname = pname if pname not in items else f"{mname}_{pname}"
        items[iname] = dict(part_of=path, component=part.get("component"), component_yaw=part.get("component_yaw", 0),
                            **pstate)
    item = items[iname]
    for k in ("on", "at", "carried_by"):
        item.pop(k, None)
    if holder:
        item[holder[0]] = holder[1]
    item["pose"] = [round(float(v), 4) for v in pose]
    return "item", dist, dyaw, None


def port_full(m, pname, ignore=None):
    """None if the port has room for one more item, else why not (its `capacity`). ignore: an item already counted."""
    cap = _get(m["desc"], "ports", pname, "capacity")
    held = [i for i in items_at(m, pname) if i != ignore]
    if isinstance(cap, int) and len(held) >= cap:
        return f"{pname} is full ({', '.join(held)}; capacity {cap})"
    return None


def move_item(m, iname, pose, holder):
    """Report a new pose and holder for an item (not a part). A port holder needs room in the port.
    Returns ("item" | "blocked", reason or None)."""
    if holder and holder[0] == "at":
        full = port_full(m, holder[1], ignore=iname)
        if full:
            return "blocked", full
    item = m["state"]["items"][iname]
    for k in ("on", "at", "carried_by"):
        item.pop(k, None)
    item[holder[0]] = holder[1]
    item["pose"] = [round(float(v), 4) for v in pose]
    return "item", None


def home_access(m, mname, pname):
    """(ok, missing): can the part be taken from / put on its home now? missing = {state: needed value} not met."""
    need = _get(m["desc"], "members", mname, "parts", pname, "home_access_when", default={}) or {}
    missing = {k: v for k, v in need.items() if current(m["state"], mname, k) != v}
    return not missing, missing


def port_centre(m, pname):
    """Where the port's marker goes (module frame): its pose, or the centre of its area for a zone (`size:`, the
    pose is then the zone's corner)."""
    x, y, z, yaw = port_pose(m, pname)
    size = m["desc"]["ports"][pname].get("size")
    if isinstance(size, list) and len(size) >= 2:
        c = np.array([x, y, z], float) + rot_z(yaw) @ np.array([size[0] / 2, size[1] / 2, 0.0])
        return float(c[0]), float(c[1]), float(c[2]), yaw
    return x, y, z, yaw


def items_at(m, pname):
    return [i for i, it in (m["state"].get("items") or {}).items() if (it or {}).get("at") == pname]


def member_homes(m):
    """[(member, part, home pose in the member frame, home pose in the module frame)].
    A part's `home:` is a pose [x, y, z, yaw] in its member's frame (11.28 meeting; read it as `mixer.bowl.home`)."""
    out = []
    for mname, mem in (m["desc"].get("members") or {}).items():
        if "pose" not in (mem or {}):
            continue
        for pname, part in (mem.get("parts") or {}).items():
            local = part.get("home") if isinstance(part, dict) else None
            if isinstance(local, list) and len(local) == 4:
                out.append((mname, pname, local, in_member_frame(mem, local)))
    return out


def switchable_states(desc):
    """[(member, key, [values])]: every state the description lists with its possible values (parts and features
    included; a part's or feature's state is stored under its name, e.g. mixer.knob)."""
    out = []
    for mname, mem in (desc.get("members") or {}).items():
        for key, vals in (mem.get("states") or {}).items():
            if isinstance(vals, list):
                out.append((mname, key, vals))
        for pname, part in (mem.get("parts") or {}).items():
            vals = (part or {}).get("states")
            if isinstance(vals, list):
                out.append((mname, pname, vals))
        for fname, feat in (mem.get("features") or {}).items():
            vals = (feat or {}).get("states") if isinstance(feat, dict) else None
            if isinstance(vals, list):
                out.append((mname, fname, vals))
    return out


def feature_pose(m, mname, fname):
    """Pose of a feature (module frame): its `pose` is written in its member's frame. None without a pose."""
    mem = (m["desc"].get("members") or {}).get(mname) or {}
    local = _get(mem, "features", fname, "pose")
    if "pose" not in mem or not (isinstance(local, list) and len(local) == 4):
        return None
    return in_member_frame(mem, local)


def state_options(desc, member, key):
    """The allowed values of a member / part / feature state, in their order, or None."""
    return next((v for mn, k, v in switchable_states(desc) if mn == member and k == key), None)


def turn(m, member, key, step):
    """The value one step left (-1) or right (+1) of the current one, for a feature with `kind: knob` (ordered states);
    None at the end of the ring."""
    vals = state_options(m["desc"], member, key) or []
    cur = current(m["state"], member, key)
    i = vals.index(cur) + step if cur in vals else None
    return vals[i] if i is not None and 0 <= i < len(vals) else None


def change_state(m, member, key, value):
    """Set a member / part / feature state, applying the rules of the module file. Returns (ok, reason).
      - the value must be one of the listed states
      - `kind: knob`: one step at a time (to a neighbouring position in the ring)
      - `enter_when: {value: {state: needed, ...}}` on a part: that value only while the other states hold
      - `driven_by: {feature: {feature value: part value}}` on a part: the two move together, both ways (e.g. lever
        up -> mixer_top open; setting mixer_top open puts the lever up)
    """
    vals = state_options(m["desc"], member, key)
    if vals is not None and value not in vals:
        return False, f"{value!r} is not one of {vals}"
    cur = current(m["state"], member, key)
    feat = _get(m["desc"], "members", member, "features", key, default={}) or {}
    if isinstance(feat, dict) and feat.get("kind") == "knob" and cur in (vals or []) and value != cur:
        if abs(vals.index(value) - vals.index(cur)) != 1:
            return False, f"a knob turns one step at a time ({cur} -> {value})"
    need = (_get(m["desc"], "members", member, "parts", key, "enter_when", default={}) or {}).get(value) or {}
    missing = {k: v for k, v in need.items() if current(m["state"], member, k) != v}
    if missing and value != cur:
        return False, "needs " + ", ".join(f"{k} {v}" for k, v in missing.items())
    mstate = m["state"].setdefault("members", {}).setdefault(member, {})
    mstate[key] = value
    for pname, part in ((_get(m["desc"], "members", member, "parts", default={}) or {}).items()):
        for feat, mapping in (((part or {}).get("driven_by") or {}).items() if isinstance(part, dict) else ()):
            if key == feat and value in (mapping or {}):        # the feature moved: the part follows
                mstate[pname] = mapping[value]
            elif key == pname:                                  # the part was set: the feature follows
                back = {pv: fv for fv, pv in (mapping or {}).items()}
                if value in back:
                    mstate[feat] = back[value]
    return True, None


def momentary(desc, member, key):
    """Values of a feature that hold only while it is held (e.g. the knob's M): it springs back when let go."""
    return list(_get(desc, "members", member, "features", key, "momentary", default=[]) or [])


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
        if mem.get("origin") not in (None, "corner"):
            probs.append(f"{mname}: origin `{mem['origin']}` unknown (known: corner, or none = component origin)")
        if mem.get("on") and mem["on"] not in surface_names(m):
            probs.append(f"{mname}: on `{mem['on']}`, which is neither a member nor the boundary surface")
        for pname, part in (mem.get("parts") or {}).items():
            for feat, mapping in (((part or {}).get("driven_by") or {}).items() if isinstance(part, dict) else ()):
                fvals = dict((kk, vv) for mn, kk, vv in switchable_states(desc) if mn == mname).get(feat)
                if fvals is None:
                    probs.append(f"{mname}.{pname}: driven_by `{feat}` is not a state of `{mname}`")
                    continue
                for fv, pv in (mapping or {}).items():
                    if fv not in fvals or pv not in ((part or {}).get("states") or []):
                        probs.append(f"{mname}.{pname}: driven_by {feat}: {fv} -> {pv} uses unknown values")
                cur_f, cur_p = current(state, mname, feat), current(state, mname, pname)
                if cur_f in (mapping or {}) and cur_p is not None and mapping[cur_f] != cur_p:
                    probs.append(f"state: {mname}.{feat} = {cur_f} but {mname}.{pname} = {cur_p} "
                                 f"(driven_by says {mapping[cur_f]})")
            for target, need in (((part or {}).get("enter_when") or {}).items() if isinstance(part, dict) else ()):
                if target not in ((part or {}).get("states") or []):
                    probs.append(f"{mname}.{pname}: enter_when `{target}` is not one of its states")
                for k, v in (need or {}).items():
                    vals = dict((kk, vv) for mn, kk, vv in switchable_states(desc) if mn == mname).get(k)
                    if vals is None or v not in vals:
                        probs.append(f"{mname}.{pname}: enter_when {target}: {k} = {v!r} is not a state of `{mname}`")
        for fname, feat in (mem.get("features") or {}).items():
            bad = [v for v in ((feat or {}).get("momentary") or []) if v not in ((feat or {}).get("states") or [])]
            if bad:
                probs.append(f"{mname}.{fname}: momentary {bad} not in its states")
        for pname, part in (mem.get("parts") or {}).items():
            for k, v in ((part or {}).get("home_access_when") or {}).items() if isinstance(part, dict) else ():
                vals = dict((kk, vv) for mn, kk, vv in switchable_states(desc) if mn == mname).get(k)
                if vals is None:
                    probs.append(f"{mname}.{pname}: home_access_when `{k}` is not a state of `{mname}`")
                elif v not in vals:
                    probs.append(f"{mname}.{pname}: home_access_when {k} = {v!r}, allowed {vals}")
            home = part.get("home") if isinstance(part, dict) else None
            if home is not None and not (isinstance(home, list) and len(home) == 4):
                probs.append(f"{mname}.{pname}: home should be a pose [x, y, z, yaw] in the {mname} frame")
            st = (part or {}).get("states")
            if isinstance(st, dict) and "contents" in st and not (part or {}).get("home"):
                probs.append(f"{mname}.{pname}: has `contents`, so it can be carried away -> needs a `home:` "
                             f"(11.28 meeting: a part while on its home, an item when not)")
    for (mname, pname), iname in parts_away(m).items():
        part = _get(desc, "members", mname, "parts", pname)
        if not isinstance(part, dict) or "home" not in part:
            probs.append(f"item {iname}: part_of `{mname}.{pname}`, which is not a part with a home")
        elif pname in ((state.get("members") or {}).get(mname) or {}):
            probs.append(f"{mname}.{pname}: in the state both under members (on its home) and as item `{iname}`")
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
        if owner not in members and owner != m["name"]:
            probs.append(f"port {pname}: owner `{owner}` is neither a member nor the module")
        held = items_at(m, pname)
        if isinstance(port.get("capacity"), int) and len(held) > port["capacity"]:
            probs.append(f"port {pname}: holds {len(held)} items {held}, capacity {port['capacity']}")
        for iname in held:
            cls = ((state.get("items") or {}).get(iname) or {}).get("class")
            if port.get("accepts") and cls not in port["accepts"]:
                probs.append(f"port {pname}: holds `{iname}` (class {cls}), accepts only {port['accepts']}")
        if port.get("frame") and port["frame"] not in members:
            probs.append(f"port {pname}: frame `{port['frame']}` is not a member")
        for k, v in (port.get("open_when") or {}).items():
            if (owner, k) not in allowed:
                probs.append(f"port {pname}: open_when `{k}` is not a state of `{owner}`")
            elif v not in allowed[(owner, k)]:
                probs.append(f"port {pname}: open_when {k} = {v!r}, allowed {allowed[(owner, k)]}")
        sp = (state.get("ports") or {}).get(pname)
        if sp and "open" in sp and port.get("open_when"):
            probs.append(f"port {pname}: `open` is stored in the state file but follows from open_when (derived)")
    for iname, item in (state.get("items") or {}).items():
        if item.get("origin") not in (None, "corner"):
            probs.append(f"item {iname}: origin `{item['origin']}` unknown (known: corner, or none = component origin)")
        if item.get("on") and item["on"] not in surface_names(m):
            probs.append(f"item {iname}: on `{item['on']}`, which is neither a member nor the boundary surface")
        comp = item.get("component")
        if comp and component_file(comp) is None:
            probs.append(f"item {iname}: component `{comp}` not in the lookup table")
    for step in plan:
        for path in step:
            mname = path.split(".")[0]
            if mname not in members:
                probs.append(f"plan: `{path}` does not start with a member")
    return probs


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


def port_open(m, pname):
    port = m["desc"]["ports"][pname]
    return all(current(m["state"], port.get("owner"), k) == v for k, v in (port.get("open_when") or {}).items())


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
    """The module's area from its `boundary:` block (size from the frame origin at a corner; 11.28 meeting: the
    board is not a member, only the area). {'name', 'centre' (x, y), 'half' (hx, hy), 'yaw'} or None."""
    b = m["desc"].get("boundary")
    if not isinstance(b, dict) or not isinstance(b.get("size"), list) or len(b["size"]) < 2:
        return None
    sx, sy = b["size"][:2]
    return dict(name=b.get("name", "boundary"), centre=(sx / 2, sy / 2), half=(sx / 2, sy / 2), yaw=0)


def frame_height(m):
    """How far the module frame is above what the module stands on (the table): `boundary.raised_by`, else 0."""
    return float(_get(m["desc"], "boundary", "raised_by", default=0.0) or 0.0)


def surface_names(m):
    """Names a member or item can stand `on:`: the members and the boundary's surface (e.g. counter_top)."""
    b = boundary(m)
    return set(m["desc"].get("members") or {}) | ({b["name"]} if b else set())


def _get(d, *path, default=None):
    """Nested get that never raises: _get(desc, 'ports', 'chute', 'owner')."""
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d
