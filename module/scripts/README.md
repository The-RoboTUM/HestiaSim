# Module scripts

Tools that work for every module in `module/` (what a module is and how its files look: `../README.md`; which
viewer for what: the repo `README.md`). First draft (2026-12-03): they follow the module format, which still
changes with the corrections to the mixer station.

- Made by: Jeffrey
- Needs: only this repo (`module/<name>/*.yaml` and the meshes in `components/`); Python packages `mujoco`, `pyyaml`
  (`glfw` and `numpy` come with `mujoco`; `pillow` only for `--snapshot`)

| File | What it does |
|---|---|
| `preview_module.py` | MuJoCo preview of one module, alone in its own frame: members and items from `components/`, plus markers for the frame, task space, ports and items; Tab panel with everything the module files say |
| `module_viewer_mujoco.py` | the preview's window: 3D view + a left panel (Tab) with the module's controls. Own window because MuJoCo's classic viewer (`mujoco.viewer`) has fixed menus that Python cannot change. (Corrected 2026-12-03: MuJoCo Studio, also in the `mujoco` package, does allow Python panels; tested and not used, see the note at the end.) |
| `check_modules.py` | loads every module and lists the problems `module_rules.check()` finds; exit code 1 if any |
| `module_rules.py` | the module format and its rules, once for all modules: loads the YAML (YAML 1.2 booleans, so the key `on:` stays `on`), frames (`component_pose`, `in_member_frame`, `port_pose`), the rules behind the keys (`place_part`, `home_access`, `port_full`, `port_open`) and the checks. No drawing, no MuJoCo: a simulation, perception or the Kitchen OS can import it |
| `module_view.py` | viewer side: turns a module into plain markers (frames, boxes, zones, labels), the colours, the Tab-panel rows and "Other fields". Imports `module_rules`, never the other way round; no MuJoCo, so an Isaac Lab preview could use it too |

## Run

The kitchen overview (all modules at their places in the U layout) is `scenes/u_table_layout/preview_kitchen.py`;
it uses `module_rules.py`, `module_view.py`, `module_viewer_mujoco.py` and `preview_module.module_parts()` from here.

```bash
cd module/scripts
uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station
uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station --set mixer.mixer_top=open
uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station --state other.state.yaml   # another state file
uv run --no-project --with pyyaml --with numpy python check_modules.py
MUJOCO_GL=egl uv run --no-project --with mujoco --with pyyaml --with pillow python preview_module.py mixer_station --snapshot out.png
```

## Using the preview

**Tab** opens and closes the left panel. Click a section header to fold it; scroll over the panel to scroll it (a thin
bar on its inner edge shows where you are). Drag a panel's inner edge to make it wider or narrower; hover over a row cut
off with `..` to see its full text.

| Section | Rows |
|---|---|
| View | boundary, markers (task space, ports, items, labels), frame (members turn see-through) |
| Members | one row per state the module YAML lists, one button per value (parts and features included); a knob (`kind: knob`) gets `<  3  >` instead: one step left / right, the current position in the middle (`@` = snail). Every change goes through `module_rules.change_state()`, so refused changes (e.g. a knob jumping) are logged, not applied, and states that move along (`mixer_top` with the `lever`) are logged too |
| Ports | open / closed (from `open_when`), owner, what it holds now, what it accepts, what it needs |
| Items | contents and where each item is |
| Module | boundary, task space, homes, features, keep_out (shows what is still empty) |
| Buttons (top) | Reload (YAML), Camera (start view), Reset (start state) |
| Plan | the plan steps, ticked when the state matches |
| Other fields in the module file | every field of the module file (description) the viewer does not draw or list yet (`path  value`), so a new field is visible at once; state values are all in the state monitor |

The preview does not check the files; `check_modules.py` does that.

**When the YAML structure changes:** what a key means is in `module_rules.py` (`place_part()`, `switchable_states()`,
`check()`, ...); how it is drawn and listed is in `module_view.py` (`markers()`, the `*_rows()` functions, `USED`);
`preview_module.py` just shows the rows. A missing or renamed field shows as
`-` and a half-edited file keeps the last good version (with a warning in the terminal) instead of closing the window.
New module-file fields appear under **Other fields** until `module_view.py` learns to draw them; then add their path to `USED`.

**Shift+Tab** opens the **state monitor** on the right (hidden by default): every value of the live state, grouped
into Members, Ports and Items (`*` and blue = differs from the state file), and the latest events (state changes, ports opening / closing, reloads, resets).
It shows the stored state as it is. A value that follows from a rule is not stored: a port's open / closed follows from
its `open_when` and is shown in the panel's port rows (the state file stored `ports.chute.open` until 2026-12-13, which
then stayed `yes` even with the chute closed; see `check_modules.py`).

- Mouse: left drag = rotate, right drag = move, scroll = zoom (Shift: horizontal). Backspace = start state, Esc = close.
- Start view: isometric (azimuth 225 deg, elevation -35.26 deg): +x and +y both point towards you. In the U layout
  (station +x = south, +y = east) that is from the station's south-east corner, looking north-west. Camera button = back to it.
- **Boundary**: the module file's `boundary:` block (area from the frame corner, `raised_by`; 11.28 meeting: the
  board is not a member), drawn as a dark-grey outline with a faint fill and the module name; the `shown_as`
  component (the wooden board) is drawn under it, display only.
  Members belong inside it; items are not bounded (they move between modules). The task-space outline is only drawn
  where it differs from the boundary.
- **Features** (parts you interact with): the knob as a sky-blue disk, a lever (`kind: lever`, e.g. `lever`) as a
  sky-blue bar with an arrow along where it points (its x: for the mixer's lever the mixer's front, like `mixer_top`),
  tilted up or down with its state, on the feature's axis (its `pose` in the member's
  frame, x = turn axis) with an arrow pointing out, and a label with its name and current state (`knob [feature]: O`).
- **Members** (fixed, part of the module): a blue outline box around each member's mesh at its YAML pose. With the frame shown, short axes mark each member's own frame (`<name> frame`):
  its `pose`, which is the bounding-box corner for `origin: corner`. The mock arm's box stays at the description pose (`mixer_top` closed).
- **Items** are not bounded: the label says where an item is now (`container [item] on counter_top`) and a thin
  line goes to its holder. Colour by holder: orange = on a member (`on:`), green = at a port (`at:`), purple = carried
  (`carried_by:`, MoveIt's colour for attached objects). The item's mesh moves with it when the live state changes
  (e.g. the container when the Panda takes it).
- Port colours follow `open_when`: bluish-green sphere + arrow = open, vermilion sphere + cross = closed. A thin grey
  line goes to the port's owner member; the label adds `holds <item>` when the state's `holds` (or an item's `at:`)
  puts an item there.
- Editing a module YAML while the preview runs reloads the markers and the panel (the meshes keep their places until
  you restart).
- `--snapshot out.png` saves the same picture, panel included (`--no-panel` without it, `--monitor` adds the state monitor).

## Parts that leave their home (the bowl)

A part with a `home:` and a `component:` of its own (the bowl, read from `mum8_chute_v2.usda`) is drawn as a body of
its own, cut out of its member's mesh. The `mixer.bowl at` row reports a pose to `module_rules.place_part()`: `home`
and `+5 mm` stay within `home_tolerance` (1 cm / 5 deg, open), so the bowl stays a part of the mixer; `pouring`
(held by the Panda above the container, `carried_by: panda`) turns it into an item at once: its state moves from the
mixer to `items` (with `part_of`) and the home marker says it is empty. Back to `home` makes it a part again.
The `container` row (in zone / taken by Panda) stands for handing the container to another module: only an item in
`pickup_zone` can be transported; the zone takes one item at a time (`capacity: 1`).
Taking the bowl out of its home or putting it back needs `home_access_when` (`mixer_top: open`: the closed head
covers the bowl); with `mixer_top` closed the move is refused and logged.

## Mock arm (mixer station only)

The row of the part with a `hinge:` entry in the module YAML (`mixer.mixer_top`) turns a mock arm: the mixer mesh is cut
into base + swinging piece, which turns on a real hinge joint to the YAML's angle for each state. Which part swings and
its angles come from the YAML; only the cut (per component, `MOCK_ARM` in `preview_module.py`) lives in the code. The cut
and the hinge axis are **guesses** (from the collision boxes in `training/.../kitchen_pour/layout.py`), not measured.
It only shows the idea "mixer_top open -> chute closed"; a real version needs the features (lever, knob) and the operable
parts designed in the module YAML first. `--no-mock-arm` shows the mixer as one mesh.

## Component lookup

`module_rules.COMPONENTS` maps the YAML's `component:` names to mesh files, because they cannot be resolved by rule yet:
`wooden_board_v1_nov26.stl` does not follow the `<part>_v<N>` naming, and the mixer STL's origin sits 0.233 m above
its bottom. Add a line there for every new component a module uses.

## Note: MuJoCo Studio

MuJoCo 4.x ships a second viewer, MuJoCo Studio (`mujoco.studio`). Its Python `plugin.ViewerPlugin` can add Dear ImGui
panels and 3D overlays (`viewer.extra_geoms`), with no extra packages. Tested 2026-12-03 on Ubuntu 24.04 (Wayland): no window
with the default settings, and through XWayland the process was force-killed after about 35 s. Not used: this preview
should stay light and run on everyone's laptop (only `mujoco` + `pyyaml`).
