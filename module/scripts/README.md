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
| `check_modules.py` | loads every module and lists the problems `module_lib.check()` finds; exit code 1 if any |
| `module_lib.py` | loads the YAML (YAML 1.2 booleans, so the key `on:` stays `on`), checks it, turns it into plain markers; no MuJoCo, so an Isaac Lab preview could use it too |

## Run

The kitchen overview (all modules at their places in the U layout) is `scenes/u_table_layout/preview_kitchen.py`;
it uses `module_lib.py`, `module_viewer_mujoco.py` and `preview_module.module_parts()` from here.

```bash
cd module/scripts
uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station
uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station --set mixer.arm=open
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
| Members | one row per state the module YAML lists, one button per value (e.g. `mixer.power`: off, on) |
| Ports | open / closed (from `open_when`), owner, what it holds now, what it accepts, what it needs |
| Items | contents and where each item is |
| Module | boundary, task space, homes, features, keep_out (shows what is still empty) |
| Buttons (top) | Reload (YAML), Camera (start view), Reset (start state) |
| Plan | the plan steps, ticked when the state matches |
| Other fields in the module file | every field of the module file (description) the viewer does not draw or list yet (`path  value`), so a new field is visible at once; state values are all in the state monitor |

The preview does not check the files; `check_modules.py` does that.

**When the YAML structure changes:** the format knowledge is in `module_lib.py` only (`markers()`, the `*_rows()`
functions, `USED`, `switchable_states()`); `preview_module.py` just shows the rows. A missing or renamed field shows as
`-` and a half-edited file keeps the last good version (with a warning in the terminal) instead of closing the window.
New module-file fields appear under **Other fields** until `module_lib.py` learns to draw them; then add their path to `USED`.

**Shift+Tab** opens the **state monitor** on the right (hidden by default): every value of the live state, grouped
into Members, Ports and Items (`*` and blue = differs from the state file), and the latest events (state changes, ports opening / closing, reloads, resets).
It shows the stored state as it is; e.g. `ports.chute.open` stays `yes` from the file even when the chute is closed by
`open_when` (the open value is derived, see `check_modules.py`).

- Mouse: left drag = rotate, right drag = move, scroll = zoom (Shift: horizontal). Backspace = start state, Esc = close.
- Start view: isometric (azimuth 225 deg, elevation -35.26 deg): +x and +y both point towards you. In the U layout
  (station +x = south, +y = east) that is from the station's south-east corner, looking north-west. Camera button = back to it.
- **Boundary** (viewer convention, decided 2026-12-03; the ontology has no boundary field): the footprint of the
  module's `surface` member (its `pose` + `size`), drawn as a dark-grey outline with a faint fill and the module name.
  Members belong inside it; items are not bounded (they move between modules). The task-space outline is only drawn
  where it differs from the boundary.
- **Members** (fixed, part of the module): a blue outline box around each member's mesh at its YAML pose (the surface
  member is the boundary instead). The mock arm's box stays at the description pose (arm closed).
- **Items** are not bounded: the label says where an item is now (`container [item] on board`) and a thin
  line goes to its holder. Colour by holder: orange = on a member (`on:`), green = at a port (`at:`), purple = carried
  (`carried_by:`, MoveIt's colour for attached objects).
- Port colours follow `open_when`: bluish-green sphere + arrow = open, vermilion sphere + cross = closed. A thin grey
  line goes to the port's owner member; the label adds `holds <item>` when the state's `holds` (or an item's `at:`)
  puts an item there.
- Editing a module YAML while the preview runs reloads the markers and the panel (the meshes keep their places until
  you restart).
- `--snapshot out.png` saves the same picture, panel included (`--no-panel` without it, `--monitor` adds the state monitor).

## Mock arm (mixer station only)

The `mixer.arm` row turns a mock arm: the mixer mesh is cut into base + arm and the arm turns on a real hinge joint. The cut
and the hinge axis are **guesses** (from the collision boxes in `training/.../kitchen_pour/layout.py`), not measured.
It only shows the idea "arm open -> chute closed"; a real version needs the features (lever, knob) and the operable
parts designed in the module YAML first. `--no-mock-arm` shows the mixer as one mesh.

## Component lookup

`module_lib.COMPONENTS` maps the YAML's `component:` names to mesh files, because they cannot be resolved by rule yet:
`wooden_board_v1_nov26.stl` does not follow the `<part>_v<N>` naming, and the mixer STL's origin sits 0.233 m above
its bottom. Add a line there for every new component a module uses.

## Note: MuJoCo Studio

MuJoCo 4.x ships a second viewer, MuJoCo Studio (`mujoco.studio`). Its Python `plugin.ViewerPlugin` can add Dear ImGui
panels and 3D overlays (`viewer.extra_geoms`), with no extra packages. Tested 2026-12-03 on Ubuntu 24.04 (Wayland): no window
with the default settings, and through XWayland the process was force-killed after about 35 s. Not used: this preview
should stay light and run on everyone's laptop (only `mujoco` + `pyyaml`).
