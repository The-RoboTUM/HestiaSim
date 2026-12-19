# U kitchen for Isaac Sim / Isaac Lab

![The exported kitchen in Isaac Sim 6.2 with the state panel (2026-12-13)](isaac_scene_view.png)

`export_usd.py` writes the U kitchen as USD, from the same files as the MuJoCo preview (`../preview_kitchen.py`):
`../scene.yaml`, the module files (through `module/scripts/module_rules.py`), `../u_layout.py` and `components/`.
The MuJoCo code is not changed or imported; the Isaac side has its own small copy of the placement code
(`place`, `module_frame`), so keep both in step when the placement rules change.

- Status: **step 2, geometry + ontology data + a state panel** (2026-12-13). No physics, no colliders yet.
- Checked: the exported meshes stand exactly where the MuJoCo preview has them (tables, adapter plate, board, mixer,
  bowl, container: 0.000 mm), opened with USD 0.25.11 (Isaac Sim 6.2's version).
- Opened in the Isaac Sim 6.2 GUI (step 1 geometry, 2026-12-13). Not checked yet: whether the Property panel shows
  the `hestia:*` attributes.

## Run

```bash
cd <HestiaSim>
# lab PC (the Isaac Lab environment already has pxr):
training/hestia_beans_pour/.venv/bin/python scenes/u_table_layout/isaac/export_usd.py
# any other machine (no GPU needed):
uv run --no-project --with usd-core --with numpy --with pyyaml python scenes/u_table_layout/isaac/export_usd.py
```

It prints every object's world pose (compare with the MuJoCo preview). Run it again after changing a YAML file.
`--no-robot` leaves the Panda out.

## Isaac environment

For now there is one Isaac install in the repo: the training package's environment
(`training/hestia_beans_pour/.venv`, from its `uv.lock`: Isaac Sim 6.2.0, Isaac Lab 47.0.0, Isaac Lab checkout in
`HestiaSim/IsaacLab`). To view the export, start Isaac Sim from there and open `usd/scene_view.usda`:

    training/hestia_beans_pour/.venv/bin/isaacsim

The exporter itself does not need it (see Run).

Planned, not decided yet: one shared Isaac environment for the whole repo (a uv workspace at the HestiaSim root:
one `pyproject.toml` with the Isaac versions, one `uv.lock`, one `.venv`; training packages and the scene tools as
members), so viewing a scene does not need `training/` and every task uses the same Isaac version. It changes the
training package's setup, so it will be agreed with its owner and tested on a branch of its own first.

## Output (`usd/`, git-ignored)

| File | What |
|---|---|
| `scene_view.usda` | **open this one in Isaac Sim**: everything at its world pose, a light, a floor, the Panda |
| `kitchen_static.usda` | the three tables + the Panda adapter plate (world frame) |
| `<module>.usda` | one per module of `scene.yaml`, in the module's own frame: members, parts with a body of their own (the bowl), items, the board under the area |
| `meshes/*.usda` | one mesh per component, mm converted to m, named by content |

Text USD (`.usda`), metres, Z up, 1 kg per unit.

## Robot

Isaac uses **NVIDIA's Panda USD** (Isaac Lab's asset, variants Physics = physx, Colliders = convex_hulls), referenced
from Isaac's asset server at `u_layout.robot_pose()`. Isaac Sim needs internet the first time. Never export or convert
the MuJoCo Menagerie Panda to USD (`components/franka_panda/README.md`). In step 1 it stands in the USD's own
default pose.

## Ontology data (step 2)

The module files are copied onto the prims as they are, not interpreted, so a new YAML field shows up without
changing the exporter:

- every YAML field -> a custom attribute `hestia:<key>` (nested keys joined with `:`, e.g.
  `hestia:open_when:mixer_top = "closed"`); the current state from `<module>.state.yaml` -> `hestia:state:<key>`
- `hestia:category` = what the prim is for: module, boundary, member, part, item, port, feature, home (the YAML's
  own `kind`, e.g. `knob`, stays `hestia:kind`); `hestia:yaml` = where in the YAML it came from
- links as relationships `hestia:<x>_prim`: port -> owner, feature -> member, part -> member and -> its home,
  home -> part, item -> the port it is `at` (or the member it is `on`), port -> the item it holds
- markers (visible, no physics): ports and features as small spheres, a zone with a `size` as a flat translucent
  box, homes as a small cross; under `<module>/ports`, `features`, `homes`
- guides (thin lines, no physics): the boundary outline under `<module>/guides`, a bounding box `bbox` under each
  member, part body and item; every guide and marker has `hestia:guide` = boundary | box | marker, which the state
  panel's View tab shows / hides
- the module prim: top-level fields, the plan as text (`hestia:plan`), and in customData `hestia_sources` the
  hashes of the YAML files it was made from

The YAML stays the source: a Kitchen OS or an Isaac Lab task should read the ontology from the YAML through
`module/scripts/module_rules.py`, not from the USD (Isaac Lab copies the scene per environment, and its Kit-less
mode has no USD stage). The copy in USD is for looking at it in Isaac.

## State panel (`state_panel.py`)

A window **"Hestia states"** inside Isaac Sim, docked as a tab next to Stage, with four tabs of its own (like the MuJoCo
viewer's Tab and Shift+Tab panels):

- **States**: per member the states the module file lists as buttons (`mixer_top` closed / open, `lever` down / up,
  the knob with `<` `>` one step at a time), the ports (OPEN / CLOSED; the marker turns green / orange), the items, the
  plan and Reset (back to `state.yaml`). Click a name (mixer_top, knob, chute, container, ...) to select it in Isaac
  and frame it in the viewport.
- **Monitor**: every live state value (`*` = differs from the state file); item fields that only describe the item
  (class, component, origin) are folded into one grey line.
- **Events**: what changed, newest first (e.g. `mixer.lever: down -> up`, `mixer.mixer_top: closed -> open (moves
  with lever)`, refused clicks with the reason).
- **View**: show / hide the helper drawings, as the MuJoCo viewer's View section: the module's area (boundary
  outline), member / item boxes (the component's bounding box; the mixer's in its closed pose), the markers (ports,
  features, homes). For the module frame, select the module prim: Isaac's own gizmo shows its axes.

The rules are `module/scripts/module_rules.py`, the same as in the MuJoCo viewer (lever up opens mixer_top and back,
port open when its `open_when` holds). A port's open / closed is computed from that rule, not stored.

1. Export, then open `usd/scene_view.usda` in Isaac Sim.
2. **Window > Script Editor**, then in the Script Editor **File > Open** `state_panel.py` and **Run** (Ctrl+Enter).

A click changes what you see only: the edits go to Isaac's session layer (never saved), so `scene_view.usda` and the
YAML stay as they are. Running it again replaces the window.

### Commands from code (`hestia`)

`state_panel.py` also creates a `hestia` command object (in Python's `builtins`, so the Script Editor and other scripts
find it). Poses are in the module frame, `[x, y, z, yaw]` in m and deg, as in the module YAML; the rules are
`module_rules.py`'s, and every command updates the stage, the panel and the Events tab:

```python
hestia.set("mixer.lever", "up")                                   # a state (same rules as the buttons)
hestia.place("mixer.bowl", [0.29, 0.36, 0.31, 0], carried_by="panda")  # a part off its home -> an item
hestia.place("mixer.bowl", hestia.home("mixer.bowl"))             # back on its home -> a part
hestia.move("container", [0.40, 0.10, 0.25, 0], carried_by="panda")    # an item, with its new holder
hestia.move("container", start_pose, at="pickup_zone")            # a port holder needs room (capacity)
hestia.pose("container"); hestia.home("mixer.bowl"); hestia.port("pickup_zone"); hestia.reset()
```

A move the rules forbid is refused and logged (e.g. the bowl out of its home while `mixer_top` is closed: "needs
mixer_top open"). `demo_moves.py` runs a short sequence with these commands (one step every 1.5 s: refused bowl move,
lever up, bowl out and back, container taken and returned, lever down); copy it for your own sequences.

## Limits

- Mixer head (`mixer_top`): the mixer model has it baked into the body, so the exporter cuts it out of the mesh and
  turns it about a guessed hinge (`<module>/mixer/mixer_top`, op `rotateY:hinge`), the same mock cut and numbers as the
  MuJoCo viewer (`preview_module.MOCK_ARM`, copied as `MOCK_HEAD`: keep them in step). A throwaway until a mixer model
  with a separate head exists; the hinge angles are the module file's placeholders.
- Next steps: colliders and physics, the robot's joint pose, the head hinge, an Isaac Lab loader. Background: `RoboTUM/docs/deep-dive` report "Hestia scene export
  to Isaac" (not in this repo).
