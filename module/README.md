# Modules

> **Status: first draft (2026-12-03).** The mixer station is the first module written this way. If the format
> works, it becomes the example for the next modules (e.g. the airfryer). Its status is in
> `mixer_station/README.md`. Changes are tracked in git history (no `_v<N>` file versions here, unlike
> `components/`).
>
> Work happens on the branch `modules/mixer-station`; commit to it directly. Run `git pull --rebase` before
> you start and before you push. With a sparse checkout, add this folder first: `git sparse-checkout add module`.

Hestia modules written down as the Hestia ontology describes them: a **module** is a bounded place with one
job (a mixer station, a storage cupboard) with its own frame. Reference: `ontology_v0.9.pdf` (draft v0.9,
2026-11-14, reading copy; steps 1 to 5 and R2 to R4 are the parts used here).

- **Component** (`components/`): one real object (mixer, board).
- **Module** (`module/`): which components belong to one place and what they can do there: members, parts,
  states, homes, ports, all in the module's own frame. Says nothing about where the module stands in the kitchen.
- **Scene** (`scenes/`): where each module (and everything else) stands in the kitchen.

See also: the repo overview and "Which viewer for what" in `../README.md`; the viewer and checker in
`scripts/README.md`; where the modules stand in the kitchen in `../scenes/u_table_layout/scene.yaml` (kitchen
preview: `../scenes/u_table_layout/README.md`).

## Layout

```
module/
├── ontology_v0.9.pdf     the ontology (reading copy; R10: it will move to an ontology repo of its own)
├── mixer_station/        mum8 mixer on the wooden board (first draft)
│   ├── README.md                   who made it, status, frame, components, ports
│   ├── mixer_station.module.yaml   description: what the place is
│   ├── mixer_station.state.yaml    state: what is true now
│   └── mixer_station.plan.yaml     plan: states that should become true, in order
└── scripts/              tools for every module (first draft, see scripts/README.md)
    ├── preview_module.py           MuJoCo preview of one module, alone in its own frame (Tab = controls)
    ├── module_viewer_mujoco.py     its window: 3D view + the Tab panel
    ├── check_modules.py            lists the problems in every module's files
    ├── module_rules.py             the format and its rules: loads and checks the YAML, frames, place_part (no drawing)
    └── module_view.py              viewer side: markers, colours, panel rows (uses module_rules)
```

Preview a module (only this repo needed):

```bash
cd module/scripts
uv run --no-project --with mujoco --with pyyaml python preview_module.py mixer_station
```

## Files per module

| File | Says | Changes |
|---|---|---|
| `README.md` | who made it, status, frame, boundary, components, ports (template below) | when any of these change |
| `<module>.module.yaml` (description) | frame, members with their parts and possible states, homes, task space, ports | only when the place is rebuilt |
| `<module>.state.yaml` (state) | current value of every state, where each item is, what each port holds | every time something happens |
| `<module>.plan.yaml` (plan) | planned states, in order | whenever the plan changes |

## Module README

Every module folder has a `README.md`. Start it with these lines (see `mixer_station/README.md`):

```markdown
# <Name>

<What the place is and its one job, one sentence.>

- Made by: <names>
- Status: <first draft / corrected after ... / in use>, <date>
- Ontology: <version and the steps / rules used>
- Frame `<frame name>`: <origin and axes, e.g. corner of the board's top face, so x, y >= 0; +x along ..., z up>
- Boundary: <what the module's area is, with size> (YAML `boundary:`: name, size from the frame corner, raised_by)
- Components: <folder + version of each member, from components/>; items passing through: <...>
- Ports: <name (direction: what it accepts)>
- Placed in: <scene(s) that use it>
```

Below these lines, write what the module assumes or decided (members, states, ports, what is left out).

## Conventions (this folder)

- Units: metres and degrees, Z-up.
- `pose: [x, y, z, yaw]` in the module frame: position of the object's origin (the origin given in its
  component README) and its rotation about z in degrees. `z = 0` means it stands on the frame's surface.
- Members and items use `origin: corner` (decision 2026-12-06): their own frame is at the bottom corner of their
  bounding box at min x, min y (in that frame's axes), so every point of them has x, y, z >= 0; `pose` places that
  corner. `component_yaw` (deg)
  says how the component's CAD axes are turned inside the member frame. The viewer takes the corner from the mesh.
  Used by the mixer and the container.
- A part's home is written on the part (`home: [x, y, z, yaw]`), as a pose in its member's frame (read it as
  `mixer.bowl.home`). While the part is off its home it is an item: it leaves its member's state and appears under
  `items:` with `part_of: <member>.<part>` and its pose. `module_rules.place_part()` applies this rule to a reported
  pose: within the part's `home_tolerance` it is a part, farther away an item (try it: the viewer's
  `mixer.bowl at` row). `home_access_when` lists the member states needed to take the part from its home or put it
  back (bowl: `mixer_top: open`). The
  pose is where the part's own frame sits when it is on its home (11.28 meeting). Exception to the corner rule: the
  round bowl's frame is the centre of its bottom (2026-12-06).
- A port with `frame: <member>` has its pose in that member's frame and moves with it (chute: `frame: mixer`);
  without `frame:` its pose is in the module frame.
- A part's `enter_when: {value: {state: needed}}` lists what must hold for the part to take that value. A part's
  `driven_by: {feature: {feature value: part value}}` couples it to a feature, both ways (`mixer_top` follows the
  `lever`: up = open, down = closed). A feature with `kind: knob` has its `states` in
  ring order and turns one step at a time; `momentary` values hold only while held (they spring back).
- A port with `size: [x, y]` is a zone (area): its `pose` is the zone's corner. `capacity` = how many items it may
  hold at once. `pickup_zone` (owner: the module) is the module's door: an item is handed to the module or taken
  away to another module only there, one at a time. Inside the module items can stand anywhere; whether something
  is a part or an item depends only on its home, not on the zone.
- `boundary:` is the module's area, not a member: `name` (the surface things stand `on:`, e.g. `counter_top`),
  `size` [x, y] from the frame origin at its corner, `raised_by` (how far the frame is above the table), and
  `shown_as` (a component the viewers draw under the area, display only).
- Geometry is referenced from `components/` (`component:` field with folder and version), never copied.
- Numbers measured from files say where they come from in a comment; anything not measured is marked `# open`.
- YAML booleans: a YAML 1.1 loader (PyYAML's default `yaml.safe_load`) turns `on`, `off`, `yes`, `no` into
  true / false, the **key** `on:` included (`on: board` loads as `True: board`). Read these files with a YAML 1.2
  loader (only `true` / `false` are booleans), e.g. ruamel.yaml or a PyYAML SafeLoader without the 1.1 bool words.
  State values are quoted (`knob: "O"`, `mixer_top: closed`) so they also survive a 1.1 loader; the key `on:` is left as the
  ontology writes it.
