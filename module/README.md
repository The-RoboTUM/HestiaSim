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
    └── module_lib.py               loads and checks the YAML, makes the markers (used by both)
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
- Frame `<frame name>`: <origin and axes, e.g. centre of the board's top face; +x along ..., z up>
- Boundary: <what the module's area is, with size>
- Components: <folder + version of each member, from components/>; items passing through: <...>
- Ports: <name (direction: what it accepts)>
- Placed in: <scene(s) that use it>
```

Below these lines, write what the module assumes or decided (members, states, ports, what is left out).

## Conventions (this folder)

- Units: metres and degrees, Z-up.
- `pose: [x, y, z, yaw]` in the module frame: position of the object's origin (the origin given in its
  component README) and its rotation about z in degrees. `z = 0` means it stands on the frame's surface.
- Geometry is referenced from `components/` (`component:` field with folder and version), never copied.
- Numbers measured from files say where they come from in a comment; anything not measured is marked `# open`.
- YAML booleans: a YAML 1.1 loader (PyYAML's default `yaml.safe_load`) turns `on`, `off`, `yes`, `no` into
  true / false, the **key** `on:` included (`on: board` loads as `True: board`). Read these files with a YAML 1.2
  loader (only `true` / `false` are booleans), e.g. ruamel.yaml or a PyYAML SafeLoader without the 1.1 bool words.
  State values are quoted (`power: "off"`) so they also survive a 1.1 loader; the key `on:` is left as the
  ontology writes it.
