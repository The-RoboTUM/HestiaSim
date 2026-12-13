"""Demo: change the mixer station from code with the `hestia` commands, one step every PAUSE seconds.

Run inside Isaac Sim, after state_panel.py (it creates `hestia`):
  Window > Script Editor > File > Open demo_moves.py > Run (Ctrl+Enter)
Watch the viewport and the panel's Events tab. Shown only: nothing is saved; Reset in the panel (or hestia.reset())
puts everything back. Copy this file to write your own sequences: poses are in the module frame, [x, y, z, yaw] in m
and deg, as in the module YAML.
"""

import asyncio
import builtins

PAUSE = 1.5  # seconds between steps


async def demo(hestia):
    home = hestia.home("mixer.bowl")
    lifted = [home[0], home[1], home[2] + 0.25, home[3]]  # 25 cm above its home
    start = hestia.pose("container")
    raised = [start[0] + 0.05, start[1] + 0.10, start[2] + 0.25, start[3]]

    steps = [
        ("try: bowl out while the head is closed (refused on purpose)",
         lambda: hestia.place("mixer.bowl", lifted, carried_by="panda")),
        ("lever up: the head opens", lambda: hestia.set("mixer.lever", "up")),
        ("bowl lifted out: now an item, carried by the Panda",
         lambda: hestia.place("mixer.bowl", lifted, carried_by="panda")),
        ("bowl back on its home: a part again", lambda: hestia.place("mixer.bowl", home)),
        ("container taken by the Panda", lambda: hestia.move("container", raised, carried_by="panda")),
        ("container back at the pickup zone", lambda: hestia.move("container", start, at="pickup_zone")),
        ("lever down: the head closes", lambda: hestia.set("mixer.lever", "down")),
    ]
    for i, (what, step) in enumerate(steps, start=1):
        print(f"[demo] {i}/{len(steps)} {what}")
        print(f"[demo]   -> {step()}")
        await asyncio.sleep(PAUSE)  # never time.sleep() in Isaac: it would freeze the window
    print("[demo] done (Reset in the panel puts everything back)")


hestia = getattr(builtins, "hestia", None)
if hestia is None:
    print("[demo] run state_panel.py first (it creates `hestia`)")
else:
    asyncio.ensure_future(demo(hestia))
