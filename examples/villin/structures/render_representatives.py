"""Render conformation overlays and individual unfolded structures in PyMOL."""

import csv
import os
from pathlib import Path

from pymol import cmd

HERE = Path(__file__).resolve().parent
with (HERE.parent / "states" / "state_populations.csv").open() as stream:
    assignments = list(csv.DictReader(stream))
folded = tuple(row["state"] for row in assignments if row["fold_status"] == "Folded")
unfolded = tuple(
    row["state"] for row in assignments if row["fold_status"] == "Unfolded"
)
compact_core = tuple(
    row["state"] for row in assignments if row["criteria"].startswith("core < ")
)
extended_core = tuple(
    row["state"] for row in assignments if row["criteria"].startswith("core ≥ ")
)
groups = {
    "folded": folded,
    "unfolded": unfolded,
    "compact": compact_core,
    "extended": extended_core,
}
only_state = os.environ.get("VILLIN_RENDER_STATE")
if only_state is not None and only_state not in (*groups, *unfolded):
    raise ValueError(
        f"VILLIN_RENDER_STATE must be one of {', '.join((*groups, *unfolded))}"
    )
render_overlays = {
    name: states
    for name, states in groups.items()
    if only_state == name or (only_state is None and name in ("compact", "extended"))
}
render_individual = [state for state in unfolded if only_state == state]
states_to_load = set(render_individual)
for states in render_overlays.values():
    states_to_load.update(states)
with (HERE / "representatives_manifest.csv").open() as stream:
    representatives = [
        row for row in csv.DictReader(stream) if row["category"] in states_to_load
    ]

cmd.reinitialize()
cmd.bg_color("white")
for name, value in (
    ("orthoscopic", 1),
    ("ambient", 0.35),
    ("direct", 0.70),
    ("specular", 0.25),
    ("shininess", 15),
    ("antialias", 2),
    ("ray_shadows", 0),
    ("ray_trace_fog", 0),
    ("depth_cue", 0),
    ("ray_opaque_background", 0),
    ("cartoon_fancy_helices", 1),
    ("cartoon_flat_sheets", 1),
    ("cartoon_smooth_loops", 1),
    ("cartoon_highlight_color", "grey85"),
):
    cmd.set(name, value)

use_reference = "folded" in render_overlays or "compact" in render_overlays
if use_reference:
    cmd.load(str(HERE / "alignment_reference.pdb"), "reference")
for row in representatives:
    state, color = row["category"], row["color"]
    obj = f"state_{state}"
    cmd.load(str(HERE / row["pdb_file"]), obj)
    cmd.dss(obj)
    cmd.set_color(
        f"color_{state}", [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    )
    cmd.color(f"color_{state}", obj)

cmd.hide("everything", "all")
proteins = "polymer.protein and not reference" if use_reference else "polymer.protein"
cmd.show("cartoon", proteins)
if use_reference:
    cmd.disable("reference")
for group, states in render_overlays.items():
    for state in states_to_load:
        visibility = cmd.enable if state in states else cmd.disable
        visibility(f"state_{state}")
    overlay = " or ".join(f"state_{state}" for state in states)
    # Use the same orientation for J in the overlays and its individual render.
    orientation = "reference" if group in ("folded", "compact") else "state_J"
    cmd.orient(f"{orientation} and name CA")
    cmd.zoom(overlay, buffer=2.0)
    cmd.png(str(HERE / f"{group}_states.png"), width=1500, height=1100, dpi=400, ray=1)
for row in representatives:
    cmd.disable(f"state_{row['category']}")
for state in render_individual:
    obj = f"state_{state}"
    cmd.enable(obj)
    cmd.orient(f"{obj} and name CA")
    cmd.zoom(obj, buffer=2.0)
    filename = f"unfolded_{state}.png" if state == "H" else f"expanded_core_{state}.png"
    cmd.png(str(HERE / filename), width=1100, height=1100, dpi=400, ray=1)
    cmd.disable(obj)
