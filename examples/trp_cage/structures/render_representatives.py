"""Render the two Trp-cage state overlays in PyMOL."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pymol import cmd

HERE = Path(__file__).resolve().parent
REP_DIR = HERE
GROUPS = {
    "folded": ("folded_states.png", "ABCD", "reference"),
    "unfolded": ("unfolded_states.png", "EFGH", "state_H"),
}


def main():
    group = os.environ.get("TRPCAGE_RENDER_GROUP")
    groups = GROUPS.values() if group is None else (GROUPS[group],)
    with (REP_DIR / "representatives_manifest.csv").open() as stream:
        representatives = {row["state"]: row for row in csv.DictReader(stream)}
    assert set(representatives) == set("ABCDEFGH")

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
        ("ray_opaque_background", 0),
        ("ray_trace_fog", 0),
        ("depth_cue", 0),
        ("cartoon_fancy_helices", 1),
        ("cartoon_flat_sheets", 1),
        ("cartoon_smooth_loops", 1),
        ("cartoon_highlight_color", "grey85"),
    ):
        cmd.set(name, value)

    cmd.load(str(HERE.parent / "trp_cage.pdb"), "reference")
    for state, row in representatives.items():
        obj = f"state_{state}"
        color = row["color"]
        channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        cmd.load(str(REP_DIR / row["pdb_file"]), obj)
        cmd.dss(obj)
        cmd.set_color(f"color_{state}", channels)
        cmd.color(f"color_{state}", obj)
        assert all(
            abs(actual - expected) < 1e-6
            for actual, expected in zip(cmd.get_color_tuple(f"color_{state}"), channels)
        )

    cmd.hide("everything", "all")
    cmd.show("cartoon", "polymer.protein and not reference")
    cmd.disable("reference")
    with TemporaryDirectory() as scratch:
        staged = Path(scratch)
        for filename, states, orientation in groups:
            for state in representatives:
                visibility = cmd.enable if state in states else cmd.disable
                visibility(f"state_{state}")
            overlay = " or ".join(f"state_{state}" for state in states)
            cmd.orient(f"{orientation} and name CA")
            cmd.zoom(overlay, buffer=2.0)
            cmd.png(
                str(staged / filename), width=2000, height=1600, dpi=400, ray=1, quiet=0
            )
        for filename, _, _ in groups:
            (HERE / filename).write_bytes((staged / filename).read_bytes())


main()
