#!/usr/bin/env python3
"""Measure villin backbone and structural descriptors in trajectory order."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import mdtraj as md

HERE = Path(__file__).resolve().parent
ROOT = HERE
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
COLUMNS = [
    "phi_2_deg",
    "psi_2_deg",
    "phi_3_deg",
    "phi_33_deg",
    "psi_33_deg",
    "H1_DSSP_alpha",
    "H2_DSSP_alpha",
    "H3_DSSP_alpha",
    "Q_residue_binary",
    "Phe_triad_all_contacts",
    "Asp3_Arg14_distance_A",
    "N4_O1_distance_A",
    "Rg_CA_A",
]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def topology():
    raw = md.load(str(ROOT / "hp35.pdb"))
    atoms = list(raw.top.atoms)
    top = md.Topology()
    chain = top.add_chain()
    perm = []
    for i, num in enumerate(sorted({a.residue.resSeq for a in atoms}), 1):
        group = [a for a in atoms if a.residue.resSeq == num]
        res = top.add_residue(group[0].residue.name, chain, resSeq=num)
        assert len({a.name for a in group}) == len(group)
        for a in group:
            top.add_atom(a.name, a.element, res)
            perm.append(a.index)
    assert top.n_residues == 35
    ix = {(a.residue.index + 1, a.name): a.index for a in top.atoms}
    return raw, top, np.array(perm), ix


def prepare(raw, top, perm, ix):
    xyz = raw.xyz[:, perm].copy()
    box = raw.unitcell_vectors
    if box is not None:
        inv = np.linalg.inv(box)

        def image(d):
            frac = np.einsum("fai,fij->faj", d, inv)
            return d - np.einsum("fai,fij->faj", np.rint(frac), box)

        for i in range(1, 36):
            ids = np.array([a.index for a in top.residue(i - 1).atoms])
            c = ix[i, "CA"]
            anchor = xyz[:, c : c + 1].copy()
            xyz[:, ids] = anchor + image(xyz[:, ids] - anchor)
            if i > 1:
                n, c = ix[i, "N"], ix[i - 1, "C"]
                delta = xyz[:, n : n + 1] - xyz[:, c : c + 1]
                xyz[:, ids] += image(delta) - delta
    return md.Trajectory(xyz, top)


def measure_all():
    rawtop, top, perm, ix = topology()
    paths = sorted((ROOT / "data/trajectories").glob("*.dcd"))
    rec = []
    offset = 0
    for path in paths:
        with md.formats.DCDTrajectoryFile(str(path)) as f:
            n = len(f)
        proc = ROOT / "data/features" / ("hp35_dihedrals_sincos_" + path.stem + ".npy")
        assert np.load(proc, mmap_mode="r").shape == (n, 124)
        rec.append(
            dict(
                run_id=int(path.stem.rsplit("-", 1)[1]),
                file=path.name,
                n_frames=n,
                global_start=offset,
            )
        )
        offset += n
    x = np.load(ROOT / "data/features/hp35_dihedrals_sincos_ALL153.npy", mmap_mode="r")
    assert x.shape == (offset, 124)
    pd.DataFrame(rec).to_csv(DATA / "frame_manifest.csv", index=False)
    dump(DATA / "descriptor_columns.json", COLUMNS)
    target = DATA / "descriptors_all_frames.npy"
    if target.exists():
        out = np.load(target, mmap_mode="r")
        assert out.shape == (offset, len(COLUMNS))
        assert np.isfinite(out).all()
        return out
    out = np.lib.format.open_memmap(
        target, mode="w+", dtype="float32", shape=(offset, len(COLUMNS))
    )
    contacts = pd.read_csv(ROOT / "data/reference_residue_contacts.csv").to_numpy() - 1
    assert contacts.shape == (53, 2)
    angle_ids = []
    for name in COLUMNS[:5]:
        typ, res, _ = name.split("_")
        i = int(res)
        angle_ids.append(
            [ix[i - 1, "C"], ix[i, "N"], ix[i, "CA"], ix[i, "C"]]
            if typ == "phi"
            else [ix[i, "N"], ix[i, "CA"], ix[i, "C"], ix[i + 1, "N"]]
        )
    side = {
        i: [
            a.index
            for a in top.residue(i - 1).atoms
            if a.element.symbol != "H" and a.name not in {"N", "CA", "C", "O", "OXT"}
        ]
        for i in [6, 10, 17]
    }
    side_pairs = [
        np.array([(a, b) for a in side[i] for b in side[j]])
        for i, j in [(6, 10), (6, 17), (10, 17)]
    ]
    salt = np.array(
        [(ix[3, a], ix[14, b]) for a in ["OD1", "OD2"] for b in ["NE", "NH1", "NH2"]]
    )
    peptide = np.array([(ix[i, "C"], ix[i + 1, "N"]) for i in range(1, 35)])
    ca = np.array([ix[i, "CA"] for i in range(1, 36)])
    max_peptide = 0.0
    start = time.monotonic()
    for k, (path, entry) in enumerate(zip(paths, rec)):
        local = 0
        for raw in md.iterload(str(path), top=rawtop.top, chunk=2000):
            t = prepare(raw, top, perm, ix)
            vals = np.empty((len(t), len(COLUMNS)), dtype="float32")
            vals[:, :5] = np.rad2deg(
                md.compute_dihedrals(t, np.array(angle_ids), periodic=False)
            )
            dssp = md.compute_dssp(t, simplified=False)
            assert dssp.shape == (len(t), 35) and not np.any(dssp == "NA")
            for j, (a, b) in enumerate([(3, 10), (14, 18), (23, 32)]):
                vals[:, 5 + j] = (dssp[:, a - 1 : b] == "H").mean(axis=1)
            distances, _ = md.compute_contacts(
                t, contacts=contacts, scheme="closest-heavy", periodic=False
            )
            vals[:, 8] = (distances <= 0.45).mean(axis=1)
            vals[:, 9] = np.all(
                np.stack(
                    [
                        md.compute_distances(t, p, periodic=False).min(axis=1) <= 0.45
                        for p in side_pairs
                    ]
                ),
                axis=0,
            )
            vals[:, 10] = 10 * md.compute_distances(t, salt, periodic=False).min(axis=1)
            vals[:, 11] = (
                10
                * md.compute_distances(t, [[ix[4, "N"], ix[1, "O"]]], periodic=False)[
                    :, 0
                ]
            )
            xyz = t.xyz[:, ca]
            vals[:, 12] = 10 * np.sqrt(
                ((xyz - xyz.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1)
            )
            max_peptide = max(
                max_peptide,
                float(10 * md.compute_distances(t, peptide, periodic=False).max()),
            )
            assert np.isfinite(vals).all()
            g = entry["global_start"] + local
            out[g : g + len(t)] = vals
            local += len(t)
        assert local == entry["n_frames"]
        out.flush()
        if (k + 1) % 10 == 0 or k + 1 == len(paths):
            print(
                f'Measured {k+1}/{len(paths)} files; {entry["global_start"]+local:,}/{offset:,} frames; {time.monotonic()-start:.1f}s',
                flush=True,
            )
    assert max_peptide < 1.8, max_peptide
    old = pd.read_csv(
        ROOT / "data/descriptor_validation.csv.gz", usecols=["global_frame"] + COLUMNS
    )
    assert np.array_equal(old.global_frame, np.arange(0, offset, 30))
    error = {}
    for j, c in enumerate(COLUMNS):
        delta = out[old.global_frame, j] - old[c].to_numpy()
        if c.endswith("_deg"):
            delta = (delta + 180) % 360 - 180
        err = float(np.max(np.abs(delta)))
        error[c] = err
        assert err < (0.001 if c.endswith("_deg") or c.endswith("_A") else 1e-6), (
            c,
            err,
        )
    dump(
        DATA / "descriptor_validation.json",
        dict(
            n_frames=offset,
            n_saved_frames=len(old),
            max_peptide_CN_A=max_peptide,
            max_abs_error_on_all_saved_frames=error,
            seconds=time.monotonic() - start,
        ),
    )
    return out


if __name__ == "__main__":
    measure_all()
