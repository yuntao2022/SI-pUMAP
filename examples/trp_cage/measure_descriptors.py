#!/usr/bin/env python3
"""Measure Trp-cage structural descriptors in trajectory order."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "trpcage_hist_mpl")
)
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SPECS = [
    ("phi_2_deg", "01_Ala2_phi", r"Ala2 $\varphi$ (degrees)"),
    ("psi_11_deg", "02_Gly11_psi", r"Gly11 $\psi$ (degrees)"),
    ("psi_12_deg", "03_Pro12_psi", r"Pro12 $\psi$ (degrees)"),
    ("psi_14_deg", "04_Ser14_psi", r"Ser14 $\psi$ (degrees)"),
    ("psi_19_deg", "05_Pro19_psi", r"Pro19 $\psi$ (degrees)"),
    (
        "Asp9_Arg16_salt_A",
        "06_Asp9_Arg16_distance",
        r"Asp9 $\cdots$ Arg16 distance ($\mathrm{\AA}$)",
    ),
    (
        "Rg_CA_A",
        "07_CA_radius_of_gyration",
        r"C$_\alpha$ radius of gyration ($\mathrm{\AA}$)",
    ),
]
ANGLES = [(2, "phi"), (11, "psi"), (12, "psi"), (14, "psi"), (19, "psi")]
CACHE = "descriptor_values_all_frames.npz"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(root, output, chunk_size):
    import mdtraj as md

    feature_path = root / "data/features/trpcage_dihedrals_sincos_ALL105.npy"
    order_path = feature_path.parent / "trpcage_dihedrals_sincos_feature_order.txt"
    topology_path = root / "trp_cage.pdb"
    x = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    check(x.shape == (1044000, 72), "Unexpected processed-data dimensions")
    n = len(x)
    names = [line.split()[1] for line in order_path.read_text().splitlines()]
    expected = [
        f"res{r}_{kind}_{trig}"
        for trig in ["sin", "cos"]
        for r in range(1, 19)
        for kind in ["phi", "psi"]
    ]
    check(names == expected, "Unexpected feature order")
    ref = md.load(str(topology_path))[0]
    top = ref.topology
    check(
        "".join(r.code for r in top.residues) == "DAYAQWLADGGPSSGRPPPS",
        "Unexpected topology sequence",
    )
    check(
        [r.resSeq for r in top.residues] == list(range(1, 21)),
        "Unexpected residue numbering",
    )
    atoms = {(a.residue.resSeq, a.name): a.index for a in top.atoms}

    def atom(r, name):
        return atoms[r, name]

    salt_pairs = np.array(
        [
            (atom(9, o), atom(16, nit))
            for o in ["OD1", "OD2"]
            for nit in ["NE", "NH1", "NH2"]
        ]
    )
    peptide_pairs = np.array([(atom(r, "C"), atom(r + 1, "N")) for r in range(1, 20)])
    ca = np.array([atom(r, "CA") for r in range(1, 21)])
    protein = {a for a in top.atoms if a.residue.is_protein}
    check(
        len(protein) == ref.n_atoms and top.n_chains == 1,
        "Expected one protein-only chain",
    )
    dihedral_atoms, mapping, values = [], [], {}
    for residue, kind in ANGLES:
        # Feature names use zero-based topology indices: res1 = PDB Ala2.
        si = names.index(f"res{residue-1}_{kind}_sin")
        co = names.index(f"res{residue-1}_{kind}_cos")
        check(
            np.allclose(x[:, si] ** 2 + x[:, co] ** 2, 1, atol=2e-6),
            "Invalid sine/cosine features",
        )
        key = f"{kind}_{residue}_deg"
        values[key] = np.rad2deg(
            np.arctan2(x[:, si].astype(float), x[:, co].astype(float))
        )
        if kind == "phi":
            dihedral_atoms.append(
                [
                    atom(residue - 1, "C"),
                    atom(residue, "N"),
                    atom(residue, "CA"),
                    atom(residue, "C"),
                ]
            )
        else:
            dihedral_atoms.append(
                [
                    atom(residue, "N"),
                    atom(residue, "CA"),
                    atom(residue, "C"),
                    atom(residue + 1, "N"),
                ]
            )
        mapping.append(
            dict(
                descriptor=key,
                pdb_residue=residue,
                topology_index=residue - 1,
                sin_column=si,
                cos_column=co,
            )
        )
    values["Asp9_Arg16_salt_A"] = np.empty(n, dtype=float)
    values["Rg_CA_A"] = np.empty(n, dtype=float)
    values["H1_DSSP_alpha"] = np.empty(n, dtype=float)
    values["Ala2_DSSP_H"] = np.empty(n, dtype=np.uint8)
    errors = np.zeros(5)
    max_cn, offset, manifest = 0.0, 0, []
    files = sorted(
        (root / "data/trajectories").glob("2JOF-0-protein-*.dcd"),
        key=lambda p: int(p.stem.rsplit("-", 1)[1]),
    )
    check(len(files) == 105, "Expected 105 input trajectories")
    for number, path in enumerate(files, 1):
        run = int(path.stem.rsplit("-", 1)[1])
        single = np.load(
            feature_path.parent
            / f"trpcage_dihedrals_sincos_2JOF-0-protein-{run:03d}.npy",
            mmap_mode="r",
        )
        check(single.shape[1] == 72, "Unexpected per-file feature dimensions")
        with md.formats.DCDTrajectoryFile(str(path)) as handle:
            expected_frames = len(handle)
        check(
            len(single) == expected_frames,
            f"DCD/processed-data length mismatch: {path.name}",
        )
        check(
            np.array_equal(single, x[offset : offset + len(single)]),
            f"Merged/per-file feature mismatch: {path.name}",
        )
        start = offset
        for traj in md.iterload(str(path), top=top, chunk=chunk_size, stride=1):
            box = traj.unitcell_vectors
            if box is not None:
                check(
                    np.isfinite(box).all() and (np.linalg.det(box) > 0).all(),
                    "Invalid periodic box",
                )
                traj = traj.image_molecules(
                    inplace=False, anchor_molecules=[protein], make_whole=True
                )
            check(np.isfinite(traj.xyz).all(), "Nonfinite coordinates")
            bond_max = float(
                10 * md.compute_distances(traj, peptide_pairs, periodic=False).max()
            )
            max_cn = max(max_cn, bond_max)
            check(
                bond_max < 1.8,
                f"Broken peptide geometry in {path.name}: {bond_max} Angstrom",
            )
            end = offset + len(traj)
            values["Asp9_Arg16_salt_A"][offset:end] = 10 * md.compute_distances(
                traj, salt_pairs, periodic=False
            ).min(axis=1)
            xyz = traj.xyz[:, ca, :].astype(float)
            values["Rg_CA_A"][offset:end] = 10 * np.sqrt(
                ((xyz - xyz.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1)
            )
            dssp = md.compute_dssp(traj, simplified=False)
            check(not np.any(dssp == "NA"), "Missing DSSP assignments")
            values["H1_DSSP_alpha"][offset:end] = (dssp[:, 1:8] == "H").mean(axis=1)
            values["Ala2_DSSP_H"][offset:end] = dssp[:, 1] == "H"
            # Validate all five recovered angles against every DCD frame.
            measured = np.rad2deg(
                md.compute_dihedrals(
                    traj, np.array(dihedral_atoms), periodic=False
                ).astype(float)
            )
            for i, item in enumerate(mapping):
                diff = (
                    values[item["descriptor"]][offset:end] - measured[:, i] + 180
                ) % 360 - 180
                errors[i] = max(errors[i], float(np.abs(diff).max()))
            offset = end
        check(
            offset - start == expected_frames,
            f"Trajectory iteration mismatch: {path.name}",
        )
        manifest.append(
            dict(
                run_id=run,
                dcd_file=path.name,
                global_start=start,
                global_stop_exclusive=offset,
                n_frames=offset - start,
                size_bytes=path.stat().st_size,
            )
        )
        if number % 10 == 0 or number == len(files):
            print(
                f"Computed all-frame geometry and DSSP: {number}/{len(files)} files, {offset:,}/{n:,} frames",
                flush=True,
            )
    check(offset == n, "Total frame count mismatch")
    check((errors < 0.005).all(), f"Processed/DCD angle mismatch: {errors}")
    check(
        all(len(v) == n and np.isfinite(v).all() for v in values.values()),
        "Invalid descriptor array",
    )
    np.savez_compressed(output / CACHE, **values)
    pd.DataFrame(manifest).to_csv(output / "trajectory_manifest.csv", index=False)
    provenance = dict(
        n_frames=n,
        n_trajectories=len(files),
        frame_stride=1,
        cluster_labels_used=False,
        sequence="DAYAQWLADGGPSSGRPPPS",
        feature_mapping=mapping,
        angle_validation_max_circular_error_deg={
            m["descriptor"]: float(e) for m, e in zip(mapping, errors)
        },
        validation="Every processed torsion value checked against its corresponding raw DCD frame.",
        max_peptide_CN_A=max_cn,
        periodic_handling="Make the protein whole before computing nonperiodic intramolecular descriptors.",
        geometry="Computed from every frame of all 105 DCD files; no subsampling or cached subset values.",
        normalization="Pooled density = count / (1044000 * bin_width); every frame has equal weight.",
        angle_bin_width_deg=10,
        distance_bin_width_A=0.25,
        sources=[
            dict(path=str(p.relative_to(root)), sha256=sha256(p))
            for p in [feature_path, order_path, topology_path]
        ],
        descriptor_cache_sha256=sha256(output / CACHE),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            matplotlib=matplotlib.__version__,
            mdtraj=md.__version__,
        ),
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure the saved Trp-cage structural descriptors."
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    args = parser.parse_args()
    acquire(HERE, HERE / "data", args.chunk_size)
