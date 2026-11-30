"""Extract verified Trp-cage conformations close to each state's SI-pUMAP centroid."""

import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import mdtraj as md
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REP_DIR = Path(__file__).resolve().parent
ROOT = REP_DIR.parent
DATA_DIR = ROOT / "data"
STATE_DIR = ROOT / "states"
sys.path.insert(0, str(STATE_DIR))
from assign_states import (
    ANGLE_INTERVALS,
    COLORS,
    KEYS,
    STATE_D_MIN_HELIX,
    STATE_D_MIN_Q,
    STATE_LETTERS,
    assign,
    interval_text,
)

NEIGHBORS = 200


def atom_sets(topology):
    atom_map = {(a.residue.resSeq, a.name): a.index for a in topology.atoms}
    a = lambda residue, name: atom_map[(residue, name)]
    torsions = np.array(
        [
            [a(1, "C"), a(2, "N"), a(2, "CA"), a(2, "C")],
            [a(11, "N"), a(11, "CA"), a(11, "C"), a(12, "N")],
            [a(12, "N"), a(12, "CA"), a(12, "C"), a(13, "N")],
        ]
    )
    salt_pairs = np.array(
        [(a(9, o), a(16, n)) for o in ["OD1", "OD2"] for n in ["NE", "NH1", "NH2"]]
    )
    peptide_pairs = np.array([(a(r, "C"), a(r + 1, "N")) for r in range(1, 20)])
    return torsions, salt_pairs, peptide_pairs


def measurements(trajectory):
    torsions, salt_pairs, peptide_pairs = atom_sets(trajectory.topology)
    angles = np.rad2deg(
        md.compute_dihedrals(trajectory, torsions, periodic=False).astype(float)
    )
    h = np.sum(md.compute_dssp(trajectory, simplified=False)[:, 1:8] == "H", axis=1)
    distance = 10 * md.compute_distances(trajectory, salt_pairs, periodic=False).min(
        axis=1
    )
    values = {k: angles[:, i] for i, k in enumerate(KEYS[:3])}
    values["H1_DSSP_alpha"], values["Asp9_Arg16_salt_A"] = h / 7, distance
    max_cn = float(
        10 * md.compute_distances(trajectory, peptide_pairs, periodic=False).max()
    )
    if not np.isfinite(trajectory.xyz).all() or max_cn >= 1.8:
        raise ValueError("Nonfinite coordinates or a broken peptide bond")
    return values, max_cn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state", choices=STATE_LETTERS, help="Replace one existing representative."
    )
    state_to_replace = parser.parse_args().state
    manifest_path = REP_DIR / "representatives_manifest.csv"
    previous = None
    if state_to_replace:
        with manifest_path.open(newline="") as stream:
            previous = {row["state"]: row for row in csv.DictReader(stream)}
        assert set(previous) == set(STATE_LETTERS)

    xy = np.load(DATA_DIR / "embeddings/si_pumap_all_frames_2d.npy", mmap_mode="r")
    with np.load(STATE_DIR / "state_labels.npz") as data:
        labels = data["category_code_zero_based"]
    with np.load(DATA_DIR / "descriptor_values_all_frames.npz") as data:
        cached = {key: data[key] for key in KEYS}
    np.testing.assert_array_equal(assign(cached), labels)

    segments = pd.read_csv(DATA_DIR / "trajectory_manifest.csv")
    stops = segments.global_stop_exclusive.to_numpy()
    np.testing.assert_array_equal(segments.global_start, np.r_[0, stops[:-1]])
    np.testing.assert_array_equal(stops - segments.global_start, segments.n_frames)
    assert xy.shape == (len(labels), 2) and stops[-1] == len(labels) == 1_044_000

    originals = pd.read_csv(manifest_path).set_index("category")
    reference = md.load_pdb(str(ROOT / "trp_cage.pdb"))[0]
    protein = set(reference.topology.atoms)
    ca = reference.topology.select("name CA")
    sequence = "".join(residue.code for residue in reference.topology.residues)
    assert sequence == "DAYAQWLADGGPSSGRPPPS" and reference.n_atoms == 272
    records = []
    with TemporaryDirectory() as scratch:
        staged = Path(scratch)
        for code, (state, color) in enumerate(zip(STATE_LETTERS, COLORS)):
            if state_to_replace and state != state_to_replace:
                continue
            category = f"R{code + 1}"
            members = np.flatnonzero(labels == code)
            points = xy[members]
            center = points.mean(axis=0, dtype=float)
            distance = np.linalg.norm(points - center, axis=1)
            radii = cKDTree(points).query(points, k=[NEIGHBORS + 1], workers=4)[0][:, 0]
            cutoff = np.median(radii)
            dense = np.flatnonzero(radii <= cutoff)
            ranked = dense[np.argsort(distance[dense], kind="stable")]
            if state == "D":
                q = np.load(DATA_DIR / "native_contact_fraction.npy", mmap_mode="r")
                assert q.shape == labels.shape
                candidates = members[ranked]
                helical = np.rint(7 * cached["H1_DSSP_alpha"][candidates])
                ranked = ranked[
                    (q[candidates] >= STATE_D_MIN_Q) & (helical >= STATE_D_MIN_HELIX)
                ]
            original_frame = int(originals.loc[category, "original_global_frame"])
            assert labels[original_frame] == code
            original_distance = np.linalg.norm(xy[original_frame] - center)

            name = f"{category}_representative.pdb"
            pdb = staged / name
            for pick in ranked:
                index = int(members[pick])
                segment = segments.iloc[np.searchsorted(stops, index, side="right")]
                local = index - int(segment.global_start)
                dcd = DATA_DIR / "trajectories" / segment.dcd_file
                assert (
                    0 <= local < segment.n_frames
                    and dcd.stat().st_size == segment.size_bytes
                )
                frame = md.load_frame(str(dcd), local, top=reference.topology)
                if frame.unitcell_vectors is not None:
                    frame.image_molecules(
                        inplace=True, anchor_molecules=[protein], make_whole=True
                    )
                raw, _ = measurements(frame)
                assert assign(raw)[0] == code
                for key in KEYS[:3]:
                    error = (raw[key][0] - cached[key][index] + 180) % 360 - 180
                    assert abs(error) < 0.005
                np.testing.assert_allclose(
                    raw[KEYS[3]][0], cached[KEYS[3]][index], atol=1e-6, rtol=0
                )
                np.testing.assert_allclose(
                    raw[KEYS[4]][0], cached[KEYS[4]][index], atol=0.002, rtol=0
                )

                frame.superpose(reference, atom_indices=ca, ref_atom_indices=ca)
                frame.unitcell_vectors = None
                frame.save_pdb(str(pdb))
                saved = md.load_pdb(str(pdb))[0]
                assert saved.n_atoms == 272 and saved.n_residues == 20
                assert (
                    "".join(residue.code for residue in saved.topology.residues)
                    == sequence
                )
                values, max_cn = measurements(saved)
                if assign(values)[0] == code and values[KEYS[3]][0] == raw[KEYS[3]][0]:
                    break
            else:
                raise RuntimeError(
                    f"No verified central representative for state {state}"
                )

            assert distance[pick] <= original_distance
            remarks = [
                f"REMARK 900 REVERSE2 STATE {state} ({category})",
                f"REMARK 900 GLOBAL FRAME {index} (ZERO-BASED); DCD FRAME {local}",
                f"REMARK 900 SOURCE {segment.dcd_file}",
                f"REMARK 900 SI-pUMAP COORDINATES {xy[index, 0]:.9f} {xy[index, 1]:.9f}",
                "REMARK 900 SELECTION: CLOSEST TO STATE CENTROID IN DENSER HALF",
                "REMARK 900 PROTEIN MADE WHOLE; CA-ALIGNED TO trp_cage.pdb",
                f"REMARK 900 ALA2 PHI {interval_text(ANGLE_INTERVALS['phi_2_deg'], '', ',')}",
                f"REMARK 900 GLY11 PSI {interval_text(ANGLE_INTERVALS['psi_11_deg'], '', ',')}; "
                f"PRO12 PSI {interval_text(ANGLE_INTERVALS['psi_12_deg'], '', ',')}",
            ]
            if state == "D":
                remarks.append(f"REMARK 900 NATIVE CONTACT FRACTION {q[index]:.6f}")
            pdb.write_text("\n".join(remarks) + "\n" + pdb.read_text())
            records.append(
                dict(
                    category=category,
                    state=state,
                    color=color,
                    global_frame=index,
                    local_frame=local,
                    source_dcd=segment.dcd_file,
                    pdb_file=name,
                    si_pumap_1=xy[index, 0],
                    si_pumap_2=xy[index, 1],
                    category_population=len(members),
                    centroid_si_pumap_1=center[0],
                    centroid_si_pumap_2=center[1],
                    distance_to_centroid=distance[pick],
                    original_global_frame=original_frame,
                    original_distance_to_centroid=original_distance,
                    radius_to_200th_neighbor=radii[pick],
                    median_neighbor_radius=cutoff,
                    verified_pdb_category=category,
                    max_peptide_CN_A=max_cn,
                    **{key: values[key][0] for key in KEYS},
                )
            )
            print(
                f"State {state}: frame {index:,}, centroid distance {distance[pick]:.4f} "
                f"(previously {original_distance:.4f})",
                flush=True,
            )
        REP_DIR.mkdir(exist_ok=True)
        manifest = staged / manifest_path.name
        pd.DataFrame(records).to_csv(manifest, index=False)
        if previous is not None:
            with manifest.open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames
                replacement = next(reader)
            previous[state_to_replace] = replacement
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(previous[state] for state in STATE_LETTERS)
        for path in staged.iterdir():
            (REP_DIR / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    main()
