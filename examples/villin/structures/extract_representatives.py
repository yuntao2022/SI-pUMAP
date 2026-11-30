"""Reuse the compact-core PDBs and verify central I and J representatives."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import mdtraj as md
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
VILLIN = HERE.parent
DATA = VILLIN / "data"
STATE_DIR = VILLIN / "states"
sys.path[:0] = [str(STATE_DIR), str(VILLIN)]
from assign_states import COLORS, CORE_CUT_ANGSTROM, LETTERS, assign
from measure_descriptors import prepare, topology

NEIGHBORS = 200


def main():
    previous = pd.read_csv(
        HERE / "representatives_manifest.csv", float_precision="round_trip"
    )
    compact = previous[previous.category.isin(LETTERS[:8])]
    xy = np.load(DATA / "embeddings/si_pumap_all_frames_2d.npy", mmap_mode="r")
    labels = np.load(STATE_DIR / "state_labels.npy")
    manifest = pd.read_csv(DATA / "frame_manifest.csv")
    stops = (manifest.global_start + manifest.n_frames).to_numpy()
    np.testing.assert_array_equal(manifest.global_start, np.r_[0, stops[:-1]])
    assert len(xy) == len(labels) == stops[-1]
    raw_top, top, permutation, ix = topology()
    reference = prepare(raw_top, top, permutation, ix)
    ca = top.select("name CA")
    rings = [
        [ix[i, a] for a in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")]
        for i in (6, 10, 17)
    ]
    torsions = [
        [ix[a] for a in [(2, "C"), (3, "N"), (3, "CA"), (3, "C")]],
        [ix[a] for a in [(2, "N"), (2, "CA"), (2, "C"), (3, "N")]],
    ]
    cap = [(ix[4, "N"], ix[1, "O"])]
    peptide = [(ix[i, "C"], ix[i + 1, "N"]) for i in range(1, 35)]

    def measure(frame):
        phi, psi = np.rad2deg(md.compute_dihedrals(frame, torsions, periodic=False)[0])
        ncap = 10 * md.compute_distances(frame, cap, periodic=False)[0, 0]
        centers = [frame.xyz[0, atoms].mean(axis=0) for atoms in rings]
        core = 10 * max(
            np.linalg.norm(centers[i] - centers[j]) for i, j in ((0, 1), (0, 2), (1, 2))
        )
        return dict(phi3=phi, psi2=psi, Ncap=ncap, core=core)

    records = []
    for state in LETTERS[8:]:
        code = LETTERS.index(state) + 1
        members = np.flatnonzero(labels == code)
        points = xy[members]
        center = points.mean(axis=0, dtype=float)
        distance = np.linalg.norm(points - center, axis=1)
        radius = cKDTree(points).query(points, k=[NEIGHBORS + 1], workers=4)[0][:, 0]
        dense = np.flatnonzero(radius <= np.median(radius))
        ranked = dense[np.argsort(distance[dense], kind="stable")]
        pdb = HERE / f"{state}_representative.pdb"
        with TemporaryDirectory() as scratch:
            candidate = Path(scratch) / pdb.name
            for pick in ranked:
                index = int(members[pick])
                run = manifest.iloc[np.searchsorted(stops, index, side="right")]
                local = index - int(run.global_start)
                raw = md.load_frame(
                    str(DATA / "trajectories" / run.file), local, top=raw_top.top
                )
                frame = prepare(raw, top, permutation, ix)
                raw_values = measure(frame)
                if (
                    raw_values["core"] < CORE_CUT_ANGSTROM
                    or assign(pd.DataFrame([raw_values]))[0] != code
                ):
                    continue
                frame.superpose(reference, atom_indices=ca, ref_atom_indices=ca)
                frame.save_pdb(str(candidate))
                saved = md.load_pdb(str(candidate), standard_names=False)
                assert saved.n_atoms == top.n_atoms and saved.n_residues == 35
                max_cn = 10 * md.compute_distances(saved, peptide, periodic=False).max()
                assert max_cn < 1.8
                values = measure(saved)
                if (
                    values["core"] < CORE_CUT_ANGSTROM
                    or assign(pd.DataFrame([values]))[0] != code
                ):
                    continue
                coordinates = candidate.read_text()
                break
            else:
                raise RuntimeError(f"No verified representative for state {state}")
        remarks = [
            f"REMARK 900 VILLIN REVERSE7 STATE {state}",
            f"REMARK 900 GLOBAL FRAME {index}; DCD FRAME {local} (ZERO-BASED)",
            f"REMARK 900 SOURCE {run.file}",
        ]
        remarks.append(f"REMARK 900 SER2 PSI {values['psi2']:.2f} DEGREES")
        pdb.write_text("\n".join(remarks) + "\n" + coordinates)
        records.append(
            dict(
                category=state,
                color=COLORS[code - 1],
                global_frame=index,
                local_frame=local,
                source_dcd=run.file,
                pdb_file=pdb.name,
                si_pumap_1=xy[index, 0],
                si_pumap_2=xy[index, 1],
                verified_pdb_category=state,
                distance_to_centroid=distance[pick],
                radius_to_200th_neighbor=radius[pick],
                **values,
            )
        )
        print(f"State {state}: frame {index:,}, verified PDB", flush=True)
    updated = pd.concat([compact, pd.DataFrame(records)], ignore_index=True)
    updated.to_csv(
        HERE / "representatives_manifest.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    main()
