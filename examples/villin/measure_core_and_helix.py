"""Measure DSSP helix counts and maximum Phe ring-centroid distance in manifest order."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mdtraj as md
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE
from measure_descriptors import prepare, topology


def measure(row):
    raw_top, top, perm, ix = topology()
    rings = [
        [ix[i, a] for a in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")]
        for i in (6, 10, 17)
    ]
    rows = []
    for raw in md.iterload(
        str(ROOT / "data/trajectories" / row[0]), top=raw_top.top, chunk=1000
    ):
        traj = prepare(raw, top, perm, ix)
        h = md.compute_dssp(traj, simplified=False)
        assert h.shape == (len(traj), 35) and not (h == "NA").any()
        counts = [
            (h[:, a - 1 : b] == "H").sum(axis=1)
            for a, b in ((3, 10), (14, 19), (23, 32), (14, 18))
        ]
        c = [traj.xyz[:, ring].mean(axis=1) for ring in rings]
        core = 10 * np.maximum.reduce(
            [np.linalg.norm(c[i] - c[j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2))]
        )
        rows.append(np.column_stack([*counts, core]).astype("float32"))
    result = np.concatenate(rows)
    assert len(result) == row[1]
    return result


if __name__ == "__main__":
    data = ROOT / "data"
    manifest = pd.read_csv(data / "frame_manifest.csv")
    np.testing.assert_array_equal(
        manifest.global_start, manifest.n_frames.cumsum() - manifest.n_frames
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = np.concatenate(
            list(
                pool.map(
                    measure,
                    manifest[["file", "n_frames"]].itertuples(index=False, name=None),
                )
            )
        )
    base = np.load(data / "descriptors_all_frames.npy", mmap_mode="r")
    np.testing.assert_allclose(
        result[:, [0, 3, 2]], base[:, 5:8] * [8, 5, 10], atol=1e-5
    )
    assert np.isfinite(result).all()
    np.savez_compressed(
        data / "core_and_helix.npz",
        H1=result[:, 0].astype("uint8"),
        H2=result[:, 1].astype("uint8"),
        H3=result[:, 2].astype("uint8"),
        core=result[:, 4],
    )
