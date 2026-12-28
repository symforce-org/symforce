# ----------------------------------------------------------------------------
# SymForce - Copyright 2025, Skydio, Inc.
# This source code is under the Apache 2.0 license found in the LICENSE file.
# ----------------------------------------------------------------------------

"""
Run the solver of examples/bal_deployed on BAL problems of the Caspar paper (Fig. 3).

Prints the mean squared error (sum of squared residuals over the number of observations) that the
solver reports, and the same value recomputed in float64 from the returned cameras and points: with
the residual of the solver, and with the plain projection (no epsilon, unit quaternions). The exit
code is 0 if the plain value is within 5% of the paper on every problem.
"""

from __future__ import annotations

import argparse
import bz2
import json
import os
import sys
import time
import typing as T
from pathlib import Path
from urllib import request

import numpy as np

URL = "https://grail.cs.washington.edu/projects/bal/data"

# File name, and final MSE of Caspar read by eye from Fig. 3 of the paper (about +-0.01)
PROBLEMS = {
    "trafalgar-257": ("trafalgar/problem-257-65132-pre.txt.bz2", 0.88),
    "ladybug-1723": ("ladybug/problem-1723-156502-pre.txt.bz2", 1.19),
    "dubrovnik-356": ("dubrovnik/problem-356-226730-pre.txt.bz2", 0.81),
    "venice-1778": ("venice/problem-1778-993923-pre.txt.bz2", 0.67),
    "final-4585": ("final/problem-4585-1324582-pre.txt.bz2", 1.13),
    "final-13682": ("final/problem-13682-4456117-pre.txt.bz2", 1.49),
}
TOLERANCE = 0.05

# Set by the Dockerfile (build argument PRECISION), with the epsilon of the generated library
DOUBLE = os.environ.get("CASPAR_PRECISION") == "double"
DTYPE = np.float64 if DOUBLE else np.float32
EPSILON = 1e-15 if DOUBLE else float(10 * np.finfo(np.float32).eps)

Data = T.Dict[str, np.ndarray]


def load(name: str, data_dir: Path) -> Data:
    remote = PROBLEMS[name][0]
    path = data_dir / remote.replace("/", "-")
    if not path.exists():
        print(f"Downloading {remote}", flush=True)
        part = path.with_suffix(".part")
        request.urlretrieve(f"{URL}/{remote}", part)
        part.rename(path)
    head, body = bz2.decompress(path.read_bytes()).split(b"\n", 1)
    n_cam, n_pt, n_obs = (int(v) for v in head.split())
    values = np.fromstring(body.decode(), dtype=np.float64, sep=" ")
    obs, cams, pts = np.split(values, [4 * n_obs, 4 * n_obs + 9 * n_cam])
    obs, cams = obs.reshape(n_obs, 4), cams.reshape(n_cam, 9)
    # Angle-axis to quaternion (xyzw); translation, focal length and distortion are unchanged.
    angle = np.linalg.norm(cams[:, :3], axis=1, keepdims=True)
    quat = np.hstack([cams[:, :3] * 0.5 * np.sinc(angle / (2 * np.pi)), np.cos(angle / 2)])
    return {
        "cam_ids": obs[:, 0].astype(np.int32),
        "pt_ids": obs[:, 1].astype(np.int32),
        "pixels": np.ascontiguousarray(obs[:, 2:]),
        "cams": np.hstack([quat, cams[:, 3:]]),
        "pts": pts.reshape(n_pt, 3),
    }


def squared_errors(
    data: Data, cams: np.ndarray, pts: np.ndarray, epsilon: float = 0.0, normalize: bool = True
) -> np.ndarray:
    """
    Squared residual of every observation in float64

    The default is the plain projection with unit quaternions. The generated solver keeps the
    quaternions as stored and adds epsilon to the depth, see examples/bal_deployed/generate.py.
    """
    cams, pts = cams.astype(np.float64), pts.astype(np.float64)
    norm = np.linalg.norm(cams[:, :4], axis=1, keepdims=True) if normalize else 1.0
    quat = cams[:, :4] / norm
    errors = []
    for start in range(0, len(data["cam_ids"]), 1_000_000):
        chunk = slice(start, start + 1_000_000)
        cam, x = data["cam_ids"][chunk], pts[data["pt_ids"][chunk]]
        q = quat[cam]
        t = 2 * np.cross(q[:, :3], x)
        x = x + q[:, 3:] * t + np.cross(q[:, :3], t) + cams[cam, 4:7]
        p = -x[:, :2] / (x[:, 2:] + epsilon * np.sign(x[:, 2:]))
        r2 = (p * p).sum(1)
        f, k1, k2 = cams[cam, 7:].T
        res = (f * (1 + k1 * r2 + k2 * r2 * r2))[:, None] * p - data["pixels"][chunk]
        errors.append((res * res).sum(1))
    return np.concatenate(errors)


def solve(lib: T.Any, data: Data) -> T.Tuple[T.Any, float, np.ndarray, np.ndarray]:
    params = lib.SolverParams()
    # From the paper: initial trust region 100 and conjugate gradient tolerance 0.001
    params.diag_init = 0.01
    params.pcg_rel_error_exit = 1e-3
    # Not given in the paper
    params.solver_iter_max = 100
    params.pcg_iter_max = 20

    cams, pts = data["cams"].astype(DTYPE), data["pts"].astype(DTYPE)
    solver = lib.GraphSolver(
        params,
        Cam_num_max=len(cams),
        Point_num_max=len(pts),
        fac_reprojection_num_max=len(data["cam_ids"]),
    )
    solver.set_Cam_nodes_from_stacked_host(cams, 0)
    solver.set_Point_nodes_from_stacked_host(pts, 0)
    solver.set_fac_reprojection_pixel_data_from_stacked_host(data["pixels"].astype(DTYPE), 0)
    solver.set_fac_reprojection_cam_indices_from_host(data["cam_ids"])
    solver.set_fac_reprojection_point_indices_from_host(data["pt_ids"])
    solver.finish_indices()
    result = solver.solve(print_progress=False, verbose_logging=True)
    solver.get_Cam_nodes_to_stacked_host(cams, 0)
    solver.get_Point_nodes_to_stacked_host(pts, 0)
    return result, solver.get_allocation_size() / 2**30, cams, pts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problems", nargs="+", choices=list(PROBLEMS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--json", type=Path, help="append one line per run to this file")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bal_deployed"))
    from generated import caspar_lib as lib  # type: ignore[import-not-found, unused-ignore]

    ok = True
    for name in args.problems:
        paper = PROBLEMS[name][1]
        data = load(name, args.data)
        n = len(data["cam_ids"])
        initial = squared_errors(data, data["cams"], data["pts"]).sum() / n
        print(f"{name}: {n} observations, initial MSE {initial:.4g}, paper {paper}", flush=True)
        for _ in range(args.repeats):
            start = time.perf_counter()
            result, gib, cams, pts = solve(lib, data)
            wall = time.perf_counter() - start
            errors = np.sort(squared_errors(data, cams, pts))
            as_solver = squared_errors(data, cams, pts, epsilon=EPSILON, normalize=False)
            row = {
                "problem": name,
                "observations": n,
                "reported": 2 * result.final_score / n,  # the score is half the sum
                "as_solver": as_solver.sum() / n,
                "plain": errors.sum() / n,
                "without_10_worst": errors[:-10].sum() / n,
                "iterations": len(result.iterations),
                "solve_s": result.runtime,
                "wall_s": wall,
                "allocation_gib": gib,
                "load": os.getloadavg()[0],
                "curve": [[it.dt_tot, it.score_best] for it in result.iterations],
            }
            passed = abs(row["plain"] / paper - 1) <= TOLERANCE
            ok = ok and passed
            print(
                "  MSE reported {reported:.4f}; in float64: solver's residual {as_solver:.4f}, "
                "plain {plain:.4f} (without the 10 worst {without_10_worst:.4f}); "
                "{iterations} iterations, {solve_s:.3f} s, {allocation_gib:.2f} GiB".format(**row)
                + f"; plain within 5% of the paper: {'PASS' if passed else 'FAIL'}",
                flush=True,
            )
            if args.json:
                with args.json.open("a") as f:
                    f.write(json.dumps(row) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
