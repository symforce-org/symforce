---
venue: ICRA
year: 2026
repo: symforce-org__symforce
url: https://github.com/symforce-org/symforce
commit: acdedd0b
paper: "Caspar: CUDA Accelerator for Symbolic Programming with Adaptive Reordering"
languages: Python, C++, CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/
base_image: nvidia/cuda:12.2.0-runtime-ubuntu22.04
gpu_required: "yes"
data: "downloaded BAL, the six problems of the paper, 542 MB compressed (demo: Trafalgar-257, 3.5 MB)"
demo: authors' Caspar tests, kernel example against numpy, and bundle adjustment of BAL Trafalgar-257 with the generated solver
run_command: docker build -t osrr/symforce-org__symforce:demo . && docker run --rm --init --gpus all osrr/symforce-org__symforce:demo
result: partial
result_detail: "All six BAL problems of Fig. 3 run on a 6 GB Pascal GPU and the MSE reported by Caspar is within 2% of the paper; 11 to 15 times faster than Ceres CUDA CGNR on 3 of 4 problems; but the MSE recomputed in float64 misses the 5% criterion on 3 of 6 problems"
fixes: "cg::labeled_partition replaced below sm_70 (patch in the image); examples run by path because epsilon must be set first; symengine from the 0.12.0 wheel; CUDA dev packages pinned to the held runtime versions"
image_size: 3.3 GB
build_minutes: 9
work_minutes: 92
date: "2026-12-27"
---

> This is the log of the first replication, made on another computer at commit acdedd0b. It names files
> (`docker/...`) of the `osrr-replication` branch of our fork. The files of this folder are a smaller
> version for the current `main`; see "Test of this branch" at the end, which also explains the
> difference between the reported and the recomputed MSE better than the text of the first log.

## Summary

Caspar generates a CUDA bundle adjuster from a symbolic residual. The paper has no tables; its results are the bars and curves of Fig. 3 (six BAL problems, RTX 4090). All six were run here on a Quadro P3000 (Pascal, 6 GB). The final MSE that the solver reports agrees with the figure to 2%, memory is below the paper's, and the speed advantage over Ceres CUDA CGNR is in the claimed range on three of four problems. The result is `partial` because the criterion, fixed before the first run, asks for the MSE recomputed in float64 from the returned cameras and points, and that fails on Ladybug, Venice and Final-4585.

## Repository

Only `symforce/caspar` belongs to the paper. The solver is the authors' `examples/bal_deployed/generate.py`, unmodified. The runner, the evaluation and the Ceres program are ours.

## Steps

1. Read the paper, digitised Fig. 3 by eye (about ±0.01 px) and wrote the criterion before the first build: C1 authors' tests; C2 float64 MSE within 5% of the paper and at most 6% above Ceres; C3 peak VRAM at most 1.25 times the paper and below Ceres CUDA CGNR; C4 at least 5 times faster than Ceres CUDA CGNR to 1.05 times the best cost, on all but one problem; C5 kernel example within 1e-5 of numpy.
2. Upstream asks for sm_75 or newer; this GPU is sm_61. `caslib.compile(cuda_arch="61")` failed only with `namespace "cooperative_groups" has no member "labeled_partition"`. `docker/pascal_labeled_partition.patch` builds the same partition with warp shuffles and ballots, for sm_70 and below only. It adds instructions to `FlushSumShared`, used by the shared-sum kernels.
3. Importing the example as a package module raised `AlreadyUsedEpsilon`; it is run by path instead.
4. The code generation test first failed on formatting only (`.clang-format` was not in the image); with that file the output equals the checked-in code.
5. Ceres 2.2.0 was built with CUDA. The dev packages had to match the held runtime versions, and `SCHUR_SPECIALIZATIONS=OFF` does not link.
6. Settings: paper: initial trust region 100 (Caspar `diag_init=0.01`), CG tolerance 1e-3. Not given in the paper: 20 inner iterations (from `examples/bal`), 100 outer iterations. Same residual, start, radius, tolerance and inner limit in Ceres; no robust loss.

## Result

MSE is the sum of squared residuals over the number of factors (this definition fits the paper on all problems). Caspar: three runs, float32. Ceres: float64.

| Problem (cameras) | Paper, Caspar | Caspar, reported | Caspar, recomputed float64 | Ceres CUDA CGNR |
| --- | --- | --- | --- | --- |
| Trafalgar 257 | 0.88 | 0.885, 0.885, 0.885 | 0.886, 0.886, 0.886 | 0.880 |
| Ladybug 1723 | 1.19 | 1.213, 1.202, 1.202 | **2.78, 2.73, 2.73** | 1.139 |
| Dubrovnik 356 | 0.81 | 0.816, 0.816, 0.815 | 0.817, 0.816, 0.816 | 0.799 |
| Venice 1778 | 0.67 | 0.673, 0.673, 0.674 | **0.82, 3.99, 0.89** | 0.673 |
| Final 4585 | 1.13 | 1.135, 1.139, 1.135 | **5.34, 6.35, 2.29** | out of memory (6 GB of RAM) |
| Final 13682 | 1.49 | 1.490, 1.490, 1.490 | 1.497, 1.503, 1.511 | not run (paper: 11 GB of VRAM) |

Where the difference comes from (one extra run per problem, `diag.log`): a few points end almost in the camera plane (depth 1e-7 to 1e-2), where the residual is very sensitive to rounding, to the epsilon in the authors' division and to the norm of the quaternion. Without the 10 worst of 5.0 million observations Venice gives 0.674; without the 10 worst of 9.1 million Final-4585 gives 1.143; Ladybug gives 1.228 without 10 and 1.140 without 100. A float64 evaluation of the authors' exact expression (epsilon, quaternion not normalised) gives 1.224, 0.674 and 1.138, close to the reported values. The paper itself says that its values are those reported by the solvers and that true costs "may differ slightly" with float32; for these problems the difference is not slight unless those few observations are left out.

| Problem | Time to 1.05 × best cost: Caspar | Ceres CUDA CGNR | Ratio | Peak VRAM: Caspar / Ceres / paper's Caspar |
| --- | --- | --- | --- | --- |
| Trafalgar | 0.108 s | 1.30 s | 12.0 | 0.11 / 0.20 / 0.47 GB |
| Ladybug | not reached (stops at 1.056 ×) | 3.38 s | - | 0.12 / 0.37 / 0.56 GB |
| Dubrovnik | 0.672 s | 7.52 s | 11.2 | 0.20 / 0.56 / 0.66 GB |
| Venice | 1.67 s | 25.4 s (one run) | 15.2 | 0.81 / 1.92 / 1.4 GB |
| Final 4585 | 4.34 s (own best) | - | - | 1.40 / - / 2.1 GB |
| Final 13682 | 18.0 s (own best) | - | - | 4.54 / - / 5.8 GB |

| Criterion | Outcome |
| --- | --- |
| C1 authors' tests | PASS: 4 code generation tests; 472 assertions in 9 CUDA test cases |
| C2 accuracy, float64 | **FAIL** on Ladybug, Venice, Final-4585; pass on the other three |
| C3 memory | PASS |
| C4 speed | PASS: 3 of the 4 problems that the baseline could run |
| C5 kernel example | PASS: largest relative error 3.4e-7 |

The default demo ends with `[demo] RESULT: PASS`; it checks C1, C5 and that the error of Trafalgar falls below 5% of the start (217.5 to 0.886). It does not test C2 to C4.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/symforce-org__symforce.git
cd symforce-org__symforce
docker build -t osrr/symforce-org__symforce:demo .        # RTX 30xx: --build-arg CUDA_ARCHS=86
docker run --rm --init --gpus all osrr/symforce-org__symforce:demo
# another problem: put a BAL file in <data> (writable by the container user), then
docker run --rm --gpus all -v <data>:/data osrr/symforce-org__symforce:demo bash -c "python3 /opt/docker/bal_common.py convert /data/<problem>.txt.bz2 /data/p.npz && python3 /opt/docker/run_bal.py caspar /data/out 3 /data/p.npz && python3 /opt/docker/run_bal.py cuda_cgnr /data/out 3 /data/p.npz"
```

## Limitations / notes

- The GPU is older than upstream supports, so the shared-sum kernels ran with our fallback. An RTX card runs the authors' kernels unchanged; that was not tested.
- Only one of the paper's baselines was run. MegBA and DeepLM were not, so "5 to 20 times faster than the best alternative" is not tested as such. Ceres evaluates residuals on the CPU, here with 2 threads, which favours Caspar. Times exclude set-up. Load average 0.1 to 2.2, partly from the runs themselves.
- Peak VRAM is the rise seen by `nvidia-smi`. Except for Trafalgar and Final-13682, the Caspar values were taken after the CUDA context existed and miss about 70 MiB.
- Venice has one baseline run, not the planned three, to save time. Final-4585 with Ceres was killed (exit code -9) at the 6 GB RAM limit of the container.
- Results vary slightly between Caspar runs. With the settings of `examples/bal` (`diag_init=1`, 50 iterations) the reported MSE was worse on three of four problems tried (Ladybug 1.93, Dubrovnik 2.94, Final-4585 4.21; Venice 0.674).
- The kernel example was fed with CuPy arrays instead of torch; the kernel definition is unchanged. `examples/multiple_factors` was not run.

## Reviewer note (2026-12-27)

One more Ladybug run, evaluated with separate code (rotation matrices, extended precision), gives 2.783 against 1.213 reported, and 1.228 without the 10 worst of 678718 observations; these lie at depths of about 1e-7 to 1e-6. The other values in the tables were checked against the raw result files.

## Test of this branch (2026-12-28)

Upstream `main` at f3745bc4, RTX 3090 (sm_86, driver 595), 2 CPU cores and 24 GB of memory for the container, on a computer that other jobs used at the same time (load average 6 to 15). No file of Caspar is changed.

**First the image of the first replication** (acdedd0b, `CUDA_ARCHS=86`, so without the fallback for old GPUs): demo PASS; 4 code generation tests, 472 assertions in 9 CUDA test cases, kernel example within 3.1e-7. The time is the one to 1.05 times the best cost, median of three runs.

| Problem | Caspar | Ceres 2.2 CUDA CGNR | Final MSE of Ceres |
| --- | --- | --- | --- |
| Trafalgar 257 | 0.019 s | 1.21 s | 0.880 |
| Ladybug 1723 | not reached (stops at 1.056 to 1.065 times) | 2.47 s | 1.139 |
| Dubrovnik 356 | 0.090 s | 5.70 s | 0.799 |
| Venice 1778 | 0.204 s | 20.3 s | 0.673 |
| Final 4585 | 0.51 s (own best) | not reached, one run, stops at MSE 2.04 | 2.04 |
| Final 13682 | 2.05 s (own best) | not reached, one run, stops at MSE 1.72 | 1.72 |

Ceres computes residuals and Jacobians on the CPU, here with 2 threads on a busy computer. The ratios (63 to 100) are therefore larger than those of the paper and say little about its claim. On the two largest problems Ceres ended with "parameter tolerance reached" after several rejected steps, with the settings of the first log; we did not tune it. Final 13682 needed 22 GB of RAM and about 16 GB of GPU memory in Ceres.

**Then this branch**, built from a fresh clone with the commands of the Dockerfile (default `CUDA_ARCHS=75`, build 5 minutes, image 1.3 GB). The demo ends with `[demo] RESULT: PASS`. All six problems, three runs each:

| Problem | Paper | Reported by Caspar | Solver's residual in float64 | Plain projection in float64 | 5% criterion (plain) |
| --- | --- | --- | --- | --- | --- |
| Trafalgar 257 | 0.88 | 0.884, 0.885, 0.885 | 0.884, 0.885, 0.885 | 0.884, 0.886, 0.886 | PASS |
| Ladybug 1723 | 1.19 | 1.202, 1.202, 1.202 | 1.222, 1.222, 1.222 | 2.73, 2.73, 2.73 | **FAIL** |
| Dubrovnik 356 | 0.81 | 0.817, 0.815, 0.816 | 0.817, 0.815, 0.816 | 0.817, 0.816, 0.816 | PASS |
| Venice 1778 | 0.67 | 0.674, 0.674, 0.673 | 0.674, 0.674, 0.673 | 0.89, 0.93, 0.71 | **FAIL** |
| Final 4585 | 1.13 | 1.136, 1.137, 1.138 | 1.136, 1.138, 1.138 | 1.45, 2.21, 2.1e6 | **FAIL** |
| Final 13682 | 1.49 | 1.488, 1.490, 1.489 | 1.488, 1.490, 1.489 | 1.502, 1.498, 1.504 | PASS |

**Where the difference comes from.** The plain projection was our choice: unit quaternions and no epsilon. The solver keeps the quaternions as they are stored (their norm differed from 1 by up to 6e-6 in the two problems that we looked at) and adds epsilon (1.2e-6) to the depth. With exactly this residual, float64 confirms the reported value on every problem (Ladybug: within 2%). So the reported values are right for the residual that is minimised. The two choices matter only for a few points almost in the camera plane. In Ladybug the ten worst observations have such depths already in the data set (3.7e-9 to 3.7e-6). In Venice and Final 4585 the quaternion norm explains nearly all of it. Without the 10 worst observations the plain MSE is 1.22, 0.673 and 1.143 to 1.148.

**In double precision** (`--build-arg PRECISION=double --build-arg CUDA_ARCHS=86`, one run each) all values agree, and all six problems pass:

| Problem | Reported = both float64 values | Time, 100 iterations | Memory |
| --- | --- | --- | --- |
| Trafalgar 257 | 0.880 | 2.2 s | 0.08 GiB |
| Ladybug 1723 | 1.138 | 1.5 s | 0.22 GiB |
| Dubrovnik 356 | 0.814 | 5.0 s | 0.38 GiB |
| Venice 1778 | 0.667 | 19.1 s | 1.55 GiB |
| Final 4585 | 1.130 | 32.5 s | 2.65 GiB |
| Final 13682 | 1.488 | 68.8 s | 8.52 GiB |

Also checked:
- `AlreadyUsedEpsilon` (step 3) appears with `import` and with `python -m`. The examples import `generated` from their own folder, so running them by path is the intended way, and it works.
- `examples/bal/gen_and_run.py` with `USE_DOUBLE = True` stops with `RuntimeError: Expected array of type <f4, got <f8`, because the library is created with `DType.FLOAT`. With the data type chosen as in `examples/multiple_factors` the solver runs in double precision; `pointdata_out` then needs `dtype=dtype` too.

Not checked: MegBA, DeepLM, GTSAM, the Schur variants of Ceres, `examples/multiple_factors`, an undisturbed timing, and the RTX 4090 of the paper.
