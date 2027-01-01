# Computational-performance benchmark

This workflow times the unmodified STEPSIC command line, `python stepsic.py config.toml`, from process launch through the written HDF5 snapshot. The publication workload is fixed in `benchmark.py`: periodic grid particles in a 1000 Mpc/h box at redshift 31, Planck2018EE+BAO, seed 42, single precision, CIC interpolation without compensation, and equal particle and Fourier grids.

## Archived measurements

The paper's `d407d1a` benchmark used native-mesh 2LPT products. Preserve its default paths, `performance/results/benchmark.json` and `performance/figures/computational-performance.pdf`. Rendering to the default figure path replaces the paper's figure. The profiles in `profiling/audit/` also predate padding.

The padded solver at `36921d9` has a separate archive under `performance/results/padded-2lpt-36921d9/` with the full JSON, the log of the resumed run and `SHA256SUMS`. The figure is under `performance/figures/padded-2lpt-36921d9/`. Run `sha256sum --check performance/results/padded-2lpt-36921d9/SHA256SUMS` from the repository root to verify all three files. Both archives retain rejected trials. Exclude entries with `validation_error` before computing medians and ranges.

## New measurements

Start from the repository root with clean generator sources. Use a fresh directory for each benchmark and keep the same `run_dir` for the preliminary 64³ 2LPT case, the matrix and the figure.

```bash
mkdir -p performance/results
run_dir="$(mktemp -d performance/results/run.XXXXXXXX)"
conda run --no-capture-output -n stepsic \
    python -m performance.benchmark --preliminary-only \
    --results "${run_dir:?}/benchmark.json"
```

The full command resumes the same artifact and runs 1LPT and 2LPT at 64³, 128³, 256³, and 512³. Each trial starts a fresh process once the host is idle, and each workload gets three trials in a deterministic shuffled order. A workload whose wall-time range exceeds 5% of its median receives up to two more trials. Snapshots, configs, and logs go to unique directories under `/tmp/stepsic-performance` and are removed after each trial.

```bash
conda run --no-capture-output -n stepsic \
    python -m performance.benchmark --results "${run_dir:?}/benchmark.json"
```

GNU `/usr/bin/time -v` records wall time, user and system CPU time, peak RSS, exit status, major page faults, and process swaps. The runner also reads the system swap-I/O counters around each process. After timing ends, it checks that the snapshot holds N³ single-precision positions and velocities. A run is invalid if the exit status is nonzero, the snapshot check fails, or either swap indicator changes. An invalid run stops the benchmark and prints the tail of its log. The runner rewrites the selected JSON after every trial. A lock file next to it keeps concurrent runners from interleaving trials.

Generate the figure alongside the measurements.

```bash
conda run --no-capture-output -n stepsic \
    python -m performance.render --results "${run_dir:?}/benchmark.json" \
    --figure "${run_dir:?}/computational-performance.pdf"
```
