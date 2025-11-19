# Apple Silicon Quant Tools — Full Technical Proposal

**Author:** George Sanders
**Project:** quant-on-apple monorepo — apple-quant-tools package (v0.1 → v1.0)
**Date:** 2025-11-19

---

## Executive summary

This document is a full technical proposal for **Apple Silicon Quant Tools**, a Python-first, monorepo-hosted library and toolkit optimised to exploit Apple M-series machines (M4 Max target) for finance workloads. The project aims to deliver high-performance Monte Carlo and PDE option-pricing primitives, deterministic/correlated RNG, Greeks, calibration helpers, and a benchmarking suite that demonstrates measurable speed and resource advantages on Apple Silicon. Longer-term goals include a Metal GPU backend, Rust/C extensions for hotspots, and an ecosystem of reproducible benchmarks useful to quant researchers, prop shops, and crypto practitioners.

Goals for v0.1 (MVP):

* Accurate and well-tested CPU/vectorised Monte Carlo options pricers with antithetic variance reduction and simple path discretisations.
* Deterministic, high-throughput RNG backends (Box–Muller / Ziggurat) that are thread-safe and benchmarked.
* A benchmark harness for 1M/10M/50M path pricing workloads and easy-to-run scripts for users to reproduce results on their M-series hardware.
* Strong developer ergonomics: typed Python APIs, CI, docs, unit tests, and example notebooks.

Target audience: quantitative developers, academic researchers, crypto infrastructure engineers, and Apple Silicon enthusiasts.

---

## Table of Contents

1. Purpose & value proposition
2. High-level architecture
3. Package/component breakdown
4. Core algorithms & design choices
5. API design (public surface)
6. Data formats, input/output conventions
7. Benchmarks and performance targets
8. CI/CD and testing strategy
9. Metal GPU acceleration plan (design & roadmap)
10. Rust/native extensions plan (pyo3) and hotspots
11. Security, correctness, and reproducibility
12. Documentation & onboarding
13. Roadmap & milestones (v0.1 → v1.0)
14. Operational considerations, community & licensing
15. Appendix: diagrams, benchmarks templates, reproducible commands

---

## 1. Purpose & value proposition

Apple Silicon Quant Tools will:

* Provide a polished, reproducible toolkit that demonstrates how to push local Apple devices for real quant workloads.
* Lower the entry barrier for Apple silicon users to run research-grade simulations locally without cloud GPUs.
* Serve as a reference implementation (and building block) for larger systems — e.g., options engines, local backtesters, and crypto MEV research.

Value to users:

* High-performance components optimised for CPUs and vectorised SIMD on Apple Silicon
* Benchmarks to justify hardware choices (e.g., M4 Max vs cloud CPU instances)
* Modules easily integrated into downstream projects (pip-installable subpackages in the monorepo)

---

## 2. High-level architecture

(Plain text architecture diagram follows; keep in repo as an ASCII diagram and include a PNG in docs later.)

```
+-------------------------------------------------------------+
| quant-on-apple (monorepo)                                   |
|                                                             |
|  packages/                                                  |
|    apple-quant-tools/     <-- core primitives (python)      |
|      src/apple_quant_tools/                                 |
|        rng/                -- RNG implementations           |
|        pricers/             -- Monte Carlo, BlackScholes    |
|        greeks/             -- Delta/Gamma/Vega helpers     |
|        calibrate/          -- optimization wrappers         |
|        utils/              -- benchmarks, perf harnesses    |
|    apple-gpu-kernels/      <-- Metal kernels & bindings     |
|    apple-data-loader/      <-- parquet/arrow ingestion      |
|    apple-portfolio/        <-- portfolio & risk modules     |
|                                                             |
|  examples/     benchmarks/   notebooks/   docs/              |
+-------------------------------------------------------------+
```

Key design principles:

* Single-responsibility packages; small API surface for each module
* Test-first: accuracy tests, property-based tests for RNG
* Benchmarks live in `benchmarks/` and are reproducible via Python scripts
* Optional C/Rust/Metal extensions only for hotspots; default installation works on vanilla macOS Python with wheels

---

## 3. Package/component breakdown

### 3.1 `apple-quant-tools` (core)

* `rng` — deterministic RNGs; thread-safe split-mix, PCG, Box–Muller, Ziggurat; vectorised normal transforms
* `pricers` — Black–Scholes closed form; Monte Carlo kernel with Euler–Maruyama; antithetic variates; control variates
* `greeks` — finite-diff and pathwise estimators for Delta, Gamma, Vega; analytic where available
* `calibrate` — wrappers around SciPy optimizers + custom loss functions (surface RMSE)
* `bench` — harness to run perf experiments; supports CPU multiprocessing and a Metal backend hook
* `io` — helpers for loading market surfaces (CSV/Parquet), caching

### 3.2 `apple-gpu-kernels` (separate package, optional)

* Metal shading language (MSL) kernels for batched Monte Carlo steps
* Small Python bindings (via CFFI or pyobjc/ctypes) to feed/receive floats
* A multiplexer: auto-select CPU vectorised vs Metal GPU backend at runtime

### 3.3 `apple-data-loader` (optional)

* Fast ingestion of tick data and OHLC using Arrow/Parquet
* Memory-mapped caches and rolling-window iterators

### 3.4 `benchmarks/` and `examples/`

* Scripts to run standard workloads and produce JSON results
* Jupyter notebooks demonstrating usage and plotting speedups

---

## 4. Core algorithms & design choices

### Random Number Generators

* Provide two classes: `DeterministicRNG` (splitmix64/PCG) and `NormalSampler` (Box–Muller & Ziggurat)
* Vectorised operations whenever possible to leverage NumPy/Numba
* Thread-safety via stream-splitting (counter-based PRNG for reproducibility across processes)
* Property checks in tests: mean/variance, Kolmogorov–Smirnov test on sample subsets

### Monte Carlo core

* Use Euler–Maruyama for SDE paths; explicit time-stepping
* Support batched simulation: shape `(n_paths, n_steps)` where memory allows, otherwise chunked
* Variance reduction: antithetic paths, control variates (use analytic BS as control) and moment-matching
* Option payoff computation vectorised across batches
* Discounting & path-aggregation implemented in C/Rust if needed for hot loops

### Greeks

* Finite-difference estimators for Delta/Gamma/Vega by bumping inputs (vectorised bumps, central difference)
* Pathwise derivative estimators for Delta where available (e.g., for European options under GBM)
* Analytical Greeks provided for Black–Scholes formula

### Calibration

* Provide objective wrappers that compute whole-surface RMSE relative to market vol surface
* Use SciPy optimizers for local search; add CMA-ES or Differential Evolution for global search in a `calibrate.opt` module
* Allow parallel evaluation of parameter candidates using `multiprocessing` or `concurrent.futures`

### Numerical stability & precision

* Default `float64` everywhere, but allow `float32` paths for GPU/NE low-precision experiments
* Guard regularization for near-zero maturities / zero volatility

---

## 5. API design (public surface)

Design goals: minimal, composable, typed, easy to test.

### Core classes & functions

```python
# top-level
from apple_quant_tools.pricers import MonteCarloPricer, black_scholes_price
from apple_quant_tools.rng import DeterministicRNG
from apple_quant_tools.bench import run_benchmark

# usage sketch
rng = DeterministicRNG(seed=42)
pricer = MonteCarloPricer(rng=rng, n_paths=1_000_000, n_steps=50, antithetic=True)
price = pricer.price_european(S0=100, K=110, r=0.02, q=0.0, sigma=0.2, T=0.5)

# get Greeks
delta = pricer.delta(...)
```

### MonteCarloPricer constructor

```py
MonteCarloPricer(
    rng: RNGInterface,
    n_paths: int = 1_000_000,
    n_steps: int = 50,
    dtype: str = "float64",
    backend: Literal["cpu", "metal"] = "cpu",
    chunk_size: Optional[int] = None,
    antithetic: bool = True,
)
```

### black_scholes_price

```py
black_scholes_price(S, K, r, q, sigma, T, call=True) -> np.ndarray
```

### Bench API

```py
run_benchmark(benchmark_name: str, config: dict) -> BenchmarkResult
```

`BenchmarkResult` is a typed dataclass containing timings, CPU/GPU memory, system info, and a JSON serializable summary.

---

## 6. Data formats, input/output conventions

* Use `pyarrow`/Parquet for large tabular datasets in `apple-data-loader`.
* Market surfaces: CSV with columns `[expiry, strike, vol]` or a Parquet table with named fields for speed.
* Benchmarks produce JSON files with keys: `timestamp`, `git_commit`, `machine_info`, `benchmark_name`, `n_paths`, `n_steps`, `time_seconds`, `peak_memory_bytes`, `backend`.
* All examples use `numpy` arrays as the standard in-memory format.

---

## 7. Benchmarks and performance targets

### Benchmark harness

* Implement a `benchmarks/` directory with scripts:

  * `benchmarks/mc_paths.py` — runs [1e5, 1e6, 1e7, 5e7] paths, varying steps [10, 50, 100]
  * `benchmarks/core_scaling.py` — runs n_paths fixed, vary `OMP_NUM_THREADS` or multiprocessing worker count
  * `benchmarks/metal_vs_cpu.py` — compare CPU vectorised Python vs Metal backend

### Targets (initial, to refine after runs on M4 Max)

* **1M paths × 50 steps** — under **0.5s** (vectorised + numba) on M4 Max (optimistic)
* **10M paths × 50 steps** — under **4s** using chunked vectorisation / multicore
* **Mean RNG throughput** — > 200M normals/s in vectorised mode (with PCG + Ziggurat in C)

> Note: these are aspirational and will be refined after empirical runs. The first objective is correctness, then stable benchmarking and then optimisation.

---

## 8. CI/CD and testing strategy

### CI goals

* Fast unit tests on GitHub macos-latest runners
* Tests: correctness (analytic vs MC), property tests for RNG, edge-case tests (T->0, sigma->0)
* Linting & formatting (ruff, black, isort)
* Performance smoke tests (small runs) to avoid regressions

### Test categories

* **Unit tests**: `tests/` covering `black_scholes`, RNG mean/var approximations, pricer small-sample accuracy
* **Integration tests**: full pricer consistency tests; calibration wrapper runs on small synthetic surfaces
* **Benchmark tests**: not run on every PR; gated behind workflow dispatch or scheduled nightly runs. These write JSON to `benchmarks/results/` and generate HTML reports

---

## 9. Metal GPU acceleration plan (design & roadmap)

### Rationale

Apple Silicon’s Metal GPU + Neural Engine can be used for high-throughput data-parallel workloads. Metal is the native GPU API on macOS and provides control over compute kernels and memory. We'll build a Metal backend as an optional package `apple-gpu-kernels` that the core package can auto-detect.

### Design principles

* Keep API parity with CPU backend: a `backend` parameter that selects CPU vs Metal
* Erase backend details for users; same `MonteCarloPricer` semantics
* Provide fallbacks when Metal is unavailable
* Keep data movement costs minimal: allocate large buffers, and chunk only when needed

### Metal implementation sketch

1. **MSL kernel**: Implement kernel for one Euler step of GBM. Kernel inputs: array of current S, drift term, vol term, array of normal variates. Kernel executes `S[i] *= exp(mu*dt + sigma*sqrt(dt)*z[i])` for every path i.
2. **Kernel orchestration**: On Python side, allocate MTLBuffers for S, normals, and parameters. Launch compute pipeline with threadgroups sized for GPU.
3. **RNG**: Use CPU-side generation of normals into GPU buffer initially (fast), then iterate to explore on-device PRNG (counter-based PRNG implemented in MSL) if beneficial.
4. **Reduction**: Compute payoffs on GPU and either reduce to a single float using parallel reduction kernel or copy payoff buffer back and reduce on CPU for simplicity.

### Metal performance considerations

* Minimise host ↔ device round trips: perform many steps on GPU without copying back each step
* Use `float32` to increase throughput; provide `float64` fallback for CPU
* Tune threadgroup sizes via heuristic and test across M2/M4/Pro variations

### Build & distribution

* Provide prebuilt wheel for MacOS with Metal bindings where feasible
* Document how to build locally using Xcode command-line tools

### Roadmap (Metal)

* **Phase 1:** Prototype MSL kernel + Python binding that runs a single-step kernel and returns results (2–3 weeks)
* **Phase 2:** Multi-step Euler integrator on GPU with host-side RNG (3–4 weeks)
* **Phase 3:** On-device PRNG and reduction kernels, precision experiments (4–6 weeks)
* **Phase 4:** Integrate with CI (nightly macOS runner benchmarks), docs, and examples (2–3 weeks)

---

## 10. Rust/native extensions plan (pyo3) and hotspots

### Why Rust

* Safe memory model, zero-cost abstractions, excellent FFI story via `pyo3`/`maturin`.
* Great fit for RNG cores, Ziggurat algorithm, and hot loops where Python overhead is meaningful.

### Candidate hotspots

* Ziggurat normal sampler (vectorised): implement in Rust and expose `sample_normals(n) -> numpy.ndarray` via pyo3
* Parallel payoff reduction: SIMD-optimised loops in Rust
* Chunked multi-step integrator: Rust core that performs per-chunk simulation and returns payoffs

### Packaging & CI

* Use `maturin` to build manylinux / macos wheels locally; in CI, build macOS wheel on macos-latest only
* Keep pure-Python fallback implementations to preserve installability on machines that can't compile native extensions

---

## 11. Security, correctness, and reproducibility

* Deterministic randomness with explicit seed handling and stream-splitting for parallel jobs
* Reproducible bench runs include `git_commit`, `python --version`, `pip freeze`, and machine info
* Use `tox` or `nox` to manage test matrices across Python versions
* Avoid shipping secrets; no remote telemetry by default; optional anonymous bench submission tooling can be added with opt-in only

---

## 12. Documentation & onboarding

Docs will include:

* Getting started: pip install, first pricer example
* API reference (autogenerated via mkdocstrings or Sphinx)
* Performance tuning guide for Apple Silicon (NUM_THREADS, OMP env vars, chunk_size tuning)
* Metal quickstart: installing Xcode tools and building the optional package
* Benchmarks: how to reproduce benchmark runs and interpret results

Onboarding checklist for contributors:

* `CONTRIBUTING.md` with style + test rules
* `DEV_ENV.md` for local dev setup (maturin, Xcode, brew deps)

---

## 13. Roadmap & milestones (v0.1 → v1.0)

### v0.1 (4–6 weeks) — MVP

* Core modules: `rng`, `pricers`, `greeks`
* Unit tests & basic integration tests
* `benchmarks/mc_paths.py` and 3 notebooks
* CI: macos pytest + lint
* Publish alpha `apple-quant-tools==0.1.0`

### v0.2 (6–10 weeks) — Stabilise & optimise

* Add Rust pyo3 Ziggurat sampler & hot loop optimisations
* Add calibration module and example surface calibration notebook
* Add benchmark comparisons (single-thread vs multi-thread)

### v0.3 (10–16 weeks) — Metal prototype

* Single-step and multi-step Metal kernels with host RNG
* Benchmarks vs CPU for float32 workloads

### v1.0 (after 6 months) — Production release

* Full Metal backend, on-device PRNG, end-to-end docs
* Examples for Heston & SABR, and extended Greeks
* Packaging, wheels for macOS, GitHub Pages docs

---

## 14. Operational considerations, community & licensing

* **License:** Apache 2.0 (permissive, allows commercial use)
* **Community:** seed with a `README`, `CONTRIBUTING.md`, and `CODE_OF_CONDUCT`
* **Issue templates:** Bug, Feature Request, Performance Regression
* **Governance:** single-owner initially (you), accept PRs, maintainers later
* **CI limits:** heavy benchmarks should be scheduled; macos runners have limits — use them for smoke checks and nightly benchmarks

---

## 15. Appendix

### 15.1 Example benchmark invocation

```bash
# Run 1M paths, 50 steps, CPU, chunk_size=100k
python -m apple_quant_tools.bench mc_paths --n_paths 1000000 --n_steps 50 --backend cpu --chunk_size 100000
```

Expected JSON output (benchmarks/results/2025-11-19-xyz.json):

```json
{
  "timestamp": "2025-11-19T20:00:00Z",
  "git_commit": "abcdef123",
  "machine": {
    "arch": "arm64",
    "model": "MacBookPro22,5 M4 Max",
    "cpu_physical": 12,
    "cpu_logical": 24,
    "mem_bytes": 137438953472
  },
  "benchmark_name": "mc_paths",
  "n_paths": 1000000,
  "n_steps": 50,
  "backend": "cpu",
  "time_seconds": 0.42,
  "peak_memory_bytes": 120394240
}
```

### 15.2 Suggested first GitHub issues (templates)

1. `chore: add .gitignore and LICENSE` — small
2. `feat: implement deterministic RNG interface and basic SplitMix64` — core
3. `feat: black_scholes closed-form implementation + tests` — core
4. `feat: MonteCarloPricer CPU implementation (vectorised + numba)` — core
5. `ci: add macos pytest workflow and lint checks` — infra
6. `docs: getting started notebook` — docs

---

## Closing notes

This proposal balances pragmatic milestones (get something correct, tested, and useful quickly) with ambitious engineering that will let us exploit Apple Silicon performance advantages. The key is to keep the pure-Python path usable while progressively moving bottlenecks into native Rust/Metal implementations. That guarantees adoption (easy install) and performance (native optimisations).

If you want, I can now:

* Convert the proposal into a README + `SPEC.md` file in the repo (I can create files in the canvas and provide the text),
* Create the first set of GitHub issues (auto-generated) and a project board, or
* Start implementing Issue #2: deterministic RNG interface with tests and a PR patch in the monorepo.

Which next action should I take?
