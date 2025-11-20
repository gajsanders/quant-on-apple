# **Phase 1 Specification — Quant on Apple**

### *Foundational Deterministic Quant Library for Apple Silicon*

**Status:** Active
**Timeline:** Phase 1 (Foundations)
**Owner:** gajsanders
**Repo:** `quant-on-apple`

---

# **📌 Overview**

Phase 1 delivers the **minimal but complete foundation** for high-performance quantitative finance tools on Apple Silicon.
It focuses exclusively on CPU-based, deterministic, reproducible components — forming the core on which future GPU/MPS acceleration (Phase 2) and advanced quant models (Phase 3–5) will be built.

This phase emphasises:

* deterministic RNGs
* efficient Monte Carlo engines
* closed-form vanilla pricing
* analytical & numerical Greeks
* high-quality testing
* CI pipeline
* benchmarking suite to stress-test Apple Silicon CPUs

No GPU/Metal/MPS integrations are included in Phase 1.

---

# **🎯 Phase 1 Objectives**

### 1. **Provide deterministic, repeatable quant computation**

Apple hardware must yield identical results with the same seed, enabling reproducible research and enterprise-grade reliability.

### 2. **Deliver baseline Monte Carlo + Vanilla Pricing tools**

These tools must be efficient, vectorised, and suitable for real workloads.

### 3. **Establish a clean, extensible code architecture**

All future phases must plug seamlessly into this structure.

### 4. **Create a benchmarking framework**

The user should be able to **measure and showcase** Apple Silicon performance with large simulations (10M+ paths).

---

# **📁 Phase 1 Deliverables (Code)**

## 1. Deterministic Random Number Generators

📍 Location: `packages/apple-quant-tools/src/apple_quant_tools/rng.py`

### **Requirements**

* Implement the following RNG engines:

  * **Philox 4×32** (counter-based, deterministic across architectures)
  * **Sobol** (low-discrepancy)
  * **Halton** (low-discrepancy, base primes, with scrambling)
* Must support:

  * seeding
  * reproducibility
  * generating:

    * standard normal draws
    * uniform draws

### **API**

```python
from apple_quant_tools.rng import Philox, Sobol, Halton

rng = Philox(seed=123)
x = rng.normal(size=(1_000_000,))
```

### **Tests**

📍 `packages/apple-quant-tools/tests/test_rng.py`

Test requirements:

* reproducibility (same seed → identical arrays)
* shape correctness
* distribution sanity (mean/variance tolerance)

---

## 2. Vectorised Monte Carlo Engine

📍 `packages/apple-quant-tools/src/apple_quant_tools/mc.py`

### **Requirements**

Support:

* **GBM (Black–Scholes model)**
* **Bachelier model**
* **Correlated multi-asset paths**

  * Cholesky decomposition
* Variance reduction:

  * **Antithetic variates**
  * **Control variates** (optional stretch goal)

### **API**

```python
from apple_quant_tools.mc import mc_paths_gbm

paths = mc_paths_gbm(
    s0=100,
    mu=0.02,
    sigma=0.2,
    dt=1/252,
    n_steps=252,
    n_paths=1_000_000,
    rng=Philox(seed=42),
)
```

### **Tests**

📍 `packages/apple-quant-tools/tests/test_mc.py`

Tests:

* shape correctness
* deterministic outputs using Philox
* correlation accuracy (if using multi-asset)

---

## 3. Vanilla Option Pricing

📍 `packages/apple-quant-tools/src/apple_quant_tools/vanilla.py`

### **Requirements**

Implement:

* **Black–Scholes** closed-form call/put
* **Bachelier** call/put
* **Monte Carlo pricing**
* **Greeks**:

  * Delta
  * Gamma
  * Vega
  * Theta (optional)
  * Rho (optional)
  * Analytic + bump-and-revalue + pathwise

### **API**

```python
from apple_quant_tools.vanilla import bs_call, mc_call

price = bs_call(s0=100, k=110, sigma=0.2, r=0.02, t=1.0)
```

### **Tests**

📍 `packages/apple-quant-tools/tests/test_vanilla.py`

Tests include:

* analytic vs known values
* MC estimate vs BS closed-form for sanity
* Greeks convergence

---

## 4. Benchmarking Suite

📍 `benchmarks/`

### **Benchmarks Included**

* 10M-path GBM Monte Carlo (CPU-only)
* Low-discrepancy vs Philox performance
* 50-asset correlated path engine
* Black–Scholes pricing performance

### **Runner**

📍 `benchmarks/run_all.py`

Command:

```bash
python benchmarks/run_all.py
```

### **Outputs**

* timing summary
* performance tables
* CSV logs

---

## 5. Continuous Integration

📍 `.github/workflows/ci.yml`

### Requirements:

* Python 3.11 + 3.12
* `pytest`
* coverage
* lint → `ruff`

CI must:

* run tests
* ensure package imports work
* fail build if coverage < 70%

---

# **🧱 Code Architecture Requirements**

### Folder structure

```
apple_quant_tools/
    rng.py
    mc.py
    vanilla.py
    utils.py (if needed)
    __init__.py
tests/
    test_rng.py
    test_mc.py
    test_vanilla.py
benchmarks/
```

### Design principles

* No external heavy dependencies (NumPy only)
* Keep GPU out of Phase 1
* All modules import cleanly from root
* No side effects on import

---

# **📈 Success Criteria**

Phase 1 is considered complete when:

### ✔ Deterministic RNGs

Produce identical sequences for the same seed.

### ✔ Monte Carlo engine

Matches analytical results within expected confidence intervals.

### ✔ Vanilla pricing

Produces correct closed-form outputs and valid Greeks.

### ✔ Benchmarks

Demonstrate clear performance metrics on Apple Silicon.

### ✔ CI

Fully green across Python versions.

---

# **🗂 Milestones**

### **M1 — RNGs**

Philox + Sobol + Halton complete + tested.

### **M2 — Monte Carlo Engine**

GBM/Bachelier + correlation + variance reduction + tests.

### **M3 — Vanilla Pricing**

Closed-form + MC + Greeks.

### **M4 — Benchmarks**

All benchmark scripts runnable.

### **M5 — CI/Docs**

CI passing; README updated with examples.

---

# **📜 Notes**

* Phase 1 should focus on **correctness and reproducibility**, not extreme speed.
* Performance improvements will come in Phase 2 (Metal/MPS).
* This phase sets the foundation for full Apple-accelerated quant research.

---
