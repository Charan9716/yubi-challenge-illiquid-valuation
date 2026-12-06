# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Deterministic, high-throughput inference and uncertainty calibration engine for non-actively traded fixed-income instruments. Combines **Nelson-Siegel-Svensson (NSS)** sovereign yield curve bootstrapping, **Huber-IRLS Bayesian Ridge + Staleness-Aware Comparable Kernel** credit spread estimation in log-spread space, **Mondrian Stratified Split Conformal Prediction**, and **exact cash-flow / convexity yield-to-price propagation**.

---

## Repository Structure

```text
yubi-challenge-illiquid-valuation/
├── README.md              # Architecture overview, execution flow, and run commands
├── SUBMISSION.md          # Concise (<800-word) engineering report
├── Dockerfile             # Reproducible Python 3.12 production container
├── Makefile               # One-command install, test, benchmark, and run targets
├── vercel.json            # Vercel Python serverless + static CDN routing config
├── requirements.txt       # Pinned Vercel Python runtime dependencies
├── api/
│   ├── health.py          # Vercel Serverless GET /api/health
│   ├── value.py           # Vercel Serverless POST /api/value
│   └── benchmark.py       # Vercel Serverless GET /api/benchmark
├── public/
│   └── index.html         # Interactive Valuation & Conformal Calibration Web Dashboard
├── pyproject.toml         # Project metadata and pinned runtime dependencies
├── requirements.lock      # Exact locked package versions
├── src/yubi_valuation/
│   ├── types.py           # BondSpec, MarketObservation, ConfidenceInterval, ValuationResult
│   ├── fixed_income.py    # Day-count conventions, schedules, YTM/DV01/convexity, callable cap
│   ├── yield_curve.py     # Constrained Nelson-Siegel-Svensson sovereign curve fitter
│   ├── spread_model.py    # Huber-IRLS Bayesian Ridge + N_eff comparable kernel
│   ├── calibration.py     # Mondrian normalized conformal calibrator & PIT/Winkler/CRPS diagnostics
│   ├── pipeline.py        # End-to-end IlliquidValuationEngine orchestrator
│   ├── simulator.py       # Multi-sector fixed-income & stale/contaminated quote simulator
│   ├── benchmark.py       # Latency, throughput, and probabilistic calibration benchmark
│   └── cli.py             # CLI (`run`, `benchmark`, `score-csv`)
└── tests/
    ├── test_fixed_income_invariants.py
    ├── test_yield_curve_invariants.py
    └── test_calibration_invariants.py
```

---

## Architectural Execution Flow

1. **Sovereign Curve Fit (`yield_curve.py`):** Fits a constrained NSS zero-rate curve ensuring positive zero/forward rates and monotonically decreasing discount factors $P(0, t)$.
2. **Disjoint Train/Calibration Split (`pipeline.py`):** Splits market observations into a training set (75%) and a strictly disjoint conformal calibration set (25%).
3. **Two-Stage Spread Inference (`spread_model.py`):**
   - **Stage 1 (Bayesian Ridge + Huber IRLS):** Fits structural credit factors in $\log(s)$ space with time-decay and bid-ask quality weights, yielding posterior mean $\mu_{\text{prior}}$ and epistemic covariance $\Sigma_{\text{post}}$.
   - **Stage 2 (Comparable Kernel):** Computes similarity weights across rating, log-tenor, seniority, sector, and issuer boost, blending local residuals via effective sample size $\gamma = N_{\text{eff}} / (N_{\text{eff}} + \kappa)$ and adding diffusive staleness uncertainty $\sigma_{\text{drift}}\sqrt{\Delta t_{\text{stale}}}$.
4. **Mondrian Conformal Calibration (`calibration.py`):** Computes normalized nonconformity scores $R_i = |z_i - \hat{z}_i| / \hat{\sigma}_{\text{raw}}(x_i)$ stratified across `LIQUID`, `SEMI_LIQUID`, and `ILLIQUID` regimes for finite-sample coverage guarantees at 50%, 80%, 90%, and 95%.
5. **Nonlinear Price & Risk Propagation (`fixed_income.py`):** Maps spread bounds $[s_L, s_U]$ through exact discounted cash flows (with `ACT/365`, `ACT/360`, `ACT/ACT`, `30/360`, and callable yield-to-worst ceiling) to output dirty/clean price, accrued interest, duration, DV01, convexity, and calibrated price intervals.

---

## One-Command Execution

### Local Python (Windows / Linux / macOS)
```powershell
# Run automated unit, invariant, and adversarial test suite + 1,000-bond end-to-end valuation
python -m pip install -r requirements.lock
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v; python -m yubi_valuation.cli run --n-bonds 1000 --seed 42
```

Or on Linux/macOS with `make`:
```bash
make install
make test
make run
```

### Docker (Production Container)
```bash
docker build -t yubi-illiquid-valuation .
docker run --rm yubi-illiquid-valuation
```

### Scoring External CSV Data
```bash
python -m yubi_valuation.cli score-csv --input-csv path/to/observations.csv --val-date 2026-06-15
```
