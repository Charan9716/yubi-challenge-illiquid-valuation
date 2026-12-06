# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

A fast, reliable pricing engine for bonds that do not trade often (illiquid fixed-income assets). Instead of outputting only a single guessed price, it estimates both a **fair price** and **honest confidence ranges** (50%, 80%, 90%, and 95%) that widen automatically when market data is old, noisy, or missing.

**Live Web Dashboard (Vercel):** https://yubi-challenge-illiquid-valuation.vercel.app

---

## What This Project Does (In Simple Words)

1. **Builds a safe baseline interest-rate curve (`yield_curve.py`):** Uses government bond rates to draw a smooth risk-free rate curve across all maturities (from 3 months to 30 years).
2. **Splits past market trades cleanly (`pipeline.py`):** Uses 75% of recent bond trades to learn pricing patterns and holds back 25% strictly to check and calibrate how wide the uncertainty ranges should be.
3. **Estimates the bond's extra risk spread (`spread_model.py`):**
   - **Step 1 (Big-picture model):** Learns how credit rating, time to maturity, sector, seniority, and bond size affect credit spreads, while ignoring rare bad/outlier trades.
   - **Step 2 (Similar-bond lookup):** Looks for similar bonds (same issuer, rating, sector, and maturity) and gives higher weight to fresher quotes. If a bond has not traded for many days, it safely leans on the big-picture model and widens the uncertainty.
4. **Calibrates honest confidence ranges (`calibration.py`):** Checks how wrong the model was on the 25% held-out trades, separately for **Liquid**, **Semi-Liquid**, and **Illiquid** bonds, so the 90% range truly covers ~90% of real prices.
5. **Converts spread into exact bond price and risk (`fixed_income.py`):** Computes exact coupon dates, accrued interest, clean/dirty price, yield, duration, DV01, convexity, and callable price limits—turning spread ranges into exact price ranges.

---

## Repository Structure

```text
yubi-challenge-illiquid-valuation/
├── README.md              # Simple project guide and run commands
├── SUBMISSION.md          # Concise (<800-word) technical report
├── Dockerfile             # Production Python 3.12 container setup
├── Makefile               # Shortcut commands (install, test, run, benchmark)
├── vercel.json            # Vercel serverless deployment configuration
├── requirements.txt       # Pinned packages for Vercel
├── requirements.lock      # Exact locked package versions for reproducibility
├── pyproject.toml         # Project config and Vercel entrypoint
├── api/
│   └── index.py           # Vercel web API (/api/health, /api/value, /api/benchmark)
├── public/
│   └── index.html         # Interactive web dashboard UI
├── src/yubi_valuation/
│   ├── types.py           # Data models (BondSpec, MarketObservation, ValuationResult)
│   ├── fixed_income.py    # Bond cash flows, day-count math, yield, duration, DV01, convexity
│   ├── yield_curve.py    # Smooth government yield curve fitter
│   ├── spread_model.py    # Credit spread model + similar-bond weighting
│   ├── calibration.py    # Confidence interval calibration and accuracy checks
│   ├── pipeline.py        # Main valuation engine tying all steps together
│   ├── simulator.py       # Synthetic bond market generator with stale & noisy quotes
│   ├── benchmark.py       # Speed, accuracy, and coverage benchmarking
│   ├── web_api.py         # JSON request handlers for the web dashboard
│   └── cli.py             # Command-line tool (`run`, `benchmark`, `score-csv`)
└── tests/
    ├── test_fixed_income_invariants.py  # Financial math & bond pricing checks
    ├── test_yield_curve_invariants.py   # Yield curve smoothness & positivity checks
    ├── test_calibration_invariants.py   # Coverage, monotonicity & outlier checks
    ├── test_stress_and_cli.py           # Market shock, CSV & CLI checks
    └── test_api.py                      # Web API & routing checks
```

---

## How to Run (One-Command Execution)

### Local Python (Windows PowerShell)
```powershell
python -m pip install -r requirements.lock
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v; python -m yubi_valuation.cli run --n-bonds 1000 --seed 42
```

### Linux / macOS (`make`)
```bash
make install
make test
make run
```

### Docker
```bash
docker build -t yubi-illiquid-valuation .
docker run --rm yubi-illiquid-valuation
```

### Score Your Own CSV File
```bash
python -m yubi_valuation.cli score-csv --input-csv path/to/observations.csv --val-date 2026-06-15
```
