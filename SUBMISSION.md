# Submission Report

**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Gedela Sri Charan  
**Institution & Roll Identifier:** Vellore Institute Of Technology | 23BCE9561  
**GitHub Repository Link:** https://github.com/Charan9716/yubi-challenge-illiquid-valuation  
**Target Commit Hash:** bb8ec38f78afabe9a3c4bfa49776090ba89fc676

---

## 1. Problem Definition
Non-actively traded fixed-income instruments (corporate bonds, NBFC paper, infrastructure debt) lack continuous order-book quotes. Marking these assets requires inferring fair credit spreads from sparse, stale, and noisy comparable prints while providing mathematically valid uncertainty bounds rather than uncalibrated point guesses. Under-estimating uncertainty masks illiquidity risk; uncalibrated intervals misprice tail exposure.

## 2. Solution Approach with Use Case
**User Workflow:**
1. Ingest sovereign benchmark yields and historical corporate quotes (`MarketObservation`).
2. Fit a continuous sovereign zero curve (`SovereignYieldCurve`).
3. Split market quotes into disjoint training (75%) and conformal calibration (25%) sets.
4. Call `IlliquidValuationEngine.value_bond(bond, val_date, days_since_last_trade)` to receive dirty/clean price, accrued interest, duration, DV01, convexity, spread decomposition, and 50%/80%/90%/95% confidence intervals.

**Design Trade-Off & Rationale:** We pair a parametric Bayesian Ridge prior with a non-parametric comparable kernel and Mondrian split conformal calibration instead of black-box deep ensembles. This delivers closed-form epistemic variance, strict finite-sample coverage guarantees, sub-2 ms p50 inference, and full auditability for fixed-income risk committees.

## 3. User Interface Design
The system exposes both a deterministic CLI (`yubi-val`: `run`, `benchmark`, `score-csv`) and an interactive Vercel-hosted Web Dashboard (`public/index.html` + `api/index.py` Python serverless API) featuring a real-time bond term-sheet pricer, staleness slider, SVG conformal fan charts, uncertainty decomposition bars, NSS yield-curve plot, and an out-of-sample stress-shock benchmark runner.

## 4. System Architecture & Technical Approach
- **Curve Layer (`yield_curve.py`):** Constrained Nelson-Siegel-Svensson (`scipy.optimize.least_squares` TRF) enforcing positive zero/forward rates and monotonic discount factors.
- **Fixed-Income Analytics (`fixed_income.py`):** Exact backward-aligned coupon schedules, `ACT/365`, `ACT/360`, `ACT/ACT`, `30/360` conventions, bracketed Brent YTM inversion, analytical DV01/convexity, and callable yield-to-worst ceilings.
- **Spread Inference (`spread_model.py`):** Models log-spread $z = \log(s)$ (guaranteeing $s > 0$) via 4-step Huber-IRLS Bayesian Ridge over rating, IG/HY kink, log-tenor, seniority, callability, log-size, and sector, weighted by time decay $e^{-\lambda \cdot \text{age}}$ and bid-ask quality. Stage 2 adds a vectorized comparable kernel weighted by effective sample size $N_{\text{eff}} = (\sum k_i)^2 / \sum k_i^2$. Total raw log-variance decomposes into epistemic ($x^T \Sigma_{\text{post}} x$), aleatoric, and diffusive staleness ($\sigma_{\text{drift}}^2 \Delta t_{\text{stale}}$) terms.
- **Calibration (`calibration.py`):** Mondrian normalized conformal prediction computes $R_i = |z_i - \hat{z}_i| / \hat{\sigma}_{\text{raw}}(x_i)$ stratified across `LIQUID`, `SEMI_LIQUID`, and `ILLIQUID` buckets, then propagates spread bounds $[s_L, s_U]$ nonlinearly through `price_bond` to preserve positive convexity asymmetry.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants Verified (`tests/`):** Strictly positive spreads/prices; clean + accrued = dirty; strict price-yield monotonicity and convexity; YTM round-trip accuracy $< 10^{-8}$; callable price $\le$ non-callable price; 100% nested interval coherence ($W_{50} \le W_{80} \le W_{90} \le W_{95}$); strictly monotonic uncertainty growth with staleness; out-of-sample conformal coverage within finite-sample tolerance.
- **Edge & Adversarial Tests:** Unseen issuers/sectors (graceful shrinkage to Bayesian prior), 365-day dark assets, and 15% fat-finger outlier quote contamination (mitigated by Huber IRLS). The fitted engine is stateless during read-only inference and thread-safe across concurrent batch requests.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11, Python 3.12.1, NumPy 2.5.5, SciPy 1.18.1 (`seed=42`, 750 train/cal observations, 250 out-of-sample bonds, 3% quote outlier contamination, staleness up to 180 days):
- **Latency & Throughput:** Fit `38.32 ms`; inference `296.83 ms` (`842.2 bonds/s`); `p50=0.982 ms`, `p95=2.699 ms`, `p99=3.448 ms`.
- **Point & Probabilistic Accuracy:** Spread MAE `12.43 bps` (RMSE `17.86 bps`), Price MAE `0.672` (RMSE `1.036`), Winkler@90 `4.135`, CRPS `0.0774`, ECE `0.0455`.
- **Empirical Coverage:** 50% $\rightarrow$ `48.40%`, 80% $\rightarrow$ `86.00%`, 90% $\rightarrow$ `95.60%`, 95% $\rightarrow$ `100.00%` (`ILLIQUID` 90% coverage: `92.86%`). Under 2.0× credit shock: ECE `0.0465`, 90% coverage `95.60%`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Exact nonlinear cash-flow discounting per confidence bound prioritizes convexity precision over pure vectorized linear-DV01 approximation. Modeling in log-spread space enforces positivity and multiplicative heteroscedasticity at the cost of slight conservative upper-tail width on small Mondrian strata.
- **10× Scale Bottlenecks & Remediation:** At 10× universe size (10,000+ comparable quotes), Stage-2 $O(N)$ dense kernel evaluation per bond becomes the primary bottleneck. Remediation: pre-index comparables via Ball-Tree / FAISS over standardized rating-tenor-sector embeddings (`O(log N)` lookup) and batch-vectorize cash-flow discounting across NumPy 2D tensors.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini 4 Hydrogen (Antigravity coding agent).
- **Diagnosed Flaw & Fix:** An initial symmetric additive interval formulation in price space ($\hat{P} \pm q \cdot \text{DV01} \cdot \sigma_{\text{bps}}$) violates fixed-income convexity asymmetry, allows negative credit spreads on high-grade short bonds under 95% intervals, and ignores call-price ceilings. Diagnosed the geometric mismatch and refactored calibration into normalized log-spread space with exact nonlinear yield-to-price inversion (`spread_upper -> price_lower`, `spread_lower -> price_upper`) through `price_bond`, preserving positivity, convexity curvature, and callable caps by construction.
