# Financial Risk Modeling for Tail-Aware Quant Risk: VaR vs CVaR vs Semivariance

This repository delivers a complete multi-asset risk modeling study designed for academic presentation and publication-oriented discussion.

Core question: is VaR alone sufficient for downside risk, or do CVaR and semivariance provide a more realistic and decision-useful view under heavy tails and stress?

Short answer from this project: CVaR and semivariance add critical information that VaR misses, especially in extreme regimes.

## 1. Project Motivation and Research Objective

### Problem
VaR is widely used because it is simple, but it only gives a threshold loss. It does not tell us how severe losses are once that threshold is breached.

### Objective
Build, compare, and validate tail-risk estimation across:
- Equity index returns (NIFTY 50)
- Crypto returns (BTC-USD)
- Interest-rate returns (US Treasury yield curve)

Using:
- VaR
- CVaR (Expected Shortfall)
- Semivariance

Across models:
- Historical Simulation (HS)
- GARCH-style conditional volatility simulation
- Student-t heavy-tail simulation
- GAN-like synthetic tail generator
- Deep GAN yield-curve model with walk-forward retraining

## 2. Main Contributions (What You Built)

1. End-to-end quant risk pipeline from raw data to report assets.
2. Unified multi-asset benchmark comparing VaR/CVaR/semivariance at 95% and 99%.
3. Heavy-tail experiment (Option A): Normal vs Student-t for tail penalty analysis.
4. Synthetic-tail experiment (Option B): HS vs GAN-like for conservative tail capture.
5. Formal VaR backtesting (exception rates + Kupiec LR POF).
6. Portfolio optimization using different risk objectives (mean-variance, mean-CVaR, mean-semivariance).
7. Risk-managed trading strategy comparison (VaR/CVaR/semivariance overlays).
8. Deep GAN forecasting on yield-curve returns.
9. Walk-forward deep GAN retraining across Yield Curve, NIFTY, BTC.
10. Auto-generated report tables/plots and notebook suite for reproducibility.

## 3. Why This Work Is Novel (Relative to Intro Quant Projects)

This is not a single-metric or single-dataset VaR exercise. Novel aspects include:

1. Cross-asset stress perspective in one framework (equity + crypto + rates).
2. Simultaneous comparison of classical, parametric heavy-tail, and generative approaches.
3. Explicit tail-severity analysis using CVaR minus VaR, not only VaR levels.
4. Integration of risk measurement with allocation and strategy layers.
5. Walk-forward deep-learning validation instead of one-shot in-sample claims.

## 4. Theory Snapshot (Defense-Ready)

- VaR(alpha): quantile cutoff at confidence alpha.
- CVaR(alpha): expected loss conditional on being beyond VaR.
- Semivariance: downside-only dispersion relative to target return.

Interpretation used in this project:
- If CVaR > VaR, tail losses beyond threshold are materially worse.
- Larger (CVaR - VaR) implies more severe downside tail behavior.
- Semivariance complements CVaR by measuring downside volatility concentration.

## 5. Experimental Design

### Datasets
- NIFTY 50 (`^NSEI`)
- Bitcoin (`BTC-USD`)
- US Treasury Yield Curve

### Key Experiments
1. Base risk metrics at 95% and 99%.
2. Model comparison across HS, GARCH, Student-t, GAN-like.
3. Option A: Normal vs Student-t tail penalty at 99%.
4. Option B: HS vs GAN-like tail conservativeness at 99%.
5. VaR backtesting (95% and 99%).
6. Portfolio optimization (train/test).
7. Risk-managed strategy performance comparison.
8. Deep GAN yield-curve forecasting.
9. Deep GAN walk-forward multi-asset stress check.

## 6. Key Results (Concrete Evidence)

### A. Core 99% tail-risk evidence (model comparison)
From `results/tables/model_comparison_99.csv`:
- Bitcoin Student-t: VaR = 0.1192, CVaR = 0.2164, gap = 0.0972.
- Bitcoin HS: VaR = 0.1080, CVaR = 0.1486, gap = 0.0406.
- Yield Curve GAN-like: VaR = 0.3184, CVaR = 0.4504, gap = 0.1320.

Interpretation: CVaR is consistently above VaR and the gap can be very large in stressed/tail-aware models.

### B. Option A (Heavy-tail test)
From `results/tables/option_a_normal_vs_student_t_99.csv`:
- BTC Normal gap = 0.0125 vs Student-t gap = 0.0972.
- NIFTY Normal gap = 0.0036 vs Student-t gap = 0.0086.

Interpretation: heavy-tail assumptions dramatically increase expected tail loss beyond VaR.

### C. Option B (GAN tail-awareness test)
From `results/tables/option_b_hs_vs_gan_99.csv`:
- BTC HS gap = 0.0406 vs GAN gap = 0.0672.
- NIFTY HS gap = 0.0154 vs GAN gap = 0.0210.
- Yield HS gap = 0.0983 vs GAN gap = 0.1320.

Interpretation: GAN-like synthetic tails produce more conservative and stress-aware risk estimates.

### D. VaR backtesting quality
From `results/tables/backtesting_var_99.csv`:
- HS exception rates are close to nominal 1% (e.g., BTC 0.0101, NIFTY 0.0101).
- Some models are too aggressive or too conservative (e.g., GARCH/BTC 0.0438, GAN/BTC 0.0036).

Interpretation: this validates the need for model calibration and shows HS baseline stability for VaR coverage.

### E. Portfolio optimization test performance
From `results/tables/portfolio_performance_test.csv`:
- Mean-CVaR portfolio: total return 0.4469, max drawdown -0.1001.
- Mean-semivariance portfolio: total return 0.3494, max drawdown -0.0791.
- Mean-variance portfolio: total return 0.2985, max drawdown -0.0638.

Interpretation: downside-aware objectives provide competitive risk-return tradeoffs and useful alternatives to pure variance.

### F. Risk-managed strategy comparison
From `results/tables/risk_managed_strategy_performance.csv`:
- Semivariance-managed strategy has highest total return (6.3543) and highest Sharpe-like (0.8776).
- CVaR-managed strategy has materially lower max drawdown (-0.4995) vs baseline (-0.8848).

Interpretation: risk controls can materially change drawdown and return profile; choice depends on mandate.

### G. Deep GAN + walk-forward evidence
From `results/tables/deep_gan_summary.csv`:
- Yield-curve forecast overall RMSE = 0.1903, MAE = 0.1331 (test window 2020-01-02 to 2023-12-29).

From `results/tables/deep_gan_walkforward_summary.csv`:
- Walk-forward blocks executed across BTC, NIFTY, YieldCurve with blockwise RMSE/MAE and CVaR diagnostics.

Interpretation: project includes out-of-sample and rolling validation, strengthening rigor.

## 7. Publishability Argument (How to Defend)

This project is publishable in student research / applied-finance venues because it has:

1. A clear research gap (VaR threshold blindness).
2. A focused hypothesis (CVaR + semivariance provide superior downside insight).
3. Multi-dataset, multi-model empirical validation.
4. Statistical backtesting of risk model behavior.
5. Additional applied layers (portfolio + trading overlays).
6. Reproducible codebase, tables, and plots.

Suggested paper angle:
- "Tail-Aware Multi-Asset Risk Modeling: Empirical Comparison of VaR, CVaR, and Semivariance with Heavy-Tail and Generative Extensions"

## 8. Validation and Defense Checklist (For Presentation Q&A)

If asked "How do you validate?":
1. Show 95%/99% risk tables and CVaR-VaR gaps.
2. Show Option A (Normal vs Student-t) as tail-sensitivity proof.
3. Show Option B (HS vs GAN-like) as synthetic-tail conservativeness proof.
4. Show VaR exception rates + Kupiec LR POF.
5. Show out-of-sample portfolio and strategy results.
6. Show walk-forward deep GAN summaries.

If asked "What is your strongest claim?":
- VaR alone is insufficient for tail-sensitive decisions; CVaR and semivariance provide actionable downside structure across assets.

If asked "What are limitations?":
- Model sensitivity to regime shifts and hyperparameters.
- No transaction-cost/slippage layer in strategy outputs.
- GAN-like/Deep GAN outputs need further calibration for production deployment.

## 9. Repository Structure

- `data/raw/` raw downloaded data
- `data/processed/` processed return series
- `src/` core modules
- `src/models/` HS, GARCH, Student-t, GAN-like, Deep GAN implementations
- `src/evaluation/` experiments, backtests, report asset generators
- `results/tables/` all output tables
- `results/plots/` all generated plots
- `notebooks/` runnable notebook suite
- `report/` report drafts and narrative

## 10. Reproducibility: Run Pipeline

```bash
# 0) Optional data refresh
python scripts/fetch_data.py

# 1) preprocess
python -c "from src.preprocessing import process_all_datasets; process_all_datasets()"

# 2) base metrics
python src/evaluation/metrics.py

# 3) core experiments
python src/evaluation/run_experiments.py

# 4) extra experiments
python src/evaluation/run_portfolio_optimization.py
python src/evaluation/run_deep_gan_experiment.py
python src/evaluation/run_risk_managed_strategy.py
python src/evaluation/run_deep_gan_walkforward.py

# 5) report assets
python src/evaluation/generate_report_assets.py
python src/evaluation/create_notebooks.py
```

## 11. Exact Output Files for Slides or Paper Drafting

Primary tables:
- `results/tables/risk_metrics_comparison.csv`
- `results/tables/risk_metrics_comparison_99.csv`
- `results/tables/model_comparison_95.csv`
- `results/tables/model_comparison_99.csv`
- `results/tables/option_a_normal_vs_student_t_99.csv`
- `results/tables/option_b_hs_vs_gan_99.csv`
- `results/tables/backtesting_var_95.csv`
- `results/tables/backtesting_var_99.csv`
- `results/tables/portfolio_performance_test.csv`
- `results/tables/risk_managed_strategy_performance.csv`
- `results/tables/deep_gan_summary.csv`
- `results/tables/deep_gan_walkforward_summary.csv`

Supporting tables:
- `results/tables/summary_statistics.csv`
- `results/tables/tail_risk_statistics.csv`
- `results/tables/dataset_correlation.csv`
- `results/tables/rolling_risk_summary_60d.csv`
- `results/tables/crisis_comparison_99.csv`
- `results/tables/deep_gan_per_tenor_errors.csv`
- `results/tables/deep_gan_vs_student_ganlike_risk.csv`
- `results/tables/deep_gan_walkforward_block_results.csv`
- `results/tables/deep_gan_walkforward_risk_errors_summary.csv`

Plots:
- `results/plots/*.png`

## 12. Final Conclusion

Across assets, models, and confidence levels, this project shows that:
1. VaR is necessary but not sufficient.
2. CVaR captures tail severity VaR omits.
3. Semivariance adds practical downside-risk context.
4. Heavy-tail and generative approaches reveal additional hidden downside.

Recommended practice from this work: report VaR, CVaR, and semivariance together, with CVaR prioritized for stress-sensitive risk decisions.