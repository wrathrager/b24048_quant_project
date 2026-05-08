# Financial Risk Modeling Report Draft

## 1. Intro (VaR Problem)
VaR is a useful first-pass risk threshold, but it does not measure loss severity once the threshold is breached. In stressed markets this limitation can materially understate downside exposure.

Research question: does CVaR and semivariance provide a better downside-risk view than VaR across equities, crypto, and rates?

## 2. Theory (CVaR + Semivariance)
- `VaR(alpha)`: lower-tail quantile at confidence `alpha`.
- `CVaR(alpha)`: conditional expected loss beyond VaR.
- `Semivariance`: mean squared downside deviation relative to target return.

Interpretation:
- `CVaR > VaR` reflects tail severity beyond the cutoff point.
- Larger `CVaR - VaR` indicates fatter or more severe left tails.

## 3. Models (HS, GARCH, Student-t, GAN-like)
- `HS`: empirical non-parametric baseline.
- `GARCH`: conditional heteroskedastic volatility model for one-step risk simulation.
- `Student-t`: heavy-tail parametric simulation.
- `GAN-like`: tail-focused synthetic sampler for stress-style tail augmentation.

## 4. Experiments
### 4.1 Base metrics (95% and 99%)
Use:
- `results/tables/risk_metrics_comparison.csv`
- `results/tables/risk_metrics_comparison_99.csv`

### 4.2 Model comparison
Use:
- `results/tables/model_comparison_95.csv`
- `results/tables/model_comparison_99.csv`

### 4.3 Option A (best): CVaR vs VaR under heavy tails
Use:
- `results/tables/option_a_normal_vs_student_t_99.csv`

Key expected pattern: Student-t should show larger tail penalty (`CVaR - VaR`) vs Normal.

### 4.4 Option B: GAN improves tail-risk estimation
Use:
- `results/tables/option_b_hs_vs_gan_99.csv`

Key expected pattern: GAN-like tail sampler should produce more conservative tail estimates than plain HS.

## 5. Results
Observations from generated tables:
- Across model comparison at 95%, `CVaR > VaR` in all rows.
- Bitcoin generally shows larger downside risk than NIFTY 50.
- Yield-curve returns show episodic large tail behavior in historical data.
- Tail-focused generators (Student-t/GAN-like) often increase the `CVaR - VaR` gap relative to simpler baselines.

## 6. Conclusion (CVaR Wins)
Main claim:
- VaR is insufficient alone for tail-risk-sensitive decisions.
- CVaR consistently captures information VaR drops.
- Semivariance adds downside-risk context that standard variance misses.

Practical recommendation:
- Report VaR, CVaR, and semivariance together, with emphasis on CVaR for stress and heavy-tail settings.
