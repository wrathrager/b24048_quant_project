# Asset Index for Paper

## Key Tables (`results/tables`)
- `risk_metrics_comparison.csv`
- `risk_metrics_comparison_99.csv`
- `model_comparison_95.csv`
- `model_comparison_99.csv`
- `option_a_normal_vs_student_t_99.csv`
- `option_b_hs_vs_gan_99.csv`
- `summary_statistics.csv`
- `tail_risk_statistics.csv`
- `dataset_correlation.csv`
- `rolling_risk_summary_60d.csv`
- `backtesting_var_95.csv`
- `backtesting_var_99.csv`
- `portfolio_weights.csv`
- `portfolio_performance_train.csv`
- `portfolio_performance_test.csv`
- `deep_gan_summary.csv`
- `deep_gan_per_tenor_errors.csv`
- `deep_gan_vs_student_ganlike_risk.csv`
- `deep_gan_walkforward_block_results.csv`
- `deep_gan_walkforward_summary.csv`
- `deep_gan_walkforward_risk_errors_summary.csv`
- `risk_managed_strategy_performance.csv`

## Key Plots (`results/plots`)
- `timeseries_bitcoin.png`
- `timeseries_nifty_50.png`
- `timeseries_yield_curve.png`
- `distribution_bitcoin.png`
- `distribution_nifty_50.png`
- `distribution_yield_curve.png`
- `rolling_vol_30_bitcoin.png`
- `rolling_vol_30_nifty_50.png`
- `rolling_vol_30_yield_curve.png`
- `rolling_var_cvar_60_bitcoin.png`
- `rolling_var_cvar_60_nifty_50.png`
- `rolling_var_cvar_60_yield_curve.png`
- `bars_model_metrics_95.png`
- `bars_model_metrics_99.png`
- `heatmap_cvar_minus_var_95.png`
- `heatmap_cvar_minus_var_99.png`
- `option_a_tail_penalty_99.png`
- `option_b_hs_vs_gan_cvar_99.png`
- `correlation_heatmap.png`
- `portfolio_cumulative_growth_test.png`
- `portfolio_drawdowns_test.png`
- `portfolio_weights.png`
- `deep_gan_training_losses.png`
- `deep_gan_yield_image_analogy.png`
- `deep_gan_distribution_comparison.png`
- `deep_gan_walkforward_rmse.png`
- `deep_gan_walkforward_cvar_error.png`
- `risk_managed_strategy_cumulative.png`
- `risk_managed_strategy_leverage.png`

## Recommended Picks for Report Sections
1. Intro/Theory: `distribution_*.png` + `risk_metrics_comparison_99.csv`
2. Models/Experiments: `bars_model_metrics_95.png`, `bars_model_metrics_99.png`
3. Option A: `option_a_tail_penalty_99.png` + `option_a_normal_vs_student_t_99.csv`
4. Option B: `option_b_hs_vs_gan_cvar_99.png` + `option_b_hs_vs_gan_99.csv`
5. Results/Conclusion: `heatmap_cvar_minus_var_99.png`, `backtesting_var_95.csv`
