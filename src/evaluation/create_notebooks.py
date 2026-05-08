"""Populate project notebooks with runnable analysis templates."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def _nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def _write_notebook(path: Path, cells: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_nb(cells), indent=2), encoding="utf-8")


def create_all_notebooks() -> None:
    n1 = NOTEBOOKS_DIR / "01_data_exploration.ipynb"
    _write_notebook(
        n1,
        [
            _md("# 01 Data Exploration\nLoad processed returns and inspect distributions."),
            _code(
                "import pandas as pd\n"
                "from pathlib import Path\n"
                "root = Path('..').resolve()\n"
                "files = {\n"
                "    'NIFTY 50': root / 'data/processed/returns_nifty.csv',\n"
                "    'Bitcoin': root / 'data/processed/returns_btc.csv',\n"
                "    'Yield Curve': root / 'data/processed/returns_yield.csv',\n"
                "}\n"
                "dfs = {k: pd.read_csv(v) for k, v in files.items()}\n"
                "{k: df.shape for k, df in dfs.items()}\n"
            ),
            _code(
                "import matplotlib.pyplot as plt\n"
                "for name, df in dfs.items():\n"
                "    s = pd.to_numeric(df['log_return'], errors='coerce').dropna()\n"
                "    s.plot(kind='hist', bins=50, alpha=0.6, title=f'{name} return distribution')\n"
                "    plt.show()\n"
            ),
        ],
    )

    n2 = NOTEBOOKS_DIR / "02_risk_measures.ipynb"
    _write_notebook(
        n2,
        [
            _md("# 02 Risk Measures\nCompute VaR, CVaR, and semivariance from processed returns."),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "import pandas as pd\n"
                "from src.risk_metrics import compute_risk_metrics\n"
            ),
            _code(
                "files = {\n"
                "    'NIFTY 50': '../data/processed/returns_nifty.csv',\n"
                "    'Bitcoin': '../data/processed/returns_btc.csv',\n"
                "    'Yield Curve': '../data/processed/returns_yield.csv',\n"
                "}\n"
                "rows = []\n"
                "for name, f in files.items():\n"
                "    r = pd.to_numeric(pd.read_csv(f)['log_return'], errors='coerce').dropna()\n"
                "    m95 = compute_risk_metrics(r, confidence_level=0.95)\n"
                "    m99 = compute_risk_metrics(r, confidence_level=0.99)\n"
                "    rows.append({'Dataset': name, 'VaR95': m95['VaR'], 'CVaR95': m95['CVaR'], 'VaR99': m99['VaR'], 'CVaR99': m99['CVaR']})\n"
                "pd.DataFrame(rows)\n"
            ),
        ],
    )

    n3 = NOTEBOOKS_DIR / "03_models_HS_GARCH.ipynb"
    _write_notebook(
        n3,
        [
            _md("# 03 HS and GARCH Models"),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "import pandas as pd\n"
                "from src.models.historical_simulation import estimate_hs_risk\n"
                "from src.models.garch_model import estimate_garch_risk\n"
            ),
            _code(
                "r = pd.to_numeric(pd.read_csv('../data/processed/returns_btc.csv')['log_return'], errors='coerce').dropna()\n"
                "hs = estimate_hs_risk(r, confidence_level=0.99)\n"
                "garch = estimate_garch_risk(r, confidence_level=0.99)\n"
                "hs, garch\n"
            ),
        ],
    )

    n4 = NOTEBOOKS_DIR / "04_heavy_tail_studentT.ipynb"
    _write_notebook(
        n4,
        [
            _md("# 04 Heavy-Tail Experiment (Option A)\nNormal vs Student-t at 99%."),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "import pandas as pd\n"
                "from src.evaluation.run_experiments import build_option_a_table\n"
                "build_option_a_table(confidence_level=0.99)\n"
            ),
        ],
    )

    n5 = NOTEBOOKS_DIR / "05_GAN_experiment.ipynb"
    _write_notebook(
        n5,
        [
            _md("# 05 GAN-like Tail Experiment (Option B)\nCompare HS vs GAN-like at 99%."),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.evaluation.run_experiments import build_option_b_table\n"
                "build_option_b_table(confidence_level=0.99)\n"
            ),
        ],
    )

    n6 = NOTEBOOKS_DIR / "06_results_visualization.ipynb"
    _write_notebook(
        n6,
        [
            _md("# 06 Results Visualization\nGenerate all tables and plots for the paper."),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.evaluation.generate_report_assets import generate_all_assets\n"
                "generate_all_assets()\n"
            ),
            _code(
                "import pandas as pd\n"
                "pd.read_csv('../results/tables/summary_statistics.csv').head()\n"
            ),
        ],
    )

    n7 = NOTEBOOKS_DIR / "07_crisis_analysis.ipynb"
    _write_notebook(
        n7,
        [
            _md(
                "# 07 Crisis Analysis\n"
                "Compare VaR vs CVaR behavior in crisis windows (2008 and COVID).\n\n"
                "This notebook computes:\n"
                "- Window-specific VaR/CVaR/semivariance\n"
                "- VaR breach frequency\n"
                "- Mean breach severity beyond VaR\n"
                "- Plots for crisis-period returns with VaR/CVaR overlays"
            ),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                "import matplotlib.pyplot as plt\n"
                "\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.risk_metrics import compute_risk_metrics\n"
            ),
            _code(
                "files = {\n"
                "    'NIFTY 50': '../data/processed/returns_nifty.csv',\n"
                "    'Bitcoin': '../data/processed/returns_btc.csv',\n"
                "    'Yield Curve': '../data/processed/returns_yield.csv',\n"
                "}\n"
                "\n"
                "crisis_windows = {\n"
                "    'GFC_2008': ('2008-09-01', '2009-06-30'),\n"
                "    'COVID_2020': ('2020-02-15', '2020-06-30'),\n"
                "}\n"
                "\n"
                "datasets = {}\n"
                "for name, path in files.items():\n"
                "    df = pd.read_csv(path)\n"
                "    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')\n"
                "    df['log_return'] = pd.to_numeric(df['log_return'], errors='coerce')\n"
                "    df = df.dropna(subset=['Date', 'log_return']).sort_values('Date').reset_index(drop=True)\n"
                "    datasets[name] = df\n"
                "\n"
                "{k: (v['Date'].min().date(), v['Date'].max().date(), len(v)) for k, v in datasets.items()}\n"
            ),
            _code(
                "def crisis_metrics(df, start, end, confidence_level=0.99):\n"
                "    w = df[(df['Date'] >= pd.Timestamp(start)) & (df['Date'] <= pd.Timestamp(end))].copy()\n"
                "    if w.empty or len(w) < 20:\n"
                "        return None\n"
                "    r = w['log_return']\n"
                "    m = compute_risk_metrics(r, confidence_level=confidence_level)\n"
                "    var = float(m['VaR'])\n"
                "    losses = -r\n"
                "    breaches = losses > var\n"
                "    breach_count = int(breaches.sum())\n"
                "    breach_rate = float(breaches.mean())\n"
                "    mean_breach_severity = float((losses[breaches] - var).mean()) if breach_count > 0 else 0.0\n"
                "    empirical_tail_loss = float(losses[breaches].mean()) if breach_count > 0 else float(losses.max())\n"
                "    var_gap = float(empirical_tail_loss - m['VaR'])\n"
                "    cvar_gap = float(empirical_tail_loss - m['CVaR'])\n"
                "    return {\n"
                "        'Observations': int(len(w)),\n"
                "        'VaR': float(m['VaR']),\n"
                "        'CVaR': float(m['CVaR']),\n"
                "        'Semivariance': float(m['Semivariance']),\n"
                "        'CVaR_minus_VaR': float(m['CVaR'] - m['VaR']),\n"
                "        'VaR_Breach_Count': breach_count,\n"
                "        'VaR_Breach_Rate': breach_rate,\n"
                "        'Mean_Breach_Severity': mean_breach_severity,\n"
                "        'Empirical_Tail_Loss': empirical_tail_loss,\n"
                "        'Tail_Gap_VaR': var_gap,\n"
                "        'Tail_Gap_CVaR': cvar_gap,\n"
                "    }\n"
            ),
            _code(
                "rows = []\n"
                "for dataset_name, df in datasets.items():\n"
                "    for crisis_name, (start, end) in crisis_windows.items():\n"
                "        res = crisis_metrics(df, start, end, confidence_level=0.99)\n"
                "        if res is None:\n"
                "            rows.append({'Dataset': dataset_name, 'Crisis': crisis_name, 'Status': 'Insufficient/Unavailable data'})\n"
                "        else:\n"
                "            rows.append({'Dataset': dataset_name, 'Crisis': crisis_name, 'Status': 'OK', **res})\n"
                "\n"
                "crisis_table = pd.DataFrame(rows)\n"
                "crisis_table\n"
            ),
            _code(
                "out = Path('../results/tables')\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "crisis_table.to_csv(out / 'crisis_comparison_99.csv', index=False)\n"
                "print('Saved:', out / 'crisis_comparison_99.csv')\n"
            ),
            _code(
                "plot_dir = Path('../results/plots')\n"
                "plot_dir.mkdir(parents=True, exist_ok=True)\n"
                "\n"
                "for dataset_name, df in datasets.items():\n"
                "    for crisis_name, (start, end) in crisis_windows.items():\n"
                "        w = df[(df['Date'] >= pd.Timestamp(start)) & (df['Date'] <= pd.Timestamp(end))].copy()\n"
                "        if len(w) < 20:\n"
                "            continue\n"
                "        m = compute_risk_metrics(w['log_return'], confidence_level=0.99)\n"
                "        plt.figure(figsize=(10, 4))\n"
                "        plt.plot(w['Date'], w['log_return'], linewidth=1.0, label='Returns')\n"
                "        plt.axhline(-m['VaR'], color='orange', linestyle='--', label='-VaR 99%')\n"
                "        plt.axhline(-m['CVaR'], color='red', linestyle='--', label='-CVaR 99%')\n"
                "        plt.title(f'{dataset_name} | {crisis_name} | Returns vs VaR/CVaR')\n"
                "        plt.xlabel('Date')\n"
                "        plt.ylabel('Log Return')\n"
                "        plt.legend()\n"
                "        plt.tight_layout()\n"
                "        file_name = f\"crisis_overlay_{dataset_name.lower().replace(' ', '_')}_{crisis_name.lower()}.png\"\n"
                "        plt.savefig(plot_dir / file_name, dpi=180)\n"
                "        plt.close()\n"
                "\n"
                "print('Saved crisis plots to', plot_dir)\n"
            ),
            _md(
                "## Interpretation Guide for Paper\n"
                "- `CVaR_minus_VaR`: larger values indicate heavier tails.\n"
                "- `Mean_Breach_Severity`: average extent of losses beyond VaR.\n"
                "- Compare `Tail_Gap_VaR` vs `Tail_Gap_CVaR`: CVaR should usually be closer to realized tail losses.\n"
                "- If a crisis row is marked unavailable, state data coverage limitations explicitly."
            ),
        ],
    )

    n8 = NOTEBOOKS_DIR / "08_portfolio_optimization.ipynb"
    _write_notebook(
        n8,
        [
            _md(
                "# 08 Portfolio Optimization (Experiment 4)\n"
                "Build and compare:\n"
                "- Mean-Variance\n"
                "- Mean-CVaR\n"
                "- Mean-Semivariance\n\n"
                "Compare out-of-sample returns and drawdowns."
            ),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.evaluation.run_portfolio_optimization import run_portfolio_optimization_experiment\n"
                "outputs = run_portfolio_optimization_experiment(train_end='2022-12-31')\n"
                "outputs\n"
            ),
            _code(
                "import pandas as pd\n"
                "weights = pd.read_csv('../results/tables/portfolio_weights.csv')\n"
                "perf_test = pd.read_csv('../results/tables/portfolio_performance_test.csv')\n"
                "weights, perf_test\n"
            ),
            _code(
                "from IPython.display import Image, display\n"
                "display(Image('../results/plots/portfolio_cumulative_growth_test.png'))\n"
                "display(Image('../results/plots/portfolio_drawdowns_test.png'))\n"
                "display(Image('../results/plots/portfolio_weights.png'))\n"
            ),
        ],
    )

    n9 = NOTEBOOKS_DIR / "09_deep_gan_yield_curve.ipynb"
    _write_notebook(
        n9,
        [
            _md(
                "# 09 Deep GAN for Yield Curve Windows\n"
                "Window format: 20x9 (10-day condition -> 10-day target), inspired by image-style framing."
            ),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.evaluation.run_deep_gan_experiment import run_deep_gan_experiment\n"
                "outputs = run_deep_gan_experiment(split_date='2019-12-31', epochs=40, batch_size=64)\n"
                "outputs\n"
            ),
            _code(
                "import pandas as pd\n"
                "pd.read_csv('../results/tables/deep_gan_summary.csv')\n"
            ),
            _code(
                "import pandas as pd\n"
                "pd.read_csv('../results/tables/deep_gan_vs_student_ganlike_risk.csv')\n"
            ),
            _code(
                "from IPython.display import Image, display\n"
                "display(Image('../results/plots/deep_gan_training_losses.png'))\n"
                "display(Image('../results/plots/deep_gan_yield_image_analogy.png'))\n"
                "display(Image('../results/plots/deep_gan_distribution_comparison.png'))\n"
            ),
        ],
    )

    n10 = NOTEBOOKS_DIR / "10_risk_managed_sharpe.ipynb"
    _write_notebook(
        n10,
        [
            _md(
                "# 10 Risk-Managed Sharpe Experiment\n"
                "Test whether VaR/CVaR/Semivariance-based position sizing improves Sharpe-like performance."
            ),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.evaluation.run_risk_managed_strategy import run_risk_managed_strategy_experiment\n"
                "outputs = run_risk_managed_strategy_experiment(lookback=252, target_risk=0.02)\n"
                "outputs\n"
            ),
            _code(
                "import pandas as pd\n"
                "pd.read_csv('../results/tables/risk_managed_strategy_performance.csv')\n"
            ),
            _code(
                "from IPython.display import Image, display\n"
                "display(Image('../results/plots/risk_managed_strategy_cumulative.png'))\n"
                "display(Image('../results/plots/risk_managed_strategy_leverage.png'))\n"
            ),
        ],
    )

    n11 = NOTEBOOKS_DIR / "11_deep_gan_walkforward.ipynb"
    _write_notebook(
        n11,
        [
            _md(
                "# 11 Walk-Forward Deep GAN Retraining\n"
                "Expanding-window retraining, next-block testing across Yield, NIFTY, BTC."
            ),
            _code(
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path('..').resolve()))\n"
                "from src.evaluation.run_deep_gan_walkforward import run_deep_gan_walkforward\n"
                "outputs = run_deep_gan_walkforward(epochs=8, test_block=126, max_blocks=3)\n"
                "outputs\n"
            ),
            _code(
                "import pandas as pd\n"
                "pd.read_csv('../results/tables/deep_gan_walkforward_summary.csv')\n"
            ),
            _code(
                "import pandas as pd\n"
                "pd.read_csv('../results/tables/deep_gan_walkforward_risk_errors_summary.csv')\n"
            ),
            _code(
                "from IPython.display import Image, display\n"
                "display(Image('../results/plots/deep_gan_walkforward_rmse.png'))\n"
                "display(Image('../results/plots/deep_gan_walkforward_cvar_error.png'))\n"
            ),
        ],
    )


if __name__ == "__main__":
    create_all_notebooks()
    print(f'Notebooks populated in: {NOTEBOOKS_DIR}')
