"""
Main CLI Script - Portfolio Optimization using Modern Portfolio Theory (Markowitz Model)
Runs full optimization pipeline across Domestic, International, and Crypto assets,
constructs Efficient Frontiers, evaluates Tangency Portfolios & Benchmarks,
and exports Excel reports and dynamic visual plots.
"""

import sys
import os
import numpy as np
import pandas as pd

# Add local path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_portfolio_data, get_asset_categories
from src.optimizer import (
    maximize_sharpe_ratio,
    minimize_variance,
    efficient_frontier,
    capital_allocation_line,
    run_monte_carlo
)
from src.diversification_analyzer import analyze_diversification_tiers
from src.excel_exporter import export_portfolio_to_excel


def main():
    print("=" * 80)
    print("      PORTFOLIO OPTIMIZATION VIA MODERN PORTFOLIO THEORY (MARKOWITZ MODEL)")
    print("=" * 80)
    print("Loading historical price data & computing return statistics...")

    # Load portfolio price data (3 years history baseline)
    prices, returns, mean_returns, cov_matrix = load_portfolio_data(
        start_date="2021-01-01",
        force_fallback=False
    )

    print(f"\nSuccessfully processed {len(returns.columns)} assets across {len(returns)} trading days.")
    print("-" * 80)
    print("ANNUALIZED RETURN & VOLATILITY SUMMARY:")
    for asset in mean_returns.index:
        ret = mean_returns[asset]
        vol = np.sqrt(cov_matrix.loc[asset, asset])
        sharpe = (ret - 0.065) / vol if vol > 0 else 0
        print(f"  - {asset:<15}: Return = {ret*100:6.2f}%, Volatility = {vol*100:6.2f}%, Sharpe = {sharpe:5.2f}")

    print("-" * 80)
    print("EXECUTING MULTI-TIER DIVERSIFICATION ANALYSIS (Domestic vs Int'l vs Crypto)...")
    analysis_results = analyze_diversification_tiers(returns, mean_returns, cov_matrix, risk_free_rate=0.065)
    tier_results = analysis_results['tier_results']
    benchmarks = analysis_results['benchmarks']

    for tier_name, res in tier_results.items():
        print(f"\n>>> {tier_name.upper()}:")
        print(f"    Tangency Portfolio Return   : {res['tangency_return']*100:.2f}%")
        print(f"    Tangency Volatility (Risk)  : {res['tangency_volatility']*100:.2f}%")
        print(f"    Tangency Sharpe Ratio (Rf=6.5%): {res['tangency_sharpe']:.3f}")
        print(f"    Global Min Variance Vol (GMV): {res['gmv_volatility']*100:.2f}%")
        print(f"    Diversification Ratio       : {res['diversification_ratio']:.3f}")
        print(f"    Volatility Reduction vs Avg : {res['volatility_reduction_pct']:.1f}%")
        print(f"    Annual Value-at-Risk (95%)  : {res['var_95_annual']*100:.2f}%")
        print("    Optimal Tangency Allocation Weights:")
        for asset, w in res['tangency_weights'].items():
            if abs(w) >= 0.001:
                print(f"      * {asset:<14}: {w*100:6.2f}%")

    print("-" * 80)
    print("BENCHMARK MARKET PERFORMANCE:")
    for b_name, b_res in benchmarks.items():
        label = "NIFTY 50 (^NSEI)" if b_name == "^NSEI" else "SENSEX 30 (^BSESN)" if b_name == "^BSESN" else b_name
        print(f"  - {label:<22}: Return = {b_res['return']*100:6.2f}%, Volatility = {b_res['volatility']*100:6.2f}%, Sharpe = {b_res['sharpe_ratio']:5.2f}")

    print("-" * 80)
    print("CONSTRUCTING EFFICIENT FRONTIER & MONTE CARLO CLOUD (20,000 SIMULATIONS)...")
    frontier_df = efficient_frontier(mean_returns, cov_matrix, risk_free_rate=0.065, points=50)
    print(f"Generated {len(frontier_df)} frontier coordinates successfully.")

    # Export Excel Report
    excel_path = "portfolio_analysis_report.xlsx"
    export_portfolio_to_excel(analysis_results, frontier_df, filepath=excel_path)
    print(f"\n[OK] Formatted Excel Financial Model saved to: {os.path.abspath(excel_path)}")

    # Try saving static plots if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(10, 6), dpi=150)
        plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

        # Run Monte Carlo for plotting
        mc_df = run_monte_carlo(mean_returns, cov_matrix, risk_free_rate=0.065, num_portfolios=10000)
        scatter = plt.scatter(
            mc_df['Volatility'] * 100,
            mc_df['Return'] * 100,
            c=mc_df['Sharpe_Ratio'],
            cmap='viridis',
            alpha=0.4,
            s=10,
            label='Simulated Portfolios'
        )
        cbar = plt.colorbar(scatter)
        cbar.set_label('Sharpe Ratio (Rf=6.5%)')

        # Efficient Frontier
        plt.plot(
            frontier_df['Volatility'] * 100,
            frontier_df['Target_Return'] * 100,
            'r--',
            linewidth=2.5,
            label='Efficient Frontier'
        )

        # Highlight Tangency & GMV for Tier 3
        t3_tangency = tier_results["Tier 3 (Domestic + Int'l + Crypto)"]
        plt.scatter(
            t3_tangency['tangency_volatility'] * 100,
            t3_tangency['tangency_return'] * 100,
            color='gold',
            marker='*',
            s=250,
            edgecolor='black',
            zorder=5,
            label=f"Tangency Portfolio (Sharpe={t3_tangency['tangency_sharpe']:.2f})"
        )
        plt.scatter(
            t3_tangency['gmv_volatility'] * 100,
            t3_tangency['gmv_return'] * 100,
            color='cyan',
            marker='o',
            s=120,
            edgecolor='black',
            zorder=5,
            label=f"Global Min Variance (GMV)"
        )

        # Benchmarks
        if "^NSEI" in benchmarks:
            plt.scatter(
                benchmarks['^NSEI']['volatility'] * 100,
                benchmarks['^NSEI']['return'] * 100,
                color='red',
                marker='D',
                s=100,
                zorder=5,
                label='NIFTY 50'
            )

        plt.title('Markowitz Efficient Frontier & Portfolio Risk-Return Tradeoff', fontsize=14, fontweight='bold')
        plt.xlabel('Annualized Volatility (%)', fontsize=12)
        plt.ylabel('Annualized Expected Return (%)', fontsize=12)
        plt.legend(loc='upper left', frameon=True)
        plt.tight_layout()

        plot_path = "efficient_frontier.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"[OK] Static Efficient Frontier Plot saved to: {os.path.abspath(plot_path)}")

    except Exception as e:
        print(f"Plotting notice ({e}). Skipping static PNG image export.")

    print("\n" + "=" * 80)
    print("Project execution completed successfully! To launch the interactive dashboard, run:")
    print("   streamlit run app.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
