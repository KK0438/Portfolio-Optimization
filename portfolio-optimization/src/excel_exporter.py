"""
Excel Exporter Module for Portfolio Optimization
Generates an Excel workbook (portfolio_analysis_report.xlsx) with executive summary,
optimal allocation weights, covariance matrix, correlation heatmap formatting,
efficient frontier points, and diversification comparison tables.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

def export_portfolio_to_excel(
    results: Dict[str, Any],
    frontier_df: pd.DataFrame,
    filepath: str = "portfolio_analysis_report.xlsx"
) -> str:
    """
    Exports complete financial optimization and diversification results to a formatted Excel file.
    """
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        # Sheet 1: Executive Summary & Diversification Comparison
        tier_results = results['tier_results']
        benchmarks = results['benchmarks']

        summary_rows = []
        for tier_name, res in tier_results.items():
            summary_rows.append({
                'Portfolio Tier': tier_name,
                'Asset Count': len(res['tickers']),
                'Tangency Return (Annual)': f"{res['tangency_return']*100:.2f}%",
                'Tangency Volatility (Annual)': f"{res['tangency_volatility']*100:.2f}%",
                'Tangency Sharpe Ratio': f"{res['tangency_sharpe']:.3f}",
                'GMV Volatility': f"{res['gmv_volatility']*100:.2f}%",
                'Diversification Ratio': f"{res['diversification_ratio']:.3f}",
                'Vol Reduction vs Avg Asset': f"{res['volatility_reduction_pct']:.1f}%",
                'Annual VaR (95%)': f"{res['var_95_annual']*100:.2f}%",
                'Annual CVaR (95%)': f"{res['cvar_95_annual']*100:.2f}%"
            })

        for b_name, b_res in benchmarks.items():
            name_label = "NIFTY 50 Benchmark" if b_name == "^NSEI" else "SENSEX 30 Benchmark" if b_name == "^BSESN" else b_name
            summary_rows.append({
                'Portfolio Tier': name_label,
                'Asset Count': 1,
                'Tangency Return (Annual)': f"{b_res['return']*100:.2f}%",
                'Tangency Volatility (Annual)': f"{b_res['volatility']*100:.2f}%",
                'Tangency Sharpe Ratio': f"{b_res['sharpe_ratio']:.3f}",
                'GMV Volatility': f"{b_res['volatility']*100:.2f}%",
                'Diversification Ratio': "1.000",
                'Vol Reduction vs Avg Asset': "0.0%",
                'Annual VaR (95%)': f"{b_res['var_95_annual']*100:.2f}%",
                'Annual CVaR (95%)': f"{b_res['cvar_95_annual']*100:.2f}%"
            })

        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_excel(writer, sheet_name='Executive Summary', index=False)

        # Sheet 2: Optimal Weights Breakdown per Tier
        weights_rows = []
        for tier_name, res in tier_results.items():
            for asset, w in res['tangency_weights'].items():
                weights_rows.append({
                    'Portfolio Tier': tier_name,
                    'Asset Ticker': asset,
                    'Tangency Weight': f"{w*100:.2f}%",
                    'Weight Decimal': w
                })

        df_weights = pd.DataFrame(weights_rows)
        df_weights.to_excel(writer, sheet_name='Optimal Allocations', index=False)

        # Sheet 3: Correlation Matrix
        df_corr = results['correlation_matrix']
        df_corr.to_excel(writer, sheet_name='Correlation Matrix')

        # Sheet 4: Efficient Frontier Points
        df_frontier = frontier_df.copy()
        # Format columns
        df_frontier.to_excel(writer, sheet_name='Efficient Frontier', index=False)

    return filepath
