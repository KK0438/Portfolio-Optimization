"""
Diversification Analyzer Module
Compares portfolio performance across Tier 1 (Domestic), Tier 2 (Domestic + Int'l),
and Tier 3 (Domestic + Int'l + Crypto) portfolios. Evaluates benchmark performance
(NIFTY 50 / SENSEX 30), computes Diversification Ratios, Value-at-Risk (VaR), and CVaR.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict, List, Tuple, Any
from .optimizer import maximize_sharpe_ratio, minimize_variance, portfolio_performance


def compute_var_cvar(
    returns_series: pd.Series,
    confidence_level: float = 0.95
) -> Tuple[float, float, float, float]:
    """
    Computes Parametric and Historical Value-at-Risk (VaR) and Conditional VaR (CVaR).

    Returns:
        var_param (float): Parametric VaR.
        cvar_param (float): Parametric CVaR.
        var_hist (float): Historical VaR.
        cvar_hist (float): Historical CVaR.
    """
    # Daily returns statistics
    mu = returns_series.mean()
    sigma = returns_series.std()

    # Parametric (Normal distribution)
    z = norm.ppf(confidence_level)
    var_param = -(mu - z * sigma)
    # CVaR (Expected Shortfall) under normality: E[X | X <= -VaR]
    cvar_param = sigma * norm.pdf(z) / (1 - confidence_level) - mu

    # Historical
    var_hist = -np.percentile(returns_series, (1 - confidence_level) * 100)
    below_var = returns_series[returns_series <= -var_hist]
    cvar_hist = -below_var.mean() if len(below_var) > 0 else var_hist

    return float(var_param), float(cvar_param), float(var_hist), float(cvar_hist)


def compute_diversification_ratio(
    weights: np.ndarray,
    cov_matrix: pd.DataFrame
) -> float:
    """
    Computes the Diversification Ratio (DR):
    DR = (w^T * sigma_individual) / sigma_portfolio
    A ratio > 1 indicates diversification benefit.
    """
    individual_vols = np.sqrt(np.diag(cov_matrix))
    weighted_vols = np.dot(weights, individual_vols)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return float(weighted_vols / port_vol) if port_vol > 0 else 1.0


def analyze_diversification_tiers(
    returns_df: pd.DataFrame,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065
) -> Dict[str, Any]:
    """
    Evaluates optimization and diversification metrics across 3 Portfolio Tiers:
    - Tier 1: Domestic Equities Only
    - Tier 2: Domestic + International
    - Tier 3: Domestic + International + Crypto

    Plus Benchmark evaluations against NIFTY 50 and SENSEX 30.
    """
    available_assets = list(returns_df.columns)

    # Asset tier groupings
    domestic_assets = [t for t in available_assets if "NS" in t or "^NSE" in t or "^BSE" in t or t in ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]]
    if not domestic_assets:
        domestic_assets = available_assets[:min(5, len(available_assets))]

    intl_assets = [t for t in available_assets if t in ["^GSPC", "^IXIC", "AAPL", "MSFT"]]
    crypto_assets = [t for t in available_assets if t in ["BTC-USD", "ETH-USD"]]

    tier1_tickers = domestic_assets
    tier2_tickers = list(set(domestic_assets + intl_assets))
    tier3_tickers = list(set(domestic_assets + intl_assets + crypto_assets))

    tiers_config = {
        "Tier 1 (Domestic)": tier1_tickers,
        "Tier 2 (Domestic + Int'l)": tier2_tickers,
        "Tier 3 (Domestic + Int'l + Crypto)": tier3_tickers
    }

    tier_results = {}

    for tier_name, tickers in tiers_config.items():
        sub_mean = mean_returns[tickers]
        sub_cov = cov_matrix.loc[tickers, tickers]
        sub_returns = returns_df[tickers]

        # Tangency Portfolio optimization
        tangency = maximize_sharpe_ratio(sub_mean, sub_cov, risk_free_rate=risk_free_rate)
        gmv = minimize_variance(sub_mean, sub_cov, risk_free_rate=risk_free_rate)

        w_tangency = tangency['weights']
        dr_tangency = compute_diversification_ratio(w_tangency, sub_cov)

        # Compute Portfolio daily returns series
        port_daily_returns = (sub_returns * w_tangency).sum(axis=1)
        var_95, cvar_95, var_95_h, cvar_95_h = compute_var_cvar(port_daily_returns, 0.95)

        # Average asset volatility
        avg_individual_vol = float(np.mean(np.sqrt(np.diag(sub_cov))))
        vol_reduction_pct = (1.0 - (tangency['volatility'] / avg_individual_vol)) * 100.0

        tier_results[tier_name] = {
            'tickers': tickers,
            'tangency_return': tangency['return'],
            'tangency_volatility': tangency['volatility'],
            'tangency_sharpe': tangency['sharpe_ratio'],
            'tangency_weights': tangency['weights_dict'],
            'gmv_return': gmv['return'],
            'gmv_volatility': gmv['volatility'],
            'gmv_sharpe': gmv['sharpe_ratio'],
            'diversification_ratio': dr_tangency,
            'volatility_reduction_pct': vol_reduction_pct,
            'var_95_daily': var_95,
            'cvar_95_daily': cvar_95,
            'var_95_annual': var_95 * np.sqrt(252),
            'cvar_95_annual': cvar_95 * np.sqrt(252)
        }

    # Benchmark Evaluations (NIFTY 50 and SENSEX 30)
    benchmarks_data = {}
    benchmark_tickers = ["^NSEI", "^BSESN"]
    for b in benchmark_tickers:
        if b in returns_df.columns:
            b_ret = mean_returns[b]
            b_vol = np.sqrt(cov_matrix.loc[b, b])
            b_sharpe = (b_ret - risk_free_rate) / b_vol if b_vol > 0 else 0
            b_var_95, b_cvar_95, _, _ = compute_var_cvar(returns_df[b], 0.95)

            benchmarks_data[b] = {
                'return': b_ret,
                'volatility': b_vol,
                'sharpe_ratio': b_sharpe,
                'var_95_annual': b_var_95 * np.sqrt(252),
                'cvar_95_annual': b_cvar_95 * np.sqrt(252)
            }

    return {
        'tier_results': tier_results,
        'benchmarks': benchmarks_data,
        'correlation_matrix': returns_df.corr()
    }
