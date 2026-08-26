"""
Markowitz Portfolio Optimization Core Module
Implements Mean-Variance Optimization, Global Minimum Variance (GMV),
Maximum Sharpe Ratio (Tangency) Portfolio, Efficient Frontier sweep,
Capital Allocation Line (CAL), and Monte Carlo Simulations using Scipy SLSQP.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, Tuple, List, Optional, Any

def portfolio_performance(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065
) -> Tuple[float, float, float]:
    """
    Computes annualized return, annualized volatility, and Sharpe Ratio of a portfolio.

    Returns:
        port_return (float): Annualized return.
        port_volatility (float): Annualized volatility (standard deviation).
        sharpe_ratio (float): Sharpe ratio relative to risk_free_rate.
    """
    weights = np.array(weights)
    port_return = np.dot(weights, mean_returns)
    port_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe_ratio = (port_return - risk_free_rate) / port_volatility if port_volatility > 0 else 0.0
    return float(port_return), float(port_volatility), float(sharpe_ratio)


def negative_sharpe_ratio(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065
) -> float:
    """Objective function for maximizing Sharpe Ratio."""
    return -portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)[2]


def portfolio_volatility_objective(
    weights: np.ndarray,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame
) -> float:
    """Objective function for minimizing portfolio volatility."""
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]


def maximize_sharpe_ratio(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065,
    allow_short: bool = False
) -> Dict[str, Any]:
    """
    Solves for the Tangency Portfolio (Maximum Sharpe Ratio).

    Returns dict with keys: 'weights', 'return', 'volatility', 'sharpe_ratio'.
    """
    num_assets = len(mean_returns)
    init_weights = np.array([1.0 / num_assets] * num_assets)

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = tuple((-1.0, 1.0) if allow_short else (0.0, 1.0) for _ in range(num_assets))

    result = minimize(
        negative_sharpe_ratio,
        init_weights,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    opt_weights = result.x
    p_ret, p_vol, p_sharpe = portfolio_performance(opt_weights, mean_returns, cov_matrix, risk_free_rate)

    weights_dict = dict(zip(mean_returns.index, opt_weights))

    return {
        'weights': opt_weights,
        'weights_dict': weights_dict,
        'return': p_ret,
        'volatility': p_vol,
        'sharpe_ratio': p_sharpe,
        'success': result.success
    }


def minimize_variance(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065,
    allow_short: bool = False
) -> Dict[str, Any]:
    """
    Solves for the Global Minimum Variance (GMV) Portfolio.
    """
    num_assets = len(mean_returns)
    init_weights = np.array([1.0 / num_assets] * num_assets)

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = tuple((-1.0, 1.0) if allow_short else (0.0, 1.0) for _ in range(num_assets))

    result = minimize(
        portfolio_volatility_objective,
        init_weights,
        args=(mean_returns, cov_matrix),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    opt_weights = result.x
    p_ret, p_vol, p_sharpe = portfolio_performance(opt_weights, mean_returns, cov_matrix, risk_free_rate)
    weights_dict = dict(zip(mean_returns.index, opt_weights))

    return {
        'weights': opt_weights,
        'weights_dict': weights_dict,
        'return': p_ret,
        'volatility': p_vol,
        'sharpe_ratio': p_sharpe,
        'success': result.success
    }


def efficient_frontier(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065,
    points: int = 50,
    allow_short: bool = False
) -> pd.DataFrame:
    """
    Sweeps target returns to construct the Efficient Frontier.
    """
    gmv = minimize_variance(mean_returns, cov_matrix, risk_free_rate, allow_short)
    min_ret = gmv['return']
    max_ret = max(mean_returns.max(), min_ret + 0.10)

    target_returns = np.linspace(min_ret, max_ret, points)
    num_assets = len(mean_returns)
    frontier_data = []

    bounds = tuple((-1.0, 1.0) if allow_short else (0.0, 1.0) for _ in range(num_assets))

    for target in target_returns:
        constraints = (
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            {'type': 'eq', 'fun': lambda w, t=target: np.dot(w, mean_returns) - t}
        )
        init_weights = np.array([1.0 / num_assets] * num_assets)

        res = minimize(
            portfolio_volatility_objective,
            init_weights,
            args=(mean_returns, cov_matrix),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        if res.success:
            w = res.x
            p_ret, p_vol, p_sharpe = portfolio_performance(w, mean_returns, cov_matrix, risk_free_rate)
            row = {'Target_Return': p_ret, 'Volatility': p_vol, 'Sharpe_Ratio': p_sharpe}
            for asset, weight in zip(mean_returns.index, w):
                row[f'Weight_{asset}'] = weight
            frontier_data.append(row)

    return pd.DataFrame(frontier_data)


def capital_allocation_line(
    tangency_ret: float,
    tangency_vol: float,
    risk_free_rate: float = 0.065,
    max_vol: float = 0.50,
    points: int = 50
) -> pd.DataFrame:
    """
    Generates Capital Allocation Line (CAL) coordinates from risk-free rate through Tangency portfolio.
    Equation: E(R_p) = R_f + Sharpe * sigma_p
    """
    vol_grid = np.linspace(0, max_vol, points)
    sharpe = (tangency_ret - risk_free_rate) / tangency_vol if tangency_vol > 0 else 0
    cal_returns = risk_free_rate + sharpe * vol_grid

    return pd.DataFrame({
        'Volatility': vol_grid,
        'Expected_Return': cal_returns,
        'Sharpe_Ratio': sharpe
    })


def run_monte_carlo(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.065,
    num_portfolios: int = 20000,
    seed: int = 42
) -> pd.DataFrame:
    """
    Simulates random portfolio weight combinations to construct Monte Carlo cloud.
    """
    np.random.seed(seed)
    num_assets = len(mean_returns)
    results = np.zeros((3 + num_assets, num_portfolios))

    asset_names = mean_returns.index

    for i in range(num_portfolios):
        weights = np.random.dirichlet(np.ones(num_assets))
        p_ret, p_vol, p_sharpe = portfolio_performance(weights, mean_returns, cov_matrix, risk_free_rate)

        results[0, i] = p_ret
        results[1, i] = p_vol
        results[2, i] = p_sharpe
        results[3:, i] = weights

    columns = ['Return', 'Volatility', 'Sharpe_Ratio'] + [f'Weight_{a}' for a in asset_names]
    df_mc = pd.DataFrame(results.T, columns=columns)
    return df_mc
