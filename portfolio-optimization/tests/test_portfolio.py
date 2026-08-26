"""
Unit Tests for Portfolio Optimization Engine
Tests mathematical validity of Markowitz MPT, weight normalization constraints,
Sharpe ratio maximization, efficient frontier points, and diversification metrics.
"""

import pytest
import numpy as np
import pandas as pd
from src.data_loader import load_portfolio_data, DEFAULT_DOMESTIC_ASSETS
from src.optimizer import maximize_sharpe_ratio, minimize_variance, efficient_frontier
from src.diversification_analyzer import analyze_diversification_tiers


@pytest.fixture
def sample_portfolio_data():
    prices, returns, mean_returns, cov_matrix = load_portfolio_data(
        tickers=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
        start_date="2022-01-01",
        force_fallback=True
    )
    return returns, mean_returns, cov_matrix


def test_data_loader_structure(sample_portfolio_data):
    returns, mean_returns, cov_matrix = sample_portfolio_data
    assert not returns.empty
    assert len(mean_returns) == 4
    assert cov_matrix.shape == (4, 4)


def test_tangency_portfolio_constraints(sample_portfolio_data):
    returns, mean_returns, cov_matrix = sample_portfolio_data
    tangency = maximize_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate=0.065)

    # Weights sum to 1.0
    w_sum = np.sum(tangency['weights'])
    assert np.isclose(w_sum, 1.0, atol=1e-4)

    # No short selling constraint
    assert np.all(tangency['weights'] >= -1e-5)

    # Sharpe ratio > individual minimum Sharpe ratio
    indiv_sharpes = (mean_returns - 0.065) / np.sqrt(np.diag(cov_matrix))
    assert tangency['sharpe_ratio'] >= np.min(indiv_sharpes)


def test_gmv_portfolio_volatility(sample_portfolio_data):
    returns, mean_returns, cov_matrix = sample_portfolio_data
    gmv = minimize_variance(mean_returns, cov_matrix, risk_free_rate=0.065)
    tangency = maximize_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate=0.065)

    # GMV volatility must be <= Tangency volatility
    assert gmv['volatility'] <= tangency['volatility'] + 1e-4


def test_efficient_frontier_points(sample_portfolio_data):
    returns, mean_returns, cov_matrix = sample_portfolio_data
    frontier = efficient_frontier(mean_returns, cov_matrix, points=20)

    assert len(frontier) > 0
    assert 'Target_Return' in frontier.columns
    assert 'Volatility' in frontier.columns
