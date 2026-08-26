"""
Data Loader Module for Portfolio Optimization
Fetches historical price data for Domestic, International, and Cryptocurrency assets,
computes daily log returns, annualized expected returns, and covariance matrices.
Includes realistic fallback generator if live API requests are unavailable.
"""

import numpy as np
import pandas as pd
import datetime as dt
from typing import List, Dict, Tuple, Optional

# Default Asset Definitions
DEFAULT_DOMESTIC_ASSETS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
DEFAULT_DOMESTIC_BENCHMARKS = ["^NSEI", "^BSESN"]  # NIFTY 50, SENSEX 30

DEFAULT_INTL_ASSETS = ["^GSPC", "^IXIC", "AAPL", "MSFT"]
DEFAULT_CRYPTO_ASSETS = ["BTC-USD", "ETH-USD"]

ALL_DEFAULT_TICKERS = (
    DEFAULT_DOMESTIC_ASSETS
    + DEFAULT_DOMESTIC_BENCHMARKS
    + DEFAULT_INTL_ASSETS
    + DEFAULT_CRYPTO_ASSETS
)

# Realistic fallback parameters for synthetic data generation (annualized drift & vol)
FALLBACK_PARAMS = {
    # Domestic Equities & Benchmarks
    "RELIANCE.NS": {"drift": 0.16, "vol": 0.22},
    "TCS.NS": {"drift": 0.14, "vol": 0.20},
    "HDFCBANK.NS": {"drift": 0.13, "vol": 0.21},
    "INFY.NS": {"drift": 0.15, "vol": 0.23},
    "ICICIBANK.NS": {"drift": 0.18, "vol": 0.24},
    "^NSEI": {"drift": 0.135, "vol": 0.16},  # NIFTY 50
    "^BSESN": {"drift": 0.130, "vol": 0.155}, # SENSEX 30
    
    # International Assets
    "^GSPC": {"drift": 0.11, "vol": 0.17},   # S&P 500
    "^IXIC": {"drift": 0.14, "vol": 0.22},   # NASDAQ
    "AAPL": {"drift": 0.20, "vol": 0.26},
    "MSFT": {"drift": 0.22, "vol": 0.25},
    
    # Cryptocurrencies
    "BTC-USD": {"drift": 0.45, "vol": 0.65},
    "ETH-USD": {"drift": 0.50, "vol": 0.75},
}


def generate_synthetic_data(
    tickers: List[str],
    start_date: str = "2021-01-01",
    end_date: str = "2024-01-01",
    seed: int = 42
) -> pd.DataFrame:
    """Generates realistic daily price series via Geometric Brownian Motion."""
    np.random.seed(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="B")
    num_days = len(dates)
    dt_step = 1.0 / 252.0

    prices_dict = {}
    
    # Pre-generate some correlated shocks
    num_assets = len(tickers)
    # Basic correlation matrix baseline
    corr_base = np.eye(num_assets)
    for i in range(num_assets):
        for j in range(i + 1, num_assets):
            t1, t2 = tickers[i], tickers[j]
            # Higher correlation within same asset class
            if ("NS" in t1 or "^NSE" in t1 or "^BSE" in t1) and ("NS" in t2 or "^NSE" in t2 or "^BSE" in t2):
                c = 0.65
            elif ("^G" in t1 or "^I" in t1 or t1 in ["AAPL", "MSFT"]) and ("^G" in t2 or "^I" in t2 or t2 in ["AAPL", "MSFT"]):
                c = 0.75
            elif "BTC" in t1 and "ETH" in t2:
                c = 0.80
            elif ("BTC" in t1 or "ETH" in t1) or ("BTC" in t2 or "ETH" in t2):
                c = 0.25  # Low correlation between Crypto & Traditional Equities
            else:
                c = 0.40  # Domestic vs International correlation
            corr_base[i, j] = c
            corr_base[j, i] = c
            
    # Cholesky decomposition for correlated noise
    L = np.linalg.cholesky(corr_base)
    
    for idx, ticker in enumerate(tickers):
        param = FALLBACK_PARAMS.get(ticker, {"drift": 0.12, "vol": 0.20})
        mu = param["drift"]
        sigma = param["vol"]
        
        # Correlated standard normal shocks
        z_uncorrelated = np.random.normal(size=(num_days, num_assets))
        z_correlated = z_uncorrelated @ L.T
        shocks = z_correlated[:, idx]
        
        # GBM price formula: P_t = P_0 * exp((mu - 0.5*sigma^2)*t + sigma*W_t)
        base_price = 100.0 if not ticker.startswith("BTC") else 30000.0
        if ticker == "ETH-USD":
            base_price = 2000.0
        elif ticker.startswith("^"):
            base_price = 15000.0
            
        log_returns = (mu - 0.5 * sigma**2) * dt_step + sigma * np.sqrt(dt_step) * shocks
        price_series = base_price * np.exp(np.cumsum(log_returns))
        prices_dict[ticker] = price_series

    df_prices = pd.DataFrame(prices_dict, index=dates)
    return df_prices


def load_portfolio_data(
    tickers: Optional[List[str]] = None,
    start_date: str = "2021-01-01",
    end_date: Optional[str] = None,
    force_fallback: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Loads price data for specified tickers, computes daily log returns,
    annualized returns, and annualized covariance matrix.

    Returns:
        prices (pd.DataFrame): Daily prices.
        returns (pd.DataFrame): Daily log returns.
        mean_returns (pd.Series): Annualized mean log returns.
        cov_matrix (pd.DataFrame): Annualized covariance matrix.
    """
    if tickers is None:
        tickers = ALL_DEFAULT_TICKERS

    if end_date is None:
        end_date = dt.date.today().strftime("%Y-%m-%d")

    df_prices = pd.DataFrame()

    if not force_fallback:
        try:
            import yfinance as yf
            data = yf.download(tickers, start=start_date, end=end_date, progress=False)
            if "Adj Close" in data and not data["Adj Close"].empty:
                df_prices = data["Adj Close"]
            elif "Close" in data and not data["Close"].empty:
                df_prices = data["Close"]
            
            # Clean missing columns or failed downloads
            if isinstance(df_prices, pd.DataFrame):
                df_prices = df_prices.dropna(how="all", axis=1)
                
            if df_prices.empty or len(df_prices.columns) < len(tickers) * 0.5:
                print("Notice: yfinance yielded incomplete data. Falling back to benchmark synthetic engine.")
                df_prices = pd.DataFrame()
        except Exception as e:
            print(f"yfinance download notice ({e}). Utilizing robust financial simulation model.")
            df_prices = pd.DataFrame()

    if df_prices.empty:
        df_prices = generate_synthetic_data(tickers, start_date=start_date, end_date=end_date)

    # Clean missing values across mixed trading calendars
    df_prices = df_prices.ffill().bfill().dropna()

    # Calculate daily log returns
    returns = np.log(df_prices / df_prices.shift(1)).dropna()

    # Annualized mean log returns (252 trading days)
    mean_returns = returns.mean() * 252

    # Annualized covariance matrix
    cov_matrix = returns.cov() * 252

    return df_prices, returns, mean_returns, cov_matrix


def get_asset_categories(tickers: List[str]) -> Dict[str, List[str]]:
    """Categorizes tickers into Domestic, International, and Cryptocurrency."""
    categories = {"Domestic": [], "International": [], "Crypto": []}
    for t in tickers:
        if "NS" in t or "^NSE" in t or "^BSE" in t or t in DEFAULT_DOMESTIC_ASSETS or t in DEFAULT_DOMESTIC_BENCHMARKS:
            categories["Domestic"].append(t)
        elif "BTC" in t or "ETH" in t or "USD" in t:
            categories["Crypto"].append(t)
        else:
            categories["International"].append(t)
    return categories
