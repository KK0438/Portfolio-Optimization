# Portfolio Optimization using Modern Portfolio Theory (Markowitz Model)

A quantitative finance platform built in Python that constructs Efficient Frontiers, solves for Tangency Portfolios (Maximum Sharpe Ratio) and Global Minimum Variance (GMV) allocations, evaluates Capital Allocation Lines (CAL), benchmarks performance against Indian stock market indices (NIFTY 50 / SENSEX 30), and quantifies diversification gains across Domestic, International, and Cryptocurrency assets.

---

## 🌟 Key Features

1. **Markowitz Mean-Variance Optimization Engine**:
   - Computes expected portfolio returns $\mathbf{w}^T \boldsymbol{\mu}$ and annualized portfolio volatility $\sqrt{\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}}$.
   - Solves for **Global Minimum Variance (GMV)** and **Maximum Sharpe Ratio (Tangency)** portfolios using `scipy.optimize.minimize` (SLSQP).
   - Generates the 50-point **Efficient Frontier** curve and 20,000+ Monte Carlo simulated portfolios.
   - Evaluates **Capital Allocation Line (CAL)** Incorporating Risk-Free Rates ($R_f = 6.5\%$).

2. **Multi-Region & Multi-Asset Diversification Analysis**:
   - **Tier 1 (Domestic India)**: RELIANCE, TCS, HDFC Bank, Infosys, ICICI Bank.
   - **Tier 2 (Domestic + Int'l)**: Tier 1 + S&P 500 (`^GSPC`), NASDAQ (`^IXIC`), Apple (`AAPL`), Microsoft (`MSFT`).
   - **Tier 3 (Domestic + Int'l + Crypto)**: Tier 2 + Bitcoin (`BTC-USD`), Ethereum (`ETH-USD`).
   - Evaluates **Diversification Ratios**, % Volatility Reduction, **Value-at-Risk (VaR 95%)**, and **Conditional VaR (CVaR 95%)**.

3. **Benchmarking against Indian Market Indices**:
   - Benchmark comparison against NIFTY 50 (`^NSEI`) and SENSEX 30 (`^BSESN`).

4. **Financial Excel Report Generator**:
   - Formatted multi-tab Excel model (`portfolio_analysis_report.xlsx`) with executive summaries, allocation breakdown, covariance heatmaps, and frontier coordinates.

5. **Interactive Glassmorphism Streamlit & Plotly Web Dashboard**:
   - Real-time adjustment of Risk-Free Rates, Monte Carlo simulation counts, Asset Universe selection, 2D/3D Efficient Frontiers, Donut allocation charts, and backtested cumulative return curves.

---

## 🚀 Quick Start Guide

### 1. Environment Setup & Dependency Installation
Activate the virtual environment:
```bash
# Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Optimization Pipeline (CLI)
```bash
python main.py
```
This executes the full optimization pipeline, prints return statistics, runs Monte Carlo simulations, exports `portfolio_analysis_report.xlsx`, and saves `efficient_frontier.png`.

### 3. Launch Interactive Web Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` to interactively explore the Markowitz Efficient Frontier, adjust risk-free rates, and download Excel reports.

### 4. Run Automated Unit Tests
```bash
pytest
```

---

## 📁 Project Directory Structure

```
portfolio-optimization/
├── .venv/                          # Virtual environment
├── src/                            # Core Python source package
│   ├── __init__.py
│   ├── data_loader.py              # Live yfinance fetcher & fallback simulation engine
│   ├── optimizer.py                # Markowitz SLSQP optimization, Tangency & CAL solver
│   ├── diversification_analyzer.py # Tier 1/2/3 analysis, VaR, CVaR, & Benchmarks
│   └── excel_exporter.py           # Multi-tab openpyxl Excel exporter
├── tests/                          # Automated unit tests
│   └── test_portfolio.py
├── app.py                          # Streamlit & Plotly interactive web app
├── main.py                         # Main CLI entry script
├── portfolio_optimization.ipynb    # Mathematical walkthrough & Jupyter Notebook
├── README.md                       # Project documentation
└── requirements.txt                # Dependency list
```
