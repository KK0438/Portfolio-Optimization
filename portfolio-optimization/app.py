"""
Interactive Web Dashboard - Portfolio Optimization using Modern Portfolio Theory
Streamlit & Plotly dark-themed application with glassmorphism UI, real-time MPT optimization,
Efficient Frontier, Tangency Portfolio, Capital Allocation Line, Monte Carlo Cloud,
Correlation Heatmap, Diversification Tiers, and Excel export.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Ensure local modules are accessible
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import (
    load_portfolio_data,
    DEFAULT_DOMESTIC_ASSETS,
    DEFAULT_DOMESTIC_BENCHMARKS,
    DEFAULT_INTL_ASSETS,
    DEFAULT_CRYPTO_ASSETS
)
from src.optimizer import (
    maximize_sharpe_ratio,
    minimize_variance,
    efficient_frontier,
    capital_allocation_line,
    run_monte_carlo
)
from src.diversification_analyzer import analyze_diversification_tiers
from src.excel_exporter import export_portfolio_to_excel

# Streamlit Page Setup
st.set_page_config(
    page_title="Portfolio Optimization - Markowitz Model",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Light Theme CSS
st.markdown("""
<style>
    .stApp {
        background: #ffffff;
        color: #172033;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Banner */
    .header-box {
        background: #f7f9fc;
        border: 1px solid #dbe3ef;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(36, 50, 80, 0.08);
    }

    .header-box h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        color: #000000;
    }

    .header-box p {
        color: #334155;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #dbe3ef;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #6366f1;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="header-box">
    <h1>
        # Portfolio Optimization via Modern Portfolio Theory (Markowitz Model)
    </h1>
    <p style="margin: 8px 0 0 0; font-size: 1.05rem;">
        Construct Efficient Frontiers, compute Tangency & Global Minimum Variance Portfolios, analyze Risk-Free Asset Capital Allocation Lines (CAL), and quantify Diversification Benefits across Domestic (India), International, and Cryptocurrency asset classes.
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.header("⚙️ Model Settings & Parameters")

rf_rate_input = st.sidebar.slider(
    "Risk-Free Rate ($R_f$ %)",
    min_value=0.0,
    max_value=12.0,
    value=6.5,
    step=0.25,
    help="Default set to 6.5% baseline reflecting Indian 10-Yr G-Sec yields."
) / 100.0

num_mc = st.sidebar.slider(
    "Monte Carlo Simulations",
    min_value=2000,
    max_value=30000,
    value=10000,
    step=2000
)

allow_short = st.sidebar.checkbox("Allow Short Selling ($w_i < 0$)", value=False)

st.sidebar.subheader("🌍 Asset Universe Selection")
select_domestic = st.sidebar.multiselect(
    "Domestic Equities (India)",
    options=DEFAULT_DOMESTIC_ASSETS,
    default=DEFAULT_DOMESTIC_ASSETS
)

select_benchmarks = st.sidebar.multiselect(
    "Indian Market Benchmarks",
    options=DEFAULT_DOMESTIC_BENCHMARKS,
    default=DEFAULT_DOMESTIC_BENCHMARKS
)

select_intl = st.sidebar.multiselect(
    "International Assets",
    options=DEFAULT_INTL_ASSETS,
    default=DEFAULT_INTL_ASSETS
)

select_crypto = st.sidebar.multiselect(
    "Cryptocurrencies",
    options=DEFAULT_CRYPTO_ASSETS,
    default=DEFAULT_CRYPTO_ASSETS
)

selected_tickers = list(set(select_domestic + select_benchmarks + select_intl + select_crypto))

if len(selected_tickers) < 2:
    st.warning("Please select at least 2 assets to optimize portfolio diversification.")
    st.stop()

# Data Loading with Cache
@st.cache_data
def get_cached_data(tickers):
    return load_portfolio_data(tickers=tickers, start_date="2021-01-01")

prices, returns, mean_returns, cov_matrix = get_cached_data(selected_tickers)

# Assets excluding benchmark indexes for optimization
optimizable_tickers = [t for t in selected_tickers if not t.startswith("^")]
if len(optimizable_tickers) < 2:
    optimizable_tickers = selected_tickers

mean_ret_opt = mean_returns[optimizable_tickers]
cov_mat_opt = cov_matrix.loc[optimizable_tickers, optimizable_tickers]

# Optimizations
tangency = maximize_sharpe_ratio(mean_ret_opt, cov_mat_opt, risk_free_rate=rf_rate_input, allow_short=allow_short)
gmv = minimize_variance(mean_ret_opt, cov_mat_opt, risk_free_rate=rf_rate_input, allow_short=allow_short)
frontier_df = efficient_frontier(mean_ret_opt, cov_mat_opt, risk_free_rate=rf_rate_input, points=50, allow_short=allow_short)
cal_df = capital_allocation_line(tangency['return'], tangency['volatility'], risk_free_rate=rf_rate_input, max_vol=max(frontier_df['Volatility'])*1.2)
mc_df = run_monte_carlo(mean_ret_opt, cov_mat_opt, risk_free_rate=rf_rate_input, num_portfolios=num_mc)

analysis_data = analyze_diversification_tiers(returns, mean_returns, cov_matrix, risk_free_rate=rf_rate_input)

# Key Summary Metric Cards
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{tangency['return']*100:.2f}%</div>
        <div class="metric-label">Tangency Return</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{tangency['volatility']*100:.2f}%</div>
        <div class="metric-label">Tangency Volatility</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{tangency['sharpe_ratio']:.3f}</div>
        <div class="metric-label">Max Sharpe Ratio</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{gmv['volatility']*100:.2f}%</div>
        <div class="metric-label">GMV Min Risk</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    nifty_sharpe = analysis_data['benchmarks'].get('^NSEI', {}).get('sharpe_ratio', 0.0)
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{nifty_sharpe:.2f}</div>
        <div class="metric-label">NIFTY 50 Sharpe</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main Workspace Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Efficient Frontier & CAL",
    "🍩 Optimal Allocations",
    "🌐 Diversification Benefits",
    "📉 Backtested Cumulative Return",
    "📥 Excel Model Export"
])

with tab1:
    st.subheader("Markowitz Efficient Frontier & Capital Allocation Line (CAL)")

    fig_ef = go.Figure()

    # Monte Carlo Cloud
    fig_ef.add_trace(go.Scatter(
        x=mc_df['Volatility'] * 100,
        y=mc_df['Return'] * 100,
        mode='markers',
        marker=dict(
            size=5,
            color=mc_df['Sharpe_Ratio'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Sharpe Ratio", x=1.02, thickness=14)
        ),
        name='Simulated Portfolios',
        hovertemplate="Return: %{y:.2f}%<br>Volatility: %{x:.2f}%<extra></extra>"
    ))

    # Efficient Frontier Line
    fig_ef.add_trace(go.Scatter(
        x=frontier_df['Volatility'] * 100,
        y=frontier_df['Target_Return'] * 100,
        mode='lines',
        line=dict(color='#ef4444', width=3, dash='dash'),
        name='Efficient Frontier'
    ))

    # Capital Allocation Line
    fig_ef.add_trace(go.Scatter(
        x=cal_df['Volatility'] * 100,
        y=cal_df['Expected_Return'] * 100,
        mode='lines',
        line=dict(color='#38bdf8', width=2),
        name=f'Capital Allocation Line (Rf={rf_rate_input*100:.1f}%)'
    ))

    # Tangency Point
    fig_ef.add_trace(go.Scatter(
        x=[tangency['volatility'] * 100],
        y=[tangency['return'] * 100],
        mode='markers',
        marker=dict(size=16, color='#eab308', symbol='star', line=dict(width=2, color='black')),
        name=f"Tangency Portfolio (Sharpe: {tangency['sharpe_ratio']:.2f})"
    ))

    # GMV Point
    fig_ef.add_trace(go.Scatter(
        x=[gmv['volatility'] * 100],
        y=[gmv['return'] * 100],
        mode='markers',
        marker=dict(size=12, color='#06b6d4', symbol='diamond', line=dict(width=2, color='black')),
        name=f"Global Min Variance (GMV)"
    ))

    # Benchmarks
    for b_symbol, b_info in analysis_data['benchmarks'].items():
        b_label = "NIFTY 50" if b_symbol == "^NSEI" else "SENSEX 30" if b_symbol == "^BSESN" else b_symbol
        fig_ef.add_trace(go.Scatter(
            x=[b_info['volatility'] * 100],
            y=[b_info['return'] * 100],
            mode='markers+text',
            text=[b_label],
            textposition="top center",
            marker=dict(size=12, color='#f43f5e', symbol='square'),
            name=f"Benchmark: {b_label}"
        ))

    fig_ef.update_layout(
        template="plotly_white",
        title="Interactive Risk-Return Tradeoff Map",
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Annualized Expected Return (%)",
        height=600,
        margin=dict(l=40, r=120, t=110, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#000000", size=11)
        ),
        title_font=dict(color="#000000")
    )

    st.plotly_chart(fig_ef, use_container_width=True)

with tab2:
    st.subheader("Optimal Portfolio Allocations")
    col_w1, col_w2 = st.columns(2)

    df_weights_tangency = pd.DataFrame({
        'Asset': list(tangency['weights_dict'].keys()),
        'Weight': list(tangency['weights_dict'].values())
    })
    df_weights_tangency = df_weights_tangency[df_weights_tangency['Weight'] > 0.001]

    df_weights_gmv = pd.DataFrame({
        'Asset': list(gmv['weights_dict'].keys()),
        'Weight': list(gmv['weights_dict'].values())
    })
    df_weights_gmv = df_weights_gmv[df_weights_gmv['Weight'] > 0.001]

    with col_w1:
        st.markdown("#### Tangency Portfolio (Max Sharpe Ratio)")
        fig_donut_t = px.pie(
            df_weights_tangency,
            values='Weight',
            names='Asset',
            hole=0.4,
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig_donut_t.update_layout(height=400)
        st.plotly_chart(fig_donut_t, use_container_width=True)

    with col_w2:
        st.markdown("#### Global Minimum Variance (GMV)")
        fig_donut_g = px.pie(
            df_weights_gmv,
            values='Weight',
            names='Asset',
            hole=0.4,
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_donut_g.update_layout(height=400)
        st.plotly_chart(fig_donut_g, use_container_width=True)

with tab3:
    st.subheader("Multi-Region & Multi-Asset Diversification Benefits")

    st.markdown("""
    Modern Portfolio Theory demonstrates that incorporating assets with low or negative correlation expands the Efficient Frontier, reducing portfolio risk without sacrificing expected return.
    """)

    tier_res = analysis_data['tier_results']
    df_tiers = pd.DataFrame({
        'Portfolio Tier': list(tier_res.keys()),
        'Tangency Return (%)': [res['tangency_return']*100 for res in tier_res.values()],
        'Volatility (%)': [res['tangency_volatility']*100 for res in tier_res.values()],
        'Sharpe Ratio': [res['tangency_sharpe'] for res in tier_res.values()],
        'Diversification Ratio': [res['diversification_ratio'] for res in tier_res.values()],
        'Vol Reduction vs Avg (%)': [res['volatility_reduction_pct'] for res in tier_res.values()],
        'Annual VaR 95% (%)': [res['var_95_annual']*100 for res in tier_res.values()]
    })

    st.dataframe(df_tiers.style.format({
        'Tangency Return (%)': '{:.2f}',
        'Volatility (%)': '{:.2f}',
        'Sharpe Ratio': '{:.3f}',
        'Diversification Ratio': '{:.3f}',
        'Vol Reduction vs Avg (%)': '{:.1f}',
        'Annual VaR 95% (%)': '{:.2f}'
    }), use_container_width=True)

    st.subheader("Asset Cross-Correlation Heatmap")
    fig_corr = px.imshow(
        analysis_data['correlation_matrix'],
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        template="plotly_dark",
        title="Correlation Matrix Across Domestic, International & Crypto Assets"
    )
    st.plotly_chart(fig_corr, use_container_width=True)

with tab4:
    st.subheader("Backtested Cumulative Growth (Base = 100)")

    # Simulate portfolio price indices
    opt_returns = (returns[optimizable_tickers] * tangency['weights']).sum(axis=1)
    gmv_returns = (returns[optimizable_tickers] * gmv['weights']).sum(axis=1)

    cum_df = pd.DataFrame({
        'Tangency Portfolio': (1 + opt_returns).cumprod() * 100,
        'GMV Portfolio': (1 + gmv_returns).cumprod() * 100
    }, index=returns.index)

    if "^NSEI" in returns.columns:
        cum_df['NIFTY 50 Benchmark'] = (1 + returns['^NSEI']).cumprod() * 100
    if "^BSESN" in returns.columns:
        cum_df['SENSEX 30 Benchmark'] = (1 + returns['^BSESN']).cumprod() * 100

    fig_cum = px.line(
        cum_df,
        template="plotly_dark",
        labels={"value": "Portfolio Value (Normalized)", "index": "Date"},
        title="Historical Cumulative Portfolio Performance vs Market Benchmarks"
    )
    fig_cum.update_layout(height=500)
    st.plotly_chart(fig_cum, use_container_width=True)

with tab5:
    st.subheader("Export Financial Model & Excel Report")
    st.write("Download the comprehensive Excel Financial Model (`portfolio_analysis_report.xlsx`) containing Executive Summaries, Optimal Weights, Covariance Matrices, and Frontier Points.")

    excel_file = export_portfolio_to_excel(analysis_data, frontier_df, filepath="portfolio_analysis_report.xlsx")
    with open(excel_file, "rb") as f:
        bytes_data = f.read()

    st.download_button(
        label="📥 Download Complete Excel Report (.xlsx)",
        data=bytes_data,
        file_name="portfolio_analysis_report.xlsx",
        mime="application/vstack.ms-excel"
    )
