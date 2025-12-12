# The Battle of Regimes: 8 Years of Risk vs. Reward

This repository contains the Python research code behind the article **"The Optimization Trap: A Regime-Based Stress Test (2018–2025)"**.

## Objective
To stress-test three distinct portfolio construction philosophies against a realistic "Global Macro" universe during a period of high volatility (Trade War, COVID, Inflation, Rates).

## Strategies Tested
1.  **Equal Weight (1/N):** Naive diversification.
2.  **Hierarchical Risk Parity (HRP):** Structural diversification using clustering (Scipy).
3.  **Max Sharpe (MVO):** Mean-Variance Optimization (PyPortfolioOpt/Scipy) with a rolling lookback.

## Usage
1.  Install dependencies: `pip install pandas numpy yfinance matplotlib seaborn scipy`
2.  Run the engine: `python robust_asset_allocation.py`

## Data
Data is fetched dynamically from Yahoo Finance (`yfinance`). No local csv files required.

## Disclaimer
This is for educational and research purposes only. Not financial advice.
