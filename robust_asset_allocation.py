import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform
from scipy.optimize import minimize

# --- 1. CONFIGURATION ---
tickers = [
    'SPY', 'QQQ', 'TLT',  # US
    'FEZ', 'TUR',         # EU/EM
    'EWJ', 'MCHI', 'INDA',# Asia
    'GLD', 'SLV',         # Commodities
    'BTC-USD', 'ETH-USD'  # Crypto
]

start_date = '2017-06-01'
end_date = '2025-12-12' 

print("Fetching Master Data Set (2017-2025)...")
raw_data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)
data = raw_data['Close']
data = data.ffill().dropna() 
returns = np.log(data / data.shift(1)).dropna()
print(f"Data Loaded: {len(tickers)} Assets, {len(returns)} Trading Days.")

# --- 2. MATHEMATICAL ENGINES ---

def getIVP(cov):
    ivp = 1. / np.diag(cov); ivp /= ivp.sum(); return ivp

def getClusterVar(cov, cItems):
    cov_slice = cov.loc[cItems, cItems]
    w = getIVP(cov_slice).reshape(-1, 1)
    return np.dot(np.dot(w.T, cov_slice), w)[0, 0]

def getQuasiDiag(link):
    link = link.astype(int)
    sortIx = pd.Series([link[-1, 0], link[-1, 1]])
    numItems = link[-1, 3]
    while sortIx.max() >= numItems:
        sortIx.index = range(0, sortIx.shape[0] * 2, 2)
        df0 = sortIx[sortIx >= numItems]
        i = df0.index; j = df0.values - numItems
        sortIx[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sortIx = pd.concat([sortIx, df0]).sort_index()
        sortIx.index = range(sortIx.shape[0])
    return sortIx.astype(int).tolist()

def getRecBipart(cov, sortIx):
    w = pd.Series(1, index=sortIx)
    cItems = [sortIx]
    while len(cItems) > 0:
        cItems = [i[j:k] for i in cItems for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
        for i in range(0, len(cItems), 2):
            cItems0 = cItems[i]; cItems1 = cItems[i + 1]
            cVar0 = getClusterVar(cov, cItems0); cVar1 = getClusterVar(cov, cItems1)
            alpha = 1 - cVar0 / (cVar0 + cVar1)
            w[cItems0] *= alpha; w[cItems1] *= 1 - alpha
    return w

def get_hrp_weights(cov, corr):
    dist = np.sqrt((1 - corr) / 2)
    link = sch.linkage(squareform(dist), 'single')
    sortIx = getQuasiDiag(link)
    sortIx = corr.index[sortIx].tolist()
    return getRecBipart(cov, sortIx).sort_index()

def get_equal_weights(n_assets):
    return np.ones(n_assets) / n_assets

def get_mvo_weights(mean_returns, cov_matrix):
    num_assets = len(mean_returns)
    args = (mean_returns, cov_matrix)
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, 1.0) for asset in range(num_assets))
    def neg_sharpe(weights, mean_returns, cov_matrix):
        p_ret = np.sum(mean_returns * weights) * 252
        p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
        return -(p_ret / (p_vol + 1e-6))
    try:
        init_guess = num_assets*[1./num_assets,]
        result = minimize(neg_sharpe, init_guess, args=args,
                          method='SLSQP', bounds=bounds, constraints=constraints)
        return pd.Series(result.x, index=mean_returns.index)
    except:
        return pd.Series(1/num_assets, index=mean_returns.index)

# --- 3. ROBUST BACKTEST ENGINE ---

print("Running Robust Walk-Forward Backtest...")
sim_start = "2018-01-01"
sim_prices = data.loc[sim_start:]
rebalance_dates = sim_prices.resample('QE').last().index

portfolio_values = pd.DataFrame(index=sim_prices.index, columns=['Equal Weight', 'HRP', 'Max Sharpe'])
portfolio_values.iloc[0] = 100.0

holdings_eq = None; holdings_hrp = None; holdings_mvo = None

for i in range(1, len(sim_prices)):
    today = sim_prices.index[i]
    
    if holdings_eq is not None:
        portfolio_values.loc[today, 'Equal Weight'] = np.dot(holdings_eq, sim_prices.loc[today])
        portfolio_values.loc[today, 'HRP'] = np.dot(holdings_hrp, sim_prices.loc[today])
        portfolio_values.loc[today, 'Max Sharpe'] = np.dot(holdings_mvo, sim_prices.loc[today])
    else:
        portfolio_values.loc[today] = 100.0

    if today in rebalance_dates or holdings_eq is None:
        lookback_data = returns.loc[:today].iloc[-127:-1] 
        if len(lookback_data) > 100:
            cov = lookback_data.cov()
            corr = lookback_data.corr()
            means = lookback_data.mean()
            w_eq = pd.Series(get_equal_weights(len(tickers)), index=tickers)
            w_hrp = get_hrp_weights(cov, corr)
            w_mvo = get_mvo_weights(means, cov)
            
            current_val = portfolio_values.loc[today]
            holdings_eq = (current_val['Equal Weight'] * w_eq) / sim_prices.loc[today]
            holdings_hrp = (current_val['HRP'] * w_hrp) / sim_prices.loc[today]
            holdings_mvo = (current_val['Max Sharpe'] * w_mvo) / sim_prices.loc[today]

portfolio_values = portfolio_values.dropna().astype(float)
portfolio_values.index = pd.to_datetime(portfolio_values.index)

# --- 4. VISUALIZATION FUNCTIONS---

def plot_timeline(perf_val):
    # FIGURE 1: The Timeline & Drawdown
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    
    # 1A. Main Equity Curve
    perf_val.plot(ax=ax1, linewidth=2.5, color=['#95a5a6', '#e67e22', '#2ecc71'])
    ax1.set_title("The Battle of Regimes: 8 Years of Risk vs. Reward", fontsize=20, fontweight='bold', pad=30)
    ax1.set_ylabel("Portfolio Value ($100 Initial)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=12, frameon=True)

    # Annotations
    events = [
        ('2018-03-22', 'Trade War', 'gray', 1.02),
        ('2020-03-11', 'COVID Crash', 'red', 1.12),
        ('2020-11-09', 'Stimulus', 'green', 1.02),
        ('2022-03-17', 'Fed Hikes', 'orange', 1.12),
        ('2022-11-01', 'Inflation Peak', 'purple', 1.02),
        ('2025-01-20', 'Current Era', 'blue', 1.12)
    ]
    y_min, y_max = ax1.get_ylim()
    ax1.set_ylim(y_min, y_max * 1.2)
    
    for date, label, color, h_mult in events:
        try:
            d = pd.to_datetime(date)
            ax1.axvline(d, color=color, linestyle='--', alpha=0.5, linewidth=1.5)
            ax1.text(d, y_max * h_mult, label, color='white', fontweight='bold', fontsize=10,
                     ha='center', va='center', 
                     bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', boxstyle='round,pad=0.3'))
        except: pass

    # 1B. Drawdown
    drawdown = (perf_val / perf_val.cummax()) - 1
    drawdown.plot(ax=ax2, linewidth=1.5, color=['#95a5a6', '#e67e22', '#2ecc71'], legend=False)
    ax2.fill_between(drawdown.index, drawdown['HRP'], 0, alpha=0.1, color='#e67e22')
    ax2.set_title("Drawdown Profile (Pain Index)", fontsize=14, fontweight='bold')
    ax2.set_ylabel("% Below Peak", fontsize=12)
    ax2.grid(True, alpha=0.3)

    # Year Labels on Bottom
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax2.tick_params(axis='x', rotation=0, labelsize=12, labelbottom=True)
    
    plt.tight_layout()
    plt.show()

def plot_allocation(returns_data):
    # FIGURE 2: The Bar Chart (2026 Bets)
    rec_window = returns_data.iloc[-126:]
    w_eq = pd.Series(get_equal_weights(len(tickers)), index=tickers)
    w_hrp = get_hrp_weights(rec_window.cov(), rec_window.corr())
    w_mvo = get_mvo_weights(rec_window.mean(), rec_window.cov())
    
    # Max Sharpe
    df_future = pd.DataFrame({'Equal Weight': w_eq, 'HRP': w_hrp, 'Max Sharpe': w_mvo})
    df_future = df_future.sort_values(by='HRP', ascending=False)

    fig, ax = plt.subplots(figsize=(14, 8))
    df_future.plot(kind='bar', ax=ax, width=0.8, color=['#95a5a6', '#e67e22', '#2ecc71'])
    ax.set_title("2026 Allocation Bets: Where the Models Disagree", fontsize=20, fontweight='bold')
    ax.set_ylabel("Weight %", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.legend(fontsize=12, title="Strategy")
    plt.tight_layout()
    plt.show()

def plot_metrics(perf_val):
    # FIGURE 3: The Scorecard Table
    total_ret = (perf_val.iloc[-1] / 100) - 1
    vol = perf_val.pct_change().std() * np.sqrt(252)
    sharpe = (perf_val.pct_change().mean() * 252) / vol
    drawdown = (perf_val / perf_val.cummax()) - 1
    mdd = drawdown.min()
    
    metrics = pd.DataFrame({'Total Return': total_ret, 'Ann. Vol': vol, 'Sharpe Ratio': sharpe, 'Max Drawdown': mdd})
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis('off')
    ax.set_title("Performance Scorecard (2018-2025)", fontsize=16, fontweight='bold')
    
    table = ax.table(cellText=np.round(metrics.values, 2),
                     colLabels=metrics.columns,
                     rowLabels=metrics.index,
                     loc='center', cellLoc='center')
    table.scale(1, 2)
    table.set_fontsize(14)
    plt.tight_layout()
    plt.show()

# --- 5. EXECUTE ---
plot_timeline(portfolio_values)
plot_allocation(returns)
plot_metrics(portfolio_values)