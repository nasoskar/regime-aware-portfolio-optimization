import numpy as np
import pandas as pd
from scipy.optimize import minimize
from environment import PortfolioEnv
from metrics import compute_metrics

COLS = ['SPY', 'EFA', 'VNQ', 'BIL', 'TLT', 'LQD', 'GLD', 'DBC']
test = pd.read_csv('test_dataset.csv', parse_dates=['Date'])
full = pd.read_csv('full_dataset.csv', parse_dates=['Date'])

rows = []

# 1. Equal-weight, buy and hold (zero action every day)
env = PortfolioEnv(test, 'vanilla', 'testing', k=1)
obs, info = env.reset()
r_ew = []
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(np.zeros(env.n_assets, dtype=np.float32))
    r_ew.extend(info['daily_returns'])
    done = terminated or truncated
r_ew = np.array(r_ew)
rows.append({'name': 'equal_weight_hold', 'seed': 0, **compute_metrics(r_ew)})

# 2. SPY, buy and hold, over the same days
spy = env.raw_returns[env.lookback_window : env.lookback_window + len(r_ew), 0]
rows.append({'name': 'spy_hold', 'seed': 0, **compute_metrics(spy)})

# 3. Min-variance Markowitz: long-only, 40% cap, 252-day window, monthly rebalance, 10 bps
def min_var_weights(cov, cap=0.4):
    n = cov.shape[0]
    cons = ({'type': 'eq', 'fun': lambda w: w.sum() - 1},)
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1 / n),
                   bounds=[(0, cap)] * n, constraints=cons, method='SLSQP')
    return res.x

def min_var_baseline(full_df, play_dates, cols, window=252, every=21, cost=0.001, cap=0.4):
    R = full_df.set_index('Date')[cols]
    w = np.full(len(cols), 1 / len(cols))          # same start as the agents: equal weights
    returns, volumes = [], []
    for i, d in enumerate(play_dates):
        fee = 0.0
        if i % every == 0:                         # rebalance once a month
            past = R.loc[:d].iloc[:-1].tail(window)    # only days strictly before d
            target = min_var_weights(np.cov(past.values, rowvar=False), cap)
            vol = np.abs(target - w).sum()
            fee = vol * cost
            volumes.append(vol)
            w = target
        r = R.loc[d].values
        returns.append(w @ r - fee)
        w = w * (1 + r)
        w = w / w.sum()                            
    return np.array(returns), volumes

play_dates = test['Date'].iloc[20:len(test) - 1]
r_mv, vols = min_var_baseline(full, play_dates, COLS)
assert len(r_mv) == len(r_ew), (len(r_mv), len(r_ew))   
rows.append({'name': 'min_variance', 'seed': 0, **compute_metrics(r_mv, vols, k=21)})

results = pd.DataFrame(rows)
print(results)
results.to_csv('test_results_baselines.csv', index=False)
pd.DataFrame({'equal_weight_hold': r_ew, 'spy_hold': spy, 'min_variance': r_mv}).to_csv(
    'test_daily_returns_baselines.csv', index=False)