import numpy as np
import pandas as pd
from scipy.optimize import minimize
from environment import PortfolioEnv
from metrics import compute_metrics

ASSETS = ['SPY', 'EFA', 'VNQ', 'BIL', 'TLT', 'LQD', 'GLD', 'DBC']
LOOKBACK = 20


def min_var_weights(cov, cap=0.4): #Markowitz min-variance
    n = cov.shape[0] #covariance matrix of assets
    res = minimize(lambda w: w @ cov @ w, np.ones(n) / n, method='SLSQP', #optimiser to minimize the portfolio var. (wΣw)
                   bounds=[(0, cap)] * n,
                   constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1})
    w = np.clip(res.x, 0, cap) #weights must sum to 1, 40% cap
    return w / w.sum()


def min_var_baseline(R, start, n_days, window=252, every=21, cost=0.001): #runs it over time
    """
    R: daily returns of every day in train & test
    start: index of the first play day
    every: every 21 trad. days it reoptimizes
    window: uses last window days of returns to reoptimize
    """
    w = np.ones(R.shape[1]) / R.shape[1]  # starts equal-weight, pays the cost to move
    rets, turns = [], []
    for j in range(n_days):
        g = start + j
        turnover = 0.0
        if j % every == 0:   # monthly re-optimisation, past data only
            target = min_var_weights(np.cov(R[g - window:g].T))
            turnover = np.abs(target - w).sum()  # new target vs drifted weights
            w = target
        r = R[g]
        rets.append(w @ r - cost * turnover)
        turns.append(turnover)
        w = w * (1 + r)
        w = w / w.sum()  # weights drift with prices
    return np.array(rets), np.array(turns)


rows, daily = [], []
for i in range(1, 5): # main loop over the four folds

    #loading the datasets
    train = pd.read_csv(f'folds/fold{i}_train.csv', parse_dates=['Date'])
    test = pd.read_csv(f'folds/fold{i}_test.csv', parse_dates=['Date'])

    # equal-weight hold = zero action every day
    env = PortfolioEnv(test, 'vanilla', 'testing', k=1)
    obs, info = env.reset()
    r_ew, t_ew = [], []
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(np.zeros(env.n_assets, dtype=np.float32))
        r_ew.extend(info['daily_returns'])
        t_ew.append(info['turnover'])
        done = terminated or truncated
    r_ew = np.array(r_ew)
    n = len(r_ew)

    # SPY hold
    r_spy = env.raw_returns[LOOKBACK:LOOKBACK + n, 0]

    # min-variance
    R = pd.concat([train, test], ignore_index=True)[ASSETS].values #the first test days have a full year of history for the covariance
    r_mv, t_mv = min_var_baseline(R, start=len(train) + LOOKBACK, n_days=n)

    assert n == len(r_spy) == len(r_mv) #makes sure all three baselines cover exactly the same number of days.
    dates = test['Date'].iloc[LOOKBACK:LOOKBACK + n].values

    for name, r, t in [('equal_weight', r_ew, np.array(t_ew)), ('spy_hold', r_spy, np.zeros(n)), ('min_variance', r_mv, t_mv)]:
        rows.append({'fold': i, 'model': name, 'days': n, **compute_metrics(r, t)})
        daily.append(pd.DataFrame({'fold': i, 'Date': dates, 'model': name, 'return': r}))

res = pd.DataFrame(rows)
res.to_csv('test_results_baselines.csv', index=False)
pd.concat(daily).to_csv('test_daily_returns_baselines.csv', index=False)
print(res.round(3).to_string(index=False))