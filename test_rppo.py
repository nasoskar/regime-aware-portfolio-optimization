# test_rppo.py
# Usage: python test_rppo.py
import os
import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO
from environment import PortfolioEnv
from metrics import compute_metrics

FOLDS = [1, 2, 3, 4]
VERSIONS = ['vanilla', 'vix_only', 'hard_labels', 'soft_probabilities', 'trend', 'macro']
SEEDS = [0, 12, 25, 38, 42]
WINDOW = 1
K = 5
LOOKBACK = 20

os.makedirs('results', exist_ok=True)
rows, daily = [], []

for fold in FOLDS:
    test_df = pd.read_csv(f'folds/fold{fold}_test.csv', parse_dates=['Date'])

    for version in VERSIONS:
        for seed in SEEDS:
            path = f'models/fold{fold}/rppo_{version}_w{WINDOW}_seed{seed}.zip'
            if not os.path.exists(path):
                print('missing:', path)
                continue

            model = RecurrentPPO.load(path, device='cpu')
            env = PortfolioEnv(test_df, version, 'testing', regime_window=WINDOW, k=K)
            obs, info = env.reset()

            lstm_state = None                          # the LSTM's memory, empty at the start
            episode_start = np.ones((1,), dtype=bool)  # tells the LSTM a new episode begins
            returns, turnovers, done = [], [], False
            while not done:
                action, lstm_state = model.predict(obs, state=lstm_state,
                                                   episode_start=episode_start,
                                                   deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_start = np.zeros((1,), dtype=bool)   # memory carries on from here
                returns.extend(info['daily_returns'])
                turnovers.append(info['turnover'])
                done = terminated or truncated

            m = compute_metrics(returns, turnovers, k=K)
            rows.append({'fold': fold, 'learner': 'rppo', 'version': version, 'window': WINDOW,
                         'seed': seed, 'days': len(returns), **m})
            dates = test_df['Date'].iloc[LOOKBACK:LOOKBACK + len(returns)].values
            daily.append(pd.DataFrame({'fold': fold, 'Date': dates, 'learner': 'rppo',
                                       'version': version, 'window': WINDOW, 'seed': seed,
                                       'return': returns}))
            print(f'fold {fold} | {version} seed {seed} | sharpe {m["sharpe"]:.3f} | '
                  f'turnover {m["turnover"]:.4f} | days {len(returns)}')

res = pd.DataFrame(rows)
res.to_csv('results/rppo_w1.csv', index=False)
pd.concat(daily).to_csv('results/rppo_w1_daily.csv', index=False)
print(res.groupby(['version', 'fold'])['sharpe'].agg(['mean', 'std']).round(3).unstack('fold'))
print('testing finished')