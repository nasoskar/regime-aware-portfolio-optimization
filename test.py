# test.py
# Usage: python test.py
import os
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from environment import PortfolioEnv
from metrics import compute_metrics

FOLDS = [1, 2, 3, 4]
WINDOWS = [1, 20]
ALL_VERSIONS = ['vanilla', 'vix_only', 'hard_labels', 'soft_probabilities', 'trend', 'macro']
SEEDS = [0, 12, 25, 38, 42]
K = 5
LOOKBACK = 20

os.makedirs('results', exist_ok=True)

for window in WINDOWS:
    versions = ALL_VERSIONS if window == 1 else [v for v in ALL_VERSIONS if v != 'vanilla']
    rows, daily = [], []

    for fold in FOLDS:
        test_df = pd.read_csv(f'folds/fold{fold}_test.csv', parse_dates=['Date'])

        for version in versions:
            for seed in SEEDS:
                path = f'models/fold{fold}/ppo_{version}_w{window}_seed{seed}.zip'
                if not os.path.exists(path):
                    print('missing:', path)
                    continue

                model = PPO.load(path, device='cpu')
                env = PortfolioEnv(test_df, version, 'testing', regime_window=window, k=K)
                obs, info = env.reset()
                returns, turnovers, done = [], [], False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    returns.extend(info['daily_returns'])
                    turnovers.append(info['turnover'])
                    done = terminated or truncated

                m = compute_metrics(returns, turnovers, k=K)
                rows.append({'fold': fold, 'learner': 'ppo', 'version': version, 'window': window,
                             'seed': seed, 'days': len(returns), **m})
                dates = test_df['Date'].iloc[LOOKBACK:LOOKBACK + len(returns)].values
                daily.append(pd.DataFrame({'fold': fold, 'Date': dates, 'learner': 'ppo',
                                           'version': version, 'window': window, 'seed': seed,
                                           'return': returns}))
                print(f'fold {fold} | {version} w{window} seed {seed} | '
                      f'sharpe {m["sharpe"]:.3f} | turnover {m["turnover"]:.4f} | days {len(returns)}')

    res = pd.DataFrame(rows)
    res.to_csv(f'results/ppo_w{window}.csv', index=False)
    pd.concat(daily).to_csv(f'results/ppo_w{window}_daily.csv', index=False)
    print(f'\n=== window {window}: mean sharpe by fold and version')
    print(res.groupby(['version', 'fold'])['sharpe'].agg(['mean', 'std']).round(3).unstack('fold'))

print('testing finished')