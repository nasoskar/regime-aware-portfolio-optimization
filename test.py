import pandas as pd
from stable_baselines3 import PPO
from environment import PortfolioEnv      
import numpy as np
from metrics import compute_metrics

VERSION = ['soft_probabilities', 'hard_labels', 'vix_only', 'trend', 'macro']
SEED = [0,12,25,38,42]
K = 1
rows = []     
daily_returns = {}
df = pd.read_csv('test_dataset.csv', parse_dates=['Date'])

for version in VERSION:
    for seed in SEED:

        name = f'{version}_regimehist'
        env = PortfolioEnv(df, version, 'testing', regime_window=20, k=K)
        model = PPO.load(f'train/final{version}_regimehist_seed{seed}.zip', device='cpu')

        obs, info = env.reset()
        done = False
        returns = []
        turnovers = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            turnovers.append(info['turnover'])
            returns.extend(info['daily_returns'])

        returns = np.array(returns)
        daily_returns[f'{name}_s{seed}'] = returns        
        rows.append({'name': name, 'seed': seed, **compute_metrics(returns, turnovers, K)})

pd.DataFrame(rows).to_csv('test_results_regimehist.csv', index=False)
pd.DataFrame(daily_returns).to_csv('test_daily_returns_regimehist.csv', index=False)

