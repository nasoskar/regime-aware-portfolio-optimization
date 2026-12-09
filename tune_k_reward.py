# tune_k_reward.py
# Usage: python tune_k_reward.py --fold 1 [--dry]
import sys
import json
import numpy as np
import pandas as pd
import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3 import PPO
from environment import PortfolioEnv
from metrics import compute_metrics

FOLD = int(sys.argv[sys.argv.index('--fold') + 1])
PROJECT = 'regime-ppo-tuning-k-reward'

KS = [1, 5, 21]
REWARDS = ['return', 'penalty']
SEEDS = [0, 12, 25, 38, 42]
VAL_DAYS = 504                      # last ~2 years of the fold's training data
BUDGET = {1: (200_000, 2048), 5: (40_000, 512), 21: (10_000, 128)}

# split this fold's training data into tuning-train and validation
fold_train = pd.read_csv(f'folds/fold{FOLD}_train.csv', parse_dates=['Date'])
train_df = fold_train.iloc[:-VAL_DAYS].reset_index(drop=True)
val_df = fold_train.iloc[-VAL_DAYS:].reset_index(drop=True)
print(f'fold {FOLD}: tune-train {train_df.Date.min().date()} to {train_df.Date.max().date()} '
      f'({len(train_df)} days), val {val_df.Date.min().date()} to {val_df.Date.max().date()}')


def evaluate(model, df, k):
    env = PortfolioEnv(df, 'vanilla', 'testing', k=k)
    obs, info = env.reset()
    returns, turnovers = [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        returns.extend(info['daily_returns'])
        turnovers.append(info['turnover'])
        done = terminated or truncated
    return compute_metrics(returns, turnovers, k=k)


rows = []
for k in KS:
    steps, n_steps = BUDGET[k]
    for reward in REWARDS:
        for seed in SEEDS:
            config = {'fold': FOLD, 'version': 'vanilla', 'k': k, 'reward_type': reward,
                      'seed': seed, 'total_timesteps': steps, 'n_steps': n_steps,
                      'batch_size': 64, 'learning_rate': 3e-4, 'gamma': 0.99, 'target_kl': 0.03}
            run = wandb.init(project=PROJECT, config=config,
                             name=f'fold{FOLD}_k{k}_{reward}_seed{seed}',
                             group=f'fold{FOLD}_k{k}_{reward}',
                             sync_tensorboard=True, reinit=True)

            env = PortfolioEnv(train_df, 'vanilla', 'training', k=k, reward_type=reward)
            model = PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=n_steps, batch_size=64,
                        gamma=0.99, target_kl=0.03, seed=seed, device='cpu', verbose=0,
                        tensorboard_log=f'runs/{run.id}')
            model.learn(total_timesteps=steps, callback=WandbCallback(verbose=0))

            m = evaluate(model, val_df, k)
            wandb.log({f'val/{key}': value for key, value in m.items()})
            run.finish()

            rows.append({'fold': FOLD, 'k': k, 'reward': reward, 'seed': seed, **m})
            print(FOLD, k, reward, seed, round(m['sharpe'], 3), round(m['turnover'], 4))

res = pd.DataFrame(rows)
res.to_csv(f'tuning/fold{FOLD}_k_reward.csv', index=False)

summary = res.groupby(['k', 'reward'])['sharpe'].agg(['mean', 'std'])
print(summary.round(3))

# decision rule: keep the default (k=1, return) unless another setting's mean Sharpe
# beats the default's mean by more than the default's seed std
default = summary.loc[(1, 'return')]
best = summary['mean'].idxmax()
if best != (1, 'return') and summary.loc[best, 'mean'] > default['mean'] + default['std']:
    choice = {'k': int(best[0]), 'reward': best[1]}
else:
    choice = {'k': 1, 'reward': 'return'}
print('chosen:', choice)
with open(f'tuning/fold{FOLD}_choice.json', 'w') as f:
    json.dump(choice, f)