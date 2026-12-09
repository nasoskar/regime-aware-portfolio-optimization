# tune_hparams.py
import os
os.environ['OMP_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
import json
import pandas as pd
import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3 import PPO
from environment import PortfolioEnv
from metrics import compute_metrics

K, REWARD, STEPS, N_STEPS = 5, 'penalty', 40_000, 512
LRS = [1e-4, 3e-4, 1e-3] # learning rate
KLS = [0.01, 0.03, 0.1] # target kl
SEEDS = [0, 12, 25, 38, 42]
os.makedirs('tuning', exist_ok=True)

fold1 = pd.read_csv('folds/fold1_train.csv', parse_dates=['Date'])
train_df = fold1[fold1['Date'] <= '2010-12-31'].reset_index(drop=True)
val_df = fold1[fold1['Date'] > '2010-12-31'].reset_index(drop=True)


def evaluate(model, df):
    env = PortfolioEnv(df, 'vanilla', 'testing', k=K)
    obs, info = env.reset()
    returns, turnovers, done = [], [], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        returns.extend(info['daily_returns'])
        turnovers.append(info['turnover'])
        done = terminated or truncated
    return compute_metrics(returns, turnovers, k=K)


rows = []
for lr in LRS:
    for kl in KLS:
        for seed in SEEDS:
            run = wandb.init(project='regime-ppo-tuning-hparams', reinit=True,
                             name=f'lr{lr}_kl{kl}_seed{seed}', group=f'lr{lr}_kl{kl}',
                             config={'lr': lr, 'target_kl': kl, 'seed': seed, 'k': K,
                                     'reward_type': REWARD, 'total_timesteps': STEPS},
                             sync_tensorboard=True)
            env = PortfolioEnv(train_df, 'vanilla', 'training', k=K, reward_type=REWARD)
            model = PPO('MlpPolicy', env, learning_rate=lr, n_steps=N_STEPS, batch_size=64,
                        gamma=0.99, target_kl=kl, seed=seed, device='cpu', verbose=0,
                        tensorboard_log=f'runs/{run.id}')
            model.learn(total_timesteps=STEPS, callback=WandbCallback(verbose=0))
            m = evaluate(model, val_df)
            wandb.log({f'val/{key}': value for key, value in m.items()})
            run.finish()
            rows.append({'lr': lr, 'target_kl': kl, 'seed': seed, **m})
            print(lr, kl, seed, round(m['sharpe'], 3))

res = pd.DataFrame(rows)
res.to_csv('tuning/hparams.csv', index=False)
summary = res.groupby(['lr', 'target_kl'])['sharpe'].agg(['mean', 'std'])
print(summary.round(3))

default = summary.loc[(3e-4, 0.03)]
best = summary['mean'].idxmax()
if best != (3e-4, 0.03) and summary.loc[best, 'mean'] > default['mean'] + default['std']:
    choice = {'learning_rate': best[0], 'target_kl': best[1]}
else:
    choice = {'learning_rate': 3e-4, 'target_kl': 0.03}
print('chosen:', choice)
json.dump(choice, open('tuning/hparams_choice.json', 'w'))