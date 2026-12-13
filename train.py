# train.py
# Usage: python train.py
import os
os.environ['OMP_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
import pandas as pd
import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3 import PPO
from environment import PortfolioEnv

FOLDS = [1, 2, 3, 4]
WINDOWS = [1, 20]
ALL_VERSIONS = ['vanilla', 'vix_only', 'hard_labels', 'soft_probabilities', 'trend', 'macro']
SEEDS = [0, 12, 25, 38, 42]

# tuned settings
K, REWARD = 5, 'penalty'
LR, KL = 3e-4, 0.03
STEPS, N_STEPS = 40_000, 512      # k = 5: about 200,000 trading days of experience

for window in WINDOWS:
    versions = ALL_VERSIONS if window == 1 else [v for v in ALL_VERSIONS if v != 'vanilla']
    for fold in FOLDS:
        train_df = pd.read_csv(f'folds/fold{fold}_train.csv', parse_dates=['Date'])
        out_dir = f'models/fold{fold}'
        os.makedirs(out_dir, exist_ok=True)

        for version in versions:
            for seed in SEEDS:
                name = f'ppo_{version}_w{window}_seed{seed}'
                path = f'{out_dir}/{name}.zip'
                if os.path.exists(path):
                    print('skip (already trained):', path)
                    continue

                env = PortfolioEnv(train_df, version, 'training', regime_window=window,
                                   k=K, reward_type=REWARD)

                config = {'fold': fold, 'learner': 'ppo', 'version': version,
                          'regime_window': window, 'seed': seed, 'k': K, 'reward_type': REWARD,
                          'total_timesteps': STEPS, 'n_steps': N_STEPS, 'batch_size': 64,
                          'learning_rate': LR, 'gamma': 0.99, 'target_kl': KL,
                          'lookback': env.lookback_window, 'cost_rate': env.cost_rate,
                          'episode_length': env.episode_length, 'log_scale': 0.5,
                          'weight_cap': 0.4, 'obs_size': env.observation_space.shape[0]}
                run = wandb.init(project='regime-ppo-main', config=config,
                                 name=f'fold{fold}_{name}', group=f'fold{fold}_{version}_w{window}',
                                 sync_tensorboard=True, reinit=True)

                model = PPO('MlpPolicy', env, learning_rate=LR, n_steps=N_STEPS, batch_size=64,
                            gamma=0.99, target_kl=KL, seed=seed, device='cpu', verbose=0,
                            tensorboard_log=f'runs/{run.id}')
                model.learn(total_timesteps=STEPS, callback=WandbCallback(verbose=0))
                model.save(path)
                run.finish()
                print('saved', path, '| obs size', config['obs_size'])

print('all training finished')