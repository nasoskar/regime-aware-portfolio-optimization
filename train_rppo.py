# train_rppo.py
# Usage: python train_rppo.py
import os
os.environ['OMP_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
import pandas as pd
import wandb
from wandb.integration.sb3 import WandbCallback
from sb3_contrib import RecurrentPPO
from environment import PortfolioEnv
import sys

FOLDS = [int(sys.argv[sys.argv.index('--fold') + 1])] if '--fold' in sys.argv else [1, 2, 3, 4]
VERSIONS = ['vanilla', 'vix_only', 'hard_labels', 'soft_probabilities', 'trend', 'macro']
SEEDS = [0, 12, 25, 38, 42]
WINDOW = 1                        # today's regime only; the LSTM provides the memory

# same settings as PPO
K, REWARD = 5, 'penalty'
LR, KL = 3e-4, 0.03
STEPS, N_STEPS = 40_000, 512

for fold in FOLDS:
    train_df = pd.read_csv(f'folds/fold{fold}_train.csv', parse_dates=['Date'])
    out_dir = f'models/fold{fold}'
    os.makedirs(out_dir, exist_ok=True)

    for version in VERSIONS:
        for seed in SEEDS:
            name = f'rppo_{version}_w{WINDOW}_seed{seed}'
            path = f'{out_dir}/{name}.zip'
            if os.path.exists(path):
                print('skip (already trained):', path)
                continue

            env = PortfolioEnv(train_df, version, 'training', regime_window=WINDOW,
                               k=K, reward_type=REWARD)

            config = {'fold': fold, 'learner': 'rppo', 'version': version,
                      'regime_window': WINDOW, 'seed': seed, 'k': K, 'reward_type': REWARD,
                      'total_timesteps': STEPS, 'n_steps': N_STEPS, 'batch_size': 64,
                      'learning_rate': LR, 'gamma': 0.99, 'target_kl': KL,
                      'lookback': env.lookback_window, 'cost_rate': env.cost_rate,
                      'episode_length': env.episode_length, 'log_scale': 0.5,
                      'weight_cap': 0.4, 'obs_size': env.observation_space.shape[0], 'lstm_hidden_size': 64}
            run = wandb.init(project='regime-rppo-main', config=config,
                             name=f'fold{fold}_{name}', group=f'fold{fold}_{version}',
                             sync_tensorboard=True, reinit=True)

            model = RecurrentPPO('MlpLstmPolicy', env, learning_rate=LR, n_steps=N_STEPS,
                                 batch_size=64, gamma=0.99, target_kl=KL, seed=seed,
                                 device='cpu', verbose=0, tensorboard_log=f'runs/{run.id}', policy_kwargs=dict(lstm_hidden_size=64))
            model.learn(total_timesteps=STEPS, callback=WandbCallback(verbose=0))
            model.save(path)
            run.finish()
            print('saved', path, '| obs size', config['obs_size'])

print('all RecurrentPPO training finished')