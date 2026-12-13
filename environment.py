import gymnasium as gym
import pandas as pd
import numpy as np
from scipy.special import softmax
from stable_baselines3.common.env_checker import check_env

class PortfolioEnv(gym.Env): # inherits from gymnasium
    def __init__(self, df, version, flag, regime_window=1, k=1, reward_type='return', risk_aversion=10.0):
        super().__init__()
        self.lookback_window = 20
        self.cost_rate = 0.001
        self.raw_returns = df[['SPY', 'EFA', 'VNQ', 'BIL', 'TLT', 'LQD', 'GLD', 'DBC']].to_numpy()
        self.version = version
        self.obs_returns = self.raw_returns * 100 # scaling returns to percentages so the network's inputs aren't tiny numbers
        self.no_obs = self.lookback_window * self.raw_returns.shape[1] + self.raw_returns.shape[1]  # 168
        self.n_assets = self.raw_returns.shape[1]
        self.weights = np.full(self.n_assets, 1/self.n_assets) # equal weights in initialization
        self.dates = df['Date'].to_numpy()
        self.t = self.lookback_window
        self.regime_window = regime_window
        self.k = k
        self.reward_type = reward_type # defines the reward of the agent
        self.risk_aversion = risk_aversion # lambda in penalty reward formula penalizing how strongly volatile days are punished

        self.flag = flag # either training or testing
        if self.flag == 'training': 
            self.episode_length = 252 # one year
        elif self.flag == 'testing':
            self.episode_length = len(self.dates) 
        else:
            raise ValueError("Flag not supported. Use training or testing.")

        if self.version == 'vix_only':
            self.regime = df[['vix_scaled']].to_numpy()
        elif self.version == 'soft_probabilities':
            self.regime = df[['p_state0', 'p_state1', 'p_state2']].to_numpy()
        elif self.version == 'hard_labels':
            self.regime = df[['hard_state_0', 'hard_state_1', 'hard_state_2']].to_numpy()
        elif self.version == 'vanilla':
            self.regime = np.empty((len(df), 0))
        elif self.version == 'trend':
            self.regime = df[['trend_state']].to_numpy()
        elif self.version == 'macro':
            self.regime = df[['p_macro0', 'p_macro1', 'p_macro2']].to_numpy()
        else:
            raise ValueError("Version not supported.")

        self.no_obs += self.regime.shape[1] * self.regime_window # adding the regime inputs

        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32) # continuous values -1 to +1, weight updates
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.no_obs,), dtype=np.float32) #input size

    def get_observation(self):
        
        regime_part = self.regime[self.t - self.regime_window + 1 : self.t + 1].flatten()
        r = np.concatenate([self.obs_returns[self.t - self.lookback_window : self.t].flatten(), #returns of the 20 days before day t
        self.weights, regime_part])
        r = r.astype(np.float32)
        return r

    def reset(self, seed=None, options=None): # runs at the start of every ep, sets the env back to its start date
        super().reset(seed=seed)

        self.weights = np.full(self.n_assets, 1/self.n_assets) #resets weights to equal

        if self.flag == 'training':
            self.t = self.np_random.integers(self.lookback_window, (len(self.dates) - self.episode_length - 1))  #for training pick a random start, leaving room for 252 days.
        elif self.flag == 'testing':
            self.t = self.lookback_window # always at day 20
        observation = self.get_observation() 
        self.steps = 0
        info = {}

        return observation, info

    def step(self, action): #decision of the agent, sets new weights

        self.steps += 1
        terminated = False # a market never ends
        info = {}
        probabilities = softmax(np.log(self.weights + 1e-8) + action * 0.5)
        probabilities = np.minimum(probabilities, 0.4) #40% cap on weights
        probabilities = probabilities / probabilities.sum()
        daily = []

        traded_volume = np.abs(probabilities - self.weights).sum()
        trading_fee = traded_volume * self.cost_rate
        w = probabilities

        for i in range(self.k): # the 5-day loop
            if self.t >= len(self.dates) - 1:
                break
            r = self.raw_returns[self.t]
            net = np.dot(w, r) - (trading_fee if i == 0 else 0.0)
            daily.append(net)
            sizes = w * (1 + r)
            w = sizes / sizes.sum()
            self.t += 1 # move to the next day

        self.weights = w
        daily = np.array(daily)
        
        observation = self.get_observation() 
        truncated = bool((self.steps >= self.episode_length // self.k) or (self.t >= len(self.dates) - 1))
        info = {'turnover': traded_volume, 'daily_returns': daily}

        if self.reward_type == 'return':
            reward = daily.sum()
        elif self.reward_type == 'penalty':
            reward = daily.sum() - self.risk_aversion * (daily ** 2).sum()
        else:
            raise ValueError('reward type must be return or penalty')

        return observation, reward, terminated, truncated, info

