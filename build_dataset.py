'''
   Builds the dataset for each of the four walk-forward folds.
   For every fold, it computes all the regime signals using only that
   fold's training data, then saves a train and test csv file
'''
import os
import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from scipy.stats import multivariate_normal    

ASSETS = ['SPY', 'EFA', 'VNQ', 'BIL', 'TLT', 'LQD', 'GLD', 'DBC']

FOLDS = [  #fold periods
    ('2012-12-31', '2013-01-01', '2015-12-31'),
    ('2015-12-31', '2016-01-01', '2018-12-31'),
    ('2018-12-31', '2019-01-01', '2021-12-31'),
    ('2022-11-22', '2022-11-23', '2026-09-29'),  
]

# Downloads
vix = yf.download('^VIX', start='2007-01-04', auto_adjust=True)['Close'].squeeze()

regime = yf.download(['SPY', '^VIX'], start='2007-01-01', end='2026-09-30', auto_adjust=True)['Close']
regime = regime.dropna()
regime['SPY_log_returns'] = np.log(regime['SPY'] / regime['SPY'].shift(1))
regime.dropna(inplace=True)

tnx = yf.download('^TNX', start='2007-04-01', auto_adjust=True)['Close'].squeeze()
irx = yf.download('^IRX', start='2007-04-01', auto_adjust=True)['Close'].squeeze()
hyg = yf.download('HYG', start='2007-04-01', auto_adjust=True)['Close'].squeeze()
ief = yf.download('IEF', start='2007-04-01', auto_adjust=True)['Close'].squeeze()

macro = pd.DataFrame({
    'yield_slope': tnx - irx,
    'credit_ratio': np.log(hyg / ief),
}).dropna()
macro['credit_stress'] = macro['credit_ratio'].diff(21) #change over 1 month
macro['slope_change'] = macro['yield_slope'].diff(63)  #change over 3 months
macro = macro[['slope_change', 'credit_stress']].dropna()

# asset returns + trend (trend needs no refitting)
base = pd.read_csv('full_dataset.csv', parse_dates=['Date'])
base = base[['Date'] + ASSETS + ['trend_regime']]
base = base.rename(columns={'trend_regime': 'trend_state'})

def forward_filter(model, X): 
    #avoiding look-ahead, the forward filter updates the state probabilities one day at a time, using only data up to that day.
    n, K = len(X), model.n_components
    B = np.column_stack([multivariate_normal(model.means_[k], model.covars_[k], allow_singular=True).pdf(X)
                         for k in range(K)])
    alpha = np.zeros((n, K))
    a = model.startprob_ * B[0]
    alpha[0] = a / a.sum()
    for t in range(1, n):
        #each day takes yesterday's belief, moves it forward with the transition matrix and multiplies 
        #by how likely today's data is in each state
        a = (alpha[t - 1] @ model.transmat_) * B[t] 
        alpha[t] = a / a.sum() # normalization
    return alpha


def macro_regime(macro, train_end, n_states=3, n_restarts=10):
    train = macro.loc[:train_end]
    scaler = StandardScaler().fit(train.values)
    X_train = scaler.transform(train.values)
    X_all = scaler.transform(macro.values)

    best, best_score = None, -np.inf
    for seed in range(n_restarts):
        m = hmm.GaussianHMM(n_components=n_states, covariance_type='full', n_iter=200, random_state=seed)
        m.fit(X_train)
        score = m.score(X_train)
        if score > best_score:
            best, best_score = m, score

    probs = forward_filter(best, X_all)
    order = np.argsort(-best.means_[:, 1])      
    probs = probs[:, order]

    out = pd.DataFrame(probs, index=macro.index, columns=[f'p_macro{i}' for i in range(n_states)])
    return out.shift(1).dropna(), best         


def market_regime(regime, train_end):
    X = regime[['SPY_log_returns', '^VIX']].values
    n_train = (regime.index <= train_end).sum()         
    scaler = StandardScaler().fit(X[:n_train])
    X_scaled = scaler.transform(X)
    X_train = X_scaled[:n_train]

    best, best_score = None, -np.inf
    for seed in range(10):
        m = hmm.GaussianHMM(n_components=3, covariance_type='full', n_iter=200, random_state=seed)
        m.fit(X_train)
        score = m.score(X_train)
        if score > best_score:
            best, best_score = m, score

    likelihood = np.column_stack([multivariate_normal.logpdf(X_scaled, mean=best.means_[k], cov=best.covars_[k])
                                  for k in range(3)])
    belief = np.zeros((len(X_scaled), 3))
    for i in range(len(X_scaled)):
        prior = best.startprob_ if i == 0 else np.dot(belief[i - 1], best.transmat_)
        log_post = likelihood[i] + np.log(prior + 1e-300)
        log_post -= log_post.max()
        post = np.exp(log_post)
        belief[i] = post / post.sum()

    order = np.argsort(scaler.inverse_transform(best.means_)[:, 1]) 
    belief = belief[:, order]
    out = pd.DataFrame(belief, index=regime.index, columns=['p_state0', 'p_state1', 'p_state2'])
    out['hard_state'] = belief.argmax(axis=1)
    out = out.shift(1).dropna()   # one-day lag
    out['hard_state'] = out['hard_state'].astype(int)
    return out.reset_index()


def build_fold(train_end, test_start, test_end):
    df = base.copy()

    # VIX: scaler fitted on this fold's training years only
    train_vix = vix.loc[:train_end]
    vix_scaled = ((vix - train_vix.mean()) / train_vix.std(ddof=0)).shift(1)
    vix_scaled = vix_scaled.rename('vix_scaled').reset_index()
    vix_scaled['Date'] = pd.to_datetime(vix_scaled['Date'])
    df = df.merge(vix_scaled, on='Date', how='inner')

    # market HMM, refit on this fold's training years
    mk = market_regime(regime, train_end)
    df = df.merge(mk, on='Date', how='inner')
    df = pd.get_dummies(df, columns=['hard_state'], dtype=int)
    for s in range(3):                                   
        if f'hard_state_{s}' not in df.columns:
            df[f'hard_state_{s}'] = 0

    # macro HMM, refit on this fold's training years
    p_macro, _ = macro_regime(macro, train_end=train_end)
    df = pd.merge(df, p_macro, how='left', on='Date')
    macro_cols = ['p_macro0', 'p_macro1', 'p_macro2']
    df[macro_cols] = df[macro_cols].ffill()
    df = df.dropna(subset=macro_cols) 

    df = df[df['Date'] <= test_end]
    bad = df.isna().sum()
    assert bad.sum() == 0, f'NaNs in fold:\n{bad[bad > 0]}'
    train = df[df['Date'] <= train_end].reset_index(drop=True)
    test = df[df['Date'] >= test_start].reset_index(drop=True)
    return train, test

if __name__ == '__main__':
    os.makedirs('folds', exist_ok=True)
    for i, (train_end, test_start, test_end) in enumerate(FOLDS, 1):
        train, test = build_fold(train_end, test_start, test_end)
        train.to_csv(f'folds/fold{i}_train.csv', index=False)
        test.to_csv(f'folds/fold{i}_test.csv', index=False)
        print(f'fold {i}: train {len(train)} rows, test {len(test)} rows, '
              f'{test["Date"].min().date()} to {test["Date"].max().date()}')

