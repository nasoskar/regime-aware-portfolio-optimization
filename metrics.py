import numpy as np

def compute_metrics(returns, turnovers=None, k=1):
    '''
    function that has all the metrics to be used for the experiments
    '''
    returns = np.asarray(returns)
    cum = np.cumprod(1 + returns)
    years = len(returns) / 252
    max_dd = (cum / np.maximum.accumulate(cum) - 1).min()
    downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2))   # downside deviation
    return {
        'sharpe': returns.mean() / returns.std() * np.sqrt(252),
        'sortino': returns.mean() / downside * np.sqrt(252),
        'calmar': (cum[-1] ** (1 / years) - 1) / abs(max_dd),   # yearly return / worst drawdown
        'final_value': cum[-1],
        'max_drawdown': max_dd,
        'turnover': np.mean(turnovers) / k if turnovers is not None else np.nan,
    }