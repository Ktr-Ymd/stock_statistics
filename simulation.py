import numpy as np
import pandas as pd

def run_monte_carlo(
    initial_amount: float,
    monthly_contribution: float,
    years: int,
    risk_annual: float,
    return_annual: float,
    n_trials: int,
    fee_annual: float = 0.0,
    leverage: float = 1.0,
    tax_rate: float = 0.20315,
    inflation_rate: float = 0.0,
    withdrawal_config: dict = None
):
    """
    Runs a Monte Carlo simulation for an investment.
    
    Args:
        ...
        inflation_rate (float): Annual inflation rate (%).
        withdrawal_config (dict): {
            "mode": bool, 
            "start_year": int, 
            "amount_year": float, # Fixed amount per year
            "rate_year": float # Fixed rate (%) of remaining balance per year
        }
        
    Returns:
        dict: Stats including real values and drawdowns.
    """
    withdrawal_config = withdrawal_config or {"mode": False}
    
    months = years * 12
    dt = 1/12
    
    # Convert percentages to decimals
    mu = return_annual / 100
    sigma = risk_annual / 100
    fee = fee_annual / 100
    inf = inflation_rate / 100
    
    mu_eff = mu * leverage
    sigma_eff = sigma * leverage
    
    drift = (mu_eff - 0.5 * sigma_eff**2) * dt
    vol = sigma_eff * np.sqrt(dt)
    
    # Random shocks
    random_shocks = np.random.normal(0, 1, size=(months, n_trials))
    monthly_returns = np.exp(drift + vol * random_shocks)
    
    fee_factor = 1 - (fee * dt) 
    
    asset_values = np.zeros((months + 1, n_trials))
    asset_values[0] = initial_amount
    
    # Drawdown tracking
    peak_values = np.full(n_trials, initial_amount)
    max_drawdowns = np.zeros(n_trials) # Ratio (positive value, e.g. 0.2 for -20%)
    
    # Withdrawal logic prep
    wd_mode = withdrawal_config.get("mode", False)
    wd_start_m = withdrawal_config.get("start_year", 60) * 12
    wd_amount_m = withdrawal_config.get("amount_year", 0) / 12
    wd_rate_m = withdrawal_config.get("rate_year", 0.0) / 100 / 12
    
    for t in range(1, months + 1):
        prev_value = asset_values[t-1]
        
        # 1. Growth
        growth = prev_value * monthly_returns[t-1]
        
        # 2. Fee
        after_fee = growth * fee_factor
        
        # 3. Cashflow (Contribution / Withdrawal)
        if wd_mode and t >= wd_start_m:
            # Withdrawal Phase
            w_amount = 0
            if wd_amount_m > 0:
                w_amount += wd_amount_m
            if wd_rate_m > 0:
                w_amount += after_fee * wd_rate_m
            
            # Check depletion
            current_val = np.maximum(after_fee - w_amount, 0)
        else:
            # Accumulation Phase
            current_val = after_fee + monthly_contribution
            
        asset_values[t] = current_val
        
        # Drawdown Calc
        # Peak is max of (Peak so far, Current Value)
        # But peak usually tracks "Peak to Date".
        peak_values = np.maximum(peak_values, current_val)
        # Drawdown = (Peak - Current) / Peak
        # Handle zero peak
        current_drawdowns = np.where(peak_values > 1e-9, (peak_values - current_val) / peak_values, 0)
        max_drawdowns = np.maximum(max_drawdowns, current_drawdowns)

    # Create DataFrame
    df_results = pd.DataFrame(asset_values)
    
    # Inflation Adjustment (Real Values)
    # real_t = nominal_t / (1 + inf)^(t/12)
    # Vectorized adjustment
    if inf != 0:
        time_years = np.arange(months + 1) / 12
        # Shape (months+1, 1) to broadcast against (months+1, n_trials)
        discount_factors = (1 + inf) ** time_years
        asset_values_real = asset_values / discount_factors[:, np.newaxis]
    else:
        asset_values_real = asset_values

    # Summary Stats (Nominal)
    percentiles = [10, 25, 50, 75, 90]
    df_summary = pd.DataFrame(index=df_results.index)
    for p in percentiles:
        df_summary[f'p{p}'] = np.percentile(asset_values, p, axis=1)
        
    # Summary Stats (Real) if needed. 
    # Let's add real median to statistics, but maybe not full graph for now unless requested.
    # The requirement says "Feature 5: Inflation Adjustment (Real Value)".
    # Better to return it in final stats.
    
    df_summary['mean'] = np.mean(asset_values, axis=1)
    
    final_values = asset_values[-1]
    final_values_real = asset_values_real[-1]
    
    invested_capital = initial_amount + (monthly_contribution * months) 
    # Note: invested capital also loses real value over time if we consider "Real Cost", but usually we compare Real Final Value vs Nominal Cost or logic varies.
    # Let's keep it simple: Real Final Value is purchasing power in today's money.
    
    profits = final_values - invested_capital
    taxes = np.where(profits > 0, profits * tax_rate, 0)
    final_values_after_tax = final_values - taxes
    
    final_stats = {
        'initial_investment': float(initial_amount),
        'total_contribution': float(monthly_contribution * months),
        'total_invested': float(invested_capital),
        'median_value': float(np.median(final_values)),
        'mean_value': float(np.mean(final_values)),
        'median_value_real': float(np.median(final_values_real)),
        'mean_value_real': float(np.mean(final_values_real)),
        'loss_probability': float(np.mean(final_values < invested_capital) * 100),
        'max_drawdown_median': float(np.median(max_drawdowns) * 100), # %
        'max_drawdown_90': float(np.percentile(max_drawdowns, 90) * 100), # Worst case (10% chance)
        'depletion_prob': float(np.mean(final_values <= 1e-1) * 100) # Prob of hitting 0
    }
    
    return {
        'results_raw': df_results, 
        'summary': df_summary,
        'final_stats': final_stats,
        'final_values': final_values,
        'asset_values_real': asset_values_real # Return full real array for plotting if needed
    }

def calculate_portfolio_stats(weights: list[float], returns: list[float], risks: list[float], correlation_matrix: pd.DataFrame):
    """
    Calculates the expected return and risk (std dev) of a portfolio.
    
    Args:
        weights (list): List of weights for each asset (must sum to 1.0 ideally, but function uses what's given).
        returns (list): List of expected annual returns (%) for each asset.
        risks (list): List of annual standard deviations (%) for each asset.
        correlation_matrix (pd.DataFrame): NxN correlation matrix (coeffs between -1 and 1).
        
    Returns:
        tuple: (portfolio_return_percent, portfolio_risk_percent)
    """
    w = np.array(weights)
    r = np.array(returns)
    sigma = np.array(risks)
    
    # Expected Return: Weighted sum
    p_ret = np.sum(w * r)
    
    # Variance: w.T * Cov * w
    # Cov_ij = sigma_i * sigma_j * rho_ij
    # We can construct Cov matrix from sigma vector and correlation matrix
    
    # Create diagonal matrix of sigmas
    D = np.diag(sigma)
    
    # Covariance Matrix = D * Corr * D
    # Ensure correlation matrix is in same order as assets
    # Assuming correlation_matrix is already sorted/aligned or is just a numpy array
    rho = correlation_matrix.values if isinstance(correlation_matrix, pd.DataFrame) else correlation_matrix
    
    cov_matrix = D @ rho @ D
    
    # Portfolio Variance
    p_var = w.T @ cov_matrix @ w
    p_risk = np.sqrt(p_var)
    
    return p_ret, p_risk

if __name__ == "__main__":
    # Quick test
    res = run_monte_carlo(
        initial_amount=1000000,
        monthly_contribution=50000,
        years=20,
        risk_annual=5.0,
        return_annual=3.0,
        n_trials=1000
    )
    print("Invested:", res['final_stats']['total_invested'])
    print("Mean Value:", res['final_stats']['mean_value'])
    print("Median Value:", res['final_stats']['median_value'])
from scipy.optimize import minimize

def maximize_sharpe_ratio(returns, risks, correlation_matrix, risk_free_rate=0.0):
    """
    Finds weights that maximize Sharpe Ratio.
    """
    n = len(returns)
    args = (returns, risks, correlation_matrix, risk_free_rate)
    
    # Constraints: sum(w) = 1
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    # Bounds: 0 <= w <= 1
    bounds = tuple((0.0, 1.0) for _ in range(n))
    
    # Initial guess
    init_guess = n * [1. / n,]
    
    def neg_sharpe(weights, returns, risks, corr, rf):
        r_p, s_p = calculate_portfolio_stats(weights, returns, risks, corr)
        # Avoid division by zero
        if s_p == 0: return 0
        return - (r_p - rf) / s_p

    result = minimize(neg_sharpe, init_guess, args=args, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x

def minimize_variance(returns, risks, correlation_matrix):
    """
    Finds weights that minimize Portfolio Variance.
    """
    n = len(returns)
    args = (returns, risks, correlation_matrix)
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, 1.0) for _ in range(n))
    init_guess = n * [1. / n,]
    
    def port_vol(weights, returns, risks, corr):
        _, s_p = calculate_portfolio_stats(weights, returns, risks, corr)
        return s_p

    result = minimize(port_vol, init_guess, args=args, method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x

def run_monte_carlo_multi_asset(
    initial_amount: float,
    weights_list: list[float],
    returns_list: list[float],
    risks_list: list[float],
    corr_matrix: pd.DataFrame,
    years: int,
    n_trials: int,
    rebalance: bool = True
):
    """
    Runs multi-asset simulation to compare Rebalancing vs Buy & Hold.
    
    Returns:
        dict: Summary stats for Total Portfolio Value.
    """
    months = years * 12
    dt = 1/12
    n_assets = len(weights_list)
    
    # Setup params
    mu = np.array(returns_list) / 100
    sigma = np.array(risks_list) / 100
    
    # Cholesky decomposition for correlated random numbers
    # Covariance Matrix needed for Cholesky
    # Cov_ij = rho_ij * sigma_i * sigma_j
    D = np.diag(sigma)
    Cov = D @ corr_matrix.values @ D
    L = np.linalg.cholesky(Cov) # shape (N, N)
    
    # Initial holdings
    # Total Init = initial_amount
    # Asset Init = Total * Weight
    current_holdings = np.array(weights_list) * initial_amount # Shape (N,)
    
    # Array to store TOTAL portfolio value paths
    # (months+1, n_trials)
    portfolio_values = np.zeros((months + 1, n_trials))
    portfolio_values[0] = initial_amount
    
    # Asset values tracker for CURRENT step for all trials
    # Shape (n_trials, n_assets)
    # Initialize: Each trial starts with same allocation
    current_asset_values = np.tile(current_holdings, (n_trials, 1)) 
    
    for t in range(1, months + 1):
        # Generate correlated random shocks for this step
        # raw Z: shape (n_trials, n_assets)
        Z = np.random.normal(0, 1, size=(n_trials, n_assets))
        # Correlated Z: Z @ L.T
        Z_corr = Z @ L.T
        
        # Calculate returns for each asset
        # r = exp( (mu - 0.5*sigma^2)dt + sigma*sqrt(dt)*Z_corr )
        drift = (mu - 0.5 * sigma**2) * dt
        shock = sigma * np.sqrt(dt) * Z_corr
        
        step_returns = np.exp(drift + shock) # Shape (n_trials, n_assets)
        
        # Update Asset Values
        current_asset_values *= step_returns
        
        # Calculate Total Portfolio Value
        total_values = np.sum(current_asset_values, axis=1)
        portfolio_values[t] = total_values
        
        # Rebalancing Logic
        if rebalance:
            # Reset weights to original target relative to Total Value
            # Target = Total * Target_Weights
            # Shape (n_t, 1) * (1, n_a) -> (n_t, n_a)
            # Efficient broadcasting
            target_holdings = total_values[:, np.newaxis] * np.array(weights_list) 
            current_asset_values = target_holdings
            # Neglect transaction costs for simplicity
    
    # Stats
    df_summary = pd.DataFrame(index=range(months+1))
    df_summary['p50'] = np.median(portfolio_values, axis=1)
    df_summary['mean'] = np.mean(portfolio_values, axis=1)
    
    final_values = portfolio_values[-1]
    
    return {
        'summary': df_summary,
        'final_median': np.median(final_values),
        'final_mean': np.mean(final_values)
    }
