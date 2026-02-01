import numpy as np
import pandas as pd
from simulation import run_monte_carlo, calculate_portfolio_stats

def test_zero_risk_zero_return():
    """Test that with 0 risk and 0 return, the result is exactly the sum of inputs."""
    print("Testing Zero Risk/Return...")
    res = run_monte_carlo(
        initial_amount=10000,
        monthly_contribution=1000,
        years=10,
        risk_annual=0,
        return_annual=0,
        n_trials=10,
        fee_annual=0
    )
    expected = 10000 + 1000 * 12 * 10
    final_avg = res['final_stats']['mean_value']
    assert abs(final_avg - expected) < 1.0, f"Expected {expected}, got {final_avg}"
    print(f"PASS: {expected} == {final_avg}")

def test_deterministic_growth():
    """Test standard compounding without noise."""
    print("Testing Deterministic Growth (5% return, 0% risk)...")
    # FV = P * (1+r)^t + PMT * ... (Roughly)
    # Simulator uses continuous compounding monthly: exp(r/12)
    res = run_monte_carlo(
        initial_amount=10000,
        monthly_contribution=0,
        years=1,
        risk_annual=0,
        return_annual=5.0, # ~5% continuous
        n_trials=10,
        fee_annual=0
    )
    # Expected: 10000 * exp(0.05)
    expected = 10000 * np.exp(0.05)
    final_avg = res['final_stats']['mean_value']
    print(f"Expected ~{expected:.2f}, Got {final_avg:.2f}")
    assert abs(final_avg - expected) < 1.0
    print("PASS")

def test_fee_deduction():
    """Test that fee reduces the value."""
    print("Testing Fee Deduction...")
    res_no_fee = run_monte_carlo(10000, 0, 10, 0, 5, 10, 0)
    res_fee = run_monte_carlo(10000, 0, 10, 0, 5, 10, 1.0) # 1% fee
    
    val_no_fee = res_no_fee['final_stats']['mean_value']
    val_fee = res_fee['final_stats']['mean_value']
    
    print(f"No Fee: {val_no_fee:.2f}, With 1% Fee: {val_fee:.2f}")
    assert val_fee < val_no_fee
    print("PASS")

def test_portfolio_stats():
    """Test portfolio risk/return calculation."""
    print("Testing Portfolio Stats...")
    
    # Asset A: Return 5%, Risk 10%
    # Asset B: Return 10%, Risk 20%
    returns = [5.0, 10.0]
    risks = [10.0, 20.0]
    
    # Case 1: Weights [0.5, 0.5], Correlation 1.0
    # Risk should be weighted average: 15%
    corr1 = pd.DataFrame([[1.0, 1.0], [1.0, 1.0]])
    r1, s1 = calculate_portfolio_stats([0.5, 0.5], returns, risks, corr1)
    
    expected_ret = 7.5
    expected_risk = 15.0
    
    assert abs(r1 - expected_ret) < 0.1
    # Floating point error tolerance
    assert abs(s1 - expected_risk) < 0.1
    print("PASS: Correlation 1.0 -> Linear Risk")

    # Case 2: Weights [0.5, 0.5], Correlation -1.0
    # Risk should be |w1*s1 - w2*s2| = |5 - 10| = 5%
    corr2 = pd.DataFrame([[1.0, -1.0], [-1.0, 1.0]])
    r2, s2 = calculate_portfolio_stats([0.5, 0.5], returns, risks, corr2)
    
    assert abs(s2 - 5.0) < 0.1
    print("PASS: Correlation -1.0 -> Risk Reduction")

    # Case 3: Returns should be same regardless of correlation
    assert r1 == r2
    print("PASS: Correlation doesn't affect Return")

def test_advanced_features():
    """Test Inflation and Drawdown."""
    print("Testing Advanced Features...")
    
    # 1. Inflation
    # 0% growth, 10% inflation -> Real Value should follow 1/(1.1)^t
    res = run_monte_carlo(
        10000, 0, 1, 0, 0, 10, 0, 1.0, 0, inflation_rate=10.0
    )
    final_real = res['final_stats']['mean_value_real']
    expected_real = 10000 / (1.10) # 1 year
    assert abs(final_real - expected_real) < 1.0
    print("PASS: Inflation Logic")
    
    # 2. Drawdown
    # Deterministic negative return
    # Initial 10000, Return -10%, Risk 0.
    # After 1 year: 9000. Peak was 10000. Drawdown should be 10%.
    # Use continuous return: exp(-0.1) approx 0.9048...
    res_dd = run_monte_carlo(
        10000, 0, 1, 0, -10.0, 5, 0
    )
    # Peak is 10000 (at t=0). Final 10000 * exp(-0.1) ~ 9048.
    # Drawdown = (10000 - 9048) / 10000 ~ 9.5%
    mdd = res_dd['final_stats']['max_drawdown_median']
    # Approximate check
    assert mdd > 9.0 and mdd < 10.0
    print("PASS: Drawdown Logic")

if __name__ == "__main__":
    test_zero_risk_zero_return()
    test_deterministic_growth()
    test_fee_deduction()
    test_portfolio_stats()
    test_advanced_features()
    print("All Logic Tests Passed.")

