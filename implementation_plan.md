# Implementation Plan - Stock Statistics Simulator

## Goal Description
Create a statistical simulator for stock and investment trust selection using Python and Streamlit. The app will allow users to input risk/return parameters for multiple assets and simulate future performance using Monte Carlo methods to visualize the difference between diversified investment trusts and individual stocks.

## User Review Required
- **Verification Method**: Since this is a GUI app, automated full verification is difficult without a browser driver. I will strictly verify the calculation logic via unit tests/scripts and ensure the Streamlit app launches successfully (dry run).
- **Assumptions**: 
    - "Multiple (max 10) trials" in the request likely refers to comparing up to 10 different *scenarios* or *assets* (e.g., Portfolio A vs Portfolio B), not just 10 Monte Carlo iterations (which would be too few). The "Number of trials" (試行回数) is a separate setting (usually 1000+).
    - Returns are modeled as Geometric Brownian Motion or similar log-normal distribution.

## Proposed Changes

### Project Root
#### [NEW] [app.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/app.py)
- Main Streamlit application.
- **UI Components**:
    - Sidebar: Global simulation settings (Years, N_Trials, Inflation/Exchange rates if applicable).
    - Main Area:
        - Input tabs/columns for defining "Assets" or "Portfolios".
            - Name, Expected Return (%), Risk/StdDev (%), Type (Trust/Stock).
            - Investment details: Initial Amount, Monthly Contribution.
            - Fees: Trust fee (%), Tax rate (%).
        - "Run Simulation" button.
        - Output:
            - **Graph**: Time-series fan chart (10th, 50th, 90th percentiles) or "Spaghetti plot" of random paths.
            - **Metrics**: Final value (Median, Mean), CAGR, Probability of loss.

#### [NEW] [simulation.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/simulation.py)
- Core logic.
- Function `run_monte_carlo(params)` -> returns `DataFrame` of paths or summary stats.
- Logic to handle:
    - Annual return/risk converted to monthly/daily steps? (Usually monthly is sufficient for long-term).
    - Leverage application (multiplying daily/monthly returns).
    - Fee deduction.
    - Tax calculation (on profit at end or annual?). *Request says "Tax rate setting"*. usually capital gains tax is 20% on profit at realization. I will simulate "Value before tax" and "Value after tax if liquidated".

#### [NEW] [logic_test.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/logic_test.py)
- Small script to verify `simulation.py` produces expected means/variances.

## Verification Plan

### Automated Tests
- Run `logic_test.py` to confirm Monte Carlo convergence (e.g. mean of 10,000 runs roughly equals mathematical exp(mu * t)).
    ```bash
    python logic_test.py
    ```
- Check Streamlit syntax/validity:
    ```bash
    streamlit run app.py --help
    ```
    (Just to check if it parses. Actual running requires user interaction).

### Manual Verification
- User to run `streamlit run app.py` and verify:
    - Can input Risk 5%, Return 3%.
    - Graphs show wider dispersion for the second case.
    - Leverage parameter amplifies volatility.

# Phase 2: Portfolio & MPT Implementation

## Goal Description
Extend the simulator to support "Portfolio" creation by combining multiple assets. Enable visualization of Modern Portfolio Theory (MPT) concepts such as the Efficient Frontier and the diversification effect on risk reduction.

## Proposed Changes

### [simulation.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/simulation.py)
#### [MODIFY]
- Add `calculate_portfolio_stats(weights, returns, risks, correlation_matrix)`:
    - Calculates expected return: $E(R_p) = \sum w_i E(R_i)$
    - Calculates portfolio risk (std dev): $\sigma_p = \sqrt{\sum_i \sum_j w_i w_j \sigma_i \sigma_j \rho_{ij}}$
- existing `run_monte_carlo` can remain largely the same, but it will take the *calculated* portfolio risk/return as inputs.

### [app.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/app.py)
#### [MODIFY]
- **Re-structure Tabs**:
    - **Tab 1: Asset Definition**: define the "Universe" of available assets (Risk, Return, Name).
    - **Tab 2: Correlations**: Matrix input for correlations between assets defined in Tab 1. Use `st.data_editor` for the matrix.
    - **Tab 3: Portfolio Construction**: Define portfolios by assigning weights to assets.
        - e.g., "Portfolio A": {Asset 1: 50%, Asset 2: 50%}
        - Auto-normalize weights to 100%? Or warn if not 100%.
    - **Tab 4: Simulation & MPT Analysis**:
        - **Efficient Frontier Plot**: Scatter plot of Risk (X) vs Return (Y).
            - Plot individual assets.
            - Plot defined portfolios.
            - (Optional) Randomly generate thousands of portfolios to visualize the "bullet" shape of the efficient frontier.
        - **Monte Carlo**: Select specific portfolios to run the time-series simulation.

## Verification Plan
### Automated Tests
- `logic_test.py`:
    - Add test for 2-asset portfolio risk.
    - Case 1: Correlation +1 (Risk should be weighted average).
    - Case 2: Correlation -1 (Risk should be minimized/zero if weights balanced).
    - Case 3: Correlation 0 (Risk should be less than weighted average).

### Manual Verification
- Verify that combining a Low Risk and High Risk asset with Correlation < 1 results in a portfolio lower to the right (better risk-return) than the linear interpolation on the MPT chart.

# Phase 4: Advanced Features

## Goal Description
Implement 5 advanced features selected by the user to enhance analysis capabilities:
1. Optimal Portfolio Solver
2. Withdrawal Strategy
3. Rebalancing Analysis
4. Real Value (Inflation)
5. Max Drawdown

## Proposed Changes

### [simulation.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/simulation.py)
#### [MODIFY]
- **Feature 5 (Inflation)**: Add `inflation_rate` param to `run_monte_carlo`. Calculate `real_final_value` = `nominal_value` / (1 + inflation)^years.
- **Feature 6 (Drawdown)**: Track `peak` value in loop. `drawdown` = (current - peak) / peak. Store `max_drawdown` per trial. Return stats on MDD.
- **Feature 3 (Withdrawal)**: Add `withdrawal_mode` (bool), `withdrawal_amount` (yearly/monthly), `withdrawal_rate` (%), `start_year`.
    - In loop: if `current_year >= start_year`, subtract withdrawal. Handle depletion (value < 0).
- **Feature 4 (Rebalancing)**: Add `run_monte_carlo_multi_asset(...)`.
    - Instead of simulating Portfolio Value directly, simulate N individual assets correlated.
    - **Rebalance Mode**: At end of year/month, reset weights to target.
    - **Buy & Hold Mode**: Let weights drift.
    - Compare totals.

### [app.py](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/app.py)
#### [MODIFY]
- **Feature 1 (Optimizer)**:
    - In "Portfolio Construction" tab, add logic (using `scipy.optimize`) to find weights that Maximize Sharpe Ratio or Minimize Variance.
    - Button: "最適ポートフォリオを提案 (Sharpe Max)".
- **UI Update**:
    - Add "Advanced Settings" in Sidebar for Inflation, Withdrawal.
    - Add "Rebalancing Verification" Mode or Tab? -> Probably a new Tab "5. リバランス検証".
    - Update charts to show Real Value (dotted line?) and Drawdown distribution.

### [requirements.txt](file:///c:/Users/golde/Documents/GitHub/antigravity-file/stock_statistics/requirements.txt)
#### [MODIFY]
- Add `scipy`.

## Verification Plan
- **Optimization**: Check if "Min Volatility" gives 100% allocation to the lowest risk asset (if correl=0) or diversified (if correl<0).
- **Withdrawal**: Check if large withdrawal leads to 0 balance.
- **Inflation**: Check if 2% inflation for 10 years reduces value by approx ~18%.
- **Rebalance**: Compare Rebalance vs Buy&Hold for 2 assets (one high growth, one low). Buy&Hold should eventually be dominated by high growth (higher return, higher risk). Rebalance should sell high/buy low (often better Sharpe, sometimes lower absolute return).


