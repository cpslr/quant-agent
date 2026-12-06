# Quantitative Finance Agent

A single, cohesive agent that wraps the four algorithms from this folder,
enhanced with integrations from top GitHub repositories (PyPortfolioOpt,
walk-forward / Deflated Sharpe Ratio backtest validation, stationarity
testing).

| Algorithm | File | What it does |
|-----------|------|--------------|
| GBM Monte Carlo | `quant_monte_carlo_gbm.py` | Simulates thousands of Geometric Brownian Motion price paths; computes percentile cones, 95% VaR, CVaR/expected shortfall, and the probability of ending below the start price. |
| Pairs Trading | `quant_pairs_trading_zscore.py` | Market-neutral mean-reversion strategy: OLS hedge ratio, stationary spread, rolling z-score entry/exit signals, backtest P&L/hit rate/Sharpe, **plus ADF stationarity testing and OU half-life estimation** (from hudson-and-thames/arbitrage_research). |
| Portfolio | `portfolio_weights_returns.py` | Computes portfolio weights, weighted (blended) return, end-of-period value, weight drift vs. targets, and self-funding rebalancing trades. **PLUS** mean-variance / Black-Litterman / Hierarchical Risk Parity optimization via **PyPortfolioOpt** (6,203 stars). |
| Data Connectors | `data_connectors_quickstart.py` | Live market data (quotes, price history, FX rates, crypto) via **yfinance** and **forex-python** — free, no API key, works anywhere. Falls back to `fincept_connector` if running inside Fincept Terminal. |
| Backtest Validation | (new in `quant_agent.py`) | **Walk-forward optimization**, **Deflated Sharpe Ratio** (penalizes overfitting from multiple parameter trials), and **historical stress testing** (2008 GFC, 2020 COVID, 2022 crypto winter, 2010 flash crash) with GO / NO-GO deployment gates (from yakub268/quant-backtest-framework concepts). |

## Files

- `quant_agent.py` — the `QuantFinanceAgent` class with all algorithms + enhancements
- `quant_agent_chat.py` — interactive AI-like chat interface (runnable via `python quant_agent_chat.py`)
- `quant_agent_chat.exe` — standalone Windows executable in `dist/` (no Python install needed)
- `demo.py` — non-interactive end-to-end demo
- `requirements.txt` — Python dependencies
- `README.md` — this file

## Quick start

```bash
pip install -r requirements.txt
python quant_agent_chat.py
```

Or run the standalone `.exe`:

```bash
dist/QuantFinanceAgent.exe
```

## Example usage

```python
from quant_agent import QuantFinanceAgent

agent = QuantFinanceAgent(seed=7)

# 1. Monte Carlo GBM — full distribution of 1-year outcomes
gbm = agent.monte_carlo_gbm(S0=100, mu=0.08, sigma=0.20, days=252,
                            n_paths=10000)
print(gbm.summary())

# 2. Pairs trading — market-neutral z-score strategy (with stationarity validation)
pairs = agent.pairs_trading(price_a, price_b, window=60, entry=2.0,
                            exit=0.5)
print(pairs.summary())
# Includes ADF p-value and OU half-life for mean-reversion validation

# 3. Portfolio — simple weights, drift, rebalancing
port = agent.portfolio(
    [("EQTY", 40000.0, 0.18), ("BOND", 30000.0, 0.04),
     ("GOLD", 20000.0, -0.06), ("CASH", 10000.0, 0.05)],
    targets={"EQTY": 0.40, "BOND": 0.30, "GOLD": 0.20, "CASH": 0.10},
)
print(port.summary())

# 4. Portfolio optimization — PyPortfolioOpt (mean-variance, Black-Litterman, HRP)
opt = agent.portfolio_optimize(prices_df, method="max_sharpe")
print(opt.summary())

# 5. Backtest validation — walk-forward, DSR, stress tests
validation = agent.validate_backtest(pnl_series, sharpe=sharpe, n_trials=10,
                                     n_windows=4)
print(validation.summary())  # GO / NO-GO decision

# 6. Live market data (works anywhere, no API key)
quotes = agent.market_data().batch_quotes(["AAPL", "MSFT", "SPY"])
print(quotes)

fx = agent.market_data().fx("USD", ["EUR", "GBP", "JPY"])
print(fx)

crypto = agent.market_data().crypto(10)
print(crypto)

hist = agent.market_data().historical("MSFT", "2024-01-01", "2024-01-31")
print(hist)
```

## Interactive chat

Run `python quant_agent_chat.py` (or `dist/QuantFinanceAgent.exe`) for a
conversational interface. Speak naturally:

- "simulate gbm" — Monte Carlo price simulation
- "pairs trading" — Market-neutral z-score backtest
- "portfolio" — Weights, drift, rebalancing
- "optimize portfolio" — PyPortfolioOpt mean-variance / HRP optimization
- "validate backtest" — Walk-forward, Deflated Sharpe, stress tests
- "market data" — Live quotes, history, FX, crypto (Yahoo Finance / forex-python,
  no API key needed; works anywhere)
- "help" — Show all commands
- "quit" — Exit

## Design

Each algorithm is its own class (`GBMMonteCarlo`, `PairsTrading`,
`PortfolioManager`, `PortfolioOptimizer`, `BacktestValidator`,
`DataConnector`) returning a typed result dataclass. `QuantFinanceAgent`
composes them and exposes one method per algorithm. Results are reproducible
via the `seed` parameter and include `.summary()` pretty-printers.

## Notes

- The GBM, pairs-trading, portfolio, and backtest-validation algorithms are
  self-contained (numpy + pandas + optional PyPortfolioOpt/statsmodels)
  and work anywhere.
- PyPortfolioOpt (`pip install PyPortfolioOpt`) is required for portfolio
  optimization. If not installed, `agent.portfolio_optimize()` raises a
  clear error and the chat interface reports it gracefully.
- statsmodels (`pip install statsmodels`) is required for the ADF
  stationarity test in pairs trading. If not installed, the test is skipped
  and `adf_pvalue` is `None`.
- Market data works anywhere via **yfinance** (quotes, history, crypto) and
  **forex-python** (FX rates) — no API key needed. Install with:
  `pip install yfinance forex-python`. Inside Fincept Terminal, the agent
  prefers `fincept_connector` and falls back to the standalone providers.
- The `.exe` is built with PyInstaller (`--onefile`) and bundles all
  dependencies. ~110 MB, no Python installation required to run.

## Repositories integrated

- **PyPortfolio/PyPortfolioOpt** (6,203 stars) — portfolio optimization
- **yakub268/quant-backtest-framework** — walk-forward, DSR, stress testing concepts
- **hudson-and-thames/arbitrage_research** — cointegration, OU mean-reversion methods
- **je-suis-tm/quant-trading** (11,395 stars) — strategy reference
- **coding-kitties/investing-algorithm-framework** (2,286 stars) — backtesting reference