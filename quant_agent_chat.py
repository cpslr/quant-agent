"""
quant_agent_chat.py
-------------------
Interactive, AI-like chat interface for QuantFinanceAgent.

Speak naturally to run algorithms:
    "simulate a monte carlo gbm path"
    "run a pairs trading backtest"
    "analyze my portfolio: EQTY 40000 0.18, BOND 30000 0.04"
    "fetch live quotes for AAPL, MSFT"

Run with:
    python quant_agent_chat.py
"""

from __future__ import annotations

import re
import sys
import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from quant_agent import QuantFinanceAgent, TRADING_DAYS

# Try to emit UTF-8 so emojis render where supported.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _strip_emojis(text: str) -> str:
    """Remove emoji / non-ASCII symbols for consoles that can't render them."""
    return re.sub(r"[^\x00-\x7F]+", "", text)


def _safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(_strip_emojis(text))


class QuantAgentChat:
    """Conversational wrapper around QuantFinanceAgent.

    Detects intent from free-text input, gathers any missing parameters
    interactively, runs the chosen algorithm, and reports results in a
    conversational style.
    """

    INTENTS = {
        "gbm": {"gbm", "monte carlo", "monte-carlo", "simulate", "simulation",
                "brownian", "var", "cvar", "value at risk", "price path",
                "path"},
        "pairs": {"pairs", "pair trading", "pair-trading", "zscore",
                  "z-score", "spread", "hedge", "market neutral",
                  "mean reversion", "pair"},
        "portfolio_opt": {"optimize", "optimization", "efficient frontier",
                          "black litterman", "black-litterman", "hrp",
                          "hierarchical", "max sharpe", "min volatility",
                          "portfolio optimize", "markowitz"},
        "portfolio": {"portfolio", "weight", "weights", "rebalance",
                      "rebalancing", "drift", "allocation", "holdings",
                      "rebalance my portfolio"},
        "validate": {"validate", "validation", "walk forward", "walk-forward",
                     "deflated sharpe", "dsr", "stress test", "go/no-go",
                     "gonogo", "backtest validation"},
        "data": {"data", "quote", "quotes", "market", "fx", "crypto",
                 "currency", "live", "price", "historical"},
        "help": {"help", "commands", "what can you do", "capabilities",
                 "menu"},
        "quit": {"quit", "exit", "bye", "goodbye", "q"},
    }

    def __init__(self, seed: Optional[int] = 7):
        self.agent = QuantFinanceAgent(seed=seed)
        self.seed = seed
        self.conversation: List[Tuple[str, str]] = []

    # ------------------------------------------------------------------ #
    # Conversation helpers
    # ------------------------------------------------------------------ #
    def say(self, text: str) -> None:
        _safe_print(f"\n🤖  {text}")
        self.conversation.append(("agent", text))

    def hear(self) -> str:
        return input("\n👤  You: ").strip()

    def _prompt(self, prompt: str) -> Optional[str]:
        """Read a line; return None if user types 'quit' or hits EOF."""
        try:
            raw = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if raw.lower() in ("quit", "exit", "q"):
            return None
        return raw

    def _prompt_int(self, prompt: str, default: int) -> Optional[int]:
        """Read an integer; return None if user quits or input is invalid."""
        raw = self._prompt(f"{prompt} [{default}]: ")
        if raw is None:
            return None
        if raw == "":
            return default
        try:
            return int(raw)
        except ValueError:
            self.say(f"⚠️  Invalid number '{raw}', using default {default}.")
            return default

    def _prompt_float(self, prompt: str, default: float) -> Optional[float]:
        """Read a float; return None if user quits or input is invalid."""
        raw = self._prompt(f"{prompt} [{default}]: ")
        if raw is None:
            return None
        if raw == "":
            return default
        try:
            return float(raw)
        except ValueError:
            self.say(f"⚠️  Invalid number '{raw}', using default {default}.")
            return default

    # ------------------------------------------------------------------ #
    # Intent detection & parameter extraction
    # ------------------------------------------------------------------ #
    def detect_intent(self, text: str) -> str:
        lower = text.lower()
        for intent, keywords in self.INTENTS.items():
            for kw in keywords:
                if kw in lower:
                    return intent
        return "unknown"

    @staticmethod
    def extract_numbers(text: str) -> List[float]:
        return [float(m) for m in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)", text)]

    @staticmethod
    def extract_tickers(text: str) -> List[str]:
        return re.findall(r"\b[A-Z]{1,5}\b", text)

    # ------------------------------------------------------------------ #
    # Handlers
    # ------------------------------------------------------------------ #
    def handle_help(self) -> None:
        self.say("Here is what I can do for you:")
        print("""
  • "simulate gbm"        — Monte Carlo price simulation (paths, VaR, CVaR)
  • "pairs trading"       — Market-neutral z-score strategy (+ stationarity test)
  • "portfolio"             — Weights, drift, and rebalancing trades
  • "optimize portfolio"    — Mean-variance / Black-Litterman / HRP optimization
                              (PyPortfolioOpt; needs price history)
  • "validate backtest"     — Walk-forward, Deflated Sharpe Ratio, stress tests
  • "market data"           — Live quotes, history, FX, crypto (Yahoo Finance,
                              no API key needed; works anywhere)
  • "help"                  — Show this menu
  • "quit"                  — Exit

You can speak naturally, for example:
  "run a monte carlo simulation with S0=100, mu=0.08, sigma=0.20"
  "analyze my portfolio: EQTY 40000 0.18, BOND 30000 0.04, GOLD 20000 -0.06"
  "optimize portfolio with max_sharpe"
  "validate backtest with 5 walk-forward windows"
  "pairs trade two synthetic assets"
""")

    def handle_unknown(self) -> None:
        self.say("I'm not sure I understood that. Try one of:")
        print("   simulate gbm   •   pairs trading   •   portfolio   •   market data")
        print("   Type 'help' for details, or 'quit' to exit.")

    # -- GBM ----------------------------------------------------------- #
    def run_gbm_interactive(self) -> None:
        self.say("Let's set up a Monte Carlo GBM simulation.")
        print("   Defaults: S0=100, mu=0.08 (8%), sigma=0.20 (20%), days=252, paths=10,000")

        S0 = self._prompt_float("Starting price S0", 100.0)
        if S0 is None:
            return
        mu = self._prompt_float("Annual drift mu (e.g. 0.08)", 0.08)
        if mu is None:
            return
        sigma = self._prompt_float("Annual volatility sigma (e.g. 0.20)", 0.20)
        if sigma is None:
            return
        days = self._prompt_int("Trading days", 252)
        if days is None:
            return
        n_paths = self._prompt_int("Number of paths", 10000)
        if n_paths is None:
            return

        self.say("Running simulation… this may take a moment.")
        result = self.agent.monte_carlo_gbm(S0=S0, mu=mu, sigma=sigma,
                                            days=days, n_paths=n_paths,
                                            seed=self.seed)
        print("\n" + result.summary())
        _safe_print("\n📊  Percentile cone (first rows):")
        print(result.cone.round(3).head().to_string(index=False))
        self.conversation.append(("agent", "GBM simulation complete."))

    # -- Pairs --------------------------------------------------------- #
    def run_pairs_interactive(self) -> None:
        self.say("Pairs trading: I need two price series.")
        print("   1. Generate a synthetic cointegrated pair (demo)")
        print("   2. Enter your own two price series (comma-separated numbers)")
        choice = self._prompt("Choose 1 or 2") or "1"

        if choice == "1":
            rng = np.random.default_rng(self.seed or 7)
            N = 750
            factor = np.cumsum(rng.normal(0.0, 1.0, N)) + 100.0
            A = pd.Series(1.0 * factor + 20.0 +
                          rng.normal(0.0, 0.6, N), name="A")
            B = pd.Series(0.6 * factor + 50.0 +
                          rng.normal(0.0, 0.6, N), name="B")
            self.say("Generated synthetic cointegrated pair A & B.")
        elif choice == "2":
            self.say("Enter prices for series A (comma-separated):")
            a_raw = self._prompt("     A: ")
            if a_raw is None:
                return
            self.say("Enter prices for series B (comma-separated):")
            b_raw = self._prompt("     B: ")
            if b_raw is None:
                return
            try:
                a_list = [float(x) for x in a_raw.split(",") if x.strip()]
                b_list = [float(x) for x in b_raw.split(",") if x.strip()]
                if len(a_list) != len(b_list):
                    raise ValueError("series must be same length")
                A = pd.Series(a_list, name="A")
                B = pd.Series(b_list, name="B")
            except Exception:
                self.say("⚠️  Could not parse — falling back to synthetic demo.")
                rng = np.random.default_rng(self.seed or 7)
                N = 750
                factor = np.cumsum(rng.normal(0.0, 1.0, N)) + 100.0
                A = pd.Series(1.0 * factor + 20.0 +
                              rng.normal(0.0, 0.6, N), name="A")
                B = pd.Series(0.6 * factor + 50.0 +
                              rng.normal(0.0, 0.6, N), name="B")
        else:
            self.say("Invalid choice — using synthetic demo.")
            rng = np.random.default_rng(self.seed or 7)
            N = 750
            factor = np.cumsum(rng.normal(0.0, 1.0, N)) + 100.0
            A = pd.Series(1.0 * factor + 20.0 +
                          rng.normal(0.0, 0.6, N), name="A")
            B = pd.Series(0.6 * factor + 50.0 +
                          rng.normal(0.0, 0.6, N), name="B")

        window = self._prompt_int("Z-score window", 60)
        if window is None:
            return
        entry = self._prompt_float("Entry z-score", 2.0)
        if entry is None:
            return
        exit_z = self._prompt_float("Exit z-score", 0.5)
        if exit_z is None:
            return

        self.say("Running pairs backtest…")
        try:
            result = self.agent.pairs_trading(
                A, B, window=int(window), entry=float(entry),
                exit=float(exit_z), seed=self.seed,
            )
            print("\n" + result.summary())
            self.conversation.append(("agent", "Pairs backtest complete."))
        except Exception as exc:  # pragma: no cover - runtime safety
            self.say(f"⚠️  Backtest failed: {exc}")

    # -- Portfolio ----------------------------------------------------- #
    def run_portfolio_interactive(self) -> None:
        self.say("Portfolio analysis: enter your holdings.")
        print("   Format: TICKER VALUE RETURN   (comma-separated holdings)")
        print('   Example: EQTY 40000 0.18, BOND 30000 0.04, GOLD 20000 -0.06, CASH 10000 0.05')
        raw = self._prompt("     Holdings: ")
        if raw is None:
            return

        holdings = []
        if raw:
            for part in raw.split(","):
                parts = part.strip().split()
                if len(parts) >= 3:
                    try:
                        holdings.append((parts[0].upper(),
                                         float(parts[1]), float(parts[2])))
                    except ValueError:
                        pass
        if not holdings:
            self.say("Using default demo holdings.")
            holdings = [("EQTY", 40000.0, 0.18), ("BOND", 30000.0, 0.04),
                        ("GOLD", 20000.0, -0.06), ("CASH", 10000.0, 0.05)]

        print("   Target weights? (comma-separated TICKER=WEIGHT, or blank for equal)")
        tgt_raw = self._prompt("     Targets: ")
        if tgt_raw is None:
            return
        targets = None
        if tgt_raw:
            targets = {}
            for part in tgt_raw.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    try:
                        targets[k.strip().upper()] = float(v.strip())
                    except ValueError:
                        pass

        result = self.agent.portfolio(holdings, targets=targets)
        print("\n" + result.summary())
        self.conversation.append(("agent", "Portfolio analysis complete."))

    # -- Portfolio Optimization ---------------------------------------- #
    def run_portfolio_opt_interactive(self) -> None:
        if not self.agent.portfolio_optimizer.available:
            self.say("PyPortfolioOpt is not installed — portfolio optimization "
                     "is unavailable. Install with: pip install PyPortfolioOpt")
            return

        self.say("Portfolio optimization (PyPortfolioOpt).")
        print("   Generating synthetic price history for EQTY, BOND, GOLD, CASH.")
        print("   Methods: max_sharpe, min_volatility, hrp, black_litterman")
        method = self._prompt("Method") or "max_sharpe"

        rng = np.random.default_rng(self.seed or 7)
        dates = pd.date_range("2023-01-01", periods=252, freq="B")
        prices = pd.DataFrame({
            "EQTY": 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 252))),
            "BOND": 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, 252))),
            "GOLD": 100 * np.exp(np.cumsum(rng.normal(-0.0001, 0.015, 252))),
            "CASH": 100 * np.exp(np.cumsum(rng.normal(0.0001, 0.002, 252))),
        }, index=dates)

        self.say(f"Running {method} optimization…")
        try:
            result = self.agent.portfolio_optimize(
                prices, method=method,
            )
            print("\n" + result.summary())
            self.conversation.append(
                ("agent", f"Portfolio optimization ({method}) complete.")
            )
        except Exception as exc:
            self.say(f"⚠️  Optimization failed: {exc}")

    # -- Backtest Validation ------------------------------------------- #
    def run_validate_interactive(self) -> None:
        self.say("Backtest validation (walk-forward, Deflated Sharpe, stress tests).")
        print("   Generating synthetic P&L series for validation.")
        n = self._prompt_int("Number of days", 252)
        if n is None:
            return

        rng = np.random.default_rng(self.seed or 7)
        pnl = pd.Series(rng.normal(0.001, 0.02, n))
        sharpe = float(pnl.mean() / pnl.std() * math.sqrt(TRADING_DAYS))

        n_trials = self._prompt_int("Parameter trials for DSR", 10)
        if n_trials is None:
            return
        n_windows = self._prompt_int("Walk-forward windows", 4)
        if n_windows is None:
            return

        self.say("Running validation suite… this may take a moment.")
        try:
            result = self.agent.validate_backtest(
                pnl, sharpe=sharpe, n_trials=n_trials, n_windows=n_windows,
            )
            print("\n" + result.summary())
            self.conversation.append(
                ("agent", f"Backtest validation complete: "
                          f"{'GO' if result.go_no_go else 'NO-GO'}."
            ))
        except Exception as exc:
            self.say(f"⚠️  Validation failed: {exc}")

    # -- Data ---------------------------------------------------------- #
    def run_data_interactive(self) -> None:
        dc = self.agent.market_data()
        if not dc.available:
            self.say("No market data provider available.")
            self.say("Install yfinance: pip install yfinance forex-python")
            return

        source = "Fincept Terminal" if dc._fc is not None else "Yahoo Finance / forex-python"
        self.say(f"Market data via {source} (no API key needed).")

        self.say("Market data options:")
        print("   1. Single quote (symbol)")
        print("   2. Batch quotes (symbols)")
        print("   3. Price history (symbol + date range)")
        print("   4. FX rates")
        print("   5. Top crypto assets")
        choice = self._prompt("     Choose 1/2/3/4/5") or "1"

        if choice == "1":
            sym = self._prompt("     Symbol (e.g. AAPL): ")
            if sym is None:
                return
            df = dc.quote(sym.strip().upper())
            if df is not None:
                print(df.round(4).to_string(index=False))
        elif choice == "2":
            syms = self._prompt("     Symbols (comma-separated, e.g. AAPL,MSFT,SPY)")
            if syms is None:
                return
            symbols = [s.strip().upper() for s in syms.split(",") if s.strip()]
            if symbols:
                df = dc.batch_quotes(symbols)
                if df is not None:
                    print(df.round(4).to_string(index=False))
        elif choice == "3":
            sym = self._prompt("     Symbol (e.g. MSFT): ")
            if sym is None:
                return
            start = self._prompt("     Start date (YYYY-MM-DD): ")
            if start is None:
                return
            end = self._prompt("     End date (YYYY-MM-DD): ")
            if end is None:
                return
            df = dc.historical(sym.strip().upper(), start.strip(), end.strip())
            if df is not None:
                print(df.round(4).to_string(index=False))
                print(f"\n{len(df)} rows fetched.")
        elif choice == "4":
            base = self._prompt("     Base currency") or "USD"
            tgts = self._prompt("     Targets (comma-separated, e.g. EUR,GBP,JPY)")
            if tgts is None:
                return
            targets = [t.strip().upper() for t in tgts.split(",") if t.strip()] \
                or ["EUR", "GBP", "JPY"]
            df = dc.fx(base, targets)
            if df is not None:
                print(df.round(4).to_string(index=False))
        elif choice == "5":
            n = self._prompt_int("     How many crypto assets", 10)
            if n is None:
                return
            df = dc.crypto(n)
            if df is not None:
                print(df.round(2).to_string(index=False))
        else:
            self.say("Invalid choice.")

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        self.say("Welcome to the Quant Finance Agent! 📈")
        self.say("I can run Monte Carlo simulations, pairs-trading backtests, "
                 "portfolio analysis, portfolio optimization, backtest "
                 "validation, and fetch market data from anywhere.")
        self.say("Type 'help' to see what I can do, or 'quit' to exit.")

        while True:
            try:
                text = self.hear()
            except (EOFError, KeyboardInterrupt):
                self.say("Goodbye! 👋")
                break

            if not text:
                continue

            self.conversation.append(("user", text))
            intent = self.detect_intent(text)

            if intent == "quit":
                self.say("Goodbye! 👋")
                break
            elif intent == "help":
                self.handle_help()
            elif intent == "gbm":
                self.run_gbm_interactive()
            elif intent == "pairs":
                self.run_pairs_interactive()
            elif intent == "portfolio":
                self.run_portfolio_interactive()
            elif intent == "portfolio_opt":
                self.run_portfolio_opt_interactive()
            elif intent == "validate":
                self.run_validate_interactive()
            elif intent == "data":
                self.run_data_interactive()
            else:
                self.handle_unknown()


def main() -> None:
    chat = QuantAgentChat(seed=7)
    chat.run()


if __name__ == "__main__":
    main()
