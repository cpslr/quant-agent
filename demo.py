"""Demo: run the QuantFinanceAgent end to end."""
from quant_agent import QuantFinanceAgent


def main() -> None:
    agent = QuantFinanceAgent(seed=7)

    print(">>> GBM Monte Carlo")
    gbm = agent.monte_carlo_gbm()
    print(gbm.summary())
    print()

    print(">>> Pairs Trading")
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    N = 750
    factor = np.cumsum(rng.normal(0.0, 1.0, N)) + 100.0
    A = pd.Series(1.0 * factor + 20.0 + rng.normal(0.0, 0.6, N), name="A")
    B = pd.Series(0.6 * factor + 50.0 + rng.normal(0.0, 0.6, N), name="B")
    pairs = agent.pairs_trading(A, B)
    print(pairs.summary())
    print()

    print(">>> Portfolio")
    port = agent.portfolio(
        [("EQTY", 40000.0, 0.18), ("BOND", 30000.0, 0.04),
         ("GOLD", 20000.0, -0.06), ("CASH", 10000.0, 0.05)],
        targets={"EQTY": 0.40, "BOND": 0.30, "GOLD": 0.20, "CASH": 0.10},
    )
    print(port.summary())


if __name__ == "__main__":
    main()
