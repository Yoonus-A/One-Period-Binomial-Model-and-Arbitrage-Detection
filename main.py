import numpy as np
from dataclasses import dataclass
import json
from datetime import datetime
import yfinance as yf


@dataclass
class BinomialResult:
    price: float
    delta: float
    bond_position: float
    risk_neutral_prob: float
    arbitrage_flag: bool
    replication_error: float


class OnePeriodBinomialPricer:
    """
    Robust one-period binomial model implementation with comprehensive
    validationand arbitrage detection
    """

    def __init__(self, s0: float, k: float, u: float, d: float, r: float):
        self.s0 = self.validate_positive(s0, "s0")
        self.k = self.validate_positive(k, "k")
        self.u = self.validate_multiplier(u, "u")
        self.d = self.validate_multiplier(d, "d")
        self.r = self.validate_rate(r, "r")
        self.validate_no_arbitrage()

    def validate_positive(self, val: float, name: str) -> float:
        if val <= 0:
            raise ValueError(f"{name} must be a positive value, got {val}")
        return float(val)

    def validate_multiplier(self, val: float, name: str) -> float:
        if val <= 0:
            raise ValueError(f"Multiplier {name} must be positiver, got {val}")
        return float(val)

    def validate_rate(self, val: float, name: str) -> float:
        if val <= -1:
            raise ValueError(f"Rate {name} must be > -1, got {val}")
        return float(val)

    def validate_no_arbitrage(self):
        """Check fundamental no-arbitrage condition with tolerance"""
        eps = 1e-10
        if not (self.d < np.exp(self.r) - eps < self.u):
            # detect d < 1+r < u
            import warnings
            warnings.warn(
                f"Arbitrage condition violated : d={self.d} < e^r={np.exp(
                    self.r) :.4 f} < u={self.u} expected"
            )

    def price_call(self) -> BinomialResult:
        """Price European call option"""
        # Terminal payoff
        Su = self.s0 * self.u
        Sd = self.s0 * self.d
        Cu = max(Su - self.k, 0.0)
        Cd = max(Sd - self.k, 0.0)

        # Risk neutral probability
        q = (np.exp(self.r) - self.d) / (self.u - self.d)

        # Price and hedge ratio
        price = (q * Cu + (1 - q) * Cd) / np.exp(self.r)  # arb free price
        delta = (Cu - Cd) / (Su - Sd)  # shares

        bond = (Su * Cd - Sd * Cu) / ((Su - Sd) * np.exp(self.r))  # bond position

        # replication strategy
        portfolio_up = delta * Su + bond * np.exp(self.r)
        portfolio_down = delta * Sd + bond * np.exp(self.r)
        replication_error = max(abs(portfolio_up - Cu), abs(portfolio_down - Cd))

        return BinomialResult(
            price=price,
            delta=delta,
            bond_position=bond,
            risk_neutral_prob=q,
            arbitrage_flag=not (0 < q < 1),
            replication_error=replication_error
        )

    def price_put(self) -> BinomialResult:
        """Price European put option using put-call parity or direct computation"""

        # Reuse call pricer
        call_result = self.price_call()
        forward = self.s0 - self.k * np.exp(-self.r)
        put_price = call_result.price - forward

        # Compute put-specific hedge ratio
        Su = self.s0 * self.u
        Sd = self.s0 * self.d
        Pu = max(self.k - Su, 0.0)
        Pd = max(self.k - Sd, 0.0)
        delta = (Pu - Pd) / (Su - Sd)

        return BinomialResult(
            price=put_price,
            delta=delta,
            bond_position=call_result.bond_position + self.k * np.exp(-self.r),
            risk_neutral_prob=call_result.risk_neutral_prob,
            arbitrage_flag=call_result.arbitrage_flag,
            replication_error=call_result.replication_error
        )

    def to_json(self, result: BinomialResult) -> str:
        """Serialize with metadata"""
        output = {
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "s0": self.s0, "k": self.k, "u": self.u,
                "d": self.d, "r": self.r
            },
            "results": {
                "price": result.price,
                "delta": result.delta,
                "bond_position": result.bond_position,
                "risk_neutral_probability": result.risk_neutral_prob,
                "arbitrage_flag": result.arbitrage_flag,
                "replication_error": result.replication_error
            }
        }
        return json.dumps(output, indent=2)


if __name__ == "__main__":
    ticker = yf.Ticker("AAPL")
    # Spot price (last traded)
    s0 = ticker.history(period="1d", interval="1m")["Close"].iloc[-1]
    data = yf.download(
        "AAPL",
        period="30d",
        interval="5m",
        auto_adjust=True,
        progress=False
    )

    prices = data["Close"].dropna()
    log_returns = np.log(prices / prices.shift(1)).dropna()
    bars_per_day = 78
    annualization_factor = 252 * bars_per_day
    sigma_annual = float(np.sqrt(annualization_factor) * log_returns.std())
    T_days = 30
    dt = T_days / 252
    u = np.exp(sigma_annual * np.sqrt(dt))
    d = np.exp(-sigma_annual * np.sqrt(dt))
    r = 0.05 * dt
    k = s0 * 1.05  # eg strike

    pricer = OnePeriodBinomialPricer(
        s0=s0,
        k=k,
        u=u,
        d=d,
        r=r
    )
    call_result = pricer.price_call()
    print(pricer.to_json(call_result))
