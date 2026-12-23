"""H5 -- Regime Asymmetry in PEAD: post-earnings drift is significantly stronger in
high-volatility / risk-off macro regimes than in risk-on regimes.
"""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm


def winsorize_surprise(eps_surprise_pct: pd.Series, lower_pct: float, upper_pct: float) -> pd.Series:
    """eps_surprise_pct is fat-tailed (a near-zero EPS estimate base can produce an
    extreme percentage surprise). Winsorizing at percentiles taken from the series'
    own distribution is the standard SUE-literature treatment for this -- decided from
    the data's shape, not tuned to any hypoproject's outcome.
    """
    lower = eps_surprise_pct.quantile(lower_pct)
    upper = eps_surprise_pct.quantile(upper_pct)
    return eps_surprise_pct.clip(lower=lower, upper=upper)


def test_h5(pead_trades: pd.DataFrame) -> dict:
    """pead_trades must carry ticker, net_return_pct, sue (winsorized surprise
    magnitude/direction), risk_off. One-sided: the sue x risk_off interaction
    coefficient is > 0 -- the surprise-to-return slope (drift) is significantly
    steeper in risk-off regimes.
    """
    df = pead_trades.copy()
    df["risk_off"] = df["risk_off"].astype(float)
    df["interaction"] = df["sue"] * df["risk_off"]

    X = sm.add_constant(df[["sue", "risk_off", "interaction"]])
    y = df["net_return_pct"]
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["ticker"]})

    coef = model.params["interaction"]
    se = model.bse["interaction"]
    t_stat = model.tvalues["interaction"]
    two_sided_p = model.pvalues["interaction"]
    p_value = two_sided_p / 2 if coef > 0 else 1 - two_sided_p / 2  # one-sided: coef > 0

    return {"coef": float(coef), "se": float(se), "t_stat": float(t_stat), "p_value": float(p_value)}
