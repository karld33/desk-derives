"""Test historique : la même note, lancée chaque mois dans le passé."""
import numpy as np
import pandas as pd

from .product import annual_return, cash_flows


def backtest(product, prices):
    """prices : colonnes = sous-jacents, index = dates. Une ligne par lancement.

    Seuls les lancements dont l'échéance complète est passée sont gardés,
    sinon les notes rappelées vite seraient surreprésentées.
    """
    prices = prices.dropna()
    last = prices.index[-1] - pd.DateOffset(years=product.maturity)
    starts = prices.loc[:last].groupby(pd.Grouper(freq="MS")).head(1).index
    if len(starts) == 0:
        return pd.DataFrame()
    initial = prices.loc[starts].to_numpy()
    perf = np.empty((len(starts), len(product.dates)))
    months = 12 // product.freq
    for i in range(len(product.dates)):
        days = starts + pd.DateOffset(months=months * (i + 1))
        # Jour férié : on prend la première clôture qui suit.
        rows = prices.index.searchsorted(days)
        perf[:, i] = (prices.to_numpy()[rows] / initial).min(axis=1)

    flows = cash_flows(product, perf)
    end = flows["end"]
    years = product.dates[end]
    received = (flows["capital"] + flows["coupons"] * product.coupon / product.freq).sum(axis=1)
    level = perf[np.arange(len(end)), end]
    return pd.DataFrame({
        "lancement": starts, "durée": years,
        "rappelée": ~flows["matured"],
        "perte": flows["capital"].sum(axis=1) < 1,
        "remboursement": flows["capital"].sum(axis=1),
        "total reçu": received,
        "rendement note": annual_return(product, flows),
        "rendement indice": level ** (1 / years) - 1,
    })
