"""Données de marché : téléchargement, stockage SQL et lecture.

Yahoo Finance fournit les indices, les taux du Trésor américain
et les options sur S&P 500. Les taux euro sont saisis à la main.
"""
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .smile import calibrate, implied_vol

DB_PATH = Path(__file__).parent.parent / "data" / "autocall.db"
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"
OPTIONS = "https://query2.finance.yahoo.com/v7/finance/options/%5ESPX"
SPX, SX5E, CAC = "S&P 500", "Euro Stoxx 50", "CAC 40"
INDICES = {SPX: "^GSPC", SX5E: "^STOXX50E", CAC: "^FCHI"}
CURRENCY = {SPX: "USD", SX5E: "EUR"}
TREASURY = {5.0: "^FVX", 10.0: "^TNX"}

# Swaps €STR du 28/12/2026, source bluegamma.io : à mettre à jour à la main.
EUR_RATES = [("2026-12-28", "EUR", 5.0, 0.0296), ("2026-12-28", "EUR", 10.0, 0.0310)]
# Hypothèse : rendement en dividendes de l'Euro Stoxx 50.
SX5E_DIVIDEND = 0.029

CREATE = """
CREATE TABLE IF NOT EXISTS prices (
    name TEXT, date TEXT, close REAL, PRIMARY KEY (name, date));
CREATE TABLE IF NOT EXISTS rates (
    date TEXT, currency TEXT, maturity REAL, rate REAL,
    PRIMARY KEY (date, currency, maturity));
CREATE TABLE IF NOT EXISTS options (
    date TEXT, expiry TEXT, strike REAL, spot REAL,
    call_bid REAL, call_ask REAL, put_bid REAL, put_ask REAL,
    PRIMARY KEY (date, expiry, strike));
"""

# Dernier taux connu pour chaque maturité.
LAST_RATES = """
SELECT maturity, rate, date
FROM rates AS r
WHERE currency = ?
  AND date = (SELECT MAX(date) FROM rates
              WHERE currency = r.currency AND maturity = r.maturity)
ORDER BY maturity"""

# Dernières cotations, avec un put coté à moins de 15 % d'écart.
LAST_OPTIONS = """
SELECT *, (put_bid + put_ask) / 2 AS put_mid, (call_bid + call_ask) / 2 AS call_mid
FROM options
WHERE date = (SELECT MAX(date) FROM options)
  AND put_bid > 0
  AND put_ask - put_bid < 0.15 * (put_bid + put_ask) / 2
ORDER BY expiry, strike"""


def _history(ticker, start=0):
    params = {"period1": start, "period2": int(time.time()), "interval": "1d"}
    r = requests.get(CHART + ticker, params=params, timeout=20,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    d = r.json()["chart"]["result"][0]
    dates = pd.to_datetime(np.array(d["timestamp"]) + d["meta"]["gmtoffset"], unit="s")
    s = pd.Series(d["indicators"]["quote"][0]["close"], dates.strftime("%Y-%m-%d"))
    return s.dropna().groupby(level=0).last()


def _option_rows(horizons=(1, 2, 3)):
    """Chaînes d'options S&P 500 aux échéances proches de 1, 2 et 3 ans."""
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0"
    s.get("https://fc.yahoo.com", timeout=20)      # dépose le cookie nécessaire
    crumb = s.get("https://query2.finance.yahoo.com/v1/test/getcrumb", timeout=20)
    crumb.raise_for_status()

    def chain(**extra):
        r = s.get(OPTIONS, params={"crumb": crumb.text, **extra}, timeout=20)
        r.raise_for_status()
        return r.json()["optionChain"]["result"][0]

    first, rows = chain(), []
    spot, today = first["quote"]["regularMarketPrice"], pd.Timestamp.now().normalize()
    for h in horizons:
        target = (today + pd.DateOffset(years=h)).timestamp()
        expiry = min(first["expirationDates"], key=lambda e: abs(e - target))
        opts = chain(date=expiry)["options"][0]
        quote = {side: {o["strike"]: (o.get("bid", 0), o.get("ask", 0)) for o in opts[side]}
                 for side in ("calls", "puts")}
        day = pd.Timestamp(expiry, unit="s").strftime("%Y-%m-%d")
        for k in sorted(set(quote["puts"])):
            if 0.4 < k / spot < 1.2:
                call = quote["calls"].get(k, (0, 0))
                rows.append((today.strftime("%Y-%m-%d"), day, k, spot, *call, *quote["puts"][k]))
    return rows


def update(path=DB_PATH):
    """Télécharge puis enregistre. Renvoie la liste des sources en échec."""
    Path(path).parent.mkdir(exist_ok=True)
    failed = []
    with closing(sqlite3.connect(path)) as con:
        con.executescript(CREATE)

        def save(label, table, get_rows):
            try:
                rows = get_rows()
                marks = ",".join("?" * len(rows[0]))
                with con:
                    con.executemany(f"INSERT OR REPLACE INTO {table} VALUES ({marks})", rows)
            except Exception as error:      # une source en panne ne bloque pas les autres
                failed.append(f"{label} ({type(error).__name__})")

        save("taux euro", "rates", lambda: EUR_RATES)
        for name, ticker in INDICES.items():
            save(name, "prices", lambda: [(name, d, c) for d, c in _history(ticker).items()])
        for maturity, ticker in TREASURY.items():
            # Rendement semestriel converti en taux annuel.
            save(ticker, "rates", lambda: [
                (d, "USD", maturity, (1 + q / 200) ** 2 - 1)
                for d, q in _history(ticker, int(time.time()) - 30 * 86400).items()])
        save("options S&P 500", "options", _option_rows)
    return failed


def query(sql, params=(), path=DB_PATH):
    with closing(sqlite3.connect(path)) as con:
        return pd.read_sql_query(sql, con, params=params)


def load_prices(path=DB_PATH):
    """Une colonne par indice, une ligne par date."""
    df = query("SELECT * FROM prices", path=path)
    return df.assign(date=pd.to_datetime(df["date"])).pivot(
        index="date", columns="name", values="close")


def load_rate(currency, maturity, path=DB_PATH):
    """Taux continu pour une maturité, et sa date."""
    df = query(LAST_RATES, (currency,), path)
    return float(np.log1p(np.interp(maturity, df["maturity"], df["rate"]))), df["date"].max()


def load_smiles(path=DB_PATH):
    """Volatilités implicites du S&P 500 par échéance."""
    df, out = query(LAST_OPTIONS, path=path), []
    for expiry, g in df.groupby("expiry"):
        T = (pd.Timestamp(expiry) - pd.Timestamp(g["date"].iloc[0])).days / 365
        spot, rate = g["spot"].iloc[0], load_rate("USD", T, path)[0]
        # Parité call-put : F = K + (call - put) x exp(rT), près de la monnaie.
        near = g[(abs(g["strike"] / spot - 1) < 0.15) & (g["call_bid"] > 0)]
        F = float((near["strike"] + (near["call_mid"] - near["put_mid"]) * np.exp(rate * T)).median())
        puts = g[g["strike"] <= F]
        vols = [implied_vol(p * np.exp(rate * T), F, k, T, call=False)
                for p, k in zip(puts["put_mid"], puts["strike"])]
        out.append({"expiry": expiry, "date": g["date"].iloc[0], "T": T,
                    "carry": float(np.log(F / spot) / T),
                    "smile": pd.Series(vols, puts["strike"].to_numpy() / spot).dropna()})
    return out


def realized(prices, years=3):
    """Volatilités et corrélations réalisées, en rendements hebdomadaires."""
    weekly = np.log(prices.dropna().resample("W-FRI").last()).diff().dropna().tail(52 * years)
    return weekly.std() * np.sqrt(52), weekly.corr()


def default_quotes(name, maturity, path=DB_PATH):
    """Données proposées par défaut : portage, volatilités à 100 % et à 60 %.

    S&P 500 : options cotées, à l'échéance la plus proche de la note.
    Euro Stoxx 50 : volatilités du S&P 500 multipliées par le rapport des
    volatilités réalisées. C'est une approximation, pas une cotation.
    """
    s = min(load_smiles(path), key=lambda s: abs(s["T"] - maturity))
    x, y = s["smile"].index.to_numpy(), s["smile"].to_numpy()
    atm, low = np.interp([1.0, 0.60], x, y)
    carry = s["carry"]
    if name != SPX:
        vol, _ = realized(load_prices(path))
        ratio = vol[name] / vol[SPX]
        atm, low = atm * ratio, low * ratio
        carry = load_rate(CURRENCY[name], maturity, path)[0] - np.log1p(SX5E_DIVIDEND)
    return {"T": s["T"], "carry": float(carry), "atm": float(atm), "low": float(low)}


def load_underlying(name, maturity, path=DB_PATH):
    q = default_quotes(name, maturity, path)
    return calibrate(name, q["carry"], q["T"], q["atm"], q["low"])


if __name__ == "__main__":
    print("Échecs :", update() or "aucun")
