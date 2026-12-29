"""Données de marché : téléchargement, stockage SQL et lecture.

Source : rendements du Trésor américain (3 mois, 5, 10 et 30 ans) publiés
sous forme d'indices Cboe et diffusés par Yahoo Finance.
"""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .curve import Curve

DB_PATH = Path(__file__).parent.parent / "data" / "rates.db"
TICKERS = {"^IRX": 0.25, "^FVX": 5.0, "^TNX": 10.0, "^TYX": 30.0}
URL = "https://query1.finance.yahoo.com/v8/finance/chart/"

CREATE = """
CREATE TABLE IF NOT EXISTS rates (
    date     TEXT NOT NULL,
    maturity REAL NOT NULL,
    rate     REAL NOT NULL,
    PRIMARY KEY (date, maturity)
)"""

# Une date n'est retenue que si les quatre maturités sont présentes.
LAST_CURVE = """
SELECT date, maturity, rate
FROM rates
WHERE date = (
    SELECT date FROM rates
    WHERE date <= ?
    GROUP BY date
    HAVING COUNT(*) = 4
    ORDER BY date DESC
    LIMIT 1
)
ORDER BY maturity"""

# LAG donne la valeur de la veille : on obtient la variation quotidienne.
DAILY_CHANGES = """
SELECT date, rate,
       rate - LAG(rate) OVER (ORDER BY date) AS change
FROM rates
WHERE maturity = ?
ORDER BY date"""


def to_annual_rate(quote, maturity):
    """Convertit une cotation en pourcentage vers un taux annuel décimal."""
    q = quote / 100
    if maturity < 1:
        # Le bon à 13 semaines est coté en taux d'escompte sur 360 jours.
        return 365 * q / (360 - 91 * q)
    # Les obligations paient deux coupons par an.
    return (1 + q / 2) ** 2 - 1


def download(period="5y"):
    rows = []
    for ticker, maturity in TICKERS.items():
        r = requests.get(URL + ticker, params={"range": period, "interval": "1d"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        data = r.json()["chart"]["result"][0]
        offset = data["meta"]["gmtoffset"]
        closes = data["indicators"]["quote"][0]["close"]
        for ts, close in zip(data["timestamp"], closes):
            if close is not None:
                day = datetime.fromtimestamp(ts + offset, timezone.utc).date()
                rows.append((day.isoformat(), maturity, to_annual_rate(close, maturity)))
    return rows


def update(path=DB_PATH, period="5y"):
    """Télécharge puis enregistre les taux. Une date existante est remplacée."""
    rows = download(period)
    Path(path).parent.mkdir(exist_ok=True)
    con = sqlite3.connect(path)
    with con:
        con.execute(CREATE)
        con.executemany("INSERT OR REPLACE INTO rates VALUES (?, ?, ?)", rows)
    con.close()
    return len(rows)


def query(sql, params=(), path=DB_PATH):
    con = sqlite3.connect(path)
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def load_curve(date="9999-12-31", path=DB_PATH):
    """Dernière courbe complète disponible à la date demandée."""
    df = query(LAST_CURVE, (date,), path)
    if df.empty:
        raise ValueError("Aucune courbe complète à cette date")
    return df["date"].iloc[0], Curve(df["maturity"], df["rate"])


def load_changes(maturity=10.0, path=DB_PATH):
    df = query(DAILY_CHANGES, (maturity,), path)
    return df.assign(date=pd.to_datetime(df["date"])).set_index("date")


def realized_vol(changes, window=63):
    """Volatilité normale annualisée sur les derniers jours (0.0100 = 100 pb)."""
    return changes.dropna().tail(window).std() * np.sqrt(252)


if __name__ == "__main__":
    print(update(), "taux enregistrés")
