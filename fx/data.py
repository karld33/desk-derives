"""Cours de change : téléchargement, stockage SQL et volatilité réalisée."""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DB_PATH = Path(__file__).parent.parent / "data" / "fx.db"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
TICKERS = {"EUR/USD": "EURUSD=X", "EUR/GBP": "EURGBP=X", "EUR/CHF": "EURCHF=X",
           "EUR/JPY": "EURJPY=X", "USD/BRL": "BRL=X", "USD/INR": "INR=X", "USD/KRW": "KRW=X"}
DELIVERABLE = [p for p in TICKERS if p.startswith("EUR")]
NDF = [p for p in TICKERS if p.startswith("USD")]

# Taux directeurs au 29/12/2026, à mettre à jour à la main. USD : milieu de fourchette.
POLICY_RATES = {"EUR": 2.75, "USD": 4.125, "GBP": 4.00, "CHF": 0.00, "JPY": 1.50,
                "BRL": 13.75, "INR": 6.00, "KRW": 3.25}

CREATE = """
CREATE TABLE IF NOT EXISTS fx (
    date TEXT NOT NULL,
    pair TEXT NOT NULL,
    rate REAL NOT NULL,
    PRIMARY KEY (date, pair)
)"""
HISTORY = "SELECT date, rate FROM fx WHERE pair = ? ORDER BY date"


def update(path=DB_PATH, period="2y"):
    rows = []
    for pair, ticker in TICKERS.items():
        r = requests.get(URL + ticker, params={"range": period, "interval": "1d"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        result = r.json()["chart"]["result"][0]
        offset = result["meta"]["gmtoffset"]
        for ts, close in zip(result["timestamp"], result["indicators"]["quote"][0]["close"]):
            if close is not None:
                day = datetime.fromtimestamp(ts + offset, timezone.utc).date()
                rows.append((day.isoformat(), pair, close))
    con = sqlite3.connect(path)
    with con:
        con.execute(CREATE)
        con.executemany("INSERT OR REPLACE INTO fx VALUES (?, ?, ?)", rows)
    con.close()
    return len(rows)


def history(pair, path=DB_PATH):
    con = sqlite3.connect(path)
    df = pd.read_sql_query(HISTORY, con, params=(pair,), parse_dates=["date"])
    con.close()
    return df.set_index("date")["rate"]


def realized_vol(series, window=63):
    return np.log(series).diff().tail(window).std() * np.sqrt(252)


if __name__ == "__main__":
    print(update(), "cours enregistrés")
