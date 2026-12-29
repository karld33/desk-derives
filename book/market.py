"""Cours réels du book : téléchargement, stockage SQL et volatilités."""
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DB_PATH = Path(__file__).parent.parent / "data" / "equity.db"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
TICKERS = {"SX5E": "^STOXX50E", "ASML": "ASML.AS", "SAP": "SAP.DE",
           "BNP": "BNP.PA", "TTE": "TTE.PA", "AIR": "AIR.PA"}
NAMES = list(TICKERS)

CREATE = """
CREATE TABLE IF NOT EXISTS prices (
    date  TEXT NOT NULL,
    name  TEXT NOT NULL,
    close REAL NOT NULL,
    PRIMARY KEY (date, name)
)"""

# On ne garde que les jours où toutes les valeurs ont coté.
COMPLETE_DAYS = """
SELECT date, name, close
FROM prices
WHERE date IN (
    SELECT date FROM prices GROUP BY date HAVING COUNT(*) = ?
)
ORDER BY date"""


def update(path=DB_PATH, period="5y"):
    rows = []
    for name, ticker in TICKERS.items():
        r = requests.get(URL + ticker, params={"range": period, "interval": "1d"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        result = r.json()["chart"]["result"][0]
        offset = result["meta"]["gmtoffset"]
        closes = result["indicators"]["quote"][0]["close"]
        for ts, close in zip(result["timestamp"], closes):
            if close is not None:
                day = datetime.fromtimestamp(ts + offset, timezone.utc).date()
                rows.append((day.isoformat(), name, close))
    con = sqlite3.connect(path)
    with con:
        con.execute(CREATE)
        con.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?)", rows)
    con.close()
    return len(rows)


class Market:
    """Cours et volatilités à la monnaie, un jour par ligne."""

    def __init__(self, prices):
        returns = np.log(prices).diff()
        # Volatilité estimée sur le passé, les jours récents pesant plus,
        # plus 1 point : une implicite cote souvent au-dessus de la réalisée.
        vols = returns.ewm(halflife=20, min_periods=60).std() * np.sqrt(252) + 0.01
        keep = vols.notna().all(axis=1)
        self.dates = prices.index[keep]
        self.spots = prices[keep].to_numpy()
        self.vols = vols[keep].to_numpy()
        self.days = (self.dates - self.dates[0]).days.to_numpy()   # jours calendaires

    def __len__(self):
        return len(self.dates)


def load(path=DB_PATH):
    con = sqlite3.connect(path)
    df = pd.read_sql_query(COMPLETE_DAYS, con, params=(len(NAMES),))
    con.close()
    prices = df.pivot(index="date", columns="name", values="close")[NAMES]
    prices.index = pd.to_datetime(prices.index)
    return Market(prices)


if __name__ == "__main__":
    print(update(), "cours enregistrés")
