"""Change à terme, NDF, options et couverture d'une entreprise.

Convention : EUR/USD = 1,10 signifie 1 EUR = 1,10 USD.
EUR est la devise de base, USD la devise de cotation.
"""
import numpy as np
from scipy.optimize import brentq

from book.black_scholes import greeks


def forward(spot, r_quote, r_base, T):
    """Cours à terme par absence d'arbitrage, avec des taux simples."""
    return spot * (1 + r_quote * T) / (1 + r_base * T)


def continuous(rate, T):
    """Taux continu équivalent, attendu par les formules d'options."""
    return np.log(1 + rate * T) / T


def ndf_settlement(notional, contract, fixing):
    """Montant en USD reçu par l'acheteur d'USD à terme (USD/BRL par exemple)."""
    return notional * (fixing - contract) / fixing


def option(spot, K, T, vol, r_quote, r_base, sign):
    """Garman-Kohlhagen : Black-Scholes où le taux de base joue le rôle du dividende."""
    return greeks(spot, K, T, vol, continuous(r_quote, T), continuous(r_base, T), sign)


def hedges(spot, T, vol, r_quote, r_base, amount, exporter, protection, margin):
    """Conditions proposées à une entreprise de la zone euro.

    amount : montant en devise, reçu (exportateur) ou payé (importateur).
    protection : pire cours garanti par l'option et le tunnel.
    margin : marge de la banque, en part du montant en euros.
    """
    F = forward(spot, r_quote, r_base, T)
    # L'exportateur craint une hausse d'EUR/devise : il achète un call EUR.
    sign = 1 if exporter else -1
    margin_eur = margin * amount / F / (1 + r_base * T)

    def cost(K, s):
        """Prix en euros du droit d'échanger tout le montant au cours K."""
        return option(spot, K, T, vol, r_quote, r_base, s)["price"] * amount / K / spot

    fair = cost(protection, sign)

    # Tunnel sans prime : l'option vendue paie l'option achetée et la marge.
    def gap(K):
        return cost(K, -sign) - fair - margin_eur

    far = protection * (0.3 if exporter else 3.0)
    other = brentq(gap, *sorted((far, protection))) if gap(protection) > 0 else None
    return {"forward": F, "client_forward": F / (1 - margin) if exporter else F / (1 + margin),
            "protection": protection, "premium": fair + margin_eur, "other": other,
            "margin": margin_eur}


def outcomes(terms, final, amount, exporter, r_base, T):
    """Montant en euros à l'échéance pour chaque solution, selon le cours final."""
    final = np.asarray(final, dtype=float)
    K, other = terms["protection"], terms["other"]
    premium = terms["premium"] * (1 + r_base * T)      # prime financée jusqu'à l'échéance
    protected = np.minimum(final, K) if exporter else np.maximum(final, K)
    result = {"Sans couverture": amount / final,
              "Terme": np.full_like(final, amount / terms["client_forward"]),
              "Option": amount / protected + (-premium if exporter else premium)}
    if other is not None:
        result["Tunnel"] = amount / np.clip(final, min(K, other), max(K, other))
    return result
