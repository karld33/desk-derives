# Desk dérivés

Application Python qui réunit trois projets sur les produits dérivés, avec des données de marché réelles :

- **Book d'options** : portefeuille fictif sur l'Euro Stoxx 50 et cinq actions, couverture dynamique en delta, gamma et vega, P&L expliqué, mode entraînement sur des périodes passées.
- **Options de taux** : caps, floors, swaptions, couverture en delta, range accrual, couvertures d'une entreprise emprunteuse.
- **Autocalls** : notes Athena et Phoenix sur le S&P 500 et l'Euro Stoxx 50.

## Lancer l'application
```
pip install -r requirements.txt
streamlit run app.py
```
Les données sont déjà dans `data/`. Un bouton dans chaque page télécharge les plus récentes.

## Contenu
| Élément | Rôle |
|---|---|
| `app.py` | Accueil et navigation |
| `page_book.py`, `page_taux.py`, `page_autocall.py` | Interface de chaque projet |
| `book/` | Marché, Black-Scholes, couverture dynamique |
| `pricer_taux/` | Courbe, options de taux, couverture, range accrual |
| `pricer_autocall/` | Volatilité locale, Monte Carlo, EDP, couverture |
| `tests/` | Tests des calculs et des pages |

## Tests
```
pip install QuantLib
python -m pytest
```

## Limites
- Le portefeuille du book est fictif. Ses volatilités sont estimées sur les cours passés, avec un skew fictif : ce ne sont pas des volatilités implicites.
- Options européennes, dividende continu, ordres exécutés au cours de clôture.
- Les limites des deux autres projets sont indiquées dans leurs pages.

Sources : Yahoo Finance, et bluegamma.io pour les swaps €STR. Projet pédagogique, pas un conseil en investissement.
