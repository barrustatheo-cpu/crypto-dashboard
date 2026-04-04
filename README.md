# Crypto Dashboard

Dashboard web affichant le prix des 10 plus grosses cryptomonnaies en temps réel, avec des graphiques interactifs Plotly.

## Fonctionnalités

- **Top 10 cryptos** : récupération automatique via l'API CoinGecko (gratuite, sans clé)
- **Stockage SQLite** : historique des prix conservé localement
- **Dashboard interactif** : graphiques Plotly (évolution des prix, capitalisation, variation 24h)
- **Mise à jour automatique** : toutes les 5 minutes via APScheduler
- **API REST** : endpoints JSON pour intégration

## Installation

```bash
pip install -r requirements.txt
```

## Lancement

```bash
uvicorn app.main:app --reload
```

Ouvrir http://localhost:8000 dans le navigateur.

## Endpoints

| Route | Méthode | Description |
|---|---|---|
| `/` | GET | Dashboard web avec graphiques |
| `/api/prices` | GET | Prix actuels en JSON |
| `/api/refresh` | POST | Forcer un rafraîchissement des données |

## Stack technique

- **FastAPI** — backend async
- **SQLite** — stockage local
- **Plotly** — graphiques interactifs
- **httpx** — client HTTP async
- **APScheduler** — tâches planifiées
- **Jinja2** — templates HTML
