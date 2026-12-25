# Hébergements touristiques du Maroc

**Morocco Tourism Accommodation Dashboard** : projet d'analyse de données, CI2 Informatique, iSMAGi, 2026/2027.

Le projet étudie la répartition de l'offre d'hébergement touristique au Maroc, par province, par famille d'établissement et par niveau de classement, à partir de l'annuaire officiel du Ministère du Tourisme (MTAESS).

- **Réalisé par :** Ismail Kamal, Saad El Mouataz, Walid Belouafi, Arbi Nigrou
- **Encadré par :** Pr. Mohamed Lazaar

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `Rapport_d'Hébergements_touristiques_du_Maroc.pdf` | Rapport du projet (bonus décrit en section 10) |
| `Présentation_d'Hébergements_touristiques_du_Maroc.pptx` | Présentation |
| `collecte_nettoyage_exploration_acp.ipynb` | Notebook : collecte, nettoyage, exploration, transformation et ACP |
| `donnees_brutes_hebergements_maroc_2026-12-13.csv` | Données brutes collectées le 13/12/2026 (4 208 établissements) |
| `application_d'Hébergements_touristiques_du_Maroc.py` | Application Streamlit (appelée `app.py` dans le rapport) |
| `requirements.txt` | Bibliothèques Python nécessaires |

## Installation

Prérequis : Python 3.10 ou plus récent, et Git.

```bash
git clone https://github.com/Walid-Belouafi/H-bergements-touristiques-du-Maroc.git
cd H-bergements-touristiques-du-Maroc
python -m venv .venv
```

Activer l'environnement virtuel :

- Windows : `.venv\Scripts\activate`
- macOS / Linux : `source .venv/bin/activate`

Installer les bibliothèques :

```bash
pip install -r requirements.txt
```

## Lancer l'application

L'application lit les données propres dans `data/morocco_tourism_accommodation_final.csv`, fichier issu de l'étape de nettoyage du notebook. Il doit se trouver à cet emplacement avant le lancement.

```bash
streamlit run "application_d'Hébergements_touristiques_du_Maroc.py"
```

L'application s'ouvre dans le navigateur, à l'adresse http://localhost:8501.

## Ouvrir le notebook

```bash
jupyter notebook collecte_nettoyage_exploration_acp.ipynb
```

La partie collecte interroge le site du ministère et nécessite une connexion Internet.

## Source des données

MTAESS, [annuaire des établissements d'hébergement touristique](https://mtaess.gov.ma/fr/annuaires/annuaire-des-etablissements-dhebergements-touristique/), extraction du 13/12/2026. Utilisation académique et non commerciale.
