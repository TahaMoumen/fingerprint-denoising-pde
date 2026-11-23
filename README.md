# Débruitage d'empreintes digitales par EDP : chaleur et Variation Totale

Projet du cours **Analyse d'images et vision**
(M2 Ingénierie Mathématique & Data Science, Université de Haute-Alsace).

## Le sujet

En police scientifique et en biométrie, une empreinte digitale bruitée peut
devenir inexploitable. On compare plusieurs méthodes pour retirer le bruit
d'une empreinte **sans effacer ses crêtes** :

| Rôle | Méthodes |
|---|---|
| **Méthodes principales** | équation de la chaleur (EDP linéaire), Variation Totale ROF (EDP non linéaire) |
| Références | filtres du cours : gaussien, médian, passe-bas de Butterworth |

Évaluation : PSNR et SSIM (RMSE et SNR définis à l'étape 1), sur du bruit gaussien
(σ = 25 et 50) et du bruit sel et poivre (5 %). Application : binarisation d'Otsu des
crêtes après débruitage.

## Organisation

```
src/           les méthodes (utils, filtres, fourier, edp)
notebooks/     01 bruits et métriques, 02 références, 03 chaleur + TV, 04 comparaison + Otsu
data/          bases FVC (téléchargées, non versionnées)
results/       figures et tableaux générés
rapport/       rapport LaTeX
SUIVI.md       journal du projet : quoi, quand, pourquoi
```

## Installation (WSL / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash data/telecharger.sh
```

## Utilisation

- Notebooks : ouvrir `notebooks/` dans VS Code, noyau `.venv`.

## Données

Base FVC2004 DB1_B (sous-ensembles DB_B), BioLab, université de Bologne.
Voir `data/README.md`.