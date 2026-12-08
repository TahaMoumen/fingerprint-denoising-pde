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

Évaluation : PSNR et SSIM (RMSE et SNR définis dans le notebook 01), sur du bruit gaussien
(σ = 25 et 50) et du bruit sel et poivre (5 %). Application : binarisation d'Otsu des
crêtes après débruitage, comparée à celle de l'empreinte propre (score Dice).

Protocole : réglage des paramètres sur une empreinte (103_1), puis test avec les
réglages figés sur la prise _1 des 9 autres doigts (moyenne ± écart-type).

## Résultats principaux (test sur 9 empreintes, PSNR moyen en dB)

| Méthode | σ = 25 | σ = 50 | Sel et poivre 5 % |
|---|---|---|---|
| Image bruitée | 21,48 | 15,85 | 17,07 |
| Gaussien | 25,61 | 22,06 | 22,64 |
| Médian 3×3 | 24,22 | 20,85 | **26,87** |
| Butterworth | **26,47** | **22,60** | 23,24 |
| Chaleur | 25,30 | 21,95 | 22,38 |
| Variation Totale | 25,12 | 21,24 | 19,71 |

Butterworth est le meilleur sur le bruit gaussien, le médian sur le sel et poivre.
La Variation Totale n'a le meilleur SSIM qu'à σ = 25 : une empreinte est une texture
oscillante, pas une image constante par morceaux.

Rapport complet (méthodes, calculs, discussion) : `rapport/rapport_final.pdf`.

## Organisation

```
src/           les méthodes (utils, filtres, fourier, edp)
notebooks/     01 bruits et métriques, 02 références, 03 chaleur + TV, 04 comparaison + Otsu
data/          bases FVC (téléchargées, non versionnées)
results/       figures générées
rapport/       rapport (PDF)
```

## Installation (WSL / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash data/telecharger.sh
```

## Utilisation

- Notebooks : ouvrir `notebooks/` dans VS Code, noyau `.venv`, et les exécuter dans l'ordre
  01 → 04. Le notebook 04 (comparaison finale + Otsu) sert de démonstration à l'oral.

## Données

Base FVC2004 DB1_B, BioLab, université de Bologne.
Voir `data/README.md`.