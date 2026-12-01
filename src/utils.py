"""
Outils communs : chargement des images, ajout de bruit, métriques.

Convention : toutes les images sont des tableaux numpy de réels dans [0, 1].
"""
from pathlib import Path

import numpy as np
from skimage import io, img_as_float
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DATA = Path(__file__).resolve().parent.parent / "data"



# 1. Chargement des images
def list_fingerprints(base="fvc2004_DB1_B"):
    """Liste triée des fichiers .tif d'une base FVC (dans data/)."""
    files = sorted((DATA / base).rglob("*.tif"))
    if not files:
        raise FileNotFoundError(f"Aucune image .tif dans {DATA / base}. "
                                "Lancer d'abord : bash data/telecharger.sh")
    return files


def load_fingerprint(path):
    """
    Charge une empreinte FVC en niveaux de gris, réels dans [0, 1].
    Les FVC sont en 8 bits (0-255) : img_as_float divise par 255.
    """
    img = io.imread(path)
    if img.ndim == 3:            # sécurité si une image est en RGB
        img = img[..., 0]
    return img_as_float(img)

def fingerprint_bbox(image):
    """
    Rectangle englobant l'empreinte : (haut, bas, gauche, droite).
    Pixels sombres (< 0.9) = crêtes. Percentiles 0.5 % et 99.5 % de leurs
    positions plutôt que min/max, pour ignorer les pixels isolés (poussières).
    """
    lignes, colonnes = np.nonzero(image < 0.9)
    if len(lignes) == 0:                       # aucune empreinte trouvée
        return 0, image.shape[0] - 1, 0, image.shape[1] - 1
    haut, bas = np.percentile(lignes, [0.5, 99.5]).astype(int)
    gauche, droite = np.percentile(colonnes, [0.5, 99.5]).astype(int)
    return haut, bas, gauche, droite


def crop_fingerprint(image):
    """
    Découpe le rectangle qui contient l'empreinte (voir fingerprint_bbox).
    Pourquoi : environ 90 % de l'image est du fond blanc, qui dominerait les métriques.
    """
    haut, bas, gauche, droite = fingerprint_bbox(image)
    return image[haut:bas + 1, gauche:droite + 1]


# 2. Bruits (cours, section 2.1) : gaussien (additif) et sel et poivre (impulsionnel)
def add_gaussian_noise(image, sigma=25, rng=None):
    """
    Bruit gaussien additif N(0, (sigma/255)^2), sigma sur l'échelle 0-255.
    Pas de clipping : le modèle y = x + n reste exactement gaussien.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    return image + rng.normal(0.0, sigma / 255.0, image.shape)


def add_salt_pepper(image, p=0.05, rng=None):
    """
    Bruit sel et poivre (non additif) : une proportion p des pixels est
    remplacée par 0 (poivre) ou 1 (sel), moitié-moitié.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    noisy = image.copy()
    u = rng.random(image.shape)
    noisy[u < p / 2] = 0.0             # poivre
    noisy[(u >= p / 2) & (u < p)] = 1.0  # sel
    return noisy


# 3. Métriques (cours, section 2.4 + PSNR/SSIM)
def rmse(clean, u):
    """Erreur quadratique moyenne, racine : sqrt( moyenne (u - x)^2 )."""
    return np.sqrt(np.mean((u - clean) ** 2))


def snr(clean, u):
    """
    Rapport signal sur bruit du cours : sum x^2 / sum (u - x)^2, en dB.
    """
    return 10 * np.log10(np.sum(clean ** 2) / np.sum((u - clean) ** 2))


def psnr(clean, u):
    """PSNR = 20 log10(1 / RMSE) pour des images dans [0, 1], en dB."""
    return peak_signal_noise_ratio(clean, u, data_range=1.0)


def ssim(clean, u):
    """SSIM entre 0 et 1 : structure, contraste, luminosité."""
    return structural_similarity(clean, u, data_range=1.0)


def all_metrics(clean, u):
    """Les 4 métriques. On clippe dans [0, 1] seulement ici, pour l'évaluation."""
    u = np.clip(u, 0.0, 1.0)
    return {"RMSE": rmse(clean, u), "SNR": snr(clean, u),
            "PSNR": psnr(clean, u), "SSIM": ssim(clean, u)}

def sweep(method, clean, noisy, param_name, values):
    """
    Teste une méthode de débruitage pour plusieurs valeurs d'un paramètre.

    method     : fonction de débruitage, ex. median_filter
    param_name : nom du paramètre à faire varier, ex. "size"
    values     : liste des valeurs à tester, ex. [3, 5, 7]

    Renvoie (resultats, meilleur) :
    - resultats : liste de (valeur, dictionnaire des 4 métriques)
    - meilleur  : la valeur qui donne le meilleur PSNR
    """
    resultats = []
    for v in values:
        u = method(noisy, **{param_name: v})
        resultats.append((v, all_metrics(clean, u)))
    meilleur = max(resultats, key=lambda r: r[1]["PSNR"])[0]
    return resultats, meilleur


# binarisation des crêtes (Otsu) et score Dice
from skimage.filters import threshold_otsu

def binarize(image):
    """
    Binarisation d'Otsu : seuil choisi automatiquement en maximisant la
    variance entre les deux classes (crêtes / vallées).
    Les crêtes sont sombres → True là où l'image est sous le seuil.
    """
    img = np.clip(image, 0, 1)
    return img < threshold_otsu(img)


def dice(a, b):
    """Score Dice entre deux masques : 2|A ∩ B| / (|A| + |B|), entre 0 et 1."""
    return 2 * np.sum(a & b) / (np.sum(a) + np.sum(b))