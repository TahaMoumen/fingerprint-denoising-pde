"""
Filtres spatiaux de référence (cours) : gaussien et médian.
Bords : mode="mirror" de scipy = réflexion autour du pixel de bord (f(0) = f(2)),
exactement l'extension par réflexion du cours. (Attention : mode="reflect" de scipy
répète le pixel de bord, f(0) = f(1).)
"""
from scipy import ndimage


def gaussian_filter(image, sigma=1.0):
    """
    Moyenne pondérée par une gaussienne d'écart-type sigma (en pixels).
    Noyau G_sigma échantillonné, normalisé, coupé à 4 sigma (réglage de scipy).
    En continu, convolution avec G_sigma = solution de la chaleur au temps T = sigma²/2.
    """
    return ndimage.gaussian_filter(image, sigma=sigma, mode="mirror")


def median_filter(image, size=3):
    """
    Médiane des voisins dans une fenêtre size × size.
    Non linéaire : insensible aux valeurs extrêmes (sel et poivre).
    """
    return ndimage.median_filter(image, size=size, mode="mirror")