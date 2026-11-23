"""
Filtres spatiaux de référence (cours) : gaussien et médian.
Bords : mode="reflect" = extension par réflexion, comme dans le cours.
"""
import numpy as np
from scipy import ndimage


def gaussian_filter(image, sigma=1.0):
    """
    Moyenne pondérée par une gaussienne d'écart-type sigma (en pixels).
    = convolution avec G_sigma = solution de la chaleur au temps T = sigma²/2.
    """
    return ndimage.gaussian_filter(image, sigma=sigma, mode='reflect')   


def median_filter(image, size=3):
    """
    Médiane des voisins dans une fenêtre size × size.
    Non linéaire : insensible aux valeurs extrêmes (sel et poivre).
    """
    return ndimage.median_filter(image,size=size,mode='reflect')
