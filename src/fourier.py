"""
Filtrage dans le domaine de Fourier (cours : théorème de convolution).

Principe : u = TF⁻¹( H · TF(y) ).
H est la fonction de transfert : elle dit, pour chaque fréquence, quelle part on garde
(1 = on garde, 0 = on coupe).

Fréquences en cycles par pixel : de 0 (fond uniforme) à 0,5 (un pixel sur deux).
Exprimées ainsi, elles ont le même sens sur les deux axes, même si l'image est
rectangulaire (l'anneau des crêtes redevient un cercle).
"""
import numpy as np


def frequency_radius(shape):
    """
    Distance D(u, v) = sqrt(u² + v²) de chaque fréquence au centre (fréquence nulle),
    en cycles par pixel. Même disposition que np.fft.fft2 (pas de fftshift).
    """
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]          # fréquences verticales (colonne)
    fx = np.fft.fftfreq(w)[None, :]          # fréquences horizontales (ligne)
    return np.sqrt(fx ** 2 + fy ** 2)


def apply_transfer(image, transfer, pad=16):
    """
    Applique une fonction de transfert H = transfer(D) dans le domaine de Fourier.

    La FFT suppose l'image périodique : le bord droit « touche » le bord gauche,
    ce qui crée de faux contours. On ajoute donc une bordure par réflexion (pad
    pixels, comme Neumann), on filtre, puis on retire la bordure.
    """
    p = np.pad(image, pad, mode="reflect")
    H = transfer(frequency_radius(p.shape))
    u = np.real(np.fft.ifft2(H * np.fft.fft2(p)))
    return u[pad:-pad, pad:-pad]


# ---------------------------------------------------------------------
# Passe-bas de Butterworth : on garde les fréquences D <= D0 (environ)
# ---------------------------------------------------------------------

def lowpass_butterworth(image, D0=0.2, n=2):
    """H = 1 / (1 + (D/D0)^(2n)). Coupure progressive, n règle la raideur."""
    return apply_transfer(image, lambda D: 1.0 / (1.0 + (D / D0) ** (2 * n)))


# ---------------------------------------------------------------------
# Fréquence des crêtes
# ---------------------------------------------------------------------

def radial_spectrum(image, n_bins=100):
    """
    Énergie moyenne du spectre |TF|² en fonction de la distance D au centre.
    Renvoie (frequences, energie).
    """
    F = np.abs(np.fft.fft2(image - image.mean())) ** 2   # on retire la moyenne (pic en 0)
    D = frequency_radius(image.shape)
    bins = np.linspace(0, 0.5, n_bins + 1)
    idx = np.digitize(D.ravel(), bins) - 1
    energie = np.bincount(idx, weights=F.ravel(), minlength=n_bins + 1)[:n_bins]
    compte = np.bincount(idx, minlength=n_bins + 1)[:n_bins]
    centres = (bins[:-1] + bins[1:]) / 2
    return centres, energie / np.maximum(compte, 1)


def ridge_frequency(image, fmin=0.03):
    """
    Fréquence des crêtes f0 = pic du spectre radial (en ignorant les très basses
    fréquences < fmin). La période des crêtes vaut 1/f0 pixels.
    """
    f, e = radial_spectrum(image)
    garde = f >= fmin
    return f[garde][np.argmax(e[garde])]
