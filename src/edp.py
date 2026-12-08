"""
Méthodes EDP de débruitage (différences finies, h = 1, conditions de Neumann) :
- équation de la chaleur (EDP linéaire, exemple du prof) ;
- Variation Totale / modèle ROF (EDP non linéaire, § 3 du cours), par descente de gradient.
"""

import numpy as np


def neighbour_differences(u):
    """
    Différences vers les 4 voisins (N, S, E, O).
    Bords : réflexion autour du pixel de bord, comme dans le cours (u(0) = u(2)),
    c'est np.pad(mode="reflect"). Version discrète de la condition de Neumann
    (du/dn = 0), centrée donc d'ordre 2.
    np.roll serait périodique : le bord haut serait mélangé au bord bas.
    """
    p = np.pad(u, 1, mode="reflect")
    return (p[:-2, 1:-1] - u,   # Nord
            p[2:, 1:-1] - u,    # Sud
            p[1:-1, 2:] - u,    # Est
            p[1:-1, :-2] - u)   # Ouest


def laplacian(u):
    """Laplacien discret à 5 points (h = 1)."""
    return sum(neighbour_differences(u))


def heat_equation(u0, T, dt=0.02, check_cfl=True):
    """
    du/dt = Laplacien(u), u(0) = u0. Schéma d'Euler explicite.
    Stabilité en 2D (h = 1) : dt <= 1/4.
    En continu (sur R²), la solution au temps T est la convolution par une
    gaussienne d'écart-type sqrt(2T).
    """
    # On ajuste dt pour tomber pile sur T : dt_eff = T / n_steps <= dt.
    # (Si on demande dt = 0.26 avec T = 1, on obtient 4 pas de 0.25 : stable.)
    n_steps = int(np.ceil(T / dt))
    dt_eff = T / n_steps
    if check_cfl and dt_eff > 0.25:
        print(f"[ATTENTION] dt = {dt_eff:.3f} > 0.25 : schéma instable")
    u = u0.copy()
    for _ in range(n_steps):
        u = u + dt_eff * laplacian(u)
    return u

# ---------------------------------------------------------------------
# Variation Totale (ROF) : E(f) = (1/2λ)||f - g||² + Σ sqrt(|∇f|² + ε²)
# ---------------------------------------------------------------------

def gradient(u):
    """
    Gradient discret par différences avant.
    Dernière ligne / colonne : gradient nul (condition de Neumann).
    Pour la TV, je garde cette discrétisation (et non la réflexion du cours) :
    c'est elle qui permet de construire -div comme l'adjoint exact du gradient,
    donc de garantir que l'énergie discrète décroît (vérifié dans le notebook 03).
    """
    gx = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx[:-1, :] = u[1:, :] - u[:-1, :]
    gy[:, :-1] = u[:, 1:] - u[:, :-1]
    return gx, gy


def divergence(px, py):
    """
    Divergence discrète par différences arrière.
    Construite pour que -div soit l'adjoint du gradient : <grad u, p> = -<u, div p>
    (version discrète de l'intégration par parties). Garantit que la
    descente de gradient fait bien décroître l'énergie discrète.
    """
    d = np.zeros_like(px)
    d[0, :] += px[0, :]
    d[1:-1, :] += px[1:-1, :] - px[:-2, :]
    d[-1, :] += -px[-2, :]
    d[:, 0] += py[:, 0]
    d[:, 1:-1] += py[:, 1:-1] - py[:, :-2]
    d[:, -1] += -py[:, -2]
    return d


def tv_energy(f, g, lam, eps):
    """Énergie ROF régularisée : (1/2λ) Σ(f - g)² + Σ sqrt(|∇f|² + ε²)."""
    gx, gy = gradient(f)
    return np.sum((f - g) ** 2) / (2 * lam) + np.sum(np.sqrt(gx**2 + gy**2 + eps**2))


def tv_denoise(g, lam, eps=0.02, n_iter=300, dt=None, return_energy=False):
    """
    Débruitage TV par descente de gradient (cours, § 3) :
        f <- f + dt * [ div(∇f / sqrt(|∇f|² + ε²)) - (f - g) / λ ],  f(0) = g.
    lam : poids du terme TV (grand λ = lissage plus fort).
    eps : régularisation de |∇f| (évite la division par 0).
    dt  : par défaut 90 % de la borne de stabilité 2 / (8/ε + 1/λ).
    """
    if dt is None:
        dt = 0.9 * 2 / (8 / eps + 1 / lam)
    f = g.copy()
    energies = []
    for _ in range(n_iter):
        gx, gy = gradient(f)
        norme = np.sqrt(gx**2 + gy**2 + eps**2)
        f = f + dt * (divergence(gx / norme, gy / norme) - (f - g) / lam)
        if return_energy:
            energies.append(tv_energy(f, g, lam, eps))
    return (f, energies) if return_energy else f