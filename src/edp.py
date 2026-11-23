"""
Équation de la chaleur (EDP linéaire, exemple du prof).
La Variation Totale (EDP non linéaire) sera ajoutée à l'étape 4.
Différences finies, conditions de Neumann (bord réfléchi), h = 1.
"""
import numpy as np


def neighbour_differences(u):
    """
    Différences vers les 4 voisins (N, S, E, O).
    np.pad(mode='edge') = condition de Neumann homogène (du/dn = 0).
    np.roll serait périodique : le bord haut serait mélangé au bord bas.
    """
    p = np.pad(u, 1, mode="edge")
    return (p[:-2, 1:-1] - u,   # Nord
            p[2:, 1:-1] - u,    # Sud
            p[1:-1, 2:] - u,    # Est
            p[1:-1, :-2] - u)   # Ouest


def laplacian(u):
    """Laplacien discret à 5 points (h = 1)."""
    return sum(neighbour_differences(u))


def heat_equation(u0, T, dt=0.2, check_cfl=True):
    """
    du/dt = Laplacien(u), u(0) = u0. Schéma d'Euler explicite.
    Stabilité en 2D (h = 1) : dt <= 1/4.
    Solution exacte au temps T = convolution par une gaussienne
    d'écart-type sqrt(2T).
    """
    n_steps = int(np.ceil(T / dt))
    dt_eff = T / n_steps
    if check_cfl and dt_eff > 0.25:
        print(f"[ATTENTION] dt = {dt_eff:.3f} > 0.25 : schéma instable")
    u = u0.copy()
    for _ in range(n_steps):
        u = u + dt_eff * laplacian(u)
    return u
