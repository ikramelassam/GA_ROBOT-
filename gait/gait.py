"""
Recettes de marche V1 et V2 (ANCIENNES ; la recette actuelle V3 est dans gait/gait_v3.py).
[famille : gait (recettes de marche)]

V1 = recette des encadrants : [(s1,p1),(s2,p2),(s3,p3),(s4,p4), T, tau_s, tau_p, A, h]
     s_i : instant (s) ou la patte i se leve, avance et redescend (duree tau_s)
     p_i : instant (s) ou la patte i pousse vers l'arriere au sol (duree tau_p)
     hors de ces deux phases, le pied reste immobile dans le repere du corps.
V2 = recette 'a phases continues' (proposition) : [phi1..phi4, T, beta, A, h, Ay, psi]
     chaque patte : vol pendant (1-beta)T, appui pendant beta*T en reculant a vitesse
     constante -> tous les pieds en appui reculent a la meme vitesse (coherence cinematique).
"""
import numpy as np

# --------------------------------------------------------------------- V1
V1_NAMES = ["s1", "p1", "s2", "p2", "s3", "p3", "s4", "p4", "T", "tau_s", "tau_p", "A", "h"]
T_MIN, T_MAX = 2.0, 10.0
V1_LOW = np.array([0] * 8 + [T_MIN, 0.3, 0.3, 0.000, 0.005])
V1_HIGH = np.array([T_MAX] * 8 + [T_MAX, 3.0, 4.0, 0.080, 0.040])
# Recette d'exemple des slides (marche 0)
V1_EXAMPLE = np.array([0, 2, 4, 6, 1, 2, 5, 6, 8.0, 1.0, 1.5, 0.030, 0.015])


def _swing_profile(lam, A, h):
    """Cycloide : vitesse nulle au decollage et a l'atterrissage."""
    x = -A / 2 + A * (lam - np.sin(2 * np.pi * lam) / (2 * np.pi))
    z = h * (1 - np.cos(2 * np.pi * lam)) / 2
    return x, z


def v1_leg_offset(t, s, p, T, ts, tp, A, h):
    tc = t % T
    us = (tc - s) % T
    up = (tc - p) % T
    if us < ts:
        return _swing_profile(us / ts, A, h)
    if up < tp:
        return A / 2 - A * (up / tp), 0.0
    es = (tc - (s + ts)) % T   # temps ecoule depuis la fin du vol
    ep = (tc - (p + tp)) % T   # temps ecoule depuis la fin de la poussee
    return (A / 2, 0.0) if es < ep else (-A / 2, 0.0)


def v1_violations(g):
    """Contraintes de la recette V1 (0 = faisable). Retourne la somme des violations normalisees."""
    T, ts, tp = g[8], g[9], g[10]
    v = max(0.0, ts + tp - T) / T
    for i in range(4):
        s, p = g[2 * i] % T, g[2 * i + 1] % T
        # recouvrement des intervalles circulaires [s, s+ts) et [p, p+tp)
        d1 = (p - s) % T   # p apres s
        d2 = (s - p) % T   # s apres p
        v += max(0.0, ts - d1) / T + max(0.0, tp - d2) / T
    return v


def v1_traj(g, rest_feet):
    """Version vectorisee : t (N,) -> positions des pieds (N, 4, 3) dans le repere du corps."""
    g = np.asarray(g, float)
    T, ts, tp, A, h = g[8:13]
    s = g[0:8:2][None, :]
    p = g[1:8:2][None, :]

    def traj(t):
        t = np.atleast_1d(np.asarray(t, float))[:, None]
        tc = t % T
        us, up = (tc - s) % T, (tc - p) % T
        in_s = us < ts
        in_p = (~in_s) & (up < tp)
        es, ep = (tc - (s + ts)) % T, (tc - (p + tp)) % T
        lam = np.clip(us / ts, 0, 1)
        cx, cz = _swing_profile(lam, A, h)
        dx = np.where(in_s, cx, np.where(in_p, A / 2 - A * up / tp, np.where(es < ep, A / 2, -A / 2)))
        dz = np.where(in_s, cz, 0.0)
        feet = np.repeat(rest_feet[None].copy(), len(t), axis=0)
        feet[:, :, 0] += dx
        feet[:, :, 2] += dz
        return feet
    return traj


def v1_period(g):
    return float(g[8])


# --------------------------------------------------------------------- V2
V2_NAMES = ["phi1", "phi2", "phi3", "phi4", "T", "beta", "A", "h", "Ay", "psi"]
V2_LOW = np.array([0, 0, 0, 0, 1.0, 0.55, 0.000, 0.005, 0.000, 0.0])
V2_HIGH = np.array([1, 1, 1, 1, 8.0, 0.92, 0.080, 0.040, 0.030, 1.0])
V2_CIRCULAR = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1], bool)
# Marche 0 V2 : sequence laterale de McGhee-Frank (ArG -> AvG -> ArD -> AvD), beta = 0,8
# convention A : 1=AvG 2=AvD 3=ArD 4=ArG -> phases : ArG 0, AvG 0.25, ArD 0.5, AvD 0.75
V2_EXAMPLE = np.array([0.25, 0.75, 0.50, 0.00, 4.0, 0.80, 0.040, 0.015, 0.0, 0.0])


def v2_traj(g, rest_feet):
    g = np.asarray(g, float)
    phi = g[0:4][None, :]
    T, beta, A, h, Ay, psi = g[4:10]

    def traj(t):
        t = np.atleast_1d(np.asarray(t, float))[:, None]
        u = (t / T - phi) % 1.0                   # phase locale, 0 = debut du vol
        sw = u < 1 - beta
        cx, cz = _swing_profile(np.clip(u / (1 - beta), 0, 1), A, h)
        lam = np.clip((u - (1 - beta)) / beta, 0, 1)
        dx = np.where(sw, cx, A / 2 - A * lam)
        dz = np.where(sw, cz, 0.0)
        feet = np.repeat(rest_feet[None].copy(), len(t), axis=0)
        feet[:, :, 0] += dx
        feet[:, :, 2] += dz
        # balancement lateral du corps = deplacer tous les pieds dans le sens oppose
        feet[:, :, 1] -= Ay * np.sin(2 * np.pi * (t / T + psi))
        if len(g) >= 12:  # V2.1 : balancement longitudinal a 2/T (avant/arriere selon la patte levee)
            Ax, psix = g[10], g[11]
            feet[:, :, 0] -= Ax * np.sin(2 * np.pi * (2 * t / T + psix))
        return feet
    return traj


def v2_period(g):
    return float(g[4])


def eval_duration(T, min_time=12.0, min_cycles=2):
    """Duree d'evaluation = nombre entier de cycles, au moins min_time secondes."""
    k = max(min_cycles, int(np.ceil(min_time / T - 1e-9)))
    return k * T
