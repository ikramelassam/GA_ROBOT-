"""Figures qui ne dependent pas des resultats d'optimisation (cinematique, allures, operateurs GA)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from legacy import robot_provisoire as rc      # figures des anciens rapports : modele PROVISOIRE
import robot_config as rc_reel
import gait
from sim import leg_ik

os.makedirs("figs", exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
W = 6.3


def rest_feet():
    feet = []
    for c1, yaw in rc.leg_layout("A"):
        r = rc.L1 + rc.R_REST
        feet.append(c1 + np.array([np.cos(yaw) * r, np.sin(yaw) * r, rc.Z_REST]))
    return np.array(feet)


def rest_feet_conv(conv):
    feet = []
    for c1, yaw in rc.leg_layout(conv):
        r = rc.L1 + rc.R_REST
        feet.append(c1 + np.array([np.cos(yaw) * r, np.sin(yaw) * r, rc.Z_REST]))
    return np.array(feet)


COM = np.array([rc.ARM_MASS * rc.ARM_POS[0] / (rc.TORSO_MASS + rc.ARM_MASS + 4 * 0.18), 0.0])


# ------------------------------------------------------------------ 1. patte plane
def fig_leg():
    fig, ax = plt.subplots(figsize=(W, 3.0))
    a, b = rc.ALPHA_REST, rc.BETA_REST
    c2 = np.array([0.0, 0.0])
    knee = c2 + rc.L2 * np.array([np.cos(a), np.sin(a)])
    foot = knee + rc.L3 * np.array([np.cos(b), np.sin(b)])
    # ATTENTION (comportement historique conserve) : ce trace utilisait deja le pied du VRAI robot (10,2 mm),
    # car l'ancien robot_config ecrasait FOOT_RADIUS ; le pied provisoire serait rc.FOOT_RADIUS (12 mm).
    ground = foot[1] - rc_reel.FOOT_RADIUS
    ax.axhline(ground * 1000, color=INK2, lw=1)
    ax.add_patch(Rectangle((-120, -25), 120 - rc.L1 * 1000 + 40, 50, fc="#eeeeec", ec=INK2, lw=1))
    ax.text(-75, 0, "châssis", ha="center", va="center", color=INK2)
    for (lam, z), col, lab in [((0.0, 0.0), C[0], "repos"), ((0.5, 0.03), C[1], "mi-vol (h = 30 mm)"),
                               ((-0.03, 0.0), C[2], "fin de poussée (−A/2)")]:
        tgt = np.array([rc.R_REST + (lam if lam != 0.5 else 0.0), rc.Z_REST + z])
        if lab.startswith("fin"):
            tgt = np.array([rc.R_REST - 0.03, rc.Z_REST])
        r, zz = tgt
        D = np.hypot(r, zz)
        phi = np.arctan2(zz, r)
        g = np.arccos((rc.L2**2 + D**2 - rc.L3**2) / (2 * rc.L2 * D))
        al = phi + g
        k = c2 + rc.L2 * np.array([np.cos(al), np.sin(al)])
        pts = np.array([c2, k, tgt]) * 1000
        ax.plot(pts[:, 0], pts[:, 1], "-o", color=col, ms=5, label=lab, alpha=1 if lab == "repos" else 0.75)
    ax.annotate("C2 (hanche)", c2 * 1000, xytext=(-55, 35), textcoords="data", color=INK, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("C3 (genou)", knee * 1000, xytext=(knee[0] * 1000 - 10, knee[1] * 1000 + 25), color=INK, fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.text(knee[0] * 500 - 8, knee[1] * 500 + 6, "L2 = 80", color=C[0], fontsize=8)
    ax.text((knee[0] + foot[0]) * 500 + 6, (knee[1] + foot[1]) * 500, "L3 = 130", color=C[0], fontsize=8)
    ax.text(18, 4, "α = 30°", fontsize=8, color=INK)
    ax.text(knee[0] * 1000 + 8, knee[1] * 1000 - 14, "β = −70°", fontsize=8, color=INK)
    ax.annotate("", (foot[0] * 1000 + 25, ground * 1000), (foot[0] * 1000 + 25, 0),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
    ax.text(foot[0] * 1000 + 29, ground * 500, f"{-ground*1000:.0f} mm", fontsize=8, color=INK2, va="center")
    ax.set_aspect("equal")
    ax.set_xlabel("distance radiale depuis l'axe C2 (mm)")
    ax.set_ylabel("hauteur (mm)")
    ax.set_xlim(-125, 175)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig("figs/patte_plane.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 2. vue de dessus
def support_margin(feet_xy, stance, com):
    P = feet_xy[stance]
    if len(P) < 3:
        if len(P) == 2:
            a, b = P
            t = np.clip(np.dot(com - a, b - a) / np.dot(b - a, b - a), 0, 1)
            return -np.linalg.norm(a + t * (b - a) - com)
        return -1.0
    # enveloppe convexe (au plus 4 points)
    cen = P.mean(0)
    ang = np.arctan2(P[:, 1] - cen[1], P[:, 0] - cen[0])
    P = P[np.argsort(ang)]
    d = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n = np.array([b[1] - a[1], -(b[0] - a[0])])
        n /= np.linalg.norm(n)
        d.append(np.dot(a - com, n))
    return min(d)


def fig_topview():
    feet = rest_feet()
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.9))
    for k, ax in enumerate(axes):
        ax.add_patch(Rectangle((-100, -100), 200, 200, fc="#eeeeec", ec=INK2, lw=0.8))
        st = np.ones(4, bool)
        st[k] = False
        P = feet[st, :2] * 1000
        ax.add_patch(Polygon(P, closed=True, fc=C[0], alpha=0.18, ec=C[0], lw=1.2))
        ax.plot(feet[:, 0] * 1000, feet[:, 1] * 1000, "o", color=C[0], ms=5)
        ax.plot(feet[k, 0] * 1000, feet[k, 1] * 1000, "o", mfc="white", mec=C[7], ms=6, mew=1.5)
        ax.plot(COM[0] * 1000, COM[1] * 1000, "+", color=C[7], ms=9, mew=2)
        m = support_margin(feet[:, :2], st, COM)
        ax.set_title(f"patte {k+1} levée\nmarge = {m*1000:+.1f} mm", fontsize=8)
        ax.set_aspect("equal")
        ax.set_xlim(-210, 210)
        ax.set_ylim(-210, 210)
        ax.set_xticks([])
        ax.set_yticks([])
        for i in range(4):
            ax.text(feet[i, 0] * 1000 * 1.13, feet[i, 1] * 1000 * 1.13, str(i + 1), ha="center", va="center",
                    fontsize=7, color=INK2)
    fig.savefig("figs/vue_dessus_marges.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 3. diagrammes de marche
def phases_v1(g, t):
    T, ts, tp = g[8], g[9], g[10]
    out = np.zeros((len(t), 4), int)  # 0 tenue, 1 vol, 2 poussee
    for i in range(4):
        s, p = g[2 * i], g[2 * i + 1]
        us, up = (t % T - s) % T, (t % T - p) % T
        out[:, i] = np.where(us < ts, 1, np.where(up < tp, 2, 0))
    return out


def phases_v2(g, t):
    T, beta = g[4], g[5]
    u = (t[:, None] / T - g[0:4][None]) % 1.0
    return np.where(u < 1 - beta, 1, 2)


def draw_gait(ax, ph, t, title):
    cols = {0: "#ffffff", 1: C[1], 2: C[0]}
    dt = t[1] - t[0]
    for i in range(4):
        for j in range(len(t)):
            ax.add_patch(Rectangle((t[j], 3 - i + 0.15), dt, 0.7, fc=cols[ph[j, i]], ec="none"))
        ax.add_patch(Rectangle((t[0], 3 - i + 0.15), t[-1] - t[0] + dt, 0.7, fc="none", ec=INK2, lw=0.6))
    ax.set_yticks([3.5, 2.5, 1.5, 0.5])
    ax.set_yticklabels(["1 AvG", "2 AvD", "3 ArD", "4 ArG"])
    ax.set_xlim(t[0], t[-1] + dt)
    ax.set_ylim(0, 4)
    ax.grid(False)
    ax.set_title(title, fontsize=9, loc="left")


def fig_gaits():
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.4))
    g = gait.V1_EXAMPLE
    t = np.arange(0, g[8], 0.02)
    draw_gait(axes[0], phases_v1(g, t), t, "Recette V1 des encadrants (T = 8 s)")
    g2 = gait.V2_EXAMPLE
    t2 = np.arange(0, g2[4], 0.01)
    draw_gait(axes[1], phases_v2(g2, t2), t2, "Recette V2 proposée, séquence latérale (T = 4 s, β = 0,8)")
    axes[1].set_xlabel("temps (s)")
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(fc=C[1], label="vol (pied levé, avance)"),
                            Patch(fc=C[0], label="poussée (au sol, recule)"),
                            Patch(fc="white", ec=INK2, label="tenue (au sol, immobile)")],
                   loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig("figs/diagrammes_marche.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 4. trajectoire du pied
def fig_foot_traj():
    feet0 = rest_feet()
    g = gait.V1_EXAMPLE
    tr = gait.v1_traj(g, feet0)
    t = np.arange(0, 16, 0.02)
    F = tr(t)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(t, (F[:, 0, 0] - feet0[0, 0]) * 1000, color=C[0], label="x (avance)")
    axes[0].plot(t, (F[:, 0, 2] - feet0[0, 2]) * 1000, color=C[1], label="z (lever)")
    axes[0].set_xlabel("temps (s)")
    axes[0].set_ylabel("déplacement du pied 1 (mm)")
    axes[0].legend(fontsize=8, loc="lower right")
    lam = np.linspace(0, 1, 100)
    x, z = gait._swing_profile(lam, 30, 15)
    axes[1].plot(x, z, color=C[1], label="vol (cycloïde)")
    axes[1].plot([15, -15], [0, 0], color=C[0], label="poussée")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("z (mm)")
    axes[1].set_aspect("equal")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig("figs/trajectoire_pied.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ 5. marge de stabilite au cours du cycle
def margin_series(kind, g, conv="A", com=COM):
    feet0 = rest_feet_conv(conv)
    if kind == "v1":
        T = g[8]
        tr = gait.v1_traj(g, feet0)
    else:
        T = g[4]
        tr = gait.v2_traj(g, feet0)
    t = np.linspace(0, T, 801)[:-1]
    F = tr(t)
    m = []
    for j in range(len(t)):
        stance = F[j, :, 2] <= feet0[:, 2] + 1e-6
        m.append(support_margin(F[j, :, :2], stance, com))
    return t / T, np.array(m)


def fig_margins():
    fig, ax = plt.subplots(figsize=(W, 2.6))
    series = [("v1", gait.V1_EXAMPLE, "A", "V1 exemple, numérotation A (1-3 diagonale)", C[0]),
              ("v1", gait.V1_EXAMPLE, "B", "V1 exemple, numérotation B (1-3 même côté)", C[1])]
    g2 = gait.V2_EXAMPLE.copy()
    series.append(("v2", g2, "A", "V2 séquence latérale, sans balancement", C[2]))
    g3 = g2.copy()
    g3[8], g3[9] = 0.025, 0.0
    best_m, best_psi = -1, 0
    for psi in np.linspace(0, 1, 41)[:-1]:
        g3[9] = psi
        mm = margin_series("v2", g3)[1].min()
        if mm > best_m:
            best_m, best_psi = mm, psi
    g3[9] = best_psi
    series.append(("v2", g3, "A", f"V2 + balancement latéral 25 mm (ψ = {best_psi:.3f})", C[6]))
    res = {}
    for kind, g, conv, lab, col in series:
        u, m = margin_series(kind, g, conv)
        ax.plot(u, m * 1000, color=col, label=f"{lab} : min {m.min()*1000:+.0f} mm", lw=1.6)
        res[lab] = m.min()
    ax.axhline(0, color=C[7], lw=1, ls="--")
    ax.set_xlabel("fraction du cycle")
    ax.set_ylabel("marge de stabilité statique (mm)")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    fig.savefig("figs/marges_cycle.pdf")
    plt.close(fig)
    return res, best_psi


# ------------------------------------------------------------------ 6. variance des operateurs de croisement
def fig_crossover_variance():
    rng = np.random.default_rng(0)
    N, G, R = 24, 25, 400
    out = {}
    for name in ["melange_U01", "BLX_0.5", "melange_U01+mut", "BLX_0.5+mut"]:
        V = np.zeros(G)
        for _ in range(R):
            x = rng.normal(0, 1, N)
            for gnr in range(G):
                V[gnr] += np.var(x)
                a = x[rng.integers(0, N, N)]
                b = x[rng.integers(0, N, N)]
                if name.startswith("melange"):
                    p = rng.random(N)
                    c = p * a + (1 - p) * b
                else:
                    lo, hi = np.minimum(a, b), np.maximum(a, b)
                    d = hi - lo
                    c = rng.uniform(lo - 0.5 * d, hi + 0.5 * d)
                if name.endswith("mut"):
                    m = rng.random(N) < 0.3
                    c[m] += rng.normal(0, 0.5, m.sum())
                x = c
        out[name] = V / R
    fig, ax = plt.subplots(figsize=(W, 2.6))
    g = np.arange(G)
    labs = {"melange_U01": "mélange p~U(0,1) seul", "BLX_0.5": "BLX-0,5 seul",
            "melange_U01+mut": "mélange + mutation 30 % (σ = 0,5)", "BLX_0.5+mut": "BLX-0,5 + mutation 30 % (σ = 0,5)"}
    for (k, v), col in zip(out.items(), [C[0], C[1], C[2], C[6]]):
        ax.plot(g, v, color=col, label=labs[k])
    ax.plot(g, (2 / 3) ** g, color=INK2, lw=1, ls=":", label="théorie (2/3)^g")
    ax.set_yscale("log")
    ax.set_xlabel("génération (sans sélection)")
    ax.set_ylabel("variance de la population")
    ax.legend(fontsize=7)
    fig.savefig("figs/variance_croisement.pdf")
    plt.close(fig)
    return {k: v[-1] for k, v in out.items()}


# ------------------------------------------------------------------ 7. temps de prise de controle
def fig_takeover():
    rng = np.random.default_rng(1)
    N, G, R = 24, 15, 3000
    fig, ax = plt.subplots(figsize=(W, 2.5))
    res = {}
    for k, col in zip([2, 3, 5], [C[0], C[1], C[2]]):
        P = np.zeros(G)
        for _ in range(R):
            fit = rng.random(N)
            fit[0] = 2.0
            for g in range(G):
                P[g] += np.mean(fit == 2.0)
                idx = np.array([rng.choice(N, k, replace=False) for _ in range(N - 2)])
                win = fit[idx].max(1)
                elites = np.sort(fit)[-2:]
                fit = np.concatenate([elites, win])
        P /= R
        ax.plot(np.arange(G), P, color=col, label=f"tournoi k = {k}")
        res[k] = int(np.argmax(P > 0.95))
        tt = (np.log(N) + np.log(np.log(N))) / np.log(k)
        ax.axvline(tt, color=col, lw=0.8, ls=":")
    ax.set_xlabel("génération (sélection seule, N = 24, 2 élites)")
    ax.set_ylabel("part de copies du meilleur")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig("figs/prise_controle.pdf")
    plt.close(fig)
    return res


if __name__ == "__main__":
    fig_leg()
    fig_topview()
    fig_gaits()
    fig_foot_traj()
    print("marges", fig_margins())
    print("variance finale", fig_crossover_variance())
    print("prise de controle (gen ou >95%)", fig_takeover())
    feet = rest_feet()
    print("COM", COM, "pieds repos", (feet * 1000).round(1))
    for k in range(4):
        st = np.ones(4, bool); st[k] = False
        print("marge patte", k + 1, support_margin(feet[:, :2], st, COM) * 1000)
