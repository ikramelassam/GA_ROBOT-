"""Analyses a priori de la recette V3 (sans optimisation) : cartes et figures du document 2.
[famille : analysis (statistiques, figures, visualisation)]"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulation import sim
from gait import gait_v3
from fitness import fitness_v3
from robot import robot_config as rc
from analysis.style import C, INK, INK2, W
from robot.robot_config import FIGS, MODEL_PATH, RESULTS

S = sim.Simulator(MODEL_PATH, timestep=0.004)
EV = fitness_v3.EvaluatorV3(S)
OUT = {}


def plan_with_phases(x, L, **kw):
    """Plan V3 avec un decalage L quelconque (L > 0,5 : sequence diagonale)."""
    P = EV.plan(x, **kw)
    P.phi = np.array([L, 0.5 + L, 0.5, 0.0]) % 1.0
    P.L = L
    P._plan_shift()
    return P


def max_in_air(beta, L):
    phi = np.array([L, 0.5 + L, 0.5, 0.0]) % 1.0
    u = np.linspace(0, 1, 2000, endpoint=False)
    sw = ((u[:, None] - phi[None]) % 1.0) < (1 - beta)
    return sw.sum(1).max()


# ------------------------------------------------------------- 1. carte de Hildebrand
def fig_hildebrand():
    betas = np.linspace(0.70, 0.95, 26)
    Ls = np.linspace(0, 1, 101)[:-1]
    air = np.array([[max_in_air(b, L) for L in Ls] for b in betas])
    x = gait_v3.BASE.copy()
    x[7] = 0.0
    marg = np.zeros_like(air, float)
    for i, b in enumerate(betas):
        x[1] = b
        for j, L in enumerate(Ls):
            if air[i, j] > 1:
                marg[i, j] = np.nan
                continue
            P = plan_with_phases(x, L, use_shift=False)
            marg[i, j] = P.a_priori(S, n=200)["marge_stat"] * 1000
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8))
    im = axes[0].contourf(Ls, betas, air, levels=[0.5, 1.5, 2.5, 3.5, 4.5], colors=["#d6e6f7", "#f6d3c2", "#f0a983", "#e36d3c"])
    cb = fig.colorbar(im, ax=axes[0], ticks=[1, 2, 3, 4])
    cb.set_label("pattes en l'air (max)")
    axes[0].set_xlabel("décalage avant/arrière L (fraction de cycle)")
    axes[0].set_ylabel("facteur de service β")
    axes[0].axvline(0.25, color=C[0], ls=":", lw=1)
    axes[0].axvline(0.75, color=C[1], ls=":", lw=1)
    axes[0].text(0.06, 0.705, "latérale", fontsize=7, color=C[0])
    axes[0].text(0.56, 0.705, "diagonale", fontsize=7, color=C[1])
    im2 = axes[1].contourf(Ls, betas, marg, levels=np.arange(-16, 2.1, 2), cmap="Reds_r")
    axes[1].contour(Ls, betas, marg, levels=[0], colors=INK, linewidths=1)
    cb2 = fig.colorbar(im2, ax=axes[1])
    cb2.set_label("marge statique min. (mm)")
    axes[1].set_xlabel("décalage L")
    axes[1].set_yticklabels([])
    fig.tight_layout()
    fig.savefig(FIGS / "v3_carte_hildebrand.pdf")
    plt.close(fig)
    i = np.argmin(np.abs(betas - 0.85))
    lat = np.nanmax(marg[i, (Ls > 0) & (Ls < 0.5)])
    dia = np.nanmax(marg[i, (Ls > 0.5)])
    OUT["hildebrand"] = dict(beta=0.85, marge_max_laterale=float(lat), marge_max_diagonale=float(dia),
                             L_best_lat=float(Ls[(Ls < 0.5)][np.nanargmax(marg[i, Ls < 0.5])]),
                             L_best_dia=float(Ls[(Ls > 0.5)][np.nanargmax(marg[i, Ls > 0.5])]))


# ------------------------------------------------------------- 2. deplacement de corps requis selon L
def fig_shift_vs_L():
    x = gait_v3.BASE.copy()
    x[0], x[1], x[7] = 3.0, 0.85, 0.010
    Ls = np.linspace(0.16, 0.34, 19)
    Ld = Ls + 0.5
    res = {"lat": [], "dia": []}
    for key, LL in (("lat", Ls), ("dia", Ld)):
        for L in LL:
            P = plan_with_phases(x, L)
            ap = P.a_priori(S, n=300)
            res[key].append((ap["shift_amp"] * 1000, ap["acc_max"], ap["marge_stat"] * 1000))
    res = {k: np.array(v) for k, v in res.items()}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.4))
    axes[0].plot(Ls, res["lat"][:, 0], color=C[0], label="séquence latérale (L)")
    axes[0].plot(Ls, res["dia"][:, 0], color=C[1], label="séquence diagonale (L − 0,5)")
    axes[0].set_ylabel("déplacement max du corps (mm)")
    axes[1].plot(Ls, res["lat"][:, 1], color=C[0])
    axes[1].plot(Ls, res["dia"][:, 1], color=C[1])
    axes[1].axhline(fitness_v3.ACC_MAX, color=C[7], ls="--", lw=1)
    axes[1].set_ylabel("accélération max du corps (m/s²)")
    for ax in axes:
        ax.set_xlabel("décalage L (latérale) ou L − 0,5 (diagonale)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGS / "v3_shift_vs_L.pdf")
    plt.close(fig)
    OUT["shift_vs_L"] = dict(L=Ls.tolist(), lat=res["lat"].tolist(), dia=res["dia"].tolist())


# ------------------------------------------------------------- 3. posture : souplesse et couple
def fig_posture():
    dHs = np.linspace(-0.015, 0.015, 13)
    dRs = np.linspace(-0.025, 0.013, 13)
    comp = np.zeros((len(dHs), len(dRs)))
    torq = np.zeros_like(comp)
    marg = np.zeros_like(comp)
    reach = np.zeros_like(comp)
    Wt = EV.mass * 9.81
    for i, dH in enumerate(dHs):
        for j, dR in enumerate(dRs):
            x = gait_v3.BASE.copy()
            x[5], x[6] = dH, dR
            P = EV.plan(x, use_shift=False, use_comp=False)
            feet = P.rest[None].copy()
            q, un = S.joint_targets(feet)
            c = P.compliance_z(S, feet)[0, 0]
            L1, L2, L3 = S.geo.L[0]
            a, bb = q[0, 0, 1], q[0, 0, 1] + q[0, 0, 2]
            r_h = L2 * np.cos(a) + L3 * np.cos(bb)            # bras de levier horizontal C2 -> pied
            comp[i, j] = c * 1000                             # mm/N
            torq[i, j] = (Wt / 3) * r_h / rc.TAU_MAX * 100    # % du couple max, 3 pattes au sol
            tri = feet[0, 1:, :2]
            marg[i, j] = gait_v3.support_margin(tri, EV.c0[:2]) * 1000
            reach[i, j] = un
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7))
    X, Y = np.meshgrid(dRs * 1000, dHs * 1000)
    cs = axes[0].contourf(X, Y, comp, levels=12, cmap="Blues")
    fig.colorbar(cs, ax=axes[0]).set_label("souplesse verticale (mm/N)")
    cs2 = axes[1].contourf(X, Y, torq, levels=12, cmap="Oranges")
    fig.colorbar(cs2, ax=axes[1]).set_label("couple C2, 3 appuis (% max)")
    for ax in axes:
        ax.set_xlabel("écartement dR (mm)")
        ax.plot(0, 0, "+", color=INK, ms=8)
    axes[0].set_ylabel("rehausse dH (mm)")
    fig.tight_layout()
    fig.savefig(FIGS / "v3_posture.pdf")
    plt.close(fig)
    OUT["posture"] = dict(comp_nom=float(comp[6, 8]), comp_min=float(comp.min()), comp_max=float(comp.max()),
                          torq_nom=float(torq[6, 8]), torq_min=float(torq.min()), torq_max=float(torq.max()),
                          dR_nom=float(dRs[8]), dH_nom=float(dHs[6]),
                          marge_patteAv_min=float(marg.min()), marge_patteAv_max=float(marg.max()))


# ------------------------------------------------------------- 4. vitesse articulaire et acceleration vs T
def fig_T():
    Ts = np.linspace(1.0, 6.0, 26)
    out = {}
    for beta in (0.80, 0.88):
        for A in (0.04, 0.08):
            qd, acc = [], []
            for T in Ts:
                x = gait_v3.BASE.copy()
                x[0], x[1], x[3], x[4] = T, beta, A, 0.03
                ap = EV.plan(x).a_priori(S, n=400)
                qd.append(ap["qd_max"])
                acc.append(ap["acc_max"])
            out[(beta, A)] = (np.array(qd), np.array(acc))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))
    cols = {(0.80, 0.04): C[0], (0.80, 0.08): C[1], (0.88, 0.04): C[2], (0.88, 0.08): C[6]}
    for k, (qd, acc) in out.items():
        lab = f"β = {k[0]:.2f}, A = {k[1]*1000:.0f} mm"
        axes[0].plot(Ts, qd, color=cols[k], label=lab)
        axes[1].plot(Ts, acc, color=cols[k])
    axes[0].axhline(fitness_v3.QD_FRAC * rc.OMEGA_MAX, color=C[7], ls="--", lw=1)
    axes[0].set_ylabel("vitesse articulaire requise (rad/s)")
    axes[1].axhline(fitness_v3.ACC_MAX, color=C[7], ls="--", lw=1)
    axes[1].set_ylabel("accélération du corps (m/s²)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("période T (s)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGS / "v3_contraintes_T.pdf")
    plt.close(fig)
    tmin = {}
    for k, (qd, acc) in out.items():
        ok = (qd <= fitness_v3.QD_FRAC * rc.OMEGA_MAX) & (acc <= fitness_v3.ACC_MAX)
        tmin[f"beta{k[0]}_A{int(k[1]*1000)}"] = float(Ts[np.argmax(ok)]) if ok.any() else None
    OUT["T_min"] = tmin


# ------------------------------------------------------------- 5. anatomie d'un cycle
def fig_cycle():
    x = gait_v3.BASE.copy()
    x[0], x[1] = 3.0, 0.86
    P = EV.plan(x)
    t = np.linspace(0, P.T, 600, endpoint=False)
    feet, sw, aux = P.build(t, S)
    feet_nc, _, _ = EV.plan(x, use_comp=False).build(t, S)
    u = t / P.T
    fig, axes = plt.subplots(3, 1, figsize=(W, 5.2), sharex=True)
    names = ["1 AvG", "2 AvD", "3 ArD", "4 ArG"]
    for k in range(4):
        axes[0].plot(u, aux["F"][:, k], color=C[[0, 1, 2, 6][k]], label=names[k])
    axes[0].set_ylabel("effort (N)")
    axes[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.3))
    axes[1].plot(u, aux["b"][:, 0] * 1000, color=C[0], label="avant/arrière (x)")
    axes[1].plot(u, aux["b"][:, 1] * 1000, color=C[1], label="latéral (y)")
    axes[1].set_ylabel("corps (mm)")
    axes[1].legend(fontsize=7, loc="lower right")
    for k in range(4):
        axes[2].plot(u, (feet[:, k, 2] - feet_nc[:, k, 2]) * 1000, color=C[[0, 1, 2, 6][k]])
    axes[2].set_ylabel("Δz pied (mm)")
    axes[2].set_xlabel("fraction du cycle")
    for ax in axes:
        for k in range(4):
            loc = (u - P.phi[k]) % 1.0
            m = loc < P.w
            ax.fill_between(u, 0, 1, where=m, transform=ax.get_xaxis_transform(), color="#ececec", lw=0)
    fig.tight_layout()
    fig.savefig(FIGS / "v3_anatomie_cycle.pdf")
    plt.close(fig)
    OUT["cycle"] = dict(F_max=float(aux["F"].max()), corr_max=float(np.abs(feet[:, :, 2] - feet_nc[:, :, 2]).max() * 1000),
                        b_max=float(np.abs(aux["b"]).max() * 1000), d=(P.d * 1000).round(1).tolist(), phi=P.phi.tolist())


if __name__ == "__main__":
    fig_cycle()
    fig_posture()
    fig_T()
    fig_shift_vs_L()
    fig_hildebrand()
    json.dump(OUT, open(RESULTS / "v3_apriori.json", "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in OUT.items() if k != "shift_vs_L"}, indent=1, default=float))
