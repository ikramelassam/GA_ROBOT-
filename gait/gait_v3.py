"""
Recette V3 -- recette « d'expert » pour l'araignee Gr2.
[famille : gait (recettes de marche)]

Genome (9 genes, tous physiques et bornes par des grandeurs mesurables) :
  T      periode du cycle (s)
  beta   facteur de service (fraction du cycle au sol), beta > 0,75 : une seule patte en l'air
  u_lag  position du decalage avant/arriere dans sa fenetre faisable (0..1)
  A      longueur de pas (m)
  h      hauteur de pas (m)
  dH     rehausse du corps (m, >0 = corps plus haut)
  dR     ecartement radial des pieds (m, >0 = pieds plus loin)
  mstar  marge de stabilite visee (m) -> deplacement minimal du corps calcule, pas evolue
  kappa  gain de compensation de la souplesse des servos (1 = modele exact)

Ce qui est GARANTI PAR CONSTRUCTION (le GA ne peut pas le casser) :
  - une seule patte en l'air a la fois (fenetre de Hildebrand faisable) ;
  - coherence cinematique : tous les pieds au sol reculent ensemble (corps rigide) ;
  - marge statique >= mstar pendant chaque vol (projection sur triangle retreci) ;
  - decollage et atterrissage verticaux (pas de raclement).
Numerotation (convention A) : 1 = AvG (LF), 2 = AvD (RF), 3 = ArD (RH), 4 = ArG (LH).
Sequence laterale de McGhee-Frank : ArG(4) -> AvG(1) -> ArD(3) -> AvD(2).
"""
import numpy as np

NAMES = ["T", "beta", "u_lag", "A", "h", "dH", "dR", "mstar", "kappa"]
UNITS = ["s", "", "", "mm", "mm", "mm", "mm", "mm", ""]
LOW = np.array([1.0, 0.76, 0.0, 0.010, 0.010, -0.015, -0.025, 0.000, 0.0])
HIGH = np.array([6.0, 0.92, 1.0, 0.080, 0.040, 0.015, 0.013, 0.025, 1.5])
BASE = np.array([2.0, 0.82, 0.5, 0.040, 0.025, 0.0, 0.0, 0.010, 1.0])   # marche 0 V3 (ecrite a la main)
BASE_LENTE = BASE.copy()             # marche 0 LENTE (T = 4 s, beta = 0,88) : point de depart faisable en rotation
BASE_LENTE[0], BASE_LENTE[1] = 4.0, 0.88   # (campagne GR, ablations de v3_marche0, voir_v3 --mode rotation)
A_LIFT = 0.20     # fraction du vol en decollage/atterrissage vertical
LOAD_RAMP = 0.5   # fraction de l'intervalle a 4 appuis utilisee pour decharger/recharger une patte
G = 9.81


def smoothstep5(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def lag_from_u(beta, u):
    """Fenetre faisable du decalage L (sequence laterale) : [1-beta, beta-0.5]."""
    lo, hi = 1.0 - beta, beta - 0.5
    return lo + u * max(0.0, hi - lo)


def phases(beta, u):
    L = lag_from_u(beta, u)
    # depart du vol de chaque patte (fraction de cycle) : 1 AvG, 2 AvD, 3 ArD, 4 ArG
    return np.array([L, 0.5 + L, 0.5, 0.0]) % 1.0, L


# ----------------------------------------------------------------- geometrie plane
def support_margin(P, c):
    """Marge signee du point c (2,) dans le polygone convexe P (n,2) ; n=2 -> distance negative au segment."""
    n = len(P)
    if n < 3:
        if n == 2:
            a, b = P
            t = np.clip(np.dot(c - a, b - a) / np.dot(b - a, b - a), 0, 1)
            return -np.linalg.norm(a + t * (b - a) - c)
        return -1.0
    cen = P.mean(0)
    P = P[np.argsort(np.arctan2(P[:, 1] - cen[1], P[:, 0] - cen[0]))]
    d = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        nrm = np.array([b[1] - a[1], -(b[0] - a[0])])
        nrm /= np.linalg.norm(nrm)
        d.append(np.dot(a - c, nrm))
    return min(d)


def project_into_inset(tri, c, m):
    """Point le plus proche de c dans le triangle 'tri' retreci de m (decale vers l'interieur).
    Si le triangle retreci est vide, renvoie le centre du cercle inscrit."""
    cen = tri.mean(0)
    tri = tri[np.argsort(np.arctan2(tri[:, 1] - cen[1], tri[:, 0] - cen[0]))]  # sens trigo
    # aretes : normale interieure n_i, contrainte n_i . x >= n_i . a_i + m
    N, bnd = [], []
    for i in range(3):
        a, b = tri[i], tri[(i + 1) % 3]
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)      # interieure pour un sens trigo
        N.append(n)
        bnd.append(np.dot(n, a) + m)
    N, bnd = np.array(N), np.array(bnd)
    if np.all(N @ c >= bnd - 1e-12):
        return c.copy()
    # sommets du triangle retreci
    V = []
    for i in range(3):
        j = (i + 1) % 3
        M = np.array([N[i], N[j]])
        V.append(np.linalg.solve(M, [bnd[i], bnd[j]]))
    V = np.array(V)
    # triangle retreci vide (m > rayon inscrit) : orientation inversee
    e1, e2 = V[1] - V[0], V[2] - V[0]
    area = 0.5 * (e1[0] * e2[1] - e1[1] * e2[0])
    if area <= 0:
        la = np.array([np.linalg.norm(tri[(i + 1) % 3] - tri[(i + 2) % 3]) for i in range(3)])
        return (la[:, None] * tri).sum(0) / la.sum()
    best, bd = None, np.inf
    for i in range(3):
        a, b = V[i], V[(i + 1) % 3]
        t = np.clip(np.dot(c - a, b - a) / np.dot(b - a, b - a), 0, 1)
        p = a + t * (b - a)
        dd = np.linalg.norm(p - c)
        if dd < bd:
            best, bd = p, dd
    return best


def _ccw(P):
    cen = P.mean(0)
    return P[np.argsort(np.arctan2(P[:, 1] - cen[1], P[:, 0] - cen[0]))]


def inset_triangle(tri, m):
    """Triangle retreci de m (aretes decalees vers l'interieur) ; None s'il est vide."""
    tri = _ccw(tri)
    N, bnd = [], []
    for i in range(3):
        a, b = tri[i], tri[(i + 1) % 3]
        e = b - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        N.append(n)
        bnd.append(np.dot(n, a) + m)
    V = []
    for i in range(3):
        j = (i + 1) % 3
        V.append(np.linalg.solve(np.array([N[i], N[j]]), [bnd[i], bnd[j]]))
    V = np.array(V)
    e1, e2 = V[1] - V[0], V[2] - V[0]
    if e1[0] * e2[1] - e1[1] * e2[0] <= 0:
        return None
    return V


def clip_convex(P, Q):
    """Intersection de deux polygones convexes (Sutherland-Hodgman), sommets en sens trigo."""
    P, Q = _ccw(P), _ccw(Q)
    out = list(P)
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        inp, out = out, []
        if not inp:
            break
        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12
        def inter(p, q):
            d1 = b - a
            d2 = q - p
            den = d1[0] * d2[1] - d1[1] * d2[0]
            t = ((a[0] - p[0]) * d1[1] - (a[1] - p[1]) * d1[0]) / (-den) if abs(den) > 1e-15 else 0.0
            return p + t * d2
        for k in range(len(inp)):
            cur, prv = inp[k], inp[k - 1]
            if inside(cur):
                if not inside(prv):
                    out.append(inter(prv, cur))
                out.append(cur)
            elif inside(prv):
                out.append(inter(prv, cur))
    return np.array(out) if len(out) >= 3 else None


def project_convex(Q, c):
    """Point de Q (convexe, sens trigo) le plus proche de c."""
    Q = _ccw(Q)
    n = len(Q)
    ins = True
    for i in range(n):
        a, b = Q[i], Q[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            ins = False
            break
    if ins:
        return c.copy()
    best, bd = None, np.inf
    for i in range(n):
        a, b = Q[i], Q[(i + 1) % n]
        t = np.clip(np.dot(c - a, b - a) / np.dot(b - a, b - a), 0, 1)
        p = a + t * (b - a)
        dd = np.linalg.norm(p - c)
        if dd < bd:
            best, bd = p, dd
    return best


# ----------------------------------------------------------------- la recette
class PlanV3:
    """Construit toute la table d'une recette V3 (boucle ouverte), et ses indicateurs a priori."""

    def __init__(self, x, geo, rest, c0, mass, kp_model, a_lift=A_LIFT, use_shift=True, use_comp=True,
                 mode="avant"):
        """mode : 'avant', 'arriere' (A < 0 et ordre des pattes inverse dans le temps) ou
        'rotation' (rotation sur place a gauche ; l'arc decrit par le pied vaut A)."""
        x = np.asarray(x, float)
        self.x = x
        self.T, self.beta, u, self.A, self.h, dH, dR, self.mstar, self.kappa = x
        self.phi, self.L = phases(self.beta, u)
        self.mode = mode
        if mode == "arriere":
            self.A = -abs(self.A)
            self.phi = (-self.phi) % 1.0
        self.w = 1.0 - self.beta                    # duree du vol (fraction de cycle)
        self.geo, self.c0, self.W, self.kp = geo, np.asarray(c0[:2], float), mass * G, kp_model
        self.a_lift = a_lift
        self.use_shift, self.use_comp = use_shift, use_comp
        # posture : ecartement radial dR (direction de la patte) et rehausse dH
        self.rest = rest.copy()
        for k in range(4):
            yaw = geo.yaw[k]
            self.rest[k, 0] += dR * np.cos(yaw)
            self.rest[k, 1] += dR * np.sin(yaw)
        self.rest[:, 2] -= dH
        self.R_foot = float(np.mean(np.linalg.norm(self.rest[:, :2], axis=1)))
        self.Gamma = self.A / self.R_foot           # rotation par pas (rad) en mode rotation
        self._plan_shift()

    # --- deplacement du pied sans deplacement du corps
    def _foot_offsets(self, u):
        """u (N,) phase du cycle -> dx (N,4), dz (N,4), swing (N,4), lam_swing (N,4)"""
        loc = (u[:, None] - self.phi[None, :]) % 1.0           # 0 = debut du vol
        sw = loc < self.w
        lam = np.clip(loc / self.w, 0, 1)
        a = self.a_lift
        sx = smoothstep5((lam - a) / (1 - 2 * a))
        dx_sw = -self.A / 2 + self.A * sx
        dz_sw = self.h * 0.5 * (1 - np.cos(2 * np.pi * lam))
        lst = np.clip((loc - self.w) / self.beta, 0, 1)
        dx_st = self.A / 2 - self.A * lst
        return np.where(sw, dx_sw, dx_st), np.where(sw, dz_sw, 0.0), sw, lam

    def _offsets(self, u):
        """Comme _foot_offsets, mais deplacement plan (N,4,2) : translation (avant/arriere) ou arc (rotation)."""
        dx, dz, sw, lam = self._foot_offsets(u)
        dxy = np.zeros(dx.shape + (2,))
        if self.mode != "rotation":
            dxy[..., 0] = dx
            return dxy, dz, sw, lam
        th = dx / self.A * self.Gamma                    # meme profil, en angle : +G/2 -> -G/2 en appui
        p = self.rest[None, :, :2]
        c, s = np.cos(th), np.sin(th)
        dxy[..., 0] = c * p[..., 0] - s * p[..., 1] - p[..., 0]
        dxy[..., 1] = s * p[..., 0] + c * p[..., 1] - p[..., 1]
        return dxy, dz, sw, lam

    # --- plan du deplacement du corps (minimal pour garantir mstar)
    def _plan_shift(self):
        """Pour chaque vol j : deplacement CONSTANT d_j du corps, le plus petit qui garde le centre de
        masse a au moins mstar a l'interieur du triangle d'appui pendant TOUT le vol (le triangle recule
        dans le repere du corps pendant le vol : on prend l'intersection des triangles retrecis du
        debut et de la fin du vol)."""
        order = np.argsort(self.phi)
        self.order = order
        self.d = np.zeros((4, 2))
        if not self.use_shift:
            return
        for j in order:
            polys = []
            for uu in (self.phi[j] + 1e-9, self.phi[j] + self.w - 1e-9):
                dxy, _, _, _ = self._offsets(np.array([uu % 1.0]))
                feet = self.rest[:, :2] + dxy[0]
                polys.append(inset_triangle(np.delete(feet, j, axis=0), self.mstar))
            Q = None if (polys[0] is None or polys[1] is None) else clip_convex(polys[0], polys[1])
            if Q is None or len(Q) < 3:
                # marge impossible a tenir pendant tout le vol : centre du triangle de mi-vol
                dxy, _, _, _ = self._offsets(np.array([(self.phi[j] + self.w / 2) % 1.0]))
                feet = self.rest[:, :2] + dxy[0]
                tri = np.delete(feet, j, axis=0)
                la = np.array([np.linalg.norm(tri[(i + 1) % 3] - tri[(i + 2) % 3]) for i in range(3)])
                p = (la[:, None] * tri).sum(0) / la.sum()
            else:
                p = project_convex(Q, self.c0)
            self.d[j] = p - self.c0

    def body_shift(self, u):
        """b(u) (N,2) : constant pendant chaque vol, transition a jerk minimal (C2) pendant les phases a
        4 appuis -> acceleration nulle aux instants de decollage et d'atterrissage."""
        b = np.zeros((len(u), 2))
        if not self.use_shift:
            return b
        order = self.order
        for idx, j in enumerate(order):
            nxt = order[(idx + 1) % 4]
            loc = (u - self.phi[j]) % 1.0
            in_sw = loc < self.w
            b[in_sw] = self.d[j]
            gap = (self.phi[nxt] - (self.phi[j] + self.w)) % 1.0
            in_gap = (~in_sw) & (loc < self.w + gap)
            if gap > 1e-9:
                sg = smoothstep5((loc[in_gap] - self.w) / gap)
                b[in_gap] = (1 - sg[:, None]) * self.d[j] + sg[:, None] * self.d[nxt]
        return b

    def load_weights(self, u):
        """Facteur de charge de chaque patte : 0 en vol, rampe dans les phases a 4 appuis."""
        wts = np.ones((len(u), 4))
        for k in range(4):
            loc = (u - self.phi[k]) % 1.0                  # 0 = decollage
            # temps avant le decollage et apres l'atterrissage
            before = (1.0 - loc)                            # fraction de cycle avant le prochain vol
            after = loc - self.w                            # depuis l'atterrissage
            gp = self._gaps_around(k)
            r_b = smoothstep5(before / max(LOAD_RAMP * gp[0], 1e-6))
            r_a = smoothstep5(after / max(LOAD_RAMP * gp[1], 1e-6))
            w = np.minimum(r_b, r_a)
            wts[:, k] = np.where(loc < self.w, 0.0, w)
        return np.maximum(wts, 1e-4)

    def _gaps_around(self, k):
        order = list(self.order)
        i = order.index(k)
        prv, nxt = order[i - 1], order[(i + 1) % 4]
        g_before = (self.phi[k] - (self.phi[prv] + self.w)) % 1.0
        g_after = (self.phi[nxt] - (self.phi[k] + self.w)) % 1.0
        return g_before, g_after

    def forces(self, feet_xy, wts):
        """Repartition statique ponderee de norme minimale des efforts verticaux (N,4)."""
        N = len(feet_xy)
        Gm = np.ones((N, 3, 4))
        Gm[:, 1, :] = feet_xy[:, :, 0] - self.c0[0]
        Gm[:, 2, :] = feet_xy[:, :, 1] - self.c0[1]
        D = wts[:, None, :]                                 # (N,1,4)
        GD = Gm * D
        M = GD @ np.transpose(Gm, (0, 2, 1))                # (N,3,3)
        rhs = np.zeros((N, 3))
        rhs[:, 0] = self.W
        lam = np.linalg.solve(M, rhs[..., None])[..., 0]    # (N,3)
        F = (GD.transpose(0, 2, 1) @ lam[..., None])[..., 0]
        return np.clip(F, 0.0, None)

    def compliance_z(self, sim, feet):
        """Souplesse verticale de chaque patte au pied (m/N), d'apres la jacobienne et kp du modele."""
        q, _ = sim.joint_targets(feet)
        c = np.zeros(feet.shape[:-1])
        for k in range(4):
            _, J = sim.geo.chain[k].jac(q[..., k, :])          # jacobienne numerique de la chaine reelle
            c[..., k] = np.sum(J[..., 2, :] ** 2, axis=-1) / self.kp   # dz/dq au carre / kp
        return c

    def build(self, t, sim):
        """t (N,) -> pieds (N,4,3) dans le repere du corps, masque de vol (N,4), et sous-produits."""
        u = (np.asarray(t, float) / self.T) % 1.0
        dxy, dz, sw, lam = self._offsets(u)
        b = self.body_shift(u)
        feet = np.repeat(self.rest[None], len(u), axis=0)
        feet[:, :, 0] += dxy[..., 0] - b[:, None, 0]
        feet[:, :, 1] += dxy[..., 1] - b[:, None, 1]
        feet[:, :, 2] += dz
        wts = self.load_weights(u)
        F = self.forces(feet[:, :, :2], wts)
        c = self.compliance_z(sim, feet)
        if self.use_comp:
            feet[:, :, 2] -= self.kappa * c * F
        return feet, sw, dict(b=b, F=F, c=c, wts=wts, u=u)

    def traj(self, sim):
        def f(t):
            return self.build(t, sim)[0]
        return f

    def swing_mask(self, t):
        u = (np.asarray(t, float) / self.T) % 1.0
        return (((u[:, None] - self.phi[None, :]) % 1.0) < self.w)

    # --- indicateurs a priori (sans simulation)
    def a_priori(self, sim, n=400, zc=None):
        t = np.linspace(0, self.T, n, endpoint=False)
        feet, sw, aux = self.build(t, sim)
        dt = self.T / n
        b = aux["b"]
        bdd = (np.roll(b, -1, 0) - 2 * b + np.roll(b, 1, 0)) / dt ** 2       # acceleration du corps
        zc = zc if zc is not None else -np.mean(self.rest[:, 2])
        stat, zmp = [], []
        for i in range(n):
            P = feet[i, ~sw[i], :2]
            stat.append(support_margin(P, self.c0))
            zmp.append(support_margin(P, self.c0 - zc / G * bdd[i]))
        q, unreach = sim.joint_targets(feet)
        qd = np.abs(np.diff(np.concatenate([q, q[:1]]), axis=0)) / dt
        return dict(marge_stat=float(np.min(stat)), marge_zmp=float(np.min(zmp)),
                    acc_max=float(np.max(np.linalg.norm(bdd, axis=1))), qd_max=float(qd.max()),
                    qd_max_joint=qd.max(axis=(0, 1)), unreach=int(unreach),
                    shift_amp=float(np.max(np.linalg.norm(b, axis=1))),
                    F_max=float(aux["F"].max()), v_ideal=self.A / (self.beta * self.T),
                    t=t, stat=np.array(stat), zmp=np.array(zmp), b=b, F=aux["F"])

    def duration(self, min_time=12.0, min_cycles=2):
        k = max(min_cycles, int(np.ceil(min_time / self.T - 1e-9)))
        return k * self.T
