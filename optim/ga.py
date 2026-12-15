"""
[famille : optim (algorithmes)]
Algorithmes d'optimisation compares :
  - ga_encadrants : GA tel que decrit dans les slides (24 / 2 elites / tournoi 3 /
                    melange pondere p~U(0,1) / mutation gaussienne 30 %), genes bruts.
  - ga_ameliore   : meme squelette, genes normalises, BLX-alpha, phases circulaires,
                    reparation des contraintes, re-evaluation des elites, pas de mutation decroissant,
                    immigrants si perte de diversite.
  - cmaes         : CMA-ES (pycma), meme budget.
  - aleatoire     : recherche aleatoire, meme budget.
Tous travaillent sur f(x_brut, envs) a MAXIMISER.
"""
import numpy as np
from gait import gait


# ---------------------------------------------------------------- codages
class Encoding:
    """Passage genotype normalise [0,1]^n <-> recette brute."""

    def __init__(self, kind):
        self.kind = kind
        if kind == "v1":
            self.low, self.high = gait.V1_LOW.copy(), gait.V1_HIGH.copy()
            self.circular = np.array([1] * 8 + [0] * 5, bool)
            self.names = gait.V1_NAMES
        elif kind == "v2":
            self.low, self.high = gait.V2_LOW.copy(), gait.V2_HIGH.copy()
            self.circular = gait.V2_CIRCULAR.copy()
            self.names = gait.V2_NAMES
        elif kind == "v3":
            from gait import gait_v3
            self.low, self.high = gait_v3.LOW.copy(), gait_v3.HIGH.copy()
            self.circular = np.zeros(len(self.low), bool)
            self.names = gait_v3.NAMES
        else:  # v21 : V2 + balancement longitudinal (Ax, psix)
            self.low, self.high = np.r_[gait.V2_LOW, 0.0, 0.0], np.r_[gait.V2_HIGH, 0.040, 1.0]
            self.circular = np.r_[gait.V2_CIRCULAR, False, True]
            self.names = gait.V2_NAMES + ["Ax", "psix"]
        self.n = len(self.low)

    def decode(self, z):
        z = np.asarray(z, float).copy()
        z[self.circular] %= 1.0
        z[~self.circular] = np.clip(z[~self.circular], 0, 1)
        if self.kind == "v1":
            x = np.empty(self.n)
            x[8:] = self.low[8:] + z[8:] * (self.high[8:] - self.low[8:])
            x[:8] = z[:8] * x[8]                        # instants = fraction de T
            return repair_v1(x)
        return self.low + z * (self.high - self.low)

    def encode(self, x):
        x = np.asarray(x, float)
        if self.kind == "v1":
            z = np.empty(self.n)
            z[8:] = (x[8:] - self.low[8:]) / (self.high[8:] - self.low[8:])
            z[:8] = (x[:8] % x[8]) / x[8]
            return z
        return (x - self.low) / (self.high - self.low)


def repair_v1(x):
    """Reparation : tau_s + tau_p <= 0,9 T puis, pour chaque patte, poussee placee
    au milieu du temps libre si elle chevauche le vol."""
    x = np.asarray(x, float).copy()
    T = x[8]
    if x[9] + x[10] > 0.9 * T:
        k = 0.9 * T / (x[9] + x[10])
        x[9] *= k
        x[10] *= k
    ts, tp = x[9], x[10]
    for i in range(4):
        s, p = x[2 * i] % T, x[2 * i + 1] % T
        if (p - s) % T < ts or (s - p) % T < tp:
            x[2 * i + 1] = (s + ts + (T - ts - tp) / 2) % T
        x[2 * i] = s
    return x


# ---------------------------------------------------------------- outils
def tournament(fit, k, rng):
    idx = rng.choice(len(fit), size=k, replace=False)
    return idx[np.argmax(fit[idx])]


def diversity(Z, circular):
    """Ecart-type moyen des genes normalises (phases : dispersion circulaire)."""
    d = []
    for j in range(Z.shape[1]):
        if circular[j]:
            a = 2 * np.pi * Z[:, j]
            R = np.hypot(np.mean(np.cos(a)), np.mean(np.sin(a)))
            d.append(np.sqrt(max(0.0, -2 * np.log(max(R, 1e-12)))) / (2 * np.pi))
        else:
            d.append(np.std(Z[:, j]))
    return float(np.mean(d))


def _evaluate_batch(f, X, envs, pool):
    if pool is None:
        return np.array([f(x, envs) for x in X])
    return np.array(pool.starmap(f, [(x, envs) for x in X]))


# ---------------------------------------------------------------- GA des encadrants
def ga_encadrants(f, x0, low, high, gens=40, pop=24, n_elite=2, k_tour=3, p_mut=0.3,
                  sigma_frac=0.10, init_noise_frac=0.10, seed=0, env_sampler=None, pool=None,
                  period_index=None):
    """Genes bruts (secondes, metres). 'Appliquer les contraintes' = ecretage aux bornes."""
    rng = np.random.default_rng(seed)
    span = high - low
    sigma = sigma_frac * span
    X = np.clip(x0 + rng.normal(0, init_noise_frac * span, (pop, len(x0))), low, high)
    X[0] = x0
    hist = []
    nevals = 0
    for g in range(gens):
        envs = env_sampler(rng) if env_sampler else None
        if g == 0:
            fit = _evaluate_batch(f, X, envs, pool)
            nevals += pop
        order = np.argsort(-fit)
        X, fit = X[order], fit[order]
        Z = (X - low) / span
        hist.append(dict(gen=g, best=fit[0], mean=float(np.mean(fit[fit > -50])) if np.any(fit > -50) else -100.0,
                         falls=int(np.sum(fit <= -50)), div=diversity(Z, np.zeros(len(x0), bool)),
                         best_x=X[0].copy(), nevals=nevals))
        if g == gens - 1:
            break
        children = []
        for _ in range(pop - n_elite):
            a = X[tournament(fit, k_tour, rng)]
            b = X[tournament(fit, k_tour, rng)]
            p = rng.random()
            c = p * a + (1 - p) * b                       # melange pondere (slide 10)
            m = rng.random(len(c)) < p_mut                # mutation 30 %
            c[m] += rng.normal(0, sigma[m])
            children.append(np.clip(c, low, high))        # contraintes = bornes
        children = np.array(children)
        fc = _evaluate_batch(f, children, envs, pool)     # elites NON re-evaluees
        nevals += len(children)
        X = np.vstack([X[:n_elite], children])
        fit = np.concatenate([fit[:n_elite], fc])
    return hist


# ---------------------------------------------------------------- GA ameliore
def ga_ameliore(f, enc, z0, gens=40, pop=24, n_elite=2, k_tour=3, p_mut=0.3,
                sigma0=0.10, sigma_end=0.02, blx_alpha=0.5, init_noise=0.10, seed=0,
                env_sampler=None, pool=None, reeval_elites=True, div_min=0.02, n_immigrants=2):
    rng = np.random.default_rng(seed)
    n = enc.n
    Z = z0 + rng.normal(0, init_noise, (pop, n))
    Z[0] = z0
    Z = _wrap(Z, enc.circular)
    hist = []
    nevals = 0
    elite_sum = None
    for g in range(gens):
        envs = env_sampler(rng) if env_sampler else None
        if g == 0:
            fit = _evaluate_batch(f, [enc.decode(z) for z in Z], envs, pool)
            nevals += pop
            nrep = np.ones(pop)
        order = np.argsort(-fit)
        Z, fit, nrep = Z[order], fit[order], nrep[order]
        div = diversity(Z, enc.circular)
        hist.append(dict(gen=g, best=fit[0], mean=float(np.mean(fit[fit > -50])) if np.any(fit > -50) else -100.0,
                         falls=int(np.sum(fit <= -50)), div=div, best_x=enc.decode(Z[0]), nevals=nevals,
                         best_nrep=int(nrep[0])))
        if g == gens - 1:
            break
        sigma = sigma0 + (sigma_end - sigma0) * g / max(1, gens - 2)
        children = []
        n_child = pop - n_elite - (n_immigrants if div < div_min else 0)
        for _ in range(n_child):
            a = Z[tournament(fit, k_tour, rng)]
            b = Z[tournament(fit, k_tour, rng)]
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            d = hi - lo
            c = rng.uniform(lo - blx_alpha * d, hi + blx_alpha * d)   # BLX-alpha par gene
            # phases : croisement sur le cercle (on ramene b pres de a avant de melanger)
            if enc.circular.any():
                bb = a + ((b - a + 0.5) % 1.0 - 0.5)
                lo2, hi2 = np.minimum(a, bb), np.maximum(a, bb)
                d2 = hi2 - lo2
                c[enc.circular] = rng.uniform(lo2 - blx_alpha * d2, hi2 + blx_alpha * d2)[enc.circular]
            m = rng.random(n) < p_mut
            c[m] += rng.normal(0, sigma, m.sum())
            children.append(c)
        while len(children) < pop - n_elite:                  # immigrants aleatoires
            children.append(rng.random(n))
        children = _wrap(np.array(children), enc.circular)
        fc = _evaluate_batch(f, [enc.decode(z) for z in children], envs, pool)
        nevals += len(children)
        if reeval_elites and env_sampler is not None:
            fe = _evaluate_batch(f, [enc.decode(z) for z in Z[:n_elite]], envs, pool)
            nevals += n_elite
            fit[:n_elite] = (fit[:n_elite] * nrep[:n_elite] + fe) / (nrep[:n_elite] + 1)
            nrep[:n_elite] += 1
        Z = np.vstack([Z[:n_elite], children])
        fit = np.concatenate([fit[:n_elite], fc])
        nrep = np.concatenate([nrep[:n_elite], np.ones(len(children))])
    return hist


def _wrap(Z, circ):
    Z = Z.copy()
    Z[:, circ] %= 1.0
    Z[:, ~circ] = np.clip(Z[:, ~circ], 0, 1)
    return Z


# ---------------------------------------------------------------- CMA-ES
def cmaes(f, enc, z0, gens=40, pop=24, sigma0=0.2, seed=0, env_sampler=None, pool=None, final="best"):
    """final="best" : recette retenue = meilleure note jamais vue (comportement historique).
    final="mean" : recette retenue = centre de la loi de recherche (es.mean), conseille par Hansen
    quand la note est bruitee. Le centre n'est pas evalue : budget inchange."""
    if final not in ("best", "mean"):
        raise ValueError(f"final doit valoir 'best' ou 'mean', pas {final!r}")
    import cma
    rng = np.random.default_rng(seed)
    es = cma.CMAEvolutionStrategy(list(z0), sigma0, {"popsize": pop, "seed": seed + 1,
                                                    "verbose": -9, "bounds": [None, None]})
    hist = []
    nevals = 0
    best_f, best_x = -np.inf, None
    for g in range(gens):
        envs = env_sampler(rng) if env_sampler else None
        Zs = es.ask()
        Zw = _wrap(np.array(Zs), enc.circular)
        fit = _evaluate_batch(f, [enc.decode(z) for z in Zw], envs, pool)
        nevals += pop
        es.tell(Zs, list(-fit + 0.0 * 0))
        i = int(np.argmax(fit))
        if fit[i] > best_f:
            best_f, best_x = fit[i], enc.decode(Zw[i])
        mean_x = enc.decode(_wrap(np.asarray(es.mean)[None, :], enc.circular)[0])
        extra = {"best_seen_x": best_x} if final == "mean" else {}
        hist.append(dict(gen=g, best=best_f, mean=float(np.mean(fit[fit > -50])) if np.any(fit > -50) else -100.0,
                         falls=int(np.sum(fit <= -50)), div=diversity(Zw, enc.circular),
                         best_x=mean_x if final == "mean" else best_x, mean_x=mean_x,
                         nevals=nevals, sigma=es.sigma, **extra))
    return hist


# ---------------------------------------------------------------- recherche aleatoire
def random_search(f, enc, gens=40, pop=24, seed=0, env_sampler=None, pool=None):
    rng = np.random.default_rng(seed)
    hist = []
    best_f, best_x = -np.inf, None
    nevals = 0
    for g in range(gens):
        envs = env_sampler(rng) if env_sampler else None
        Z = rng.random((pop, enc.n))
        fit = _evaluate_batch(f, [enc.decode(z) for z in Z], envs, pool)
        nevals += pop
        i = int(np.argmax(fit))
        if fit[i] > best_f:
            best_f, best_x = fit[i], enc.decode(Z[i])
        hist.append(dict(gen=g, best=best_f, mean=float(np.mean(fit[fit > -50])) if np.any(fit > -50) else -100.0,
                         falls=int(np.sum(fit <= -50)), div=diversity(Z, enc.circular),
                         best_x=best_x, nevals=nevals))
    return hist
