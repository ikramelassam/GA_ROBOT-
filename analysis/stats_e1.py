"""
Statistiques de la campagne E1 (10 graines) pour le tome 1.
[famille : analysis (statistiques, figures, visualisation)]
Lit results/valid_E1.json (revalidation + 30 environnements de test) et les historiques E1_*.pkl.
Ecrit results/stats_E1.json et doc_v1/tab_E1_10.tex.
Tests : Mann-Whitney unilateral (scipy), effet A12 de Vargha-Delaney, intervalle de Wilson pour les chutes.
"""
import glob, json, pickle, re
import numpy as np
from scipy.stats import mannwhitneyu
from robot.robot_config import FIGS, RESULTS, ROOT

METH = ["GA_encadrants", "GA_ameliore", "CMA_ES", "Aleatoire"]
LAB = {"GA_encadrants": "GA des encadrants", "GA_ameliore": "GA amélioré", "CMA_ES": "CMA-ES",
       "Aleatoire": "Recherche aléatoire"}


def a12(x, y):
    """Probabilite qu'une valeur de x soit superieure a une valeur de y (egalites comptees 1/2)."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def fr(x, d=1):
    s = f"{x:.{d}f}".replace(".", "{,}")
    return s.replace("-", "$-$") if x < 0 else s


def main():
    import os; os.makedirs(ROOT / "doc_v1", exist_ok=True); os.makedirs(RESULTS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    V = json.load(open(RESULTS / "valid_E1.json"))
    hist = {}
    for f in glob.glob(str(RESULTS / "E1_*_s*.pkl")):
        m = re.match(r"E1_(.+)_s(\d+)\.pkl", os.path.basename(f))
        hist.setdefault(m.group(1), {})[int(m.group(2))] = pickle.load(open(f, "rb"))
    out = {}
    for meth in METH:
        rs = V[meth]
        v = np.array([r["v"] for r in rs])
        F = np.array([r["F"] for r in rs])
        out[meth] = dict(n=len(rs), v=v.tolist(), F=F.tolist(),
                         v_med=float(np.median(v)), v_q1=float(np.percentile(v, 25)), v_q3=float(np.percentile(v, 75)),
                         F_med=float(np.median(F)),
                         slip_med=float(np.median([r["slip"] for r in rs])),
                         clear_med=float(np.median([r["clear"] for r in rs])),
                         clear_all=[r["clear"] for r in rs],
                         marge_med=float(np.median([r["marge"] for r in rs])),
                         rob_v_med=float(np.median([r["rob_v_med"] for r in rs])),
                         rob_v_p10=float(np.median([r["rob_v_p10"] for r in rs])),
                         falls=float(np.sum([r["rob_fall"] * 30 for r in rs])),
                         sat_med=float(np.median([r["sat"] for r in rs])),
                         T_med=float(np.median([r["x"][8] for r in rs])),
                         A_med=float(np.median([r["x"][11] * 1000 for r in rs])),
                         T_at_min=int(np.sum([abs(r["x"][8] - 2.0) < 0.02 for r in rs])),
                         A_at_max=int(np.sum([r["x"][11] > 0.0795 for r in rs])),
                         div_end=float(np.median([h[-1]["div"] for h in hist[meth].values()])),
                         div_start=float(np.median([h[0]["div"] for h in hist[meth].values()])))
        k = int(round(out[meth]["falls"]))
        out[meth]["falls_ci"] = wilson(k, 30 * len(rs))
    tests = {}
    pairs = [("Aleatoire", "GA_encadrants"), ("GA_ameliore", "GA_encadrants"), ("GA_ameliore", "CMA_ES"),
             ("CMA_ES", "Aleatoire"), ("GA_ameliore", "Aleatoire"), ("CMA_ES", "GA_encadrants")]
    for a, b in pairs:
        x, y = out[a]["v"], out[b]["v"]
        p = mannwhitneyu(x, y, alternative="greater").pvalue
        tests[f"{a}>{b}"] = dict(p=float(p), A12=float(a12(x, y)))
    base = V.get("Marche_0", [None])[0]
    res = dict(methods=out, tests=tests, marche0=base)
    json.dump(res, open(RESULTS / "stats_E1.json", "w"), indent=1)
    # tableau
    rows = []
    if base:
        rows.append(f"Marche 0 (départ) & 1 & {fr(base['F'], 2)} & {fr(base['v'])} & — & {fr(base['slip'], 2)} & "
                    f"{fr(base['clear'])} & {fr(base['marge'], 0)} & 0 & {fr(base['rob_v_med'])} & {fr(base['rob_v_p10'])}\\\\")
    for meth in METH:
        o = out[meth]
        rows.append(f"{LAB[meth]} & {o['n']} & {fr(o['F_med'], 2)} & {fr(o['v_med'])} & [{fr(o['v_q1'])}–{fr(o['v_q3'])}] & "
                    f"{fr(o['slip_med'], 2)} & {fr(o['clear_med'])} & {fr(o['marge_med'], 0)} & {int(o['falls'])}/{30 * o['n']} & "
                    f"{fr(o['rob_v_med'])} & {fr(o['rob_v_p10'])}\\\\")
    tab = ["\\begin{center}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
           "\\begin{tabular}{@{}lcccccccccc@{}}", "\\toprule",
           " & & \\multicolumn{6}{c}{\\textbf{Nominal, pas de 2 ms}} & \\multicolumn{3}{c}{\\textbf{30 mondes de test}}\\\\",
           "\\cmidrule(lr){3-8}\\cmidrule(l){9-11}",
           "\\textbf{Méthode} & \\textbf{n} & \\textbf{$F$} & \\textbf{$v$} & \\textbf{[Q1–Q3]} & \\textbf{Gliss.} & "
           "\\textbf{Lever} & \\textbf{Marge} & \\textbf{Chutes} & \\textbf{$v$ méd.} & \\textbf{$v$ 10\\,\\%}\\\\",
           " & & & mm/s & mm/s & m & mm & mm & & mm/s & mm/s\\\\", "\\midrule"] + rows + [
           "\\bottomrule", "\\end{tabular}",
           "\\captionof{table}{Campagne E1 — recette V1, servos $k_p=15$, environnement nominal, 40 générations. Médianes sur "
           "10 graines (la meilleure recette de chaque graine), [premier–troisième quartile] pour la vitesse. "
           "« Gliss. » : glissement brut cumulé des pieds pendant l'évaluation ; « Lever » : lever réel moyen des pieds "
           "commandés en l'air ; « Marge » : marge statique minimale commandée. Chutes : total sur 10 recettes × 30 mondes.}",
           "\\label{tab:E1-10}", "\\end{center}"]
    open(ROOT / "doc_v1/tab_E1_10.tex", "w").write("\n".join(tab))
    for k, v in out.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk not in ("v", "F", "clear_all")})
    for k, v in tests.items():
        print(k, v)


if __name__ == "__main__":
    main()
