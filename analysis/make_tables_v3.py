"""Tableaux LaTeX du document 2, generes depuis les resultats (aucune recopie a la main).
[famille : analysis (statistiques, figures, visualisation)]"""
import json, os
import numpy as np
from gait import gait_v3
from robot.robot_config import RESULTS, ROOT

LAB = {"GA_encadrants": "GA des encadrants", "GA_ameliore": "GA amélioré", "CMA_ES": "CMA-ES",
       "GA_ameliore_robuste": "GA amélioré", "CMA_ES_robuste": "CMA-ES", "GA_ameliore_robuste_b": "GA amélioré"}


def fr(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if abs(x) < 0.5 * 10 ** (-d):
        x = 0.0
    s = f"{x:.{d}f}".replace(".", "{,}")
    return s.replace("-", "$-$") if x < 0 else s


def valid_table(block, caption, label):
    p = RESULTS / f"valid3_{block}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    rows = []
    for meth, rs in d.items():
        for i, r in enumerate(rs):
            n = r["nom"]
            rows.append(f"{LAB.get(meth, meth)} & {i} & {fr(n['v'])} & {fr(r['v_ideal'])} & {fr(n['clear_min'])} & "
                        f"{fr(n['slip'], 2)} & {fr(n['sat'], 2)} & {fr(r['marge_stat'])} & {fr(r['acc_max'], 2)} & "
                        f"{fr(r['qd_max'], 1)} & {fr(100 * r['rob_feas'], 0)} & {fr(r['rob_v_med'])} & {fr(r['rob_clear_med'])} & "
                        f"{fr(r['rob_slip_med'], 2)}\\\\")
    s = ["\\begin{table}[h]", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{2.6pt}",
         "\\begin{tabular}{@{}lccccccccccccc@{}}", "\\toprule",
         " & & \\multicolumn{8}{c}{\\textbf{Nominal (pas de 2 ms) et a priori}} & \\multicolumn{4}{c}{\\textbf{30 env. de test}}\\\\",
         "\\cmidrule(lr){3-10}\\cmidrule(l){11-14}",
         "\\textbf{Méthode} & \\textbf{g.} & \\textbf{$v$} & \\textbf{$v_{\\text{id}}$} & \\textbf{Lever} & \\textbf{Gliss.} & "
         "\\textbf{Sat.} & \\textbf{Marge} & \\textbf{Acc.} & \\textbf{$\\dot q_{\\max}$} & \\textbf{Faisable} & \\textbf{$v$} & "
         "\\textbf{Lever} & \\textbf{Gliss.}\\\\",
         " & & mm/s & mm/s & mm & m/m & & mm & m/s² & rad/s & \\% & mm/s & mm & m/m\\\\", "\\midrule"]
    s += rows
    s += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    return "\n".join(s)


def recipes_table():
    cols = [("Marche 0", gait_v3.BASE)]
    for b, lab in (("F1", "F1"), ("F2", "F2"), ("F3", "F3 (recom.)")):
        p = RESULTS / f"valid3_{b}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            cands = [r for rs in d.values() for r in rs]
            best = sorted(cands, key=lambda r: (r["rob_feas"], r["rob_v_med"]), reverse=True)[0]
            cols.append((lab, np.array(best["x"])))
    mm = {3, 4, 5, 6, 7}
    out = ["\\begin{table}[h]\\centering\\small\\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}\\toprule",
           "Gène & Unité & " + " & ".join(c[0] for c in cols) + "\\\\\\midrule"]
    sym = ["$T$", "$\\beta$", "$u_L$", "$A$", "$h$", "$\\Delta H$", "$\\Delta R$", "$m^\\star$", "$\\kappa$"]
    unit = ["s", "", "", "mm", "mm", "mm", "mm", "mm", ""]
    for j in range(9):
        vals = [c[1][j] * (1000 if j in mm else 1) for c in cols]
        out.append(f"{sym[j]} & {unit[j]} & " + " & ".join(fr(v, 1 if j in mm else 2) for v in vals) + "\\\\")
    # traduction dans la recette des encadrants
    out.append("\\midrule\\multicolumn{" + str(2 + len(cols)) + "}{@{}l}{\\emph{Traduction dans la recette des encadrants}}\\\\")
    for nm, f in (("$\\tau_s$", lambda x: (1 - x[1]) * x[0]), ("$\\tau_p$", lambda x: x[1] * x[0]),
                  ("$s_4$ (ArG)", lambda x: 0.0), ("$s_1$ (AvG)", lambda x: gait_v3.lag_from_u(x[1], x[2]) * x[0]),
                  ("$s_3$ (ArD)", lambda x: 0.5 * x[0]), ("$s_2$ (AvD)", lambda x: (0.5 + gait_v3.lag_from_u(x[1], x[2])) * x[0])):
        out.append(f"{nm} & s & " + " & ".join(fr(f(c[1]), 2) for c in cols) + "\\\\")
    out.append("\\bottomrule\\end{tabular}\\caption{Recettes V3 : marche 0 et meilleure recette de chaque campagne "
               "(classées par faisabilité puis vitesse sur les 30 environnements de test), et leur traduction en "
               "instants de la recette des encadrants ($p_i = s_i + \\tau_s$).}\\label{tab:recettesV3}\\end{table}")
    return "\n".join(out)


def compare_table():
    p = RESULTS / "compare_doc2.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    rows = []
    for name, r in d.items():
        n, rb = r["nom"], r["rob"]
        rows.append(f"{name} & {fr(n['v'])} & {fr(n['clear_min'])} & {fr(n['slip'], 2)} & {fr(n['sat'], 2)} & "
                    f"{fr(100 * rb['feas'], 0)} & {fr(rb['v_med'])} & {fr(rb['v_p10'])} & {fr(rb['clear_med'])} & {fr(rb['slip_med'], 2)}\\\\")
    s = ["\\begin{table}[h]", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}lccccccccc@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{\\textbf{Nominal}} & \\multicolumn{5}{c}{\\textbf{30 environnements de test}}\\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-10}",
         "\\textbf{Recette} & \\textbf{$v$} & \\textbf{Lever} & \\textbf{Gliss.} & \\textbf{Sat.} & \\textbf{Faisable} & "
         "\\textbf{$v$ méd.} & \\textbf{$v$ 10\\,\\%} & \\textbf{Lever} & \\textbf{Gliss.}\\\\",
         " & mm/s & mm & m/m & & \\% & mm/s & mm/s & mm & m/m\\\\", "\\midrule"]
    s += rows
    s += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Toutes les recettes sous les mêmes mesures (glissement net, lever réel minimal) et les mêmes "
          "30 environnements de test. « Faisable » : sans chute, lever $\\ge\\SI{12}{mm}$, glissement $\\le\\SI{0,5}{m/m}$, "
          "saturation $\\le\\SI{90}{\\%}$.}", "\\label{tab:compare}", "\\end{table}"]
    return "\n".join(s)


if __name__ == "__main__":
    for b, cap, lab in (("F1", "Campagne F1 (environnement nominal) : meilleure recette de chaque graine.", "tab:F1"),
                        ("F2", "Campagne F2 (fitness robuste).", "tab:F2"),
                        ("F3", "Campagne F3 (robuste, $m^\\star\\ge\\SI{10}{mm}$, $A\\le\\SI{120}{mm}$).", "tab:F3")):
        t = valid_table(b, cap, lab)
        if t:
            open(ROOT / f"doc2/tab3_{b}.tex", "w").write(t)
            print("ecrit", b)
    open(ROOT / "doc2/tab3_recettes.tex", "w").write(recipes_table())
    t = compare_table()
    if t:
        open(ROOT / "doc2/tab3_compare.tex", "w").write(t)
        print("ecrit compare")
