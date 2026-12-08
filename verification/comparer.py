"""Compare deux dossiers de resultats : .pkl (contenu exact), .json/.tex (octets), et le texte affiche sans les durees."""
import sys, pickle, re, filecmp
from pathlib import Path
import numpy as np
a, b = Path(sys.argv[1]), Path(sys.argv[2])
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(eq(u, v) for u, v in zip(x, y))
    if isinstance(x, np.ndarray): return np.array_equal(x, y)
    return x == y or (x != x and y != y)
ok = True
for f in sorted((a / "results").iterdir()):
    g = b / "results" / f.name
    same = eq(pickle.load(open(f, "rb")), pickle.load(open(g, "rb"))) if f.suffix == ".pkl" else filecmp.cmp(f, g, shallow=False)
    print(("IDENTIQUE " if same else "DIFFERENT ") + f.name); ok &= same
for f in sorted((a / "doc_v3").iterdir()):
    same = filecmp.cmp(f, b / "doc_v3" / f.name, shallow=False); print(("IDENTIQUE " if same else "DIFFERENT ") + "doc_v3/" + f.name); ok &= same
def lignes(p):   # chiffres seulement : on retire durees, chemins et noms de commande
    out = []
    for l in open(p, encoding="utf-8", errors="replace"):
        if l.startswith(("G1 ", "  s ")) or re.match(r"^(GA_|CMA|Marche|F3)", l) or "A12" in l or "{'p'" in l:
            out.append(re.sub(r" t=\d+s", "", l.rstrip()))
    return out
la, lb = lignes(a / "log.txt"), lignes(b / "log.txt")
print(f"lignes de chiffres affichees : {len(la)} / {len(lb)} ->", "IDENTIQUES" if la == lb else "DIFFERENTES"); ok &= la == lb
print("BILAN :", "TOUT IDENTIQUE" if ok else "DIFFERENCES")
