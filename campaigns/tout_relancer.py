"""Relancer le calcul et retrouver les resultats du tome 3 (campagne G1 : marche avant) -- famille « campaigns ».

    python -m campaigns.tout_relancer rapide    2 graines x 6 generations, dans un dossier a part (essai_rapide/).
                                                Verifie que tout tourne ; les chiffres different de ceux du tome (moins de calcul).
                                                ~40 min mesurees sur le vrai robot (Pool(2)), bien plus que les ~3 min du robot provisoire.
    python -m campaigns.tout_relancer complet   protocole du tome : 10 graines x 40 generations x 3 methodes, puis validation
                                                (20 mondes) et test (50 mondes), statistiques, marche 0.
                                                Plusieurs heures sur 2 coeurs (plus vite avec plus de coeurs : modifier Pool(2) dans
                                                campaigns/run_v3g.py et campaigns/validate_g1.py).
                                                Tes anciens results/ sont d'abord copies dans results_originaux/.
Chaque etape affiche sa duree. A la fin : python -m analysis.voir_resultats (tableau) puis la fenetre 3D d'une recette.
"""
import os, sys, shutil, subprocess, time
from robot.robot_config import ROOT

ICI = str(ROOT)      # racine du projet


def etape(titre, cmd, cwd):
    """Lance 'python -m <module> <arguments>' depuis le dossier cwd (qui doit etre une racine de projet)."""
    print(f"\n=== {titre} ===\n$ python -m {' '.join(cmd)}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-m"] + cmd, cwd=cwd)
    print(f"--- {titre} : {'OK' if r.returncode == 0 else 'ERREUR'} en {time.time() - t:.0f} s", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)


def rapide():
    dest = os.path.join(ICI, "essai_rapide")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    # copie du projet (code + spider/) ; les sorties et les dossiers lourds ne sont pas copies
    shutil.copytree(ICI, dest, ignore=shutil.ignore_patterns("results", "figs", "films", "essai_rapide", "results_originaux",
                                                            "__pycache__", "*.zip", "*.gif", ".git", "verification"))
    os.makedirs(os.path.join(dest, "results")); os.makedirs(os.path.join(dest, "figs"))
    for f in os.listdir(os.path.join(ICI, "results")):      # la recette F3 de reference sert a la validation
        if f.startswith("valid3_F"):
            shutil.copy(os.path.join(ICI, "results", f), os.path.join(dest, "results", f))
    # le code COPIE est execute (cwd = dest) : ses chemins (ROOT) pointent donc vers essai_rapide/
    etape("1/3 optimisation (2 graines x 6 generations x 3 methodes)", ["campaigns.run_v3g", "G1", "0,1", "6"], dest)
    etape("2/3 validation (20 mondes) et test (50 mondes)", ["campaigns.validate_g1", "g1"], dest)
    etape("3/3 statistiques", ["analysis.stats_g1"], dest)
    print(f"\nTermine. Resultats dans {dest}/results/ . Tableau : cd essai_rapide && python -m analysis.voir_resultats")


def complet():
    res, old = os.path.join(ICI, "results"), os.path.join(ICI, "results_originaux")
    if os.path.exists(res) and not os.path.exists(old):
        shutil.copytree(res, old)
        print("Copie de securite : results_originaux/")
    for f in os.listdir(res):          # on repart de zero pour la campagne G1 (les valid3_F* sont gardes)
        if f.startswith("G1_") or f in ("g1_valid.json", "stats_G1.json"):
            os.remove(os.path.join(res, f))
    etape("1/4 optimisation G1 (10 graines x 40 generations x 3 methodes)",
          ["campaigns.run_v3g", "G1", "0,1,2,3,4,5,6,7,8,9", "40"], ICI)
    etape("2/4 validation et test", ["campaigns.validate_g1", "g1"], ICI)
    etape("3/4 statistiques", ["analysis.stats_g1"], ICI)
    etape("4/4 marche 0 et ablations", ["campaigns.v3_marche0"], ICI)
    print("\nTermine. python -m analysis.voir_resultats pour le tableau ; comparer avec results_originaux/ .")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "rapide":
        rapide()
    elif mode == "complet":
        complet()
    else:
        print(__doc__)
