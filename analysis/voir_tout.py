"""Voir N'IMPORTE QUELLE recette sur le vrai robot : V1, V1 optimisee, V2, V2.1, V3 (marche 0), V3 optimisee (G1).
[famille : analysis (statistiques, figures, visualisation)]

Usage (depuis la racine du projet) -- toutes les options : python -m analysis.voir_tout --help
    python -m analysis.voir_tout liste                 -> les versions disponibles et leurs genes
    python -m analysis.voir_tout v1                    -> fenetre 3D : recette V1 des encadrants
    python -m analysis.voir_tout v1 --video            -> films/marche_v1.gif
    python -m analysis.voir_tout v1 --mesures --fitness -> sans fenetre : mesures + note
    python -m analysis.voir_tout v1_opt                -> V1 optimisee au tome 1 (robot provisoire), rejouee sur le vrai robot
    python -m analysis.voir_tout v2                    -> V2 marche 0
    python -m analysis.voir_tout v2.1                  -> V2.1 (V2 + balancement longitudinal)
    python -m analysis.voir_tout v3                    -> V3 marche 0 (identique a python -m analysis.voir_v3)
    python -m analysis.voir_tout v3_opt                -> meilleure recette V3 de la campagne G1 (vrai robot)
    python -m analysis.voir_tout v3_opt --methode CMA_ES --graine 0   -> une recette G1 precise
    python -m analysis.voir_tout tout                  -> tableau comparatif des 6 versions (memes mesures)
    python -m analysis.voir_tout tout --video          -> tableau + un GIF par version dans films/
    python -m analysis.voir_tout v1 --recette 0 2 4 6 1 2 5 6 8 1 1.5 0.03 0.015   -> ses propres genes
    python -m analysis.voir_tout v2 --A 0.05 --h 0.02  -> un seul gene change (--T, --beta, --A, --h)
Toutes les options de voir_v3 marchent (monde perturbe, affichage, --video, --csv, --vitesse...).
V1 et V2 ne savent que marcher en avant : dans la fenetre, seules les touches 1 (marche) et 0 (arret) changent le mode.
--mode, --ordre, --sans-souplesse et --sans-balancement ne concernent que la V3.
"""
import argparse, json
import numpy as np
from gait import gait, gait_v3
from analysis import voir_v3
from robot import robot_config as rc
from robot.robot_config import RESULTS

# V1 optimisee du tome 1 : Tome1/results/ma_recette_V1.json (GA ameliore, graine 0, 120 generations,
# 83,8 mm/s sur le robot PROVISOIRE). Rejouee telle quelle sur le vrai robot.
V1_OPT = np.array([1.7520714363213146, 0.803658521020084, 0.8241213621870509, 1.692199985321231,
                   1.9618543171379517, 0.7577730777916812, 0.8428703428559582, 1.7051875970033363,
                   2.003326620430737, 0.5352443433531102, 0.4287435535248344, 0.08, 0.037448099161624844])
# V2.1 = V2 + balancement longitudinal du corps (Ax, psix). Les recettes V2.1 optimisees du tome 1 (valid_E5.json)
# ne sont pas sur le disque : Ax = 10 mm, psix = 0 sont des valeurs de DEMONSTRATION (a remplacer avec --recette).
V21_DEMO = np.r_[gait.V2_EXAMPLE, 0.010, 0.0]

# version -> (famille de la recette, description)
VERSIONS = {
    "v1": ("v1", "V1 des encadrants (recette d'exemple des slides, T = 8 s)"),
    "v1_opt": ("v1", "V1 optimisee au tome 1 (GA ameliore, robot provisoire), rejouee sur le vrai robot"),
    "v2": ("v2", "V2 marche 0 (phases continues, McGhee-Frank, beta = 0,8)"),
    "v2.1": ("v2", "V2.1 = V2 + balancement longitudinal (Ax = 10 mm, psix = 0 : valeurs de demonstration)"),
    "v3": ("v3", "V3 marche 0 (gait_v3.BASE, ecrite a la main)"),
    "v3_opt": ("v3", "V3 optimisee : meilleure recette de la campagne G1 sur le vrai robot"),
}
NB_GENES = {"v1": 13, "v1_opt": 13, "v2": 10, "v2.1": 12, "v3": 9, "v3_opt": 9}
# genes modifiables un par un (--T, --beta, --A, --h) : indice dans le vecteur de chaque famille
GENES_ANCIENS = {"v1": {"T": 8, "A": 11, "h": 12}, "v2": {"T": 4, "beta": 5, "A": 6, "h": 7}}
LecteurV3 = voir_v3.Lecteur
TOUCHES_V3 = dict(voir_v3.TOUCHES_MODE)


def noms(version, x):
    fam = VERSIONS[version][0]
    if fam == "v1":
        return gait.V1_NAMES
    if fam == "v2":
        return gait.V2_NAMES + (["Ax", "psix"] if len(x) >= 12 else [])
    return gait_v3.NAMES


def texte_recette(version, x):
    return ", ".join(f"{n} {v:.4g}" for n, v in zip(noms(version, x), x))


# ------------------------------------------------------------------------------------------------ recettes
def meilleure_g1(methode=None, graine=None):
    """Recette V3 optimisee de results/g1_valid.json : la plus souvent faisable sur les 50 mondes de test,
    puis la plus rapide (ou celle de la methode / graine demandees)."""
    p = RESULTS / "g1_valid.json"
    if not p.exists():
        raise SystemExit("results/g1_valid.json absent : lancer python -m campaigns.validate_g1 g1")
    G1 = json.load(open(p))
    cands = [(m, s, r) for m, d in G1.items() if m != "Marche0_V3" and (methode is None or m == methode)
             for s, r in d.items() if graine is None or s == str(graine)]
    if not cands:
        raise SystemExit(f"recette G1 introuvable ({methode} graine {graine}). Methodes : "
                         + ", ".join(m for m in G1 if m != "Marche0_V3") + f" ; graines : {', '.join(next(iter(G1.values())))}")
    m, s, r = max(cands, key=lambda c: (c[2].get("test_feas", 0), c[2].get("test_med", 0)))
    return np.array(r["x"], float), m, s, r


def recette_de(version, a, bavard=True):
    """Vecteur de genes de la version (None = marche 0 V3 choisie par voir_v3 selon le mode)."""
    info = None
    if a.recette is not None:
        if len(a.recette) != NB_GENES[version]:
            raise SystemExit(f"--recette : {NB_GENES[version]} genes attendus pour {version}, {len(a.recette)} donnes")
        x = np.array(a.recette, float)
    elif version == "v1":
        x = gait.V1_EXAMPLE.copy()
    elif version == "v1_opt":
        x = V1_OPT.copy()
    elif version == "v2":
        x = gait.V2_EXAMPLE.copy()
    elif version == "v2.1":
        x = V21_DEMO.copy()
    elif version == "v3":
        x = None
    else:
        x, m, s, info = meilleure_g1(a.methode, a.graine)
        if bavard:
            print(f"V3 optimisee : campagne G1, methode {m}, graine {s}")
    fam = VERSIONS[version][0]
    if fam != "v3" and x is not None:
        for nom, i in GENES_ANCIENS[fam].items():
            val = getattr(a, nom)
            if val is not None:
                x[i] = val
        if a.beta is not None and fam == "v1":
            print("ATTENTION : --beta n'existe pas dans la V1 (ignore)")
    return x, info


# ------------------------------------------------------------------------------------------------ lecteur V1 / V2
def classe_lecteur(fam):
    """Lecteur de voir_v3 (fenetre, film, CSV, mondes perturbes) dont la table de consignes vient d'une recette V1 / V2."""
    class LecteurAncien(LecteurV3):
        def charger(self, mode):
            self.mode = "avant"
            self.x = np.array(self.x_impose, float)
            if fam == "v1":
                traj, T = gait.v1_traj(self.x, self.feet_repos), gait.v1_period(self.x)
            else:
                traj, T = gait.v2_traj(self.x, self.feet_repos), gait.v2_period(self.x)
            dur = gait.eval_duration(T)                  # un nombre entier de cycles : la table boucle sans saut
            n_ctrl = int(round(dur / self.dt_c))
            self.feet = traj(np.arange(n_ctrl) * self.dt_c)
            self.table, self.unreach = self.S.joint_targets(self.feet)
            print(f"Recette {fam.upper()} : " + ", ".join(
                f"{n} {v:.4g}" for n, v in zip(gait.V1_NAMES if fam == "v1" else gait.V2_NAMES + ["Ax", "psix"], self.x)))
            print(f"Duree d'un parcours : {dur:.1f} s ({T:.2f} s par cycle). Le film repete la table en boucle.")
            print(f"Points inatteignables : {self.unreach} sur {self.table.shape[0] * 4} (pieds x pas de commande)", flush=True)
    return LecteurAncien


def regler_voir_v3(fam):
    """Branche voir_v3 sur la bonne recette : lecteur V1 / V2 (marche avant seulement) ou lecteur V3 d'origine."""
    if fam == "v3":
        voir_v3.Lecteur = LecteurV3
        voir_v3.TOUCHES_MODE = dict(TOUCHES_V3)
    else:
        voir_v3.Lecteur = classe_lecteur(fam)
        voir_v3.TOUCHES_MODE = {k: v for k, v in TOUCHES_V3.items() if v in ("avant", "arret")}


# ------------------------------------------------------------------------------------------------ mesures
def mesures(fam, x, env=None, kp=None, dt=0.002):
    """Memes mesures pour toutes les familles (campaigns.analyze_v3.eval_any) + faisabilite aux seuils de la V3."""
    from campaigns.analyze_v3 import eval_any, feasible
    m = eval_any(fam, np.asarray(x, float), env=env, kp=rc.KP if kp is None else kp, dt=dt)
    m["faisable"] = feasible(m)
    return m


def note_ancienne(fam, x, env=None, kp=None, dt=0.002):
    """Note de la fitness V1 / V2 (fitness.Evaluator, celle des campagnes du tome 1)."""
    from campaigns.analyze_v3 import _sim
    return _sim(rc.KP if kp is None else kp, dt)[fam].run(np.asarray(x, float), env)["F"]


def afficher_mesures(version, x, a):
    from fitness import fitness_v3
    fam = VERSIONS[version][0]
    env = voir_v3.environnement(a)
    m = mesures(fam, x, env, a.kp, a.pas / 1000)
    print(f"\n--- Mesures {version} ({voir_v3.texte_env(env)}) ---")
    print(f"vitesse {m['v']:+.1f} mm/s | derive laterale {m['dy']:+.1f} mm | inclinaison {m['tilt']:.2f} deg | "
          f"{'CHUTE' if m['fell'] else 'pas de chute'}")
    print(f"lever min {m['clear_min']:.1f} mm (>= {1000 * fitness_v3.CLEAR_MIN:.0f}) | glissement {m['slip']:.2f} "
          f"(<= {fitness_v3.SLIP_MAX}) | couple max {100 * m['sat']:.0f} % (<= {100 * fitness_v3.SAT_MAX:.0f} %) | "
          f"cout de transport {m['cot']:.2f} | puissance {m['power']:.2f} W")
    print(f"faisable (seuils de la V3) : {'OUI' if m['faisable'] else 'NON'}")
    if fam != "v3":
        print(f"note de la fitness {fam.upper()} (tome 1) : {note_ancienne(fam, x, env, a.kp, a.pas / 1000):.3f}")
        if fam == "v1":
            print(f"contraintes de la recette V1 : {'respectees' if gait.v1_violations(x) == 0 else 'NON respectees'}")


def tableau_tout(a):
    """Les 6 versions sous les memes mesures, dans le meme monde ; un GIF par version avec --video."""
    env = voir_v3.environnement(a)
    print(f"Comparaison des versions sur le vrai robot ({voir_v3.texte_env(env)}) -- mesures communes (eval_any)\n")
    lignes = []
    for version, (fam, desc) in VERSIONS.items():
        x, _ = recette_de(version, a, bavard=False)
        x = gait_v3.BASE.copy() if x is None else x
        print(f"  {version:7s} ...", flush=True)
        m = mesures(fam, x, env, a.kp, a.pas / 1000)
        lignes.append((version, m))
        if a.video or a.gif:
            regler_voir_v3(fam)
            voir_v3.video(x, fichier=f"marche_{version.replace('.', '_')}.gif", fps=a.fps, mode="avant", a=a)
    print(f"\n{'version':8s} {'v mm/s':>7s} {'lever min':>9s} {'gliss.':>6s} {'couple':>6s} {'chute':>5s} {'faisable':>8s}")
    for version, m in lignes:
        print(f"{version:8s} {m['v']:7.1f} {m['clear_min']:8.1f}  {m['slip']:6.2f} {100 * m['sat']:5.0f}% "
              f"{'oui' if m['fell'] else 'non':>5s} {'OUI' if m['faisable'] else 'non':>8s}")
    print("lever min en mm (>= 12) ; glissement net en m par m parcouru (<= 0,5) ; couple max en % de 1,88 N.m (<= 90 %)")


# ------------------------------------------------------------------------------------------------ ligne de commande
def options():
    p = argparse.ArgumentParser(prog="python -m analysis.voir_tout",
                                description="Voir n'importe quelle recette (V1, V1 optimisee, V2, V2.1, V3, V3 optimisee) sur le vrai robot.",
                                epilog=__doc__.split("\n", 2)[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("version", choices=list(VERSIONS) + ["tout", "liste"],
                   help="v1, v1_opt, v2, v2.1, v3, v3_opt ; 'tout' = tableau comparatif ; 'liste' = recettes disponibles")
    p.add_argument("--recette", nargs="+", type=float, metavar="GENE",
                   help="ses propres genes : 13 pour v1 (s1 p1 s2 p2 s3 p3 s4 p4 T tau_s tau_p A h), 10 pour v2 "
                        "(phi1..phi4 T beta A h Ay psi), 12 pour v2.1 (+ Ax psix), 9 pour v3 (T beta u_L A h dH dR m* kappa)")
    p.add_argument("--methode", help="v3_opt : GA_encadrants, GA_ameliore ou CMA_ES (defaut : la meilleure)")
    p.add_argument("--graine", type=int, help="v3_opt : numero de graine (defaut : la meilleure)")
    p.add_argument("--mode", choices=list(voir_v3.MODES), default="avant", help="V3 seulement : avant, arriere, rotation...")
    return voir_v3.ajouter_options(p, recette_cli=False)


def main():
    a = options().parse_args()
    if a.version == "liste":
        for version, (fam, desc) in VERSIONS.items():
            x, _ = recette_de(version, a, bavard=False)
            x = gait_v3.BASE if x is None else x
            print(f"{version:7s} {desc}\n        {texte_recette(version, x)}")
        return
    if a.version == "tout":
        tableau_tout(a)
        return
    fam = VERSIONS[a.version][0]
    x, info = recette_de(a.version, a)
    print(VERSIONS[a.version][1])
    regler_voir_v3(fam)
    fichier = f"marche_{a.version.replace('.', '_')}.gif"
    if fam == "v3":
        a.marche0 = a.version == "v3"          # v3 = marche 0 ecrite a la main ; v3_opt = recette G1 (x donne)
        if info is not None:
            from analysis import voir_resultats
            voir_resultats.resume_validation(info, "avant")
        voir_v3.lancer(a, x, fichier=fichier if a.mode == "avant" else None)
        return
    if a.mode != "avant":
        print(f"ATTENTION : la {fam.upper()} ne sait que marcher en avant (--mode {a.mode} ignore)")
    a.mode, a.ordre = "avant", "mcghee"
    if a.fitness:
        afficher_mesures(a.version, x, a)
        print()
    if a.video or a.gif:
        voir_v3.video(x, fichier=fichier, fps=a.fps, mode="avant", a=a)
    elif a.mesures:
        voir_v3.video(x, mode="avant", a=a, filmer=False)
    elif not a.fitness:
        voir_v3.fenetre(x, vitesse=a.vitesse or (0.5 if a.lent else 1.0), mode="avant", a=a)


if __name__ == "__main__":
    main()
