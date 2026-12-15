# Code du Tome 3 (V3) — vrai robot araignée Gr2

Optimisation de la marche du robot quadrupède « araignée » : une recette de marche à 9 gènes est simulée
dans MuJoCo sur le vrai modèle de l'équipe, notée par une fitness avec contraintes, et optimisée par
plusieurs algorithmes (GA des encadrants, GA amélioré, CMA-ES). Voir aussi `LIRE_VRAI_ROBOT.md`
(ce qui change par rapport au robot provisoire).

## La chaîne en une ligne

```
SPIDER.xml → robot (cinématique) → gait (recette) → simulation (MuJoCo) → fitness (note) → optim (algorithmes) → campaigns → analysis
```

## Carte du projet

| # | Dossier | Rôle | Fichiers | À lire en premier ? |
|---|---|---|---|---|
| 1 | `spider/` | Modèle 3D de l'équipe — **NE PAS MODIFIER** | `SPIDER.xml` (utilisé), `urdf/` (limites fausses), `meshes/` | non (lu par le code) |
| 2 | `robot/` | Configuration et cinématique du vrai robot | `robot_config.py` réglages + chemins + numérotation des pattes · `robot_real.py` FK/IK lues dans le XML · `verifier_modele.py` contrôle du modèle | **oui** : `robot_config.py` |
| 3 | `gait/` | Recettes de marche (génome) | `gait_v3.py` recette V3 actuelle (9 gènes) · `gait.py` V1, V2 (anciennes) | **oui** : `gait_v3.py` |
| 4 | `simulation/` | Simulation physique MuJoCo | `sim.py` charge le XML, ajoute sol et actionneurs, joue une marche, mesure | oui |
| 5 | `fitness/` | Note d'une marche + mondes aléatoires | `fitness_v3.py` objectif + contraintes (règles de Deb) · `fitness.py` V1/V2, mondes aléatoires de base | **oui** : `fitness_v3.py` |
| 6 | `optim/` | Algorithmes comparés | `ga.py` GA des encadrants, GA amélioré, CMA-ES, recherche aléatoire | oui |
| 7 | `campaigns/` | Lancer les calculs | `tout_relancer.py` tout d'un coup · `run_v3g.py` campagne G1 · `validate_g1.py` validation/test · `v3_marche0.py` marche 0 et ablations · `extra_v3.py` prix de la marge, Sobol, identification k_p · `analyze_v3.py` analyses du document 2 · `run_v3.py` campagnes F1-F3 | `tout_relancer.py` |
| 8 | `analysis/` | Statistiques, figures, tableaux, visualisation | `stats_g1.py` statistiques G1 · `voir_v3.py` voir une marche (fenêtre / GIF) · `voir_resultats.py` tableau des recettes · `detail_violations.py` règles dépassées · `fig_g1_conv.py` convergence · `figures_v3_apriori.py` figures a priori V3 · `make_tables_v3.py` tableaux LaTeX · `stats_e1.py` stats du tome 1 · `figures_static.py` figures des anciens rapports · `style.py` couleurs communes | `voir_v3.py` |
| — | `legacy/` | Modèle **provisoire** (ne pas simuler avec) | `robot_provisoire.py` anciennes valeurs [H] · `verify_urdf.py` ancien test URDF | non |
| — | `results/` | Sorties brutes (`.pkl` historiques, `.json` validation/statistiques) | | |
| — | `figs/`, `films/`, `doc_v3/` | Figures `.pdf`, films `.gif`, tableaux LaTeX | | |
| — | `verification/` | Sorties des vérifications avant/après la réorganisation | | |
| — | `log_opt.txt`, `log_valid.txt` | Journaux de la campagne G1 sur le vrai robot (UTF-16) | | |

Tous les chemins (`spider/SPIDER.xml`, `results/`, `figs/`, `films/`) sont définis **une seule fois** dans
`robot/robot_config.py` à partir de `ROOT` (le dossier racine) : ils restent valables quel que soit le script.

## Installation

```
pip install mujoco numpy scipy matplotlib imageio cma SALib
```

**Toutes les commandes se lancent depuis la racine du projet** (le dossier qui contient ce README),
avec `python -m dossier.script` (sous macOS/Linux : `python3 -m ...`).

## Relancer le calcul

| Commande | Effet |
|---|---|
| `python -m robot.verifier_modele` | Vérifie le modèle avant toute campagne (FK, butées, posture de repos, tenue debout) |
| `python -m campaigns.tout_relancer rapide` | 2 graines × 6 générations dans `essai_rapide/` : vérifie que tout tourne (~25 min mesurées sur le vrai robot, 2 cœurs) |
| `python -m campaigns.tout_relancer complet` | Protocole du tome : 10 graines × 40 générations × 3 méthodes, validation (20 mondes), test (50 mondes), statistiques, marche 0. Plusieurs heures. `results/` est d'abord copié dans `results_originaux/` |
| `python -m campaigns.run_v3g G1 0,1,2,3,4,5,6,7,8,9 40` | Seulement l'optimisation G1 |
| `python -m campaigns.validate_g1 g1` | Seulement la validation et le test |
| `python -m campaigns.v3_marche0` | Marche 0 et ablations mécanisme par mécanisme |
| `python -m campaigns.extra_v3 sobol` | (ou `prix`, `ident`) analyses complémentaires |
| `python -m campaigns.run_v3 F3 0,1,2 40` puis `python -m campaigns.analyze_v3 validate F3` | Chaîne F1-F3 (analyses du tome 3 avant la campagne G1) |

Les résultats ne sont pas identiques au chiffre près d'une machine à l'autre (version de numpy/MuJoCo),
mais ils le sont sur la même machine (graines fixées).

## Voir la marche

Toutes les options : `python -m analysis.voir_v3 --help`.

| Commande | Effet |
|---|---|
| `python -m analysis.voir_v3` | Fenêtre 3D, marche avant **optimisée** (recette G1 la plus robuste de `results/g1_valid.json`, utilisée par défaut dans tous les modes ; souris : tourner/zoomer ; fermer = arrêter) |
| `python -m analysis.voir_v3 --marche0` | La marche 0 écrite à la main (T = 2 s ; lente en rotation : T = 4 s, β = 0,88) au lieu de la recette optimisée |
| `python -m analysis.voir_v3 --mode rotation` | Rotation sur place à gauche (même recette optimisée) ; aussi `arriere`, `rotation_droite` |
| `python -m analysis.voir_v3 --lent` | Idem, 2× plus lent (ou `--vitesse 0.25` à `2`) |
| `python -m analysis.voir_v3 --video` | Écrit `films/marche_v3.gif` (`films/marche_v3_<mode>.gif` hors mode avant ; `--fps`, `--resolution 800x600`) |
| `python -m analysis.voir_v3 --ordre perimetre` | Ordre AvG → ArG → ArD → AvD (au lieu de McGhee-Frank) |
| `python -m analysis.voir_v3 --recette T beta u_L A h dH dR m* kappa` | Une recette donnée (A, h, dH, dR, m* en mètres) |
| `python -m analysis.voir_v3 --A 0.06 --h 0.03` | Recette par défaut avec un seul gène changé (`--T`, `--beta`, `--A`, `--h` ; m et s) |
| `python -m analysis.voir_v3 --sans-souplesse --sans-balancement` | Sans compensation de la souplesse (κ = 0) / sans déplacement du corps |
| `python -m analysis.voir_v3 --pente 3 --poussee 3 --charge` | Dans un monde perturbé : `--pente DEG`, `--direction-pente DEG`, `--poussee N`, `--decalage-cdm MM MM`, `--zone-morte DEG`, `--charge`, `--frottement MU`, ou `--seed N` (monde tiré comme dans les campagnes) |
| `python -m analysis.voir_v3 --pas 4 --kp 15 --duree 20` | Pas de temps (ms), raideur des servos simulés, durée du film ou des mesures (s) |
| `python -m analysis.voir_v3 --contacts --forces --transparent --centre-masse --traces-pieds --camera dessus` | Affichage (`--camera suivre`, `fixe` ou `dessus`) |
| `python -m analysis.voir_v3 --mesures --fitness` | Sans fenêtre : mesures (vitesse x, lacet, dérive, points inatteignables) et note officielle avec les règles dépassées |
| `python -m analysis.voir_v3 --video --csv` | Écrit aussi `results/trace_<mode>.csv` (position, angles du corps, angles articulaires, couples, toutes les 20 ms) |

**Touches dans la fenêtre** (cliquer d'abord dans la fenêtre) :

| Touche | Effet |
|---|---|
| `1` / `2` | Marche avant / arrière |
| `3` / `4` | Rotation sur place à gauche / à droite |
| `0` | Arrêt : retour à la posture de repos `REST_Q` |
| `+` / `-` | Vitesse de la simulation ×1,25 / ÷1,25 (sur un clavier AZERTY : `+` / `-` du pavé numérique) |
| `espace` | Pause |
| `R` | Réinitialiser le robot |
| `C`, `F`, `T`, `Tab`, `Maj+Tab` | Raccourcis natifs de MuJoCo : points de contact, forces de contact, transparent, panneaux de réglages |

Chaque changement de mode passe en douceur par la posture de repos : aucun saut de consigne n'est envoyé aux servos.
La fenêtre et le film rejouent la table de consignes telle quelle ; `--fitness` donne la note officielle
(même évaluateur que les campagnes, limite de vitesse des servos comprise).
Sur macOS, la fenêtre se lance parfois avec `mjpython -m analysis.voir_v3`.

## Voir les résultats

| Commande | Effet |
|---|---|
| `python -m analysis.voir_resultats` | Tableaux des méthodes × graines : G1 (marche avant) et GR (rotation, s'il y en a) |
| `python -m analysis.voir_resultats GA_ameliore 3` | Statistiques de validation, note officielle et règles dépassées, puis fenêtre 3D de la recette trouvée (méthodes : `GA_encadrants`, `GA_ameliore`, `CMA_ES`, `Marche0_V3`, `GA_ameliore_rotation`) |
| `python -m analysis.voir_resultats GA_ameliore 3 --video` | Écrit `films/marche_GA_ameliore_s3.gif` ; accepte toutes les options de `voir_v3` (monde, affichage, sorties, `--mode`) |
| `python -m campaigns.run_v3g GR 0,1,2 40` puis `python -m campaigns.validate_g1 gr` | Produit les résultats de rotation (absents pour l'instant) |
| `python -m analysis.detail_violations` | De combien chaque règle (couple, glissement, levée) est dépassée |
| `python -m analysis.stats_g1` | Statistiques de la campagne G1 (relit `results/`) → `results/stats_G1.json`, `doc_v3/tab_G1.tex`, `figs/g1_synthese.pdf` |
| `python -m analysis.fig_g1_conv` | Courbes de convergence → `figs/g1_convergence.pdf` |

## Voir n'importe quelle version (V1, V2, V2.1, V3, optimisées)

`python -m analysis.voir_tout VERSION` avec VERSION = `v1`, `v1_opt`, `v2`, `v2.1`, `v3`, `v3_opt` (accepte toutes les options de `voir_v3`).

| Commande | Effet |
|---|---|
| `python -m analysis.voir_tout liste` | Les versions et leurs gènes |
| `python -m analysis.voir_tout v1` | Fenêtre 3D de la recette V1 des encadrants (touches 1 marche / 0 arrêt) |
| `python -m analysis.voir_tout v1 --video` | Écrit `films/marche_v1.gif` |
| `python -m analysis.voir_tout v2 --mesures --fitness` | Mesures + note, sans fenêtre |
| `python -m analysis.voir_tout v3_opt --methode CMA_ES --graine 0` | Une recette précise de la campagne G1 (défaut : la meilleure) |
| `python -m analysis.voir_tout v1 --recette 0 2 4 6 1 2 5 6 8 1 1.5 0.03 0.015` | Ses propres gènes (13 pour V1, 10 V2, 12 V2.1, 9 V3) |
| `python -m analysis.voir_tout tout --video` | Tableau comparatif des 6 versions (mêmes mesures) + un GIF par version (~5 min) |

`v1_opt` = V1 optimisée au tome 1 sur le robot **provisoire**, rejouée telle quelle ; `v2.1` utilise Ax = 10 mm, psix = 0
(valeurs de démonstration : les recettes V2.1 optimisées du tome 1 ne sont pas sur le disque).

## Attention

- L'ordre des levées est imposé dans la V3 (McGhee-Frank : ArG, AvG, ArD, AvD) ; ce n'est pas un gène.
- Bornes : `gait_v3.HIGH` limite A à 80 mm ; la campagne G1 utilise A ≤ 120 mm et m* ≥ 10 mm (`campaigns/run_v3g.py`).
- Les valeurs du robot provisoire (`legacy/robot_provisoire.py`) ne servent qu'aux figures des anciens rapports.
