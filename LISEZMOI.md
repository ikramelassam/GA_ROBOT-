# Code du Tome 3 (V3) — version complète

Installation : pip install mujoco numpy scipy matplotlib imageio cma SALib
Tout se lance depuis ce dossier (chemins relatifs).

## Relancer le calcul et retrouver les résultats (le plus simple)
- python3 tout_relancer.py rapide    ~3 min (2 graines x 6 générations, dossier essai_rapide/) : vérifie que tout tourne
- python3 tout_relancer.py complet   protocole du tome : 10 graines x 40 générations x 3 méthodes (26 460 simulations),
                                     validation (20 mondes), test (50 mondes), statistiques, marche 0. Compter ~1 h 15 à 1 h 30
                                     sur 2 coeurs (mesuré ici : ~0,15 s par évaluation). Tes results/ sont copiés dans results_originaux/ avant.
Les résultats ne seront pas identiques au chiffre près (hasard des mondes, version de numpy/MuJoCo) mais doivent être très proches.
La chaîne F1-F3 (analyses du tome 3 avant la campagne G1) se relance à part : python3 run_v3.py F3 0,1,2 40 puis python3 analyze_v3.py validate F3.

## Voir la marche
- python3 voir_v3.py                      fenêtre 3D, marche 0 (souris : tourner/zoomer ; fermer = arrêter)
- python3 voir_v3.py --lent               idem, 2x plus lent
- python3 voir_v3.py --video              écrit marche_v3.gif
- python3 voir_v3.py --ordre perimetre    ordre avant G -> arrière G -> arrière D -> avant D (au lieu de McGhee-Frank)
- python3 voir_v3.py --recette T beta u_L A h dH dR m* kappa    (A, h, dH, dR, m* en mètres)
(sur macOS, la fenêtre se lance parfois avec : mjpython voir_v3.py)

## Voir les résultats
- python3 voir_resultats.py                      tableau des 3 méthodes x 10 graines (recette, vitesse, part faisable)
- python3 voir_resultats.py GA_ameliore 3        fenêtre 3D de la recette trouvée (méthodes : GA_encadrants, GA_ameliore, CMA_ES, F3_recommandee, Marche0_V3)
- python3 voir_resultats.py GA_ameliore 3 --video
- films/ : films déjà prêts.  results/ : tous les résultats bruts (.pkl historiques, .json de validation/statistiques).
- python3 stats_g1.py       statistiques de la campagne G1 (relit results/)
- python3 v3_marche0.py     marche 0 et ablations mécanisme par mécanisme

## Relancer les calculs (long)
- python3 run_v3g.py G1 0,1,2,3,4,5,6,7,8,9 40
- python3 validate_g1.py g1
- python3 extra_v3.py sobol   (ou : prix, ident)

## Attention
- L'ordre des levées est imposé dans la V3 (McGhee-Frank : ArG, AvG, ArD, AvD) ; ce n'est pas un gène.
- Bornes : gait_v3.HIGH limite A à 80 mm ; la campagne F3 a utilisé A <= 120 mm et m* >= 10 mm (voir run_v3.py).
