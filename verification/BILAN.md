# Vérifications avant / après le nettoyage et la réorganisation (2026-12-08, même machine)

| Dossier | État du code | Commandes |
|---|---|---|
| `avant/` | commit « État initial » | `python verifier_modele.py`, `python tout_relancer.py rapide`, `figures_static.py`, `verify_urdf.py` |
| `apres_etape1/` | après « Isoler les valeurs du modèle provisoire dans legacy/ » | mêmes commandes |
| `apres/` | après la réorganisation en packages | `python -m robot.verifier_modele`, `python -m campaigns.tout_relancer rapide`, `python -m analysis.figures_static`, `python -m legacy.verify_urdf`, `python -m analysis.voir_v3 --video` |

## Résultat : tout est identique

- `tout_relancer rapide` (2 graines × 6 générations × 3 méthodes, validation 20 mondes, test 50 mondes) :
  les 6 historiques `.pkl` (comparés valeur par valeur), `g1_valid.json`, `stats_G1.json`, `tab_G1.tex`
  (comparés octet par octet) et les 26 lignes de chiffres affichées sont **identiques** avant, après l'étape 1 et après l'étape 2.
- `verifier_modele` : chiffres identiques (seule la ligne `Modele :` affiche maintenant le chemin complet du XML).
- `figures_static` : texte affiché et 7 PDF identiques à l'octet (lancé avec `SOURCE_DATE_EPOCH=0 PYTHONIOENCODING=utf-8`).
- `verify_urdf` : sortie identique (y compris ses ÉCHEC, qui existaient déjà : ce test vise le modèle provisoire).
- `voir_v3 --video` : écrit `films/marche_v3.gif` (300 images).
- Hors `rapide` : `voir_resultats`, `detail_violations`, `stats_g1`, `fig_g1_conv` lancés sur `results/` avec l'ancien
  et le nouveau code : sorties, JSON, tableau et PDF identiques.

Refaire la comparaison : `python verification/comparer.py DOSSIER_A DOSSIER_B`
(chaque dossier contient `results/`, `doc_v3/` et `log.txt` = la sortie de `tout_relancer rapide`).
