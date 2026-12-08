"""Style commun des figures (couleurs, police, largeur de page) -- famille « analysis ».
Importer ce module regle matplotlib (sans fenetre, backend Agg) et cree le dossier figs/ s'il manque.
(Ces lignes etaient en tete de figures_static.py ; elles sont ici pour que les scripts du vrai robot
n'aient plus a importer figures_static, qui depend du modele provisoire.)"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robot.robot_config import FIGS

os.makedirs(FIGS, exist_ok=True)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
W = 6.3      # largeur d'une figure pleine page (pouces)
