"""Empreintes d'un GIF : md5 du fichier et md5 de chaque image (pour comparer deux films image par image).
Usage : python verification/empreintes_gif.py film.gif [autre.gif]"""
import hashlib, sys
import imageio.v2 as imageio

def empreintes(p):
    images = imageio.mimread(p, memtest=False)
    return hashlib.md5(open(p, "rb").read()).hexdigest(), [hashlib.md5(im.tobytes()).hexdigest() for im in images]

a = empreintes(sys.argv[1])
print(f"{sys.argv[1]} : fichier {a[0]}, {len(a[1])} images")
if len(sys.argv) > 2:
    b = empreintes(sys.argv[2])
    print(f"{sys.argv[2]} : fichier {b[0]}, {len(b[1])} images")
    diff = [i for i, (u, v) in enumerate(zip(a[1], b[1])) if u != v]
    print("fichiers identiques" if a[0] == b[0] else "fichiers differents",
          "| images identiques" if len(a[1]) == len(b[1]) and not diff else f"| {len(diff)} images differentes, nb {len(a[1])}/{len(b[1])}")
