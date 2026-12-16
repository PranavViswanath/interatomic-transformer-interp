"""Atom sprites for the page, drawn in mintfig's house style and lit the same way as the ones on 'Attention Counts Bonds'."""
import os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import mintfig.pub as mp
L = np.array([-0.45, 0.55, 0.70]); L /= np.linalg.norm(L)
def sprite(col, name):
    n = 400; g = np.linspace(-1, 1, n); X, Y = np.meshgrid(g, g); rr = X ** 2 + Y ** 2; Zz = np.sqrt(np.clip(1 - rr, 0, 1)); diff = np.clip(X * L[0] + Y * L[1] + Zz * L[2], 0, 1); H = np.array([L[0], L[1], L[2] + 1]); H /= np.linalg.norm(H)
    spec = np.clip(X * H[0] + Y * H[1] + Zz * H[2], 0, 1) ** 40; base = np.array(to_rgb(col)); img = np.clip(base * (0.42 + 0.58 * diff[..., None]) + 0.45 * spec[..., None], 0, 1); edge = np.clip((1 - np.sqrt(rr)) * n / 3, 0, 1); img[(np.sqrt(rr) > 0.975) & (rr <= 1)] = base * 0.55
    with mp.use('nature'):
        fig = plt.figure(figsize=(2, 2)); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(np.dstack([img, edge]), origin='lower', interpolation='bilinear'); ax.axis('off'); mp.save_figure(fig, os.path.join(os.path.dirname(os.path.abspath(__file__)), name), dpi=160, lock_dimensions=False, transparent=True); plt.close(fig)
sprite('#c9c4b4', 'atom_metal.png'); sprite('#b8321f', 'atom_metal_charged.png'); sprite('#2c5a87', 'atom_O.png'); print('saved')
