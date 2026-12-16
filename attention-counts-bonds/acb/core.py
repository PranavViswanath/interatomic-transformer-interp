"""The checkpoint in $PET_CKPT (default checkpoints/pet-mad-s-v1.6.0.ckpt) loaded into acb.pet, with the hydride frames
used throughout.
  xh_graph(X, k, r)   X with k hydrogens on symmetric directions; the first at distance r, the others at DFIX[X]
                      (1.10 A for Li..F, 1.45 A for Na..Cl)
  fwd3(g, **hooks)    energy in eV (raw energy x the scale in results/verify/<checkpoint>.json, written by experiment 00)
  CAP[X]              octet valence min(n, 8 - n), n = valence electrons
Neutral systems; spin multiplicity by electron parity (only used by spin-conditioned checkpoints)."""
import numpy as np, torch, math, os, json
import torch.nn.functional as F
from ase import Atoms
from .pet import PETGen
_CK = os.environ.get('PET_CKPT', 'checkpoints/pet-mad-s-v1.6.0.ckpt'); _name = os.path.basename(_CK).replace('.ckpt', '')
_G = PETGen(_CK, 'cuda'); P = _G.P; H = _G.H; NL = _G.NL_ATT
_HERE = os.path.dirname(os.path.abspath(__file__))
SC = json.load(open(os.path.join(_HERE, '..', 'results', 'verify', f'{_name}.json')))['scale']
dev = 'cuda'
KEYS = [k_ for k_ in ['node_embedders.0.weight', 'edge_embedder.weight'] + [f'gnn_layers.{l}.neighbor_embedder.weight' for l in range(1, _G.L)] if k_ in P]
ORIG = {k_: P[k_].clone() for k_ in KEYS}
class _M:
    def graph(self, atoms): return _G.graph(atoms)
    def __call__(self, g): _G.meta(g); self.meta = _G.meta_; return None
m = _M()
geoms = {1: [[0, 0, 1]], 2: [[np.sin(np.radians(52.5)), 0, np.cos(np.radians(52.5))], [-np.sin(np.radians(52.5)), 0, np.cos(np.radians(52.5))]],
         3: [[1, 0, 0], [-0.5, 3 ** .5 / 2, 0], [-0.5, -3 ** .5 / 2, 0]], 4: [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
         5: [[1, 0, 0], [-0.5, 3 ** .5 / 2, 0], [-0.5, -3 ** .5 / 2, 0], [0, 0, 1], [0, 0, -1]], 6: [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]}
DIRS = {k: np.array(v, float) / np.linalg.norm(np.array(v, float), axis=1, keepdims=True) for k, v in geoms.items()}
ROW2 = ['Li', 'Be', 'B', 'C', 'N', 'O', 'F']; ROW3 = ['Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl']
NVAL = {e: i + 1 for i, e in enumerate(ROW2)} | {e: i + 1 for i, e in enumerate(ROW3)}
CAP = {e: min(n, 8 - n) for e, n in NVAL.items()}
DFIX = {e: (1.10 if e in ROW2 else 1.45) for e in NVAL}
RS = np.r_[np.arange(0.80, 2.001, 0.05), 4.5]
def xh_graph(X, k, r, Y='H', d0=None):
    d0 = DFIX[X] if d0 is None else d0
    return m.graph(Atoms(X + Y * k, positions=np.r_[[[0, 0, 0]], [DIRS[k][0] * r], DIRS[k][1:] * d0]))
SPIN_SHIFT = [0]
def fwd3(g, amod=None, rec=None, idshift=None, kmod=None, kgeo=None, hmod=None, omod=None, emod=None, wrec=None, imod=None, cmod=None, **kw):
    bad = [k_ for k_, v in kw.items() if v is not None]
    if bad: raise NotImplementedError(f'hooks {bad} not available')
    spin = 1 + int((int(g['Z'].sum().item()) + SPIN_SHIFT[0]) % 2)
    E = _G.fwd(g, amod=amod, rec=rec, idshift=idshift, charge=0, spin=spin, kmod=kmod, kgeo=kgeo, hmod=hmod, omod=omod, emod=emod, wrec=wrec, imod=imod, cmod=cmod)
    m.meta = _G.meta_
    if rec is not None and 'en' in rec: rec['en'] = rec['en'] * SC
    return E * SC
def set_sigma(l_target, sig_new):
    def amod(l, A):
        if l not in sig_new: return A
        row = A[0, :, 0, :]; s = 1 - row[:, 0]; sn = sig_new[l].clamp(1e-4, 1 - 1e-4)
        newrow = torch.cat([(1 - sn)[:, None], row[:, 1:] * (sn / s.clamp_min(1e-12))[:, None]], 1)
        A = A.clone(); A[0, :, 0, :] = newrow; return A
    return amod


def clean_json(o):
    """NaN and inf -> None, numpy scalars -> Python, so results are strict JSON."""
    if isinstance(o, dict): return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)): return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    return o
