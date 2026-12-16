"""DFT octet staircase: r2SCAN (PET-MAD's functional), def2-TZVP, grid level 3, spin-restricted (ROKS for odd electron
counts) with Fermi smearing 0.002 Ha (annealed from 0.02 Ha when needed). Run from dft/. Hydride frames X H_k, k = 1..5 (X-H 1.10 A row 2, 1.45 A row 3), the
k-th H on r = 0.8..2.0 A by 0.1 plus 4.5 A; binding = E(4.5) - min_r E. Every scan runs outward and inward with density
continuation and keeps the lower energy per point.
usage: python u1_dft_matched.py  (writes dft_staircase.json; then u1c_retry.py, then u1d_far_fallback.py)"""
import os, sys, json, time, numpy as np
MODE = sys.argv[1] if len(sys.argv) > 1 else 'dft'
geoms = {1: [[0, 0, 1]], 2: [[np.sin(np.radians(52.5)), 0, np.cos(np.radians(52.5))], [-np.sin(np.radians(52.5)), 0, np.cos(np.radians(52.5))]],
         3: [[1, 0, 0], [-0.5, 3 ** .5 / 2, 0], [-0.5, -3 ** .5 / 2, 0]], 4: [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
         5: [[1, 0, 0], [-0.5, 3 ** .5 / 2, 0], [-0.5, -3 ** .5 / 2, 0], [0, 0, 1], [0, 0, -1]], 6: [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]}
DIR = {k: np.array(v, float) / np.linalg.norm(np.array(v, float), axis=1, keepdims=True) for k, v in geoms.items()}
BL = {('C', 'H'): 1.09, ('N', 'H'): 1.01, ('O', 'H'): 0.96, ('Si', 'H'): 1.48, ('P', 'H'): 1.42, ('S', 'H'): 1.34,
      ('C', 'F'): 1.33, ('N', 'F'): 1.37, ('O', 'F'): 1.42, ('Si', 'F'): 1.58, ('P', 'F'): 1.56, ('S', 'F'): 1.56}
TASKS = []
for els, d0 in ((['Li', 'Be', 'B', 'C', 'N', 'O', 'F'], 1.10), (['Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl'], 1.45)):
    for X in els:
        for k in range(1, 6): TASKS.append(('A', X, 'H', k, d0, [round(x, 3) for x in np.arange(0.80, 2.001, 0.10)] + [4.5]))
for X in ('C', 'N', 'O', 'Si', 'P', 'S'):
    for Y in ('H', 'F'):
        for k in range(1, 7):
            d0 = BL[X, Y]; TASKS.append(('B', X, Y, k, d0, [round(d0 + x, 3) for x in np.arange(-0.25, 0.551, 0.10)] + [4.5]))
SETS = os.environ.get('U1_SETS', 'A'); TASKS = [t for t in TASKS if t[0] in SETS]   # 'A' = the hydride staircase only
UKS = os.environ.get('U1_UKS', '0') == '1'
def positions(k, d0, r): return np.r_[[[0, 0, 0]], [DIR[k][0] * r], DIR[k][1:] * d0]
def key(t): return f'{t[0]}:{t[1]}{t[2]}{t[3]}'

os.environ.setdefault('OMP_NUM_THREADS', '4')
from pyscf import gto, dft, scf, lib
HA = 27.211386
def build(sym, pos):
    mol = gto.Mole(atom=[[s_, p] for s_, p in zip(sym, pos)], basis='def2-tzvp', unit='Angstrom', verbose=0)
    mol.spin = sum(gto.charge(s_) for s_ in sym) % 2; mol.build(); return mol
def _mf(mol, sigma):
    mf = scf.addons.smearing_(dft.RKS(mol).set(xc='r2scan', max_cycle=150, conv_tol=1e-8), sigma=sigma, method='fermi'); mf.grids.level = 3; return mf
def rks(mol, dm0=None):
    """Converge at sigma = 0.002 Ha; otherwise anneal the smearing 0.02 -> 0.01 -> 0.005 -> 0.002 Ha with density continuation."""
    mf = _mf(mol, 0.002); e = mf.kernel(dm0=dm0)
    if not mf.converged:
        dm = dm0
        for sg in (0.02, 0.01, 0.005, 0.002):
            mf = _mf(mol, sg); mf.damp = 0.3; e = mf.kernel(dm0=dm); dm = mf.make_rdm1()
    return (e * HA if mf.converged else np.nan), mf.make_rdm1()
def scan(t):
    lib.num_threads(4)
    s, X, Y, k, d0, rs = t; sym = [X] + [Y] * k; n = len(rs); passes = []
    for order in (range(n), range(n - 1, -1, -1)):
        E = np.full(n, np.nan); dm = None
        for i in order:
            mol = build(sym, positions(k, d0, rs[i]))
            if dm is None:   # fresh start: best of two guesses
                cands = []
                for g in ('minao', 'atom'):
                    mol.verbose = 0; m0 = _mf(mol, 0.002)
                    cands.append(rks(mol, m0.get_init_guess(key=g)))
                e, dm = min(cands, key=lambda c: (np.inf if np.isnan(c[0]) else c[0]))
            else:
                e, dm = rks(mol, dm)
            E[i] = e
        passes.append(E)
    E = np.fmin(passes[0], passes[1]); dis = np.nanmax(np.abs(passes[0] - passes[1]))
    sd = np.nanmax(np.abs(np.diff(E[:-1], 2))) if n > 3 else 0.0
    return key(t), dict(E=E.tolist(), B=float(E[-1] - np.nanmin(E[:-1])), pass_disagree=float(dis), max_2nd_diff=float(sd),
                        n_nan=int(np.isnan(E).sum()), rmin=float(rs[int(np.nanargmin(E[:-1]))]))
def uks_bde(cell):
    """Spin-polarised vertical BDE of the k-th partner: closed-shell molecule at d0 (RKS, no smearing) vs doublet fragments."""
    lib.num_threads(4)
    X, Y, k = cell; d0 = BL[X, Y]; pos = positions(k, d0, d0)
    mol = gto.M(atom=[[s_, p] for s_, p in zip([X] + [Y] * k, pos)], basis='def2-tzvp', verbose=0)
    em = dft.RKS(mol).set(xc='r2scan', max_cycle=200).kernel() * HA
    fr = gto.M(atom=[[X, pos[0]]] + [[Y, p] for p in pos[2:]], basis='def2-tzvp', spin=1, verbose=0)
    ef = dft.UKS(fr).set(xc='r2scan', max_cycle=300).kernel() * HA
    ea = dft.UKS(gto.M(atom=[[Y, [0, 0, 0]]], basis='def2-tzvp', spin=1, verbose=0)).set(xc='r2scan').kernel() * HA
    return f'{X}{Y}{k}', float(ef + ea - em)

if __name__ == '__main__':
    from multiprocessing import Pool
    t0 = time.time(); OUT = {}
    with Pool(3) as pool:
        for i, (kk, v) in enumerate(pool.imap_unordered(scan, TASKS)):
            OUT[kk] = v
            print(f'{i + 1:3d}/{len(TASKS)} {kk:10s} B {v["B"]:7.2f} eV  rmin {v["rmin"]:.2f}  passes differ {v["pass_disagree"]:.3f}  2nd-diff {v["max_2nd_diff"]:.2f}  nan {v["n_nan"]}  ({time.time() - t0:.0f} s)', flush=True)
            json.dump(OUT, open('dft_staircase.json', 'w'), indent=0)
        cells = [] if not UKS else [('N', 'H', 5), ('N', 'F', 5), ('P', 'H', 5), ('P', 'F', 5), ('O', 'H', 6), ('O', 'F', 6), ('S', 'H', 6), ('S', 'F', 6), ('N', 'F', 3), ('P', 'F', 3), ('S', 'F', 2), ('C', 'H', 4)]
        for kk, v in pool.imap_unordered(uks_bde, cells):
            OUT['UKS:' + kk] = v; print(f'UKS vertical BDE {kk}: {v:.2f} eV', flush=True)
    json.dump(OUT, open('dft_staircase.json', 'w'), indent=0); print('done', time.time() - t0)
