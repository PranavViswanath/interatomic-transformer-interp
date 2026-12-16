"""Far points (4.5 A) with two open-shell fragments: replaced by separated fragments E(X H_(k-1)) + E(H) in the same
convention; flagged far_from_fragments."""
import os, sys, json, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '4'); sys.argv = ['u1', 'dft']
exec(open('u1_dft_matched.py').read().split("if __name__ == '__main__':")[0])
def robust(sym, pos):
    mol = build(sym, pos)
    for g in ('minao', 'atom', 'huckel', '1e'):
        dm = _mf(mol, 0.05).get_init_guess(key=g)
        for sg in (0.05, 0.02, 0.01, 0.005, 0.002):
            mf = _mf(mol, sg); mf.max_cycle = 300; mf.level_shift = 0.3 if sg > 0.002 else 0.0; mf.damp = 0.3; mf.kernel(dm0=dm); dm = mf.make_rdm1()
        if mf.converged: return mf.e_tot * HA
    return np.nan
lib.num_threads(4); eH = robust(['H'], np.zeros((1, 3))); print('H atom', eH, flush=True)
D = json.load(open('dft_staircase.json')); T = {key(t): t for t in TASKS}
for kk, v in D.items():
    if not kk.startswith('A:'): continue
    E = np.array([np.nan if x is None else x for x in v['E']], float)
    if np.isfinite(E[-1]): continue
    s, X, Y, k, d0, rs = T[kk]; pos = positions(k, d0, 4.5); efr = robust([X] + [Y] * (k - 1), pos[[0] + list(range(2, k + 1))]) if k > 1 else robust([X], pos[:1])
    E[-1] = efr + eH; v.update(E=E.tolist(), B=float(E[-1] - np.nanmin(E[:-1])), n_nan=int(np.isnan(E).sum()), far_from_fragments=True); print(kk, round(v['B'], 3), flush=True)
json.dump(D, open('dft_staircase.json', 'w'), indent=0)
