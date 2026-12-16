"""Re-converge the set-A scan points that did not converge on the first pass (same convention, more robust start)."""
import os, json, time, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys; sys.argv = ['u1', 'dft']
exec(open('u1_dft_matched.py').read().split("if __name__ == '__main__':")[0])
D = json.load(open('dft_staircase.json')); T = {key(t): t for t in TASKS}
def rks_robust(mol, dm0=None):
    for g in ([dm0] if dm0 is not None else []) + ['minao', 'atom', 'huckel', '1e']:
        dm = g if not isinstance(g, str) else _mf(mol, 0.05).get_init_guess(key=g)
        for sg in (0.05, 0.02, 0.01, 0.005, 0.002):
            mf = _mf(mol, sg); mf.max_cycle = 300; mf.level_shift = 0.3 if sg > 0.002 else 0.0; mf.damp = 0.3; mf.kernel(dm0=dm); dm = mf.make_rdm1()
        if mf.converged: return mf.e_tot * HA, dm
    return np.nan, None
def fix(kk):
    lib.num_threads(4); s, X, Y, k, d0, rs = T[kk]; E = np.array(D[kk]['E'], float); dm = None
    for i in [i for i in range(len(rs)) if not np.isfinite(E[i])]:
        E[i], dm = rks_robust(build([X] + [Y] * k, positions(k, d0, rs[i])), dm)
    return kk, dict(D[kk], E=E.tolist(), B=float(E[-1] - np.nanmin(E[:-1])), n_nan=int(np.isnan(E).sum()), retried=True)
if __name__ == '__main__':
    from multiprocessing import Pool
    bad = [kk for kk, v in D.items() if kk.startswith('A:') and v['n_nan'] > 0]; print('retrying', bad, flush=True)
    with Pool(3) as pool:
        for kk, v in pool.imap_unordered(fix, bad):
            D[kk] = v; print(f'  {kk:10s} B {v["B"]:6.2f} eV  remaining NaN {v["n_nan"]}', flush=True); json.dump(D, open('dft_staircase.json', 'w'), indent=0)
