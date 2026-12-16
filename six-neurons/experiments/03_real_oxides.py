"""Real materials computed with plain PBE, from MatPES. What the model still adds per +U metal atom, and its forces, before and after.

The two energy scales differ by one constant per element. Those are fitted on 4,500 validation structures where the +U rule does not apply, separately for each model.
The test is every +U oxide and fluoride in the MatPES test split with at most 24 atoms, plus other materials for comparison."""
import sys; sys.path.insert(0, '.')
import pyarrow.parquet as pq
from six.lab import *


def load(split):
    rows = pq.read_table(os.path.join(ROOT, 'data', f'matpes-pbe-{split}.parquet'), columns=['nsites', 'lattice', 'species', 'positions', 'forces', 'energy']).to_pylist()
    return [dict(s=(r['species'], np.array(r['positions'], float), np.array(r['lattice'], float).reshape(3, 3)), F=np.array(r['forces'], float), E=r['energy']) for r in rows if r['nsites'] <= 24 and all(s in Z for s in r['species'])]
def kind(d): s = set(d['s'][0]); return ('U' if s & set(PLUS_U) else 'n') + ('O' if s & {'O', 'F'} else '-')
def counts(L): return np.array([np.bincount([Z[s] - 1 for s in d['s'][0]], minlength=83) for d in L], float)


rng = np.random.default_rng(0); V, T = load('validation'), load('test'); kv, kt = np.array([kind(d) for d in V]), np.array([kind(d) for d in T])
fit = [V[i] for k in ('n-', 'U-', 'nO') for i in rng.permutation(np.where(kv == k)[0])[:1500]]
test = [T[i] for k, n in (('UO', 10 ** 6), ('n-', 500), ('U-', 500), ('nO', 700)) for i in rng.permutation(np.where(kt == k)[0])[:n]]
XF, XT = counts(fit), counts(test); EF, ET = np.array([d['E'] for d in fit]), np.array([d['E'] for d in test]); K = np.array([kind(d) for d in test]); n_u = XT[:, [Z[m] - 1 for m in PLUS_U]].sum(1); UO = K == 'UO'


def constants(E):
    """robust least squares, one energy per element"""
    n = XF.sum(1); w = 1 / n; y = EF - E
    for _ in range(10):
        c = np.linalg.lstsq(np.r_[XF * w[:, None], 1e-4 * np.eye(83)], np.r_[y * w, np.zeros(83)], rcond=None)[0]; r = abs((y - XF @ c) / n); w = 1 / n / np.sqrt(1 + (r / (2 * np.median(r) + 1e-9)) ** 2)
    return c


G = PET(MODEL); R = dict(fit=len(fit), oxides=int(UO.sum()), others=int((~UO).sum())); F_ = {}
for name, P in (('as trained', None), ('six off', zero(G, SIX)), ('wider set off', zero(G, WIDER))):
    c = constants(energies(G, [d['s'] for d in fit], P)); E, F = energies_forces(G, [d['s'] for d in test], P); left = E + XT @ c - ET
    f = F_[name] = np.array([1000 * np.abs(a - d['F']).mean() for a, d in zip(F, test)]); per = left[UO] / n_u[UO]
    by = {m: float(np.median(left[q] / n_u[q])) for m in PLUS_U for q in [UO & (XT[:, Z[m] - 1] == n_u)]}
    R[name] = dict(extra_eV_per_plus_u_atom=float(np.median(per)), mean_abs=float(np.abs(per).mean()), by_metal=by, energy_error_meV_per_atom={k: float(1000 * np.median(np.abs(left[K == k] / XT[K == k].sum(1)))) for k in ('UO', 'nO', 'U-', 'n-')}, force_error_meV_A={k: float(np.median(f[K == k])) for k in ('UO', 'nO', 'U-', 'n-')})
    r = R[name]; print(f"{name:13s} | extra per +U atom {r['extra_eV_per_plus_u_atom']:.2f} eV | median force error, meV/A:", {k: round(v) for k, v in r['force_error_meV_A'].items()}, '| by metal', {k: round(v, 2) for k, v in by.items()}, flush=True)
R['forces_better_on'] = float(np.mean(F_['six off'][UO] < F_['as trained'][UO])); print(f"{R['oxides']} +U oxides and fluorides, forces better on {100 * R['forces_better_on']:.0f} %"); save('03_real_oxides', R)
