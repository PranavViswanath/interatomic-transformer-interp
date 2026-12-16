"""How much the edit moves materials the +U rule has nothing to do with. Uses the PET-MAD test set, leaving out anything that holds a +U metal together with O or F."""
import re, sys; sys.path.insert(0, '.')
from six.lab import *


def read(path):
    L = open(path).read().split('\n'); i, out = 0, []
    while i < len(L) and L[i].strip():
        n, h = int(L[i]), L[i + 1]; R = [l.split() for l in L[i + 2:i + 2 + n]]; i += n + 2
        q, pb = re.search(r'Lattice="([^"]+)"', h), re.search(r'pbc="([^"]+)"', h); c = np.array(q.group(1).split(), float).reshape(3, 3) if q else np.eye(3) * 200.
        if pb: c = np.array([v if p == 'T' or np.linalg.norm(v) > 40 else np.eye(3)[k] * 200. for k, (v, p) in enumerate(zip(c, pb.group(1).split()))])
        sy = [r[0] for r in R]
        if 1 < n <= 60 and all(s in Z for s in sy) and not (set(sy) & set(PLUS_U) and set(sy) & {'O', 'F'}):
            out.append((' '.join(re.findall(r'(?:subset|dataset)="?([^"\s]+)', h)), (sy, np.array([r[1:4] for r in R], float), c)))
    return out


G = PET(MODEL); D = read(os.path.join(ROOT, 'data', 'mad-test-mad-settings.xyz')); S = [s for _, s in D]
base = energies(G, S); moved = lambda ns: 1000 * np.abs(energies(G, S, zero(G, ns)) - base) / [len(s[0]) for s in S]; d = moved(SIX); cluster = np.array(['cluster' in n for n, _ in D]); R = {}
for name, q in (('crystals, surfaces and molecules', ~cluster), ('small clusters', cluster)):
    R[name] = dict(structures=int(q.sum()), median=float(np.median(d[q])), p95=float(np.quantile(d[q], .95)), largest=float(d[q].max())); r = R[name]
    print(f"{name:34s} {r['structures']:5d} | change in energy, meV/atom: median {r['median']:.2f}, 95 % under {r['p95']:.1f}, largest {r['largest']:.1f}")
w = moved(WIDER); R['all'] = dict(structures=len(S), median=float(np.median(d)), p95=float(np.quantile(d, .95))); R['wider set'] = dict(neurons=len(WIDER), median=float(np.median(w)), p95=float(np.quantile(w, .95))); print(f"all {len(S)}: median {np.median(d):.2f} | with the wider set of {len(WIDER)} neurons {np.median(w):.2f}")
top = np.argsort(-d)[:10]; R['moved most'] = [[''.join(f'{e}{S[k][0].count(e)}' for e in dict.fromkeys(S[k][0])), D[k][0], round(float(d[k]), 1)] for k in top]; R['share_under_1_meV'] = float(np.mean(d < 1)); R['share_under_5_meV'] = float(np.mean(d < 5))
print(f"{100 * R['share_under_1_meV']:.0f} % move by less than 1 meV/atom, {100 * R['share_under_5_meV']:.0f} % by less than 5"); print('moved most:', R['moved most']); save('04_everything_else', R)
