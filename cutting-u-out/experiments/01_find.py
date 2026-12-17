"""Find the six neurons, switch them off one at a time, and compare with controls.

Choosing looks at V, Fe and W against Cu, Ti and Nb only. A neuron is picked if it fires for a +U metal with O or F, and at most a third as much for anything else.
The picked neurons are ranked by how much each one adds to oxygen on V, Fe and W. Cr, Co, Ni and Mo are never looked at."""
import sys; sys.path.insert(0, '.')
from six.lab import *

G = PET(MODEL); MATRICES = {v: k for k, v in G.mlps().items()}; ALL = [(k, u) for k in MATRICES for u in range(G.P[k].shape[1])]
TRAIN, CONTRAST, HELD = ['V', 'Fe', 'W'], ['Cu', 'Ti', 'Nb'], ['Cr', 'Co', 'Ni', 'Mo']

# ---- choose
cases = [(m, x, g) for m in TRAIN + CONTRAST for x in ('O', 'F', 'S', 'N', None) for g in (0, 1)]
peak = [{k: h.max(0) for k, (h, _) in activity(G, slab(m, x) if g else rocksalt(m, x) if x else metal(m)).items()} for m, x, g in cases]
picked = []
for k in MATRICES:
    row = {c: peak[n][k] for n, c in enumerate(cases)}
    on = np.max([np.minimum(row[m, 'O', g], row[m, 'F', g]) for m in TRAIN for g in (0, 1)], 0)
    off = np.max([v for (m, x, g), v in row.items() if not (m in TRAIN and x in ('O', 'F'))], 0)
    ok = on > 3 * off; ok &= on > (.01 * on[ok].max() if ok.any() else 0); picked += [(k, int(u)) for u in np.where(ok)[0]]
with_o, bare = [pbe_slab(m) for m in TRAIN], [pbe_slab(m, False) for m in TRAIN]
adds = lambda P=None: energies(G, with_o, P) - energies(G, bare, P)
base = adds(); rank = sorted(((float((base - adds(zero(G, [n]))).sum()), n) for n in picked), reverse=True)
six = [n for _, n in rank[:6]]; assert six == SIX, six
print(f'{len(ALL)} hidden neurons, {len(picked)} picked, the six strongest:', [(MATRICES[k], u) for k, u in six])

# ---- switch off one at a time
steps = []
for n in range(7):
    err, _ = pbe_errors(G, zero(G, SIX[:n])); steps.append(err)
    print(f'{n} off | error against PBE, eV: +U metals {mae(err, WITH_U):5.2f} | never looked at {mae(err, HELD):5.2f} | metals without +U {mae(err, WITHOUT_U):.2f}')

# ---- controls: the same number of neurons from the same two layers
rng = np.random.default_rng(0); pool = {k: [u for u in range(1024) if (k, u) not in picked] for k in (B1, B2)}
rand = [mae(pbe_errors(G, zero(G, [(k, int(u)) for k in (B1, B2) for u in rng.choice(pool[k], 3, replace=False)]))[0], WITH_U) for _ in range(50)]
ox = [activity(G, pbe_slab(m)) for m in WITH_U]
busy = [(k, int(u)) for k in (B1, B2) for u in sorted(pool[k], key=lambda u: -np.mean([a[k][0][:, u].mean() for a in ox]))[:3]]
busiest = mae(pbe_errors(G, zero(G, busy))[0], WITH_U)
print(f'controls, +U metals: 50 random sets of six {min(rand):.2f} to {max(rand):.2f} | the six busiest other neurons {busiest:.2f}')

# ---- when they fire, and the attention head that brings the oxygen in
def under(m, oxygen=True):
    """what the metal atom below the oxygen does: the six neurons, and each block-1 head's attention from that atom to the oxygen"""
    s = pbe_slab(m, oxygen); a = len(pbe_slab(m, False)[0]) - PBE[m]['repeat'] ** 2; act = activity(G, s); i, j, slot = G.ij
    o = (i == a) & (j == len(s[0]) - 1) if oxygen else None
    return [float(act[k][0][a, u]) for k, u in SIX], ([float(x) for x in G.attn[0][a][:, slot[o][0] + 1]] if oxygen and bool(o.any()) else None)
fire = {'Mo alone': under('Mo', False)[0], 'Cu with O': under('Cu')[0], 'Mo with O': under('Mo')[0]}; attn = {m: under(m)[1] for m in WITH_U}
for k, v in fire.items(): print(f'{k:10s}', ' '.join(f'{x:5.2f}' for x in v))
print('head 3 attention from the metal to the oxygen:', {m: round(v[2], 3) for m, v in attn.items()}, '| largest of the other heads', round(max(x for v in attn.values() for h, x in enumerate(v) if h != 2), 3))
save('01_find', dict(hidden=len(ALL), picked=len(picked), six=[[MATRICES[k], u] for k, u in SIX], ranking=[[round(a, 3), MATRICES[k], u] for a, (k, u) in rank], errors=steps, plus_u=[mae(e, WITH_U) for e in steps], held=[mae(e, HELD) for e in steps], other=[mae(e, WITHOUT_U) for e in steps],
                     random_six=rand, busiest_six=dict(neurons=[[MATRICES[k], u] for k, u in busy], plus_u=busiest), fire=fire, attention_to_oxygen=attn))
