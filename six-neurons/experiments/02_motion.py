"""One oxygen dropped on molybdenum, moved by the model's own forces, as trained and with the six neurons zeroed.

The surface is Mo(110), bottom two layers fixed, everything else free. There is friction and no heat bath. The step shrinks until the energy before friction is conserved,
because the trained model's energy rises 10 eV within about 0.005 A when a new atom notices the oxygen, and a fixed step jumps into that wall and throws the oxygen off.
The first drop starts above an atom and is the one on the page (docs/data.js). Four more start at random places. The ten drops run five at a time."""
import sys; sys.path.insert(0, '.')
import multiprocessing as mp
from six.lab import *

G = PET(MODEL); G0 = G.P; EDIT = zero(G, SIX); sy, p0, cell = pbe_slab('Mo'); O = len(sy) - 1; TOP = O - 4
floor = np.unique(p0[:-1, 2].round(2))[1]; free = p0[:, 2] > floor + .1; mass = np.where(np.array(sy) == 'O', 15.999, 95.95)[:, None]; INV = 9.6485e-3 / mass       # eV/A per amu to A/fs^2
SHIFT = [u * cell[0] + v * cell[1] for u in (-1, 0, 1) for v in (-1, 0, 1)]


def force(q, P, symbols=sy):
    """energy, forces and |activity| of the six neurons on every atom"""
    G.P = P; h = {}; G.tap = lambda k, x, own: h.__setitem__(k, x.abs()); E, F = energies_forces(G, [(symbols, q, cell)]); G.tap = None; G.P = G0
    return E[0], F[0], np.array([h[k][:, u].detach().cpu().numpy() for k, u in SIX])


def relaxed(P):
    q = p0[:-1].copy()
    for _ in range(300): f = force(q, P, sy[:-1])[1]; q[free[:-1]] += np.clip(.01 * f[free[:-1]], -.03, .03)
    return q


def drop(P, surface, e0, start, fs=360., friction=.012, frame=2., tol=.02):
    q = np.r_[surface, [start]]; v = np.zeros_like(q); kin = lambda v: float((.5 * v ** 2 / INV).sum()); e, f, h = force(q, P); t, dt, out, worst = 0., .25, [], 0.
    while t < fs + 1e-9:
        if t >= len(out) * frame - 1e-9: out.append((q.copy(), e - e0, h.copy()))
        step = min(dt, max(len(out) * frame - t, 1e-6)); total = e + kin(v)
        while True:
            v1 = (v + .5 * step * f * INV) * free[:, None]; q1 = q + step * v1; e1, f1, h1 = force(q1, P); v2 = (v1 + .5 * step * f1 * INV) * free[:, None]; miss = abs(e1 + kin(v2) - total)
            if miss < tol * max(step / .25, .05) or step < 2e-4: break
            step *= .4
        worst = max(worst, miss); q, e, f, h, v = q1, e1, f1, h1, v2 * np.exp(-friction * step); t += step; dt = min(.25, step * 1.6)
    return out, worst


def bonds(q): return sorted(round(float(np.linalg.norm(q[O] - q[i] - s)), 2) for i in range(O) for s in SHIFT if np.linalg.norm(q[O] - q[i] - s) < 2.4)


rng = np.random.default_rng(0); STARTS = [np.zeros(2)] + [rng.random() * cell[0, :2] + rng.random() * cell[1, :2] for _ in range(4)]; MODELS = {'as trained': G0, 'six off': EDIT}


def one(job):
    name, k = job; torch.set_num_threads(2); P = MODELS[name]; surface = relaxed(P); e0 = energies(G, [(sy[:-1], surface, cell)], P)[0] + pbe_errors(G, P)[1]
    out, worst = drop(P, surface, e0, surface[TOP] + [0, 0, 3.6] if k == 0 else np.r_[STARTS[k], surface[TOP:, 2].mean() + 3.6]); q, e, _ = out[-1]
    print(f'{name:10s} start {k} | ends at {e:6.2f} eV, bonded to {len(bonds(q))} metal atoms {bonds(q)} | energy conserved to {worst:.3f} eV', flush=True); return out, worst


if __name__ == '__main__':
    jobs = [(name, k) for name in MODELS for k in range(len(STARTS))]
    with mp.get_context('spawn').Pool(5) as pool: done = dict(zip(jobs, pool.map(one, jobs, chunksize=1)))
    runs = {name: [done[name, k][0] for k in range(len(STARTS))] for name in MODELS}; R = dict(starts=[s.tolist() for s in STARTS])
    for name in MODELS: R[name] = [dict(energy_eV=o[-1][1], metals_within_2p4_A=bonds(o[-1][0]), worst_energy_miss_eV=done[name, k][1]) for k, o in enumerate(runs[name])]
    # what each resting place costs under each model
    ends = {'on top': runs['as trained'][0][-1][0], 'hollow': runs['six off'][0][-1][0]}; extra = {w: float(energies(G, [(sy, q, cell)])[0] - energies(G, [(sy, q, cell)], EDIT)[0]) for w, q in ends.items()}
    R['added_by_the_six_eV'] = extra; print('what the six neurons add, eV:', {k: round(v, 1) for k, v in extra.items()}); save('02_motion', R)
    # the page
    def bill(out): return [(atom_energies(G, [(sy, q, cell)])[0] - atom_energies(G, [(sy, q, cell)], EDIT)[0])[TOP:O].round(2) for q, _, _ in out]
    low = [0, 0, p0[TOP, 2]]
    D = dict(dt=2., cell=cell[:2, :2].round(4), top=TOP, run=[dict(pos=[(q - low).round(3) for q, _, _ in o], e=[round(e, 2) for _, e, _ in o], fire=[h[:, TOP].round(2) for _, _, h in o], bill=bill(o) if n == 0 else np.zeros((len(o), 4))) for n, o in enumerate((runs['as trained'][0], runs['six off'][0]))])
    open(os.path.join(ROOT, 'docs', 'data.js'), 'w').write('const D=' + json.dumps(D, separators=(',', ':'), default=lambda x: x.tolist()) + ';')
