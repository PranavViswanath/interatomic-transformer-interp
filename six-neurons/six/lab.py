"""Structures, energies, the six neurons, and the edit."""
import json, os, numpy as np, torch
from .pet import PET, DEV

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
MODEL = 'pet-omat-xs-v1.0.0'
ELEMENTS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm '
            'Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi').split()
Z = {e: i + 1 for i, e in enumerate(ELEMENTS)}
PLUS_U = 'V Cr Mn Fe Co Ni Mo W'.split()                     # the Materials Project's +U metals, corrected only when O or F is present

# ---------------------------------------------------------------- the edit
B1, B2 = (f'gnn_layers.{l}.trans.layers.0.center_mlp.w_out.weight' for l in (0, 1))   # output matrix of the atom MLP in block 1 and block 2
SIX = [(B1, 750), (B2, 598), (B2, 354), (B1, 660), (B1, 898), (B2, 101)]              # strongest first; experiments/01_find.py derives this list
# a wider set from a separate search that was never told about the rule. It removes more and disturbs more, see experiments 03 and 04
WIDER = [(B1, u) for u in (177, 294, 399, 550, 629, 660, 675, 750, 896, 940)] + [(B2, u) for u in (101, 129, 226, 238, 307, 310, 328, 332, 338, 342, 350, 354, 359, 435, 566, 598, 651, 681, 784, 811, 940, 1009)]


def zero(G, neurons):
    """weights with the output column of each (matrix, neuron) set to zero"""
    P = dict(G.P)
    for k, u in neurons:
        if P[k] is G.P[k]: P[k] = G.P[k].clone()
        P[k][:, u] = 0
    return P


# ---------------------------------------------------------------- structures are (symbols, positions, cell)
FCC = dict(V=3.82, Fe=3.45, W=4.03, Cu=3.63, Ti=4.11, Nb=4.22)
OXIDE = dict(V=4.09, Fe=4.31, W=4.4, Cu=4.25, Ti=4.18, Nb=4.21)
F4 = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
PBE = json.load(open(os.path.join(ROOT, 'data', 'pbe_oxygen_on_metals.json')))        # one published PBE adsorption energy per metal, with its slab
WITH_U, WITHOUT_U = 'V Cr Fe Co Ni Mo W'.split(), 'Al Cu Rh Ir Pd Pt Au Nb Ta Ru Os Mg Zn'.split()


def metal(m): return [m] * 4, F4 * FCC[m], np.eye(3) * FCC[m]


def rocksalt(m, x):
    a = OXIDE[m] * (1.2 if x == 'S' else 1.)
    return [m] * 4 + [x] * 4, np.r_[F4, (F4 + [.5, 0, 0]) % 1] * a, np.eye(3) * a


def slab(m, x=None, h=1.5, layers=4):
    """fcc(100), 2 x 2, with x at height h over a hollow"""
    s = FCC[m] / 2 ** .5
    P = [[(i + (l % 2) / 2) * s, (j + (l % 2) / 2) * s, -l * FCC[m] / 2] for l in range(layers) for i in range(2) for j in range(2)]
    return [m] * len(P) + ([x] if x else []), np.array(P + ([[s / 2, s / 2, h]] if x else [])), np.diag([2 * s, 2 * s, 60.])


def pbe_slab(e, oxygen=True):
    """the slab of arXiv 2601.21056 for element e, rebuilt from its drawing, with O on top of an atom at the height of the PBE point"""
    q = PBE[e]; f, n, a = q['facet'], q['repeat'], q['row']; z = np.r_[0, np.cumsum(q['spacings'])]
    if f == 'bcc100': A = np.eye(2) * a; sh = [np.zeros(2), np.full(2, a / 2)]
    elif f == 'bcc110': a /= (2 / 3) ** .5; A = np.array([[a / 2, a / 2 ** .5], [-a / 2, a / 2 ** .5]]); sh = [np.zeros(2), np.array([a / 2, 0.])]
    else:
        a /= 3 ** .5 / 2; A = np.array([[a, 0.], [a / 2, a * 3 ** .5 / 2]]); t = (A[0] + A[1]) / 3
        sh = [np.zeros(2), t, 2 * t] if f == 'fcc111' else [np.zeros(2), t]
    m = len(z) - 1; P = [np.r_[i * A[0] + j * A[1] + sh[(l - m) % len(sh)], z[l]] for l in range(m + 1) for i in range(n) for j in range(n)]
    c = np.zeros((3, 3)); c[:2, :2] = A * n; c[2, 2] = 60.
    return [e] * len(P) + (['O'] if oxygen else []), np.array(P + ([np.array([0, 0, z[-1] + q['d']])] if oxygen else [])), c


# ---------------------------------------------------------------- batched evaluation
def neighbours(s, rc):
    _, pos, cell = s; p = torch.tensor(np.asarray(pos, float), device=DEV); inv = np.linalg.inv(cell)
    k = [int(np.ceil(rc * np.linalg.norm(inv[:, q]))) for q in range(3)]
    T = torch.cartesian_prod(*[torch.arange(-q, q + 1, device=DEV, dtype=torch.float64) for q in k]); sh = T @ torch.tensor(np.asarray(cell, float), device=DEV)
    v = p[None, None] + sh[:, None, None] - p[None, :, None]; d = v.norm(dim=-1); t, i, j = torch.where((d < rc) & (d > 1e-6))
    return i, j, T[t].float(), v[t, i, j].float()


def batches(G, structures, budget=60000):
    """graphs holding as many whole structures as fit in `budget` neighbour pairs; yields (indices, graph)"""
    ix, part, n, e = [], [], 0, 0
    def graph():
        return dict(i=torch.cat([q[0] for q in part]), j=torch.cat([q[1] for q in part]), S=torch.cat([q[2] for q in part]), vec=torch.cat([q[3] for q in part]), N=n,
                    Z=torch.tensor([Z[a] for k in ix for a in structures[k][0]], device=DEV), own=torch.cat([torch.full((len(structures[k][0]),), r, device=DEV) for r, k in enumerate(ix)]))
    for k, s in enumerate(structures):
        i, j, S, v = neighbours(s, G.rc)
        if ix and e + len(i) > budget: yield ix, graph(); ix, part, n, e = [], [], 0, 0
        ix.append(k); part.append((i + n, j + n, S, v)); n += len(s[0]); e += len(i)
    if ix: yield ix, graph()


def atom_energies(G, structures, P=None):
    """eV per atom, one array per structure; P replaces the weights"""
    P0 = G.P; G.P = P or P0; out = []
    for ix, g in batches(G, structures): out += np.split(G.forward(g).cpu().numpy() * G.scale, np.cumsum([len(structures[k][0]) for k in ix])[:-1])
    G.P = P0; return out


def energies(G, structures, P=None): return np.array([e.sum() for e in atom_energies(G, structures, P)])


def energies_forces(G, structures, P=None, budget=14000):
    P0 = G.P; G.P = P or P0; E, F = np.zeros(len(structures)), []
    for ix, g in batches(G, structures, budget):
        with torch.enable_grad():
            v = g['vec'].detach().requires_grad_(True); e = G.forward({**g, 'vec': v}); d, = torch.autograd.grad(e.sum(), v)
        f = torch.zeros((g['N'], 3), device=DEV).index_add(0, g['i'], d).index_add(0, g['j'], -d).cpu().numpy() * G.scale
        E[ix] = torch.zeros(len(ix), device=DEV, dtype=torch.float64).index_add(0, g['own'], e.detach().double()).cpu().numpy() * G.scale
        F += np.split(f, np.cumsum([len(structures[k][0]) for k in ix])[:-1])
    G.P = P0; return E, F


def activity(G, s):
    """|activity| of every hidden neuron in structure s: {output matrix: atoms or bonds x neurons}, with the atom that owns each row"""
    out = {}; G.tap = lambda k, h, own: out.__setitem__(k, (h.abs().cpu().numpy(), own.cpu().numpy()))
    for _, g in batches(G, [s]): G.forward(g)
    G.tap = None; return out


# ---------------------------------------------------------------- scoring against PBE
def pbe_errors(G, P=None):
    """one oxygen on each published slab against its PBE energy, eV. PET-OMat has no usable energy for a lone O atom, so one constant is fitted on the metals without +U."""
    M = WITH_U + WITHOUT_U; e = energies(G, [pbe_slab(m, o) for m in M for o in (True, False)], P).reshape(-1, 2)
    r = {m: e[k, 0] - e[k, 1] - PBE[m]['E_pbe'] for k, m in enumerate(M)}; c = np.median([r[m] for m in WITHOUT_U])
    return {m: float(r[m] - c) for m in M}, float(c)


def mae(err, ms): return float(np.mean([abs(err[m]) for m in ms]))


def save(name, obj):
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(obj, open(os.path.join(ROOT, 'results', name + '.json'), 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
