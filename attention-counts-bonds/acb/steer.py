"""Reading an atom's bond count off its attention, and setting it.
For atom X (atom 0) with bonded tokens B, per block and head:
  centre-row share   sigma = attention X pays to B / (that + attention X keeps on its own token)
  bond-row share     rho   = attention each bond token pays to X's other bond tokens / (that + to X and to itself)
sf_curves(X): sigma and rho in the hydride frames X H_k at the fixed distance, k = 1..6 (k = 0 is 0 by definition):
X's count curve. steer_sf(Cc, Ce, B, dk): reads the count kappa from block 0's sigma on that curve, then sets every
block's sigma and rho to the curve's values at kappa + dk, redistributing only the attention among X's own token and
B. ortho_dirs_sf: the control, the same-length push in a random direction orthogonal to the curve's mean tangent."""
import numpy as np, torch
from .core import fwd3, xh_graph, DFIX, NL, H, dev, m
def sf_curves(X):
    Cc = np.zeros((NL, 7, H)); Ce = np.zeros((NL, 6, H))
    for k in range(1, 7):
        As = {}
        def grab(l, A): As[l] = A.detach(); return A
        with torch.no_grad(): fwd3(xh_graph(X, k, DFIX[X]), amod=grab)
        for l in range(NL):
            A0 = As[l][0]; Cc[l, k] = (1 - A0[:, 0, 0]).cpu().numpy()
            if k >= 2: R = A0[:, 1:k + 1, 1:k + 1]; Ce[l, k - 1] = (R.sum(-1) - torch.diagonal(R, dim1=-2, dim2=-1)).mean(1).cpu().numpy()
    return Cc, Ce
def _interp(Ct, x):
    K = Ct.shape[0] - 1; x = min(max(x, 0.0), float(K)); j = min(int(np.floor(x)), K - 1); fr = x - j; return Ct[j] + fr * (Ct[j + 1] - Ct[j])
def _inv(cm, val):
    cm = np.maximum.accumulate(cm); return float(np.interp(val, cm, np.arange(len(cm))))
def ortho_dirs_sf(Cc, Ce, seed):
    rr = np.random.default_rng(seed); out = ([], [])
    for which, C in ((0, Cc), (1, Ce)):
        for l in range(NL):
            t = C[l][-1] - C[l][1]; t = t / np.linalg.norm(t); z = rr.standard_normal(H); z -= (z @ t) * t; z /= np.linalg.norm(z)
            out[which].append(torch.tensor(z, dtype=torch.float32, device=dev))
    return out
def steer_sf(Cc, Ce, B, dk, ortho=None, st_out=None, write=None):
    """B: list of the site's bonded token indices (atom 0's sequence). Returns an amod. The count is read on (Cc, Ce);
    the shares are written on write = (Ccw, Cew) if given (one shared curve for every element), else on (Cc, Ce)."""
    Wc, We = (Cc, Ce) if write is None else write
    cmc, cme = Cc[0].mean(1), Ce[0].mean(1); Tc = [torch.tensor(Wc[l], dtype=torch.float32, device=dev) for l in range(NL)]
    Te = [torch.tensor(We[l], dtype=torch.float32, device=dev) for l in range(NL)]; st = {} if st_out is None else st_out; B = list(B)
    def target(T, x, l, which):
        if ortho is None: return _interp(T, x + dk)
        base = _interp(T, x); step = _interp(T, x + dk) - base; return base + step.norm() * ortho[which][l]
    def amod(l, A):
        if not B: return A                                     # nothing bonded: leave attention untouched
        A = A.clone(); X0 = A[0]
        if l == 0:
            sb = X0[:, 0, B].sum(-1); st['kap'] = _inv(cmc, float((sb / (sb + X0[:, 0, 0])).mean())); st['m'] = []
            for r in B:
                oth = [c for c in B if c != r]
                if not oth: st['m'].append(0.0); continue
                so = X0[:, r, oth].sum(-1); si = X0[:, r, 0] + X0[:, r, r]; st['m'].append(_inv(cme, float((so / (so + si)).mean())))
        row = X0[:, 0, :].clone(); sb = row[:, B].sum(-1); s0 = row[:, 0]; Ms = sb + s0; sn = target(Tc[l], st['kap'], l, 0).clamp(1e-4, 1 - 1e-4)
        row[:, B] = row[:, B] * (Ms * sn / sb.clamp_min(1e-12))[:, None]; row[:, 0] = Ms * (1 - sn); A[0, :, 0, :] = row
        if len(B) >= 2:
            for q, r in enumerate(B):
                oth = [c for c in B if c != r]; r_ = X0[:, r, :].clone(); so = r_[:, oth].sum(-1); si = r_[:, 0] + r_[:, r]; Mr = so + si
                rn = target(Te[l], st['m'][q], l, 1).clamp(1e-4, 1 - 1e-4)
                r_[:, oth] = r_[:, oth] * (Mr * rn / so.clamp_min(1e-12))[:, None]; r_[:, [0, r]] = r_[:, [0, r]] * (Mr * (1 - rn) / si.clamp_min(1e-12))[:, None]
                A[0, :, r, :] = r_
        return A
    return amod
def bonded_tokens(g, idx):
    """atom 0's token indices for the neighbour atom indices idx (absent ones skipped)."""
    m(g); mt = m.meta; sel = torch.where(mt['ki'] == 0)[0]; kj = mt['kj'][sel].tolist(); sl = (mt['slot'][sel] + 1).tolist()
    return [t for j, t in zip(kj, sl) if j in set(idx)]


# ---------------------------------------------------------------- shared helpers (frames, binding, share setting)
RSB = np.r_[np.arange(0.80, 2.001, 0.10), 4.5]          # radial grid; the last point is the far reference


def binding(X, k, make=None, rs=RSB):
    """Binding of the k-th H on X in the hydride frame X H_k (the other k-1 H at the row's fixed distance):
    E(H at 4.5 A) - min over the radial grid, in eV. make(g) -> amod builds the intervention for each geometry."""
    E = []
    for r in rs:
        g = xh_graph(X, k, r); E.append(float(fwd3(g, amod=None if make is None else make(g))))
    E = np.array(E); return float(E[-1] - E[:-1].min())


def H_tokens(g, k):
    """atom 0's tokens for its k hydrogens (absent ones skipped)."""
    return bonded_tokens(g, list(range(1, k + 1)))


def staircase(X, make=None, kmax=6):
    """make(g, k) -> amod or None."""
    return np.array([binding(X, k, None if make is None else (lambda g, k=k: make(g, k))) for k in range(1, kmax + 1)])


def ip(C, x):
    K = len(C) - 1; x = min(max(x, 0.0), float(K)); j = min(int(np.floor(x)), K - 1); f = x - j
    return C[j] + f * (C[j + 1] - C[j])


def state_at(Cc, Ce, kappa):
    """The 16 * NL share vector of a count-curve point: centre-row shares at kappa, bond-row shares at kappa - 1."""
    return np.concatenate([np.r_[ip(Cc[l], kappa), ip(Ce[l], max(0.0, kappa - 1))] for l in range(NL)])


def set_state(B, tgt):
    """amod: set atom 0's centre-row and bond-row shares (over sink + bonded tokens B) to tgt at every block."""
    T = torch.tensor(np.clip(tgt, 1e-4, 1 - 1e-4).reshape(NL, 16), dtype=torch.float32, device=dev)
    def amod(l, A):
        A = A.clone(); X0 = A[0]; row = X0[:, 0, :].clone(); sb = row[:, B].sum(-1); Ms = sb + row[:, 0]; sn = T[l, :8]
        row[:, B] = row[:, B] * (Ms * sn / sb.clamp_min(1e-12))[:, None]; row[:, 0] = Ms * (1 - sn); A[0, :, 0, :] = row
        if len(B) >= 2:
            rn = T[l, 8:]
            for r in B:
                oth = [c for c in B if c != r]; r_ = X0[:, r, :].clone(); so = r_[:, oth].sum(-1); si = r_[:, 0] + r_[:, r]; Mr = so + si
                r_[:, oth] = r_[:, oth] * (Mr * rn / so.clamp_min(1e-12))[:, None]; r_[:, [0, r]] = r_[:, [0, r]] * (Mr * (1 - rn) / si.clamp_min(1e-12))[:, None]
                A[0, :, r, :] = r_
        return A
    return amod


def first_crossing(g, x):
    """first + -> - zero crossing of g along x (linear interpolation); nan if none."""
    s = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
    if len(s) == 0: return float('nan')
    i = s[0]; return float(x[i] + (x[i + 1] - x[i]) * g[i] / (g[i] - g[i + 1]))
