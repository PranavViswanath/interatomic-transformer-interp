"""Piece-level restore and inject hooks for experiments/04_route.py.
Token types around atom X in a frame X H_k + H: X, Hin (the incoming H), Hold (existing H); bond tokens by direction
X->Hin, X->Hold, Hin->X, Hold->X, H-H. Pieces, per block b and token type:
  attn.b.h|type   one head's attention output (A @ v, before the output projection) on that type's rows
  cmlp.b|type     the centre (atom) MLP hidden units of that atom type
  bmlp.b|type     the bond MLP hidden units on that bond type
  comb.b|type     the merge (combination MLP) output on that bond type
  init.b|type     the layer's fresh bond-token state on that bond type
record(g) returns a dict to fill and the hooks that fill it; restorer(S, R, L) returns hooks that set the pieces S to
their values in record R (layout L)."""
import torch
from .core import m, NL, H, dev


CT = ['X', 'Hin', 'Hold']; PT = ['X->Hin', 'X->Hold', 'Hin->X', 'Hold->X', 'H-H']
def ctype(i): return 'X' if i == 0 else ('Hin' if i == 1 else 'Hold')
def ptype(i, j):
    if i == 0: return 'X->Hin' if j == 1 else 'X->Hold'
    if j == 0: return 'Hin->X' if i == 1 else 'Hold->X'
    return 'H-H'
def layout(g):
    m(g); mt = m.meta; ki, kj, sl = mt['ki'].tolist(), mt['kj'].tolist(), mt['slot'].tolist(); N = g['N']
    rows = {t: [] for t in CT + PT}; slots = {t: [] for t in PT}; edges = {t: [] for t in PT}
    for i in range(N): rows[ctype(i)].append((i, 0))
    for e, (i, j, s) in enumerate(zip(ki, kj, sl)): p = ptype(i, j); rows[p].append((i, s + 1)); slots[p].append((i, s)); edges[p].append(e)
    T = lambda L: (torch.tensor([a for a, _ in L], device=dev).long(), torch.tensor([b for _, b in L], device=dev).long()) if L else None
    return {'rows': {t: T(v) for t, v in rows.items()}, 'cen': {t: torch.tensor([i for i, _ in rows[t]], device=dev).long() for t in CT},
            'slots': {t: T(v) for t, v in slots.items()}, 'edges': {t: torch.tensor(v, device=dev).long() for t, v in edges.items()}}
def record(g):
    R = {}
    def om(b, o): R[('attn', b)] = o.clone(); return o
    def hm(b, h): R[('cmlp', b)] = h.clone(); return h
    def em(b, h): R[('bmlp', b)] = h.clone(); return h
    def im(l, e): R[('init', l)] = e.clone(); return e
    def cm(l, c): R[('comb', l)] = c.clone(); return c
    return R, dict(omod=om, hmod=hm, emod=em, imod=im, cmod=cm)
def restorer(S, R, L):
    """S: list of piece names; R: clean record at this geometry; L: layout. Returns hook kwargs."""
    P = {}
    for nm in S:
        comp, typ = nm.split('|'); parts = comp.split('.'); kind, b = parts[0], int(parts[1]); h = int(parts[2]) if len(parts) > 2 else None
        P.setdefault((kind, b), []).append((typ, h))
    def om(b, o):
        if ('attn', b) not in P: return o
        o = o.clone()
        for typ, h in P[('attn', b)]:
            ix = L['rows'][typ]
            if ix is None: continue
            o[ix[0], h, ix[1], :] = R[('attn', b)][ix[0], h, ix[1], :]
        return o
    def hm(b, x):
        if ('cmlp', b) not in P: return x
        x = x.clone()
        for typ, _ in P[('cmlp', b)]: ix = L['cen'][typ]; x[ix] = R[('cmlp', b)][ix]
        return x
    def em(b, x):
        if ('bmlp', b) not in P: return x
        x = x.clone()
        for typ, _ in P[('bmlp', b)]:
            ix = L['slots'][typ]
            if ix is not None: x[ix[0], ix[1]] = R[('bmlp', b)][ix[0], ix[1]]
        return x
    def im(l, x):
        if ('init', l) not in P: return x
        x = x.clone()
        for typ, _ in P[('init', l)]:
            ix = L['slots'][typ]
            if ix is not None: x[ix[0], ix[1]] = R[('init', l)][ix[0], ix[1]]
        return x
    def cm(l, x):
        if ('comb', l) not in P: return x
        x = x.clone()
        for typ, _ in P[('comb', l)]: ix = L['edges'][typ]; x[ix] = R[('comb', l)][ix]
        return x
    return dict(omod=om, hmod=hm, emod=em, imod=im, cmod=cm)
PIECES = [f'attn.{b}.{h}|{t}' for b in range(NL) for h in range(H) for t in CT + PT] + [f'cmlp.{b}|{t}' for b in range(NL) for t in CT] + \
         [f'{k}.{b}|{t}' for k in ('bmlp', 'comb', 'init') for b in range(NL) for t in PT]
GROUPS = {}
for b in range(NL):
    GROUPS[f'G atom attention (entry) b{b}'] = [f'attn.{b}.{h}|{t}' for h in range(H) for t in ('X', 'X->Hin', 'X->Hold')]
    GROUPS[f'G all MLPs b{b}'] = [f'cmlp.{b}|{t}' for t in CT] + [f'bmlp.{b}|{t}' for t in PT]
    GROUPS[f'G merges b{b}'] = [f'comb.{b}|{t}' for t in PT]
    GROUPS[f'G H-sequence attention b{b}'] = [f'attn.{b}.{h}|{t}' for h in range(H) for t in ('Hin', 'Hold', 'Hin->X', 'Hold->X', 'H-H')]
GROUPS['G all atom attention (entry)'] = sum([GROUPS[f'G atom attention (entry) b{b}'] for b in range(NL)], [])
GROUPS['G everything downstream'] = [p for p in PIECES if p not in GROUPS['G all atom attention (entry)']]
