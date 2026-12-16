"""04. The route: block-1 attention carries the count through the atom's existing bonds to the decision.

Decision frames (03's frames): the incoming H scanned on r = 0.8..2.0 A by 0.1 plus 4.5 A; B = E(4.5) - min_r E.
  primary   X H_(cap-1) + H, count steered +1 (the atom counts one more and refuses the H it would accept)
  secondary X H_cap + H,     count steered -1 (the atom counts one fewer and accepts the H it would refuse)
Necessity (restore): in the steered run, set pieces back to their clean values at every r;
  f = (B_restore - B_steer) / (B_clean - B_steer).
Sufficiency (inject): in the clean run, set pieces to their steered values, the rest of the model left to respond;
  s = (B_inject - B_clean) / (B_steer - B_clean).
Pieces (acb.route): 246 per element (head outputs, atom MLPs, bond MLPs, merges, fresh bond states, by token type).
Held-out route: for each element with capacity >= 2, the 16 pieces with the highest mean single-piece f over the OTHER
nine such elements (same direction); restored and injected on the held-out element.
Fixed sets: every piece the steering itself writes (the atom's own attention outputs, all blocks; sanity, = 1);
everything else (downstream); the atom's own block-1 attention outputs (all heads).

usage: PET_CKPT=checkpoints/pet-mad-s-v1.6.0.ckpt python experiments/04_route.py"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from acb.core import clean_json, fwd3, xh_graph, CAP, ROW2, ROW3, _name
from acb.steer import sf_curves, steer_sf, H_tokens, RSB
from acb.route import layout, record, restorer, PIECES, GROUPS
torch.set_grad_enabled(False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ELS = ROW2 + ROW3; E2 = [X for X in ELS if CAP[X] >= 2]


def bind(E): E = np.array(E); return float(E[-1] - E[:-1].min())


def prep(X, kt, dk):
    Cc, Ce = sf_curves(X); geo = []
    for r in RSB:
        g = xh_graph(X, kt, r); L = layout(g); B = H_tokens(g, kt)
        Rc, hk = record(g); Ec = float(fwd3(g, **hk))
        Rs, hk = record(g); Es = float(fwd3(g, amod=steer_sf(Cc, Ce, B, dk), **hk))
        geo.append(dict(g=g, L=L, B=B, Rc=Rc, Rs=Rs, Ec=Ec, Es=Es))
    return Cc, Ce, geo


def restore_f(Cc, Ce, dk, geo, S):
    Bc, Bs = bind([x['Ec'] for x in geo]), bind([x['Es'] for x in geo])
    Br = bind([float(fwd3(x['g'], amod=steer_sf(Cc, Ce, x['B'], dk), **restorer(S, x['Rc'], x['L']))) for x in geo])
    return (Br - Bs) / (Bc - Bs)


def inject_s(geo, S):
    Bc, Bs = bind([x['Ec'] for x in geo]), bind([x['Es'] for x in geo])
    Bi = bind([float(fwd3(x['g'], **restorer(S, x['Rs'], x['L']))) for x in geo])
    return (Bi - Bc) / (Bs - Bc)


DIRS = {'primary': lambda X: (CAP[X], +1), 'secondary': lambda X: (CAP[X] + 1, -1)}
FIXED = {'sanity: all atom attention': GROUPS['G all atom attention (entry)'], 'downstream': GROUPS['G everything downstream'],
         'block-1 atom attention': [f'attn.1.{h}|{t}' for h in range(8) for t in ('X', 'X->Hin', 'X->Hold')]}
res = dict(checkpoint=_name, elements={})
PREP = {}
for X in ELS:                                                             # pass 1: every single piece, both directions
    res['elements'][X] = {}
    for dname, fn in DIRS.items():
        kt, dk = fn(X); Cc, Ce, geo = PREP[(X, dname)] = prep(X, kt, dk)
        d = dict(B_clean=bind([x['Ec'] for x in geo]), B_steer=bind([x['Es'] for x in geo]))
        d['single'] = {p: restore_f(Cc, Ce, dk, geo, [p]) for p in PIECES}
        d['fixed_restore'] = {k: restore_f(Cc, Ce, dk, geo, S) for k, S in FIXED.items()}
        d['fixed_inject'] = {k: inject_s(geo, S) for k, S in FIXED.items()}
        res['elements'][X][dname] = d
        print(f"{X} {dname}: B {d['B_clean']:.2f} -> {d['B_steer']:.2f}; " + ', '.join(f'{k} {v:.2f}' for k, v in d['fixed_restore'].items()), flush=True)
for X in E2:                                                              # pass 2: held-out top-16
    for dname, fn in DIRS.items():
        kt, dk = fn(X); Cc, Ce, geo = PREP[(X, dname)]
        others = [Y for Y in E2 if Y != X]
        score = {p: np.mean([res['elements'][Y][dname]['single'][p] for Y in others]) for p in PIECES}
        top = sorted(PIECES, key=lambda p: -score[p])[:16]
        d = res['elements'][X][dname]
        d['heldout_top16'] = top; d['heldout_top16_restore'] = restore_f(Cc, Ce, dk, geo, top); d['heldout_top16_inject'] = inject_s(geo, top)
        print(f"{X} {dname}: held-out top-16 restore {d['heldout_top16_restore']:.2f} inject {d['heldout_top16_inject']:.2f}", flush=True)
summ = {}
for dname in DIRS:
    med = lambda f: float(np.median([f(res['elements'][X][dname]) for X in E2]))
    summ[dname] = dict(sanity=med(lambda d: d['fixed_restore']['sanity: all atom attention']), downstream=med(lambda d: d['fixed_restore']['downstream']),
                       block1_attention_restore=med(lambda d: d['fixed_restore']['block-1 atom attention']),
                       block1_attention_inject=med(lambda d: d['fixed_inject']['block-1 atom attention']),
                       heldout_top16_restore=med(lambda d: d['heldout_top16_restore']), heldout_top16_inject=med(lambda d: d['heldout_top16_inject']))
pool = {p: np.mean([res['elements'][X]['primary']['single'][p] for X in E2]) for p in PIECES}
res['top_pieces_primary_pooled'] = sorted(((p, float(v)) for p, v in pool.items()), key=lambda x: -x[1])[:16]
res['summary_median_capacity_ge_2'] = summ
json.dump(clean_json(res), open(os.path.join(ROOT, 'results', f'04_route_{_name}.json'), 'w'), indent=1)
print(json.dumps(dict(summary=summ, top=res['top_pieces_primary_pooled'][:8]), indent=1))
