"""PET (PreLN transformer, RMSNorm, SwiGLU, feedforward featurizer) rewritten from metatrain's pet modules so every
attention map and MLP can be read and edited. Hooks are indexed by attention block b (NL_ATT = GNN layers x attention
layers per GNN layer).
PETGen(path).fwd(g, amod=None, rec=None, ...) returns the raw energy (sum of per-atom raw energies); multiply by the
energy scale measured against official metatrain (experiments/00_verify_replica.py).
  amod(b, A)       edits block b's attention (atoms, heads, tokens, tokens); token 0 is the atom's own token
  rec              filled with ('A', b), ('Afull', b) (attention after amod), ('q', b), ('k', b), ('v', b), 'en', ...
  omod, hmod, emod, imod, cmod   edit the attention outputs, atom-MLP hidden units, bond-MLP hidden units, fresh bond
                   states and merge outputs (used by acb/route.py)"""
import math, torch, torch.nn.functional as F, numpy as np
from ase.neighborlist import neighbor_list
from .checkpoint import load


def bump(d, rc, width):
    """PET's smooth cutoff (metatrain cutoff_function)."""
    x = ((d - (rc - width)) / width).clamp(1e-6, 1 - 1e-6)
    return torch.sigmoid(2 / torch.tan(math.pi * x))


def get_state_any(path):
    ck = load(path); w = ck['wrapped_model_checkpoint'] if 'wrapped_model_checkpoint' in ck else ck
    sd = w.get('best_model_state_dict') or w.get('model_state_dict'); hyp = w['model_data']['model_hypers']
    if any(k.startswith('backend.') for k in sd): sd = {k[len('backend.'):]: v for k, v in sd.items() if k.startswith('backend.')}
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}, hyp

class PETGen:
    def __init__(self, path, device='cuda'):
        P, h = get_state_any(path); self.h = h; self.dev = device
        self.P = {k: v.to(device).float() if v.is_floating_point() else v.to(device) for k, v in P.items()}
        self.L = h['num_gnn_layers']; self.T = h.get('num_attention_layers', 1); self.H = h['num_heads']; self.NL_ATT = self.L * self.T
        self.temp = h.get('attention_temperature') or 1.0
        assert h.get('featurizer_type', 'feedforward') == 'feedforward' and h.get('transformer_type', 'PreLN') == 'PreLN'
        assert h.get('normalization', 'RMSNorm') == 'RMSNorm' and h.get('activation', 'SwiGLU') == 'SwiGLU'
        self.cond = bool(h.get('system_conditioning'))
    def graph(self, atoms):
        a = atoms.copy()
        if not a.pbc.any(): a.center(vacuum=self.h['cutoff'] + 1.0)
        i, j, S = neighbor_list('ijS', a, self.h['cutoff']); dev = self.dev
        return dict(i=torch.as_tensor(i, device=dev), j=torch.as_tensor(j, device=dev), S=torch.as_tensor(S, dtype=torch.float32, device=dev),
                    cell=torch.as_tensor(np.asarray(a.cell[:]), dtype=torch.float32, device=dev), R=torch.as_tensor(a.positions.copy(), dtype=torch.float32, device=dev),
                    Z=torch.as_tensor(a.numbers, device=dev), N=len(a))
    def meta(self, g):
        h, dev, P = self.h, self.dev, self.P; R = g['R']; N = g['N']; i0, j0, S0 = g['i'], g['j'], g['S']
        rc, w = h['cutoff'], h['cutoff_width']; nt = h.get('num_neighbors_adaptive'); wa = h.get('cutoff_width_adaptive') or w
        method = (h.get('adaptive_cutoff_method') or 'grid').lower()     # metatrain's checkpoint upgrade: missing -> 'grid'
        vec0 = R[j0] - R[i0] + S0 @ g['cell']; d0 = torch.sqrt((vec0 ** 2).sum(-1) + 1e-15)
        if nt is None: ra = torch.full((N,), rc, device=dev)
        elif method == 'grid':            # metatrain get_adaptive_cutoffs_grid (probe grid + Gaussian weights)
            nt = float(nt); probes = torch.arange(0.5, rc, wa / 4.0, device=dev)
            wts = bump(d0[None, :], probes[:, None], wa)
            neff = torch.zeros((len(probes), N), device=dev).index_add_(1, i0, wts).T
            x = torch.linspace(0, 1, neff.shape[1], device=dev); diff = neff - nt + nt * x[None] ** 3
            (wt,) = torch.gradient(diff, dim=-1); wt = wt.abs().clamp_min(1e-12)
            logw = -0.5 * (diff / wt) ** 2; ww = torch.exp(logw - logw.max()); ww = ww / ww.sum(1, keepdim=True)
            ra = probes @ ww.T
        else:
            nt = float(nt); cnt0 = torch.bincount(i0, minlength=N); M0 = int(cnt0.max()) if len(i0) else 1
            order0 = torch.argsort(i0, stable=True); start0 = torch.cumsum(cnt0, 0) - cnt0
            slot0 = torch.empty_like(i0); slot0[order0] = torch.arange(len(i0), device=dev) - start0[i0[order0]]
            Dp = torch.full((N, M0), 1e3, device=dev); Dp[i0, slot0] = d0
            valid0 = torch.zeros((N, M0), device=dev); valid0[i0, slot0] = 1.0; valid0 = valid0 * (Dp <= rc)
            n_of = lambda r, D: (bump(D, r[:, None], wa) * valid0).sum(1) + nt * (r / rc) ** 3
            Dd = Dp.detach(); lo = torch.zeros(N, device=dev); hi = torch.full((N,), rc, device=dev); r = 0.5 * hi
            for _ in range(16):
                below = (n_of(r, Dd) - nt) <= 0; lo = torch.where(below, r, lo); hi = torch.where(below, hi, r); r = 0.5 * (lo + hi)
            rr = r.detach().clone().requires_grad_(True)
            with torch.enable_grad(): dn = torch.autograd.grad(n_of(rr, Dd).sum(), rr)[0]
            ra = (r.detach() - (n_of(r.detach(), Dp) - nt) / dn.clamp_min(1e-6)).clamp(rc / 16, rc)
        pair0 = 0.5 * (ra[i0] + ra[j0]); keep = (d0 <= pair0) & (d0 <= rc)
        ki = i0[keep]; kj = j0[keep]; kS = S0[keep]; vec = vec0[keep]; d = d0[keep]; pair = pair0[keep]; E = len(ki)
        Si = kS.round().long() + 32; code = lambda a_, b_, s: ((a_ * N + b_) * 64 + s[:, 0]) * 4096 + s[:, 1] * 64 + s[:, 2]
        kf = code(ki, kj, Si); kr = code(kj, ki, 64 - Si); srt, perm = torch.sort(kf); rev = perm[torch.searchsorted(srt, kr)]
        assert bool((kf[rev] == kr).all()), 'reverse edge missing'
        cnt = torch.bincount(ki, minlength=N); M = max(int(cnt.max()) if E else 1, 1)
        order = torch.argsort(ki, stable=True); start = torch.cumsum(cnt, 0) - cnt
        slot = torch.empty_like(ki); slot[order] = torch.arange(E, device=dev) - start[ki[order]]
        fc = torch.zeros((N, M), device=dev); fc[ki, slot] = bump(d, pair, w)
        self.meta_ = dict(ki=ki, kj=kj, slot=slot, rev=rev, fc=fc, d=d, vec=vec, M=M, N=N, ra=ra); return self.meta_
    def ff(self, x, pre):
        P = self.P; v, gg = F.linear(x, P[pre + '.w_in.weight'], P[pre + '.w_in.bias']).chunk(2, -1)
        return F.linear(v * torch.sigmoid(gg), P[pre + '.w_out.weight'], P[pre + '.w_out.bias'])
    def pair_qkv(self, l, zx, zy, vec, sink=False):
        """ZERO-CONTEXT query of centre element zx and keys / values of neighbour elements zy (n,) at edge vectors vec (n, 3)
        for attention block l (t = 0): layer l's own weights on the initial node / edge embeddings (no history). Exact for
        l = 0 (block 0 is pairwise). Returns q (H, hd), k (n, H, hd), v (n, H, hd)."""
        P = self.P; dev = self.dev; H = self.H; p = f'gnn_layers.{l}'; tp = f'{p}.trans.layers.0'; sp = P['species_to_species_index']
        zx = torch.as_tensor([int(zx)], device=dev); zy = torch.as_tensor(zy, device=dev).long()
        node = P['node_embedders.0.weight'][sp[zx]]
        c = F.linear(node, P[tp + '.center_contraction.weight'], P[tp + '.center_contraction.bias']) if (tp + '.center_contraction.weight') in P else node
        vec = torch.as_tensor(vec, dtype=torch.float32, device=dev).reshape(-1, 3); d = vec.norm(dim=-1, keepdim=True)
        gl = F.linear(torch.cat([vec, d], -1), P[p + '.edge_embedder.weight'], P[p + '.edge_embedder.bias']); ein = P['edge_embedder.weight'][sp[zy]]
        parts = [gl, ein] if l == 0 else [gl, P[p + '.neighbor_embedder.weight'][sp[zy]], ein]
        ed = F.linear(F.silu(F.linear(torch.cat(parts, -1), P[p + '.compress.0.weight'], P[p + '.compress.0.bias'])), P[p + '.compress.2.weight'], P[p + '.compress.2.bias'])
        tok = torch.cat([c, ed], 0); x = F.rms_norm(tok, (tok.shape[-1],), P[tp + '.norm_attention.weight']); C = x.shape[-1]; hd = C // H
        q, k, v = F.linear(x, P[tp + '.attention.input_linear.weight'], P[tp + '.attention.input_linear.bias']).reshape(-1, 3, H, hd).unbind(1)
        return (q[0], k[1:], v[1:], k[0]) if sink else (q[0], k[1:], v[1:])
    def pair_logits(self, l, zi, zj, vec):
        """ZERO-CONTEXT centre-row logit gap to the sink, block l: (q(Z_i) . (k(Z_j, vec) - k_sink(Z_i))) / sqrt(hd) per edge
        and head, (E, H); no cutoff bias. Exact for l = 0."""
        zi = torch.as_tensor(zi, device=self.dev).long(); zj = torch.as_tensor(zj, device=self.dev).long(); vec = torch.as_tensor(vec, dtype=torch.float32, device=self.dev).reshape(-1, 3)
        out = torch.empty((len(zi), self.H), device=self.dev)
        for z in torch.unique(zi).tolist():
            msk = zi == z; q, k, _, k0 = self.pair_qkv(l, z, zj[msk], vec[msk], sink=True); hd = q.shape[-1]
            out[msk] = ((k - k0[None]) * q[None]).sum(-1) / (math.sqrt(hd) * self.temp)
        return out
    def fwd(self, g, amod=None, rec=None, idshift=None, charge=0, spin=1, Zover=None, kmod=None, kgeo=None, geo_over=None, hmod=None, omod=None, emod=None, wrec=None, imod=None, cmod=None):
        """kgeo: dict(edges=[(e, vec_target)], which='k' | 'v'): at every block, the listed edge tokens' KEY (or VALUE)
        is recomputed from the layer's token built with the geometry input at vec_target (the live history, neighbour
        embedding and everything else unchanged); all other uses of the token (query, residual stream) are untouched.
        geo_over: [(e, vec_target)]: the listed edges' geometry input (edge_embedder of every layer) reads vec_target
        (the edge's cutoff factor and everything else unchanged): the pair sees itself at r_target in its own inputs."""
        P = self.P; mt = self.meta(g); ki, kj, slot, rev, fc, M, N = mt['ki'], mt['kj'], mt['slot'], mt['rev'], mt['fc'], mt['M'], mt['N']; dev = self.dev; H = self.H
        fac = torch.cat([torch.ones(N, 1, device=dev), fc], 1); logmask = torch.log(fac.clamp_min(1e-15)).masked_fill(fac <= 0, float('-inf'))
        def pad(x_e):
            out = torch.zeros((N, M, x_e.shape[-1]), device=dev); out[ki, slot] = x_e; return out
        flat = lambda x: x[ki, slot]
        rms = lambda x, w_: F.rms_norm(x, (x.shape[-1],), w_)
        Z = g['Z'] if Zover is None else Zover
        e_sp = P['species_to_species_index'][Z]; node = P['node_embedders.0.weight'][e_sp]; edge_in = P['edge_embedder.weight'][e_sp[kj]]
        if idshift is not None:
            node = torch.cat([(node[0] + idshift['node'])[None], node[1:]], 0); edge_in = edge_in + (kj == 0).float()[:, None] * idshift['edge'][None]
        cond = None
        if self.cond:
            qmax = (P['system_conditioning.charge_embedding.weight'].shape[0] - 1) // 2
            ce = P['system_conditioning.charge_embedding.weight'][charge + qmax]; se = P['system_conditioning.spin_multiplicity_embedding.weight'][spin - 1]
            x = F.silu(F.linear(torch.cat([ce, se]), P['system_conditioning.project.0.weight'], P['system_conditioning.project.0.bias']))
            cond = F.linear(x, P['system_conditioning.project.2.weight'], P['system_conditioning.project.2.bias'])
        geo = torch.cat([mt['vec'], mt['d'][:, None]], -1); nb_sp = e_sp[kj]; b = 0
        if geo_over:
            geo = geo.clone()
            for e_, v_ in geo_over: v_ = torch.as_tensor(v_, dtype=torch.float32, device=dev); geo[e_] = torch.cat([v_, v_.norm()[None]])
        for l in range(self.L):
            p = f'gnn_layers.{l}'
            gl = F.linear(geo, P[p + '.edge_embedder.weight'], P[p + '.edge_embedder.bias'])
            parts = [gl, edge_in] if l == 0 else [gl, P[p + '.neighbor_embedder.weight'][nb_sp] + ((kj == 0).float()[:, None] * idshift[f'nb{l}'][None] if (idshift is not None and f'nb{l}' in idshift) else 0), edge_in]
            ed = pad(F.linear(F.silu(F.linear(torch.cat(parts, -1), P[p + '.compress.0.weight'], P[p + '.compress.0.bias'])), P[p + '.compress.2.weight'], P[p + '.compress.2.bias']))
            if imod is not None: ed = imod(l, ed)                    # CU: the layer's fresh bond-token state (atoms, M, C), restore/edit
            if wrec is not None: wrec[('einit', l)] = flat(ed).detach().clone()          # the layer's fresh bond-token state (a write into edge_in via edf)
            if kgeo is not None:
                assert self.T == 1, 'kgeo: one attention layer per GNN layer only'
                ke = torch.as_tensor([e_ for e_, _ in kgeo['edges']], device=dev); vt = torch.stack([torch.as_tensor(v_, dtype=torch.float32, device=dev) for _, v_ in kgeo['edges']])
                gla = F.linear(torch.cat([vt, vt.norm(dim=-1, keepdim=True)], -1), P[p + '.edge_embedder.weight'], P[p + '.edge_embedder.bias'])
                pa = [gla] + [x_[ke] for x_ in parts[1:]]
                ed_alt = F.linear(F.silu(F.linear(torch.cat(pa, -1), P[p + '.compress.0.weight'], P[p + '.compress.0.bias'])), P[p + '.compress.2.weight'], P[p + '.compress.2.bias'])
            for t_ in range(self.T):
                tp = f'{p}.trans.layers.{t_}'; exp_ = (tp + '.center_contraction.weight') in P
                c = F.linear(node, P[tp + '.center_contraction.weight'], P[tp + '.center_contraction.bias']) if exp_ else node
                tok = torch.cat([c[:, None], ed], 1); x = rms(tok, P[tp + '.norm_attention.weight']); pre = tp + '.attention'; B_, T_, C = x.shape; hd = C // H
                q, k, v = F.linear(x, P[pre + '.input_linear.weight'], P[pre + '.input_linear.bias']).reshape(B_, T_, 3, H, hd).permute(2, 0, 3, 1, 4)
                if kmod is not None: q, k, v = kmod(b, q, k, v)     # (atoms, H, T, hd) each
                if kgeo is not None:
                    xa = rms(ed_alt, P[tp + '.norm_attention.weight']); _, ka, va = F.linear(xa, P[pre + '.input_linear.weight'], P[pre + '.input_linear.bias']).reshape(-1, 3, H, hd).unbind(1)
                    ia, ta = ki[ke], slot[ke] + 1
                    if 'k' in kgeo['which']: k = k.clone(); k[ia, :, ta, :] = ka
                    if 'v' in kgeo['which']: v = v.clone(); v[ia, :, ta, :] = va
                A = torch.softmax(q @ k.transpose(-1, -2) / (math.sqrt(hd) * self.temp) + logmask[:, None, None, :], -1)
                if rec is not None:
                    rec[('A', b)] = A[0, :, 0, :].detach().clone(); rec[('q', b)] = q[0].detach().clone(); rec[('k', b)] = k[0].detach().clone(); rec[('v', b)] = v[0].detach().clone(); rec[('lm', b)] = logmask[0].detach().clone()
                if amod is not None: A = amod(b, A)
                if rec is not None: rec[('Afull', b)] = A.detach().clone()
                o_ = A @ v                                           # (atoms, H, T, hd): attention output before the output projection
                if omod is not None: o_ = omod(b, o_)                # attention outputs before the output projection
                a = F.linear(o_.transpose(1, 2).reshape(B_, T_, C), P[pre + '.output_linear.weight'], P[pre + '.output_linear.bias'])
                if wrec is not None:                                 # per-head writes (output projection split by head; biases are constant)
                    ph = torch.einsum('nhtd,chd->nhtc', o_.detach(), P[pre + '.output_linear.weight'].view(C, H, hd))
                    wrec[('eattn', b)] = ph[ki, :, slot + 1, :].clone()
                    if exp_: wrec[('nattn', b)] = torch.einsum('nhc,dc->nhd', ph[:, :, 0, :], P[tp + '.center_expansion.weight']).clone()
                if exp_:
                    node = node + F.linear(a[:, 0], P[tp + '.center_expansion.weight'], P[tp + '.center_expansion.bias'])
                    xin = rms(node, P[tp + '.norm_center_features.weight'])
                    if rec is not None: rec[('xin', b)] = xin.detach().clone()
                    pc_ = tp + '.center_mlp'; v_, g_ = F.linear(xin, P[pc_ + '.w_in.weight'], P[pc_ + '.w_in.bias']).chunk(2, -1); hid = v_ * torch.sigmoid(g_)
                    if rec is not None and rec.get('vg'): rec[('cv', b)] = v_[0].detach().clone(); rec[('cg', b)] = g_[0].detach().clone()
                    if hmod is not None: hid = hmod(b, hid)          # (atoms, hidden): centre-MLP hidden units
                    if rec is not None: rec[('hid', b)] = hid.detach().clone()
                    cmo = F.linear(hid, P[pc_ + '.w_out.weight'], P[pc_ + '.w_out.bias']); node = node + cmo
                    if wrec is not None: wrec[('ncm', b)] = cmo.detach().clone()
                else: node = a[:, 0]
                ed = ed + a[:, 1:]
                if emod is None and not (rec is not None and rec.get('vg')):
                    mo_ = self.ff(rms(ed, P[tp + '.norm_mlp.weight']), tp + '.mlp'); ed = ed + mo_
                    if wrec is not None: wrec[('ebm', b)] = flat(mo_).detach().clone()
                else:                                                # bond-token MLP hidden units (record halves / edit); same math as self.ff
                    ve, ge = F.linear(rms(ed, P[tp + '.norm_mlp.weight']), P[tp + '.mlp.w_in.weight'], P[tp + '.mlp.w_in.bias']).chunk(2, -1)
                    if rec is not None and rec.get('vg'): rec[('ev', b)] = ve[0].detach().clone(); rec[('eg', b)] = ge[0].detach().clone()
                    he = ve * torch.sigmoid(ge)
                    if emod is not None: he = emod(b, he)            # (atoms, M, hidden)
                    mo_ = F.linear(he, P[tp + '.mlp.w_out.weight'], P[tp + '.mlp.w_out.bias']); ed = ed + mo_
                    if wrec is not None: wrec[('ebm', b)] = flat(mo_).detach().clone()
                if rec is not None: rec[('ed', b)] = flat(ed)[ki == 0].detach()   # edge stream after block b
                b += 1
            if cond is not None: node = node + cond[None]
            edf = flat(ed)
            cat = F.layer_norm(torch.cat([edf, edf[rev]], -1), (2 * edf.shape[-1],), P[f'combination_norms.{l}.weight'], P[f'combination_norms.{l}.bias'])
            comb = F.linear(F.silu(F.linear(cat, P[f'combination_mlps.{l}.0.weight'], P[f'combination_mlps.{l}.0.bias'])), P[f'combination_mlps.{l}.2.weight'], P[f'combination_mlps.{l}.2.bias'])
            if cmod is not None: comb = cmod(l, comb)                # CU: the merge (bond + reverse) output per edge (E, C), restore/edit
            edge_in = edge_in + edf + comb
            if wrec is not None: wrec[('comb', l)] = comb.detach().clone()
        def head(x, pre):
            x = F.silu(F.linear(x, P[pre + '.0.weight'], P[pre + '.0.bias'])); return F.silu(F.linear(x, P[pre + '.2.weight'], P[pre + '.2.bias']))
        if wrec is not None:                                     # taps on the two read-out streams (gradients = read-out directions)
            zn = torch.zeros_like(node, requires_grad=True); ze = torch.zeros_like(edge_in, requires_grad=True); node = node + zn; edge_in = edge_in + ze
            wrec['taps'] = (zn, ze); wrec['ki'] = ki.detach().clone(); wrec['kj'] = kj.detach().clone(); wrec['fce'] = fc[ki, slot].detach().clone()
        en = F.linear(head(node, 'node_heads.energy.0'), P['node_last_layers.energy.0.energy___0.weight'], P['node_last_layers.energy.0.energy___0.bias'])[:, 0]
        eraw = F.linear(head(edge_in, 'edge_heads.energy.0'), P['edge_last_layers.energy.0.energy___0.weight'], P['edge_last_layers.energy.0.energy___0.bias'])[:, 0]
        ee = eraw * fc[ki, slot]
        if wrec is not None: wrec['eraw'] = eraw.detach().clone()
        self.e_atom = en + torch.zeros(N, device=dev).index_add(0, ki, ee)
        if rec is not None: rec['en'] = en.detach()
        return en.sum() + ee.sum()
