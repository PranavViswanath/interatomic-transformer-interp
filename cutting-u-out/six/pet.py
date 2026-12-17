"""PET's forward pass, written out from the checkpoint's arrays so that every hidden neuron can be read and every weight edited.

tap(name, hidden, owner) is called at every MLP with its hidden activity. `name` is the output matrix it feeds, `owner` the atom each row belongs to.
Energies are raw. Multiply by PET.scale for eV. experiments/05_official.py compares this with the official code."""
import math, os, struct, numpy as np, torch, torch.nn.functional as F
from .reader import read

CKPT = os.environ.get('PET_CHECKPOINTS', 'checkpoints')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False)

def bump(d, rc, width):
    x = ((d - (rc - width)) / width).clamp(1e-6, 1 - 1e-6)
    return torch.sigmoid(2 / torch.tan(math.pi * x))

class PET:
    def __init__(self, name):
        ck = read(os.path.join(CKPT, name + '.ckpt')); ck = ck.get('wrapped_model_checkpoint', ck)
        sd = ck.get('best_model_state_dict') or ck['model_state_dict']; self.h = h = ck['model_data']['model_hypers']; self.name = name
        # energy scale in eV per raw unit, stored at byte 387 of the serialised scaler
        key = [k for k in sd if k.endswith('scaler.energy_scaler_buffer')]
        self.scale = struct.unpack_from('<d', sd[key[0]].cpu().numpy().tobytes(), 387)[0] if key else None
        if any(k.startswith('backend.') for k in sd): sd = {k[8:]: v for k, v in sd.items() if k.startswith('backend.')}
        self.P = {k: (v.float() if v.is_floating_point() else v).to(DEV) for k, v in sd.items() if torch.is_tensor(v)}
        self.L, self.T, self.H = h['num_gnn_layers'], h.get('num_attention_layers', 1), h['num_heads']
        self.temp = h.get('attention_temperature') or 1.0; self.rc = h['cutoff']; self.tap = None
        assert h.get('featurizer_type', 'feedforward') == 'feedforward' and h.get('transformer_type', 'PreLN') == 'PreLN' and h.get('activation', 'SwiGLU') == 'SwiGLU'

    # ---------------------------------------------------------------- weights
    def lin(self, x, n): return F.linear(x, self.P[n + '.weight'], self.P.get(n + '.bias'))
    def rms(self, x, n): return F.rms_norm(x, (x.shape[-1],), self.P[n + '.weight'])
    def mlps(self):
        """output matrix of every hidden layer before the energy heads, in order"""
        o = {}
        for l in range(self.L):
            for t in range(self.T):
                p = f'gnn_layers.{l}.trans.layers.{t}'; o[f'atom MLP {l * self.T + t}'] = p + '.center_mlp.w_out.weight'; o[f'bond MLP {l * self.T + t}'] = p + '.mlp.w_out.weight'
            o[f'merge {l}'] = f'combination_mlps.{l}.2.weight'
        return o

    # ---------------------------------------------------------------- neighbours
    def edges(self, g):
        """adaptive cutoffs, kept edges, each edge's reverse, and its slot in its atom's token list"""
        h = self.h; N = g['N']; i0, j0, S0, v0 = g['i'], g['j'], g['S'], g['vec']; d0 = v0.norm(dim=-1)
        rc, w = h['cutoff'], h['cutoff_width']; nt = h.get('num_neighbors_adaptive'); wa = h.get('cutoff_width_adaptive') or w
        if nt is None: ra = torch.full((N,), rc, device=DEV)
        elif (h.get('adaptive_cutoff_method') or 'grid').lower() == 'grid':
            probes = torch.arange(.5, rc, wa / 4, device=DEV); n = torch.stack([torch.zeros(N, device=DEV).index_add_(0, i0, bump(d0, p, wa)) for p in probes], 1)
            diff = n - nt + nt * torch.linspace(0, 1, len(probes), device=DEV)[None] ** 3; (wt,) = torch.gradient(diff, dim=-1)
            lw = -.5 * (diff / wt.abs().clamp_min(1e-12)) ** 2; ww = torch.exp(lw - lw.max()); ra = probes @ (ww / ww.sum(1, keepdim=True)).T
        else:
            n_of = lambda r: torch.zeros(N, device=DEV).index_add_(0, i0, bump(d0, r[i0], wa)) + nt * (r / rc) ** 3
            lo = torch.zeros(N, device=DEV); hi = torch.full((N,), rc, device=DEV); r = .5 * hi
            for _ in range(16): low = n_of(r) <= nt; lo = torch.where(low, r, lo); hi = torch.where(low, hi, r); r = .5 * (lo + hi)
            with torch.enable_grad(): rr = r.clone().requires_grad_(True); dn = torch.autograd.grad(n_of(rr).sum(), rr)[0]
            ra = (r - (n_of(r) - nt) / dn.clamp_min(1e-6)).clamp(rc / 16, rc)
        pair = .5 * (ra[i0] + ra[j0]); keep = (d0 <= pair) & (d0 <= rc); i, j, d, pair = i0[keep], j0[keep], d0[keep], pair[keep]; s = S0[keep].round().long() + 32
        code = lambda a, b, s: (((a * N + b) * 64 + s[:, 0]) * 64 + s[:, 1]) * 64 + s[:, 2]
        srt, perm = torch.sort(code(i, j, s)); kr = code(j, i, 64 - s); rev = perm[torch.searchsorted(srt, kr)]; assert bool((code(i, j, s)[rev] == kr).all())
        cnt = torch.bincount(i, minlength=N); M = max(int(cnt.max()) if len(i) else 1, 1); o = torch.argsort(i, stable=True); slot = torch.empty_like(i); slot[o] = torch.arange(len(i), device=DEV) - (torch.cumsum(cnt, 0) - cnt)[i[o]]
        fc = torch.zeros((N, M), device=DEV); fc[i, slot] = bump(d, pair, w); return i, j, slot, rev, fc, M, torch.cat([v0[keep], d[:, None]], -1)

    # ---------------------------------------------------------------- forward
    def mlp(self, x, pre, flat=None, owner=None):
        v, gate = self.lin(x, pre + '.w_in').chunk(2, -1); h = v * torch.sigmoid(gate)
        if self.tap is not None:
            self.tap(pre + '.w_out.weight', h if flat is None else flat(h), owner)
        return self.lin(h, pre + '.w_out')
    def forward(self, g):
        """raw energy of every atom"""
        P = self.P; N = g['N']; i, j, slot, rev, fc, M, geo = self.edges(g); H = self.H; me = torch.arange(N, device=DEV); sp = P['species_to_species_index'][g['Z']]
        fac = torch.cat([torch.ones(N, 1, device=DEV), fc], 1); logmask = torch.log(fac.clamp_min(1e-15)).masked_fill(fac <= 0, float('-inf')); flat = lambda x: x[i, slot]
        node = P['node_embedders.0.weight'][sp]; edge = P['edge_embedder.weight'][sp[j]]; self.attn = []; self.ij = (i, j, slot)
        for l in range(self.L):
            p = f'gnn_layers.{l}'; parts = [self.lin(geo, p + '.edge_embedder')] + ([P[p + '.neighbor_embedder.weight'][sp[j]]] if l else []) + [edge]
            ed = torch.zeros((N, M, P[p + '.compress.2.weight'].shape[0]), device=DEV); ed[i, slot] = self.lin(F.silu(self.lin(torch.cat(parts, -1), p + '.compress.0')), p + '.compress.2')
            for t in range(self.T):
                b = l * self.T + t; tp = f'{p}.trans.layers.{t}'; x = self.rms(torch.cat([self.lin(node, tp + '.center_contraction')[:, None], ed], 1), tp + '.norm_attention'); B, K, C = x.shape; hd = C // H
                q, k, v = self.lin(x, tp + '.attention.input_linear').reshape(B, K, 3, H, hd).permute(2, 0, 3, 1, 4)
                A = torch.softmax(q @ k.transpose(-1, -2) / (math.sqrt(hd) * self.temp) + logmask[:, None, None, :], -1); o = A @ v; self.attn.append(A[:, :, 0])
                a = self.lin(o.transpose(1, 2).reshape(B, K, C), tp + '.attention.output_linear'); node = node + self.lin(a[:, 0], tp + '.center_expansion')
                m = self.mlp(self.rms(node, tp + '.norm_center_features'), tp + '.center_mlp', owner=me)
                node = node + m; ed = ed + a[:, 1:]; ed = ed + self.mlp(self.rms(ed, tp + '.norm_mlp'), tp + '.mlp', flat, i)
            e = flat(ed); cat = torch.cat([e, e[rev]], -1); n = f'combination_norms.{l}'; cm = f'combination_mlps.{l}'
            hid = F.silu(self.lin(F.layer_norm(cat, (cat.shape[-1],), P[n + '.weight'], P[n + '.bias']), cm + '.0'))
            if self.tap is not None: self.tap(cm + '.2.weight', hid, i)
            edge = edge + e + self.lin(hid, cm + '.2')
        head = lambda x, s: self.lin(F.silu(self.lin(F.silu(self.lin(x, f'{s}_heads.energy.0.0')), f'{s}_heads.energy.0.2')), f'{s}_last_layers.energy.0.energy___0')[:, 0]
        return head(node, 'node') + torch.zeros(N, device=DEV).index_add(0, i, head(edge, 'edge') * fc[i, slot])
