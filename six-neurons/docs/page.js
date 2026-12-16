{
const INK = "#1e1e1e", RED = "#a00000", BLUE = "#2c5a87", GRAY = "#8a877c", PAPER = "#fffff8", HATCH = "#efe9d6", NS = "http://www.w3.org/2000/svg";
const el = id => document.getElementById(id), clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), lerp = (a, b, f) => a + (b - a) * f, smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };
// one clock for both panels: the edit on the right, the oxygen arrives, the signal runs through the network, then the model's own forces take over
const EDIT = .8, COME = 2.8, SIG = 4.2, GO = 7, FRAMES = D.run[0].e.length, FS = 42, SPAN = FRAMES * D.dt / FS, DUR = GO + SPAN + 1;
const at = (arr, x) => { const i = Math.min(FRAMES - 2, Math.floor(x)), f = x - i, a = arr[i], b = arr[i + 1]; return Array.isArray(a) ? a.map((v, k) => Array.isArray(v) ? v.map((w, q) => lerp(w, b[k][q], f)) : lerp(v, b[k], f)) : lerp(a, b, f); };
function state(p, t) { const R = D.run[p], x = clamp((t - GO) * FS / D.dt, 0, FRAMES - 1.001); return {pos: at(R.pos, x), e: at(R.e, x), fire: at(R.fire, x), bill: at(R.bill, x), lift: 1.05 * (1 - smooth((t - COME) / 1.4)), sig: (t - SIG) / .42, done: smooth((t - GO - SPAN * .72) / .8), t}; }

// ---------------------------------------------------------------- atoms
const img = n => { const i = new Image(); i.src = n; i.onload = () => frame(cur); return i; }, IM = {m: img("atom_metal.png"), c: img("atom_metal_charged.png"), o: img("atom_O.png")}, mols = [0, 1].map(p => ({cv: el("m" + p)}));
function size() { mols.forEach(m => { const r = m.cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2.5); Object.assign(m, {W: r.width, H: r.height, d}); m.cv.width = r.width * d; m.cv.height = r.height * d; }); }
const C = Math.cos(.33), Q = Math.sin(.33), [A, B] = D.cell, COPIES = []; D.run[0].pos[0].slice(0, -1).forEach((p, i) => { if (p[2] < -3) return; for (let u = -2; u <= 2; u++) for (let v = -2; v <= 2; v++) { const s = [u * A[0] + v * B[0], u * A[1] + v * B[1]], x = p[0] + s[0], y = p[1] + s[1], X = x * C - y * Q, Y = x * Q + y * C; if (X > -4.9 && X < 4.9 && Math.abs(Y) < 3.1) COPIES.push([i, ...s]); } });
function atoms(p, s) {
  const {cv, W, H, d} = mols[p], c = cv.getContext("2d"), S = Math.min(H / 9.7, W / 12), cx = W / 2, y0 = H - 4.2 * S;
  const put = (x, y, z) => [cx + (x * C - y * Q) * S, y0 - z * S - (x * Q + y * C) * S * .3, -(x * Q + y * C)], ball = (im, q, r, al = 1) => { r *= S / .905; c.globalAlpha = al; if (im.complete && im.naturalWidth) c.drawImage(im, q[0] - r, q[1] - r, 2 * r, 2 * r); c.globalAlpha = 1; };
  c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, W, H); const o = s.pos.at(-1), O = put(o[0], o[1], o[2] + s.lift), on = smooth(s.sig - 5);
  const near = (x, y, z) => .3 * z - .95 * (x * Q + y * C), all = COPIES.map(([i, u, v]) => { const a = s.pos[i], x = a[0] + u, y = a[1] + v; return {i, q: put(x, y, a[2]), k: near(x, y, a[2]), far: Math.hypot(x - o[0], y - o[1], a[2] - o[2] - s.lift)}; });
  all.push({i: -1, q: O, k: near(o[0], o[1], o[2] + s.lift)}); all.sort((a, b) => a.k - b.k).forEach(({i, q}) => {
    if (i < 0) { all.filter(a => a.far < 2.6).forEach(a => { c.strokeStyle = `rgba(143,139,126,${smooth((2.6 - a.far) / .4)})`; c.lineWidth = .2 * S; c.beginPath(); c.moveTo(O[0], O[1]); const g = (a.far - .85) / a.far; c.lineTo(lerp(O[0], a.q[0], g), lerp(O[1], a.q[1], g)); c.stroke(); }); ball(IM.o, O, .68); return; }
    ball(IM.m, q, 1); const k = i - D.top, b = k >= 0 ? clamp(s.bill[k] / 5) * on : 0; if (b > .02) ball(IM.c, q, 1, b);
  });
  c.textAlign = "center"; c.font = `${Math.round(.62 * S)}px Virgil, cursive`; c.fillStyle = PAPER; c.fillText("O", O[0], O[1] + .22 * S);
  const ev = (s.e < 0 ? "\u2212" : "+") + Math.abs(s.e).toFixed(1) + " eV"; c.fillStyle = p ? INK : RED; c.font = `500 ${W < 420 ? 19 : 22}px JBM, monospace`;
  c.textAlign = "left"; c.globalAlpha = on * (1 - s.done); c.fillText(ev, O[0] + 1.05 * S, O[1] + 7); c.globalAlpha = s.done;
  c.textAlign = "center"; c.font = `${W < 420 ? 18 : 21}px Virgil, cursive`; c.fillText((p ? "settles in the hollow, " : "stuck on top of one atom, ") + ev, W / 2, 34); c.globalAlpha = 1;
}

// ---------------------------------------------------------------- PET as flow blocks, hand-drawn once, with the live parts on top
const SIXAT = [[0, 1, 1], [1, 2, 2], [1, 4, 4], [0, 3, 3], [0, 1, 5], [1, 1, 5]];   // which block, and where in the drawn grid, for neurons 750 598 354 660 898 101
function flow(p) {
  const svg = document.createElementNS(NS, "svg"), make = (n, a, txt) => { const e = document.createElementNS(NS, n); Object.entries(a).forEach(([k, v]) => e.setAttribute(k, v)); if (txt !== undefined) e.textContent = txt; svg.appendChild(e); return e; };
  svg.setAttribute("viewBox", "0 0 560 222"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", "PET as blocks: tokens, then attention and MLP twice, then the energy" + (p ? ", with six neurons crossed out" : "")); el("f" + p).appendChild(svg);
  const rc = rough.svg(svg); let sd = 31; const o = x => Object.assign({seed: sd++, roughness: 1.1, bowing: .8, stroke: INK, strokeWidth: 1.4}, x || {}), add = n => svg.appendChild(n), word = (x, y, s, size = 15, fill = GRAY, anchor = "middle") => make("text", {x, y, "font-family": "Virgil, cursive", "font-size": size, fill, "text-anchor": anchor}, s);
  const arrow = (x1, x2, y = 106) => { add(rc.line(x1, y, x2, y, o())); add(rc.line(x2, y, x2 - 6, y - 5, o())); add(rc.line(x2, y, x2 - 6, y + 5, o())); }, live = {tok: [], head: [], six: [], dots: []};
  // tokens, one per neighbour, the oxygen's last
  for (let i = 0; i < 7; i++) { const y = 50 + i * 17, ox = i === 6; add(rc.rectangle(14, y, 34, 12, o({stroke: ox ? BLUE : INK, fill: ox ? BLUE : HATCH, fillStyle: "solid", strokeWidth: 1.1}))); if (ox) live.tok.push(svg.lastChild); } word(31, 190, "tokens"); word(31, 208, "1 per atom", 12);
  [0, 1].forEach(b => {
    const x = 78 + b * 206; add(rc.rectangle(x, 32, 184, 140, o({stroke: "#bbb6a4", strokeLineDash: [6, 6]}))); word(x + 92, 24, "block " + (b + 1));
    add(rc.rectangle(x + 12, 56, 68, 100, o({fill: PAPER, fillStyle: "solid"}))); for (let i = 0; i < 8; i++) { const hx = x + 33 + (i % 2) * 26, hy = 71 + Math.floor(i / 2) * 23; make("circle", {cx: hx, cy: hy, r: 7, fill: HATCH, stroke: INK, "stroke-width": 1}); if (!b && i === 2) live.head.push(make("circle", {cx: hx, cy: hy, r: 7.5, fill: BLUE, opacity: 0})); } word(x + 46, 190, "attention"); word(x + 46, 208, "8 heads", 12);
    arrow(x + 82, x + 100); add(rc.rectangle(x + 103, 56, 70, 100, o({fill: PAPER, fillStyle: "solid"}))); for (let r = 0; r < 7; r++) for (let c = 0; c < 5; c++) make("circle", {cx: x + 114 + c * 12, cy: 67 + r * 13, r: 2, fill: "#c9c4b4"}); word(x + 138, 190, "MLP"); word(x + 138, 208, "1,024 neurons", 12);
  });
  SIXAT.forEach(([b, c, r], i) => { const x = 78 + b * 206 + 114 + c * 12, y = 67 + r * 13; make("circle", {cx: x, cy: y, r: 5.2, fill: PAPER, stroke: RED, "stroke-width": 1.3}); live.six.push({f: make("circle", {cx: x, cy: y, r: 6.4, fill: RED, opacity: 0}), b}); if (p) { const g = make("g", {opacity: 0, stroke: RED, "stroke-width": 2, "stroke-linecap": "round"}); [[-1, 1], [1, -1]].forEach(([u, v]) => { const l = document.createElementNS(NS, "line"); Object.entries({x1: x - 6, y1: y - 6 * u, x2: x + 6, y2: y - 6 * v}).forEach(([k, q]) => l.setAttribute(k, q)); g.appendChild(l); }); live.six[i].x = g; } });
  arrow(52, 86); arrow(254, 292); arrow(460, 494); add(rc.circle(527, 106, 56, o({fill: HATCH, fillStyle: "solid"}))); live.bill = make("circle", {cx: 527, cy: 106, r: 27, fill: RED, opacity: 0}); live.sum = word(527, 112, "E", 19, INK); word(527, 190, "energy");
  live.link = make("path", {d: "M50 158 C 70 168, 84 118, 104 96", fill: "none", stroke: BLUE, "stroke-width": 2.4, "stroke-dasharray": 90, "stroke-dashoffset": 90, "stroke-linecap": "round"});
  for (let i = 0; i < 7; i++) live.dots.push(make("circle", {cx: 0, cy: 106, r: 3.6, fill: BLUE, opacity: 0})); return live;
}
let flows = [];
function wires(p, s) {
  const L = flows[p], on = k => smooth(s.sig - k), eye = on(.4), op = (e, v) => e.setAttribute("opacity", v.toFixed(3)); L.tok.forEach(e => op(e, on(-.6))); L.head.forEach(e => op(e, eye)); L.link.setAttribute("stroke-dashoffset", (90 * (1 - eye)).toFixed(1));
  L.six.forEach((q, i) => { const gone = p ? smooth((s.t - EDIT - i * .22) / .25) : 0; if (q.x) op(q.x, gone); op(q.f, clamp(Math.abs(s.fire[i]) / 6, 0, 1) * on(q.b ? 3.6 : 1.6) * (p ? 0 : 1)); });
  const pay = p ? 0 : on(5);   // what the six add to this atom, eV
  op(L.bill, pay); L.sum.setAttribute("fill", pay > .5 ? PAPER : INK); L.sum.textContent = on(5) > .5 ? (p ? "+0" : "+5") : "E";
  const gaps = [[52, 84], [160, 178], [254, 290], [366, 384], [460, 492]]; L.dots.forEach((e, i) => { const g = gaps[i % 5], k = i % 5, u = (s.t * 1.1 + i * .37) % 1, hot = !p && k > 0 && on(k === 1 ? 1.2 : k + .2) > .5 && (k === 2 || k === 4); if (i > 4) { op(e, 0); return; } e.setAttribute("cx", lerp(g[0], g[1], u).toFixed(1)); e.setAttribute("fill", hot ? RED : BLUE); op(e, on(-1) * Math.sin(Math.PI * u)); });
}

// ---------------------------------------------------------------- play
let cur = 0, last = 0, raf = 0, playing = false;
function frame(t) { if (!flows.length) return; [0, 1].forEach(p => { const s = state(p, t); atoms(p, s); wires(p, s); }); }
function tick(ts) { if (!playing) return; cur = Math.min(DUR, cur + clamp((ts - last) / 1000, 0, .1)); last = ts; frame(cur); if (cur < DUR) raf = requestAnimationFrame(tick); else playing = false; }
function play(t = 0) { cancelAnimationFrame(raf); cur = t; playing = true; last = performance.now(); raf = requestAnimationFrame(tick); }
el("replay").addEventListener("click", () => play());
(document.fonts ? Promise.all(["16px Virgil", "500 20px JBM"].map(f => document.fonts.load(f))) : Promise.resolve()).catch(() => 0).then(() => {
  flows = [flow(0), flow(1)]; size(); frame(0); const ro = new ResizeObserver(() => { size(); frame(cur); }); ro.observe(el("m0")); window.__hero = {seek: t => { playing = false; cur = t; frame(t); }, duration: () => DUR};
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { cur = DUR; frame(DUR); return; }
  const io = new IntersectionObserver(es => { if (es[0].isIntersecting && cur === 0 && !playing) play(); }, {threshold: .2}); io.observe(el("m0"));
});
}
