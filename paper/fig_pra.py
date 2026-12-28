"""Fig. 3 (Clifford couplings in training) and Fig. 5 (scaling, gradients, noise) of the paper,
from results/pra (validation protocol, eight seeds; the learning rate is chosen per setting by mean
validation accuracy), results/rev2/edge.jsonl (single detuned coupling), results/sweep (n=12, L=3 reference runs) and results/noise/noise_sweep.jsonl."""
import json, glob, collections, numpy as np
from common import *
P = RES + 'pra/'
def load(pat, key, d=None):
    g = collections.defaultdict(lambda: collections.defaultdict(dict)); fs = glob.glob((d or P) + pat); assert fs, pat
    for f in fs:
        for l in open(f):
            r = json.loads(l); g[key(r)][r['lr']][r['seed']] = r
    out = {}
    for k, h in g.items():
        full = {lr: v for lr, v in h.items() if len(v) == 8}; assert full, (pat, k)
        b = max(full, key=lambda lr: np.mean([r['best_val'] for r in full[lr].values()]))
        out[k] = np.array([full[b][s]['val_selected_test'] for s in range(8)])
    return out
S = json.load(open(HERE + 'suite.json'))
ref = lambda name, k: np.array(S[f'{name}|{k}']['acc'])
def draw(ax, xs, ys, c, m, lab, ls='-'):
    y = np.array([a.mean() for a in ys]); lo = y - [a.min() for a in ys]; hi = [a.max() for a in ys] - y
    ax.errorbar(xs, y, yerr=[lo, hi], color=c, marker=m, ls=ls, label=lab, capsize=2, elinewidth=.9, mec='white', mew=.5)
def solved(a): return int((a >= .9).sum())
report = {}
# ---------------- Fig. 3 ----------------
C = load('clifford.jsonl', lambda r: (r['n'], r['cfg']['L'], r['k']))
for k in (4, 5, 6): C[(12, 3, k)] = ref('qha_cz', k)
D = load('detune.jsonl', lambda r: round(np.pi / 2 - r['cfg']['zz_fixed'], 3))
D[0.0] = ref('qha_cz', 5)
fig, ax = plt.subplots(1, 2, figsize=(6.02, 2.75), gridspec_kw=dict(width_ratios=[1.2, 1]))
sets = [((12, 3), BLUE, ''), ((12, 4), ORANGE, ''), ((13, 3), AQUA, '//'), ((13, 4), MAG, '//')]
forbid = lambda n, L, k: k % 2 == 1 and (n % 2 == 1 or L <= 3)      # Prop. 1: odd n any L; even n, L<=3
for j, ((n, L), c, h) in enumerate(sets):
    ys = [C[(n, L, k)] for k in (4, 5, 6)]; report[f'clifford n={n} L={L}'] = [f'{a.mean():.2f} ({solved(a)}/8)' for a in ys]
    xs = np.arange(3) + (j - 1.5) * .2; v = [solved(a) for a in ys]
    ax[0].bar(xs, v, .18, color=c, hatch=h, edgecolor='white', lw=.5, label=f'$n={n}$, $L={L}$')
    for x, vv, k in zip(xs, v, (4, 5, 6)):
        ax[0].text(x, vv + .15, 'x' if forbid(n, L, k) else str(vv), ha='center', fontsize=8, color=GREY if forbid(n, L, k) else 'black')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['$k=4$', '$k=5$', '$k=6$']); ax[0].set_ylim(0, 9.3); ax[0].set_yticks([0, 2, 4, 6, 8])
ax[0].set_ylabel('supports solved (of 8)'); ax[0].set_title('(a) all couplings $\\pi/2$; x: forbidden by Prop. 1', loc='left')
ax[0].legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, fontsize=8, handlelength=1.2, columnspacing=.8); ax[0].grid(axis='x', visible=False)
ds = sorted(D); ys = [D[d] for d in ds]; report['detune k=5'] = {d: f'{D[d].mean():.2f} ({solved(D[d])}/8)' for d in ds}
X0 = .012; xs = np.array([max(d, X0) for d in ds]); draw(ax[1], xs, ys, BLUE, 'o', 'every coupling')
# single detuned edge (block 2, between r in S and d not in S), results/rev2
E = load('edge.jsonl', lambda r: round(float(r['name'].split('_')[1]), 3), RES + 'rev2/')
E[0.0] = ref('qha_cz', 5); es = sorted(E); report['edge k=5'] = {d: f'{E[d].mean():.2f} ({solved(E[d])}/8)' for d in es}
draw(ax[1], np.array([max(d, X0) for d in es]) * 1.13, [E[d] for d in es], ORANGE, 's', 'one coupling', ls='--')
ax[1].set_xscale('log'); tk = [X0, 0.03, 0.1, 0.3, 0.6, np.pi / 2]
ax[1].set_xticks(tk); ax[1].set_xticklabels(['0', '0.03', '0.1', '0.3', '0.6', '$\\pi/2$'])
ax[1].axhline(.5, color=GREY, lw=.8, ls=':'); ax[1].set_ylim(.4, 1.04); ax[1].set_xlabel('detuning $\\delta$, coupling $\\gamma=\\pi/2-\\delta$')
ax[1].set_title('(b) $n=12$, $L=3$, $k=5$', loc='left'); ax[1].minorticks_off(); ax[1].set_ylabel('test accuracy')
ax[1].legend(loc='upper center', bbox_to_anchor=(.5, -.25), ncol=2, fontsize=8, handlelength=1.8)
fig.tight_layout(); fig.savefig(OUT+'clifford.pdf',bbox_inches='tight',pad_inches=.01)
# ---------------- Fig. 5 ----------------
N = load('scale_n.jsonl', lambda r: (r['n'], r['k']))
for k in (3, 4, 5, 6): N[(12, k)] = ref('qha', k)
Ld = load('scale_L.jsonl', lambda r: r['cfg']['L']); Ld[3] = ref('qha', 4)
T = load('scale_ntrain.jsonl', lambda r: r['n_train'] + r['n_val']); T[2500] = ref('qha', 4)
fig = plt.figure(figsize=(6.02, 4.0)); gs = fig.add_gridspec(2, 6)
ax = [fig.add_subplot(gs[0, 2*i:2*i+2]) for i in range(3)] + [fig.add_subplot(gs[1, :3]), fig.add_subplot(gs[1, 3:])]
for n, c, m in [(10, AQUA, '^'), (12, BLUE, 'o'), (14, ORANGE, 's')]:
    ys = [N[(n, k)] for k in (3, 4, 5, 6)]; report[f'scale n={n}'] = [f'{a.mean():.2f} ({solved(a)}/8)' for a in ys]
    draw(ax[0], np.arange(3, 7) + .05 * (n - 12), ys, c, m, f'$n={n}$')
ax[0].set_xticks([3, 4, 5, 6]); ax[0].set_xlabel('order $k$'); ax[0].set_ylabel('test accuracy'); ax[0].legend(loc='center right', fontsize=8); ax[0].set_title('(a) size', loc='left')
xs = sorted(Ld); draw(ax[1], xs, [Ld[x] for x in xs], BLUE, 'o', None); ax[1].set_xticks(xs); ax[1].set_xlabel('blocks $L$'); ax[1].set_title('(b) depth, $k=4$', loc='left')
report['depth k=4'] = {x: f'{Ld[x].mean():.2f} ({solved(Ld[x])}/8)' for x in xs}
xs = sorted(T); draw(ax[2], xs, [T[x] for x in xs], BLUE, 'o', None); ax[2].set_xscale('log'); ax[2].set_xticks(xs); ax[2].set_xticklabels([str(x) for x in xs], fontsize=7.5)
ax[2].minorticks_off(); ax[2].set_xlabel('training sequences'); ax[2].set_title('(c) data, $k=4$', loc='left')
report['ntrain k=4'] = {x: f'{T[x].mean():.2f} ({solved(T[x])}/8)' for x in xs}
for a in ax[:3]: a.axhline(.5, color=GREY, lw=.8, ls='--'); a.set_ylim(.4, 1.04)
G = [json.loads(l) for l in open(P + 'grad_equal_depth.jsonl')]
for ent, c, m, lab in [('all', BLUE, 'o', 'all-to-all'), ('butterfly', ORANGE, 's', 'butterfly'), ('ring', AQUA, '^', 'ring')]:
    for L, ls in [(3, '-'), (4, '--')]:
        r = sorted([g for g in G if g['ent'] == ent and g['L'] == L], key=lambda g: g['n'])
        if not r: continue
        x = [g['n'] for g in r]; y = [g['var'] for g in r]
        ax[3].plot(x, y, color=c, marker=m, ls=ls, label=lab if L == 3 else None, mec='white', mew=.5, ms=4)
        ax[3].fill_between(x, [g['ci'][0] for g in r], [g['ci'][1] for g in r], color=c, alpha=.15, lw=0)
        report[f'grad {ent} L={L}'] = {g['n']: f"{g['var']:.2e}" for g in r}
ax[3].set_yscale('log'); ax[3].set_xlabel('qubits $n$'); ax[3].set_ylabel('Var$[\\partial_\\theta\\langle Z_1\\rangle]$'); ax[3].legend(fontsize=8, loc='lower left')
ax[3].set_title('(d) gradients', loc='left')
p = sorted((r['p'], r['acc']) for r in map(json.loads, open(RES + 'noise/noise_sweep.jsonl'))); x, y = zip(*p)
ax[4].plot(x, y, color=BLUE, marker='o', mec='white', mew=.5); ax[4].axhline(.5, ls='--', color=GREY, lw=.8); ax[4].set_ylim(.42, 1.04); ax[4].set_ylabel('test accuracy')
ax[4].set_xlabel('depolarizing $p$'); ax[4].set_title('(e) noise, $n=8$', loc='left')
fig.tight_layout(w_pad=.8, h_pad=1.0); fig.savefig(OUT+'ablation.pdf',bbox_inches='tight',pad_inches=.01)
json.dump(report, open(HERE + 'fig_pra_numbers.json', 'w'), indent=1, default=str); print(json.dumps(report, indent=1, default=str))
