"""Proposition 1(a) for real entanglers: with R_Z or R_X encoding, R_Y rotations and CNOT/CZ gates on any
graph the odd Walsh weight of every read-out vanishes; a fixed T gate on every qubit restores it."""
import itertools, functools, numpy as np
np.seterr(all='ignore')                       # spurious BLAS flags on Apple silicon
n = 5; rng = np.random.default_rng(1); I = np.eye(2); H = np.array([[1, 1], [1, -1]]) / 2**.5
X = np.array([[0, 1], [1, 0]]); Z = np.diag([1., -1.]); P0, P1 = np.diag([1, 0]), np.diag([0, 1])
kron = lambda m: functools.reduce(np.kron, m)
ry = lambda t: np.array([[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]])
rz = lambda t: np.diag([np.exp(-.5j*t), np.exp(.5j*t)]); rx = lambda t: np.cos(t/2)*I - 1j*np.sin(t/2)*X
def ctrl(c, t, U):
    a, b = [I]*n, [I]*n; a[c] = P0; b[c] = P1; b[t] = U; return kron(a) + kron(b)
pairs = list(itertools.combinations(range(n), 2)); cube = np.array(list(itertools.product([1, -1], repeat=n)))
graphs = {'path': [(i, i+1) for i in range(n-1)], 'star': [(0, j) for j in range(1, n)], 'all': pairs,
          'random': [pairs[i] for i in rng.permutation(10)[:6]]}
ZW = [np.diag(kron([Z if u == w else I for u in range(n)])) for w in range(n)]
had = np.array([[np.prod(x[list(S)]) for x in cube] for k in range(n+1) for S in itertools.combinations(range(n), k)])
deg = np.array([k for k in range(n+1) for _ in itertools.combinations(range(n), k)])
worst, least = 0, {2: 9, 3: 9, 6: 9}
for enc, (g, E), U, L, T in itertools.product(('rz', 'rx'), graphs.items(), (Z, X), (2, 3, 6), (False, True)):
    V = functools.reduce(lambda a, e: ctrl(*e, U) @ a, E, np.eye(2**n)); p = rng.uniform(0, 2*np.pi, (2, L, n))
    f = []
    for x in cube:
        v = np.eye(2**n)[0].astype(complex)
        for l in range(L):
            v = kron([rz(p[0, l, w]*x[w]) @ H if enc == 'rz' else rx(p[0, l, w]*x[w]) for w in range(n)]) @ v
            v = V @ (kron([(rz(np.pi/4) if T else I) @ ry(p[1, l, w]) for w in range(n)]) @ v)
        f.append([abs(v)**2 @ z for z in ZW])
    odd = ((had @ np.array(f) / 2**n)[deg % 2 == 1]**2).sum()
    if T: least[L] = min(least[L], odd)
    else: worst = max(worst, odd)
print(f'odd Walsh weight: real gates <= {worst:.1e}; with T gates, smallest value over graphs and gates per depth: ' + ', '.join(f'L={k} {v:.1e}' for k, v in least.items()))
assert worst < 1e-28 and min(least[3], least[6]) > 1e-3   # two blocks with CZ on the complete graph and R_X encoding stay near zero
# even-degree graphs of R_ZZ couplings: odd weight at pi/2 and with every coupling detuned by 0.3 rad
ring = [(i, (i+1) % n) for i in range(n)]
for g, E in (('ring', ring), ('complete, n=5', pairs)):
    for d in (0., .3):
        res = []
        for L in (3, 6):
            p = rng.uniform(0, 2*np.pi, (2, L, n)); V = np.exp(-.5j*(np.pi/2-d)*sum(ZW[i]*ZW[j] for i, j in E)); f = []
            for x in cube:
                v = np.eye(2**n)[0].astype(complex)
                for l in range(L):
                    v = kron([ry(p[1, l, w]) for w in range(n)]) @ (V * (kron([rz(p[0, l, w]*x[w]) @ H for w in range(n)]) @ v))
                f.append([abs(v)**2 @ z for z in ZW])
            res.append(((had @ np.array(f) / 2**n)[deg % 2 == 1]**2).sum())
        print(f'R_ZZ {g}, detuning {d}: odd Walsh weight L=3 {res[0]:.1e}, L=6 {res[1]:.1e}')
        assert max(res) < 1e-28 if d == 0 else min(res) > 1e-4
