"""Minimal reproducer: makeQ2aa (same-spin two-hole map) rejects a PHYSICAL 2-RDM.

Run from the V2RDM repo (or with it on PYTHONPATH):
    PYTHONPATH=/path/to/V2RDM  python repro_q2aa_bug.py

It builds the exact, N-representable ground-state 2-RDM of a 4-site Hubbard ring
(half filling, a spin singlet) by exact diagonalization, then asks the repo's own
DQ constraints what Q2aa they imply for that physical state, and checks positivity.

A correct DQG relaxation MUST keep every physical 2-RDM feasible, so the implied
Q2aa must be PSD. Against the current code it is NOT (min eigenvalue ~ -0.186):
the map drops the same-spin two-hole cross terms that fire only when the two
antisymmetric pairs share an index -- impossible at r=2 (one pair), hence invisible
in the 2-site tests, but active for every r>=3. Result: the v2-RDM "lower bound"
comes out ABOVE the exact energy.

Expected output:
    current code : Q2aa(min eig) = -1.86e-01   <<< BUG: physical 2-RDM is infeasible
    fixed  code  : Q2aa(min eig) = +7.03e-04        physical 2-RDM is feasible
"""

import io
import itertools
from contextlib import redirect_stdout
from itertools import combinations

import makeSDPAB
import numpy as np

L = r = 4
bonds = [(i, (i + 1) % L) for i in range(L)]  # ring
Na = Nb = 2  # half filling, singlet
t, U = 1.0, 2.0


# ---- exact ground state ----
def _cc(p, q, occ):
    if q not in occ:
        return 0, None
    o = list(occ)
    s = (-1) ** o.index(q)
    o.remove(q)
    if p in o:
        return 0, None
    pos = sum(1 for x in o if x < p)
    s *= (-1) ** pos
    o.insert(pos, p)
    return s, tuple(o)


basis = [tuple(sorted(u + d)) for u in combinations(range(L), Na) for d in combinations(range(L, 2 * L), Nb)]
ix = {b: i for i, b in enumerate(basis)}
doc = [sum(1 for i in range(L) if i in b and L + i in b) for b in basis]
H = np.zeros((len(basis),) * 2)
for b, occ in enumerate(basis):
    H[b, b] += U * doc[b]
    for i, j in bonds:
        for p, q in [(i, j), (j, i), (L + i, L + j), (L + j, L + i)]:
            s, n = _cc(p, q, occ)
            if s:
                H[ix[n], b] += -t * s
w, v = np.linalg.eigh(0.5 * (H + H.T))
g = v[:, 0]
st = {basis[i]: g[i] for i in range(len(basis)) if abs(g[i]) > 1e-14}


def ap(state, ops):
    s = state
    for kind, orb in reversed(ops):
        out = {}
        for occ, amp in s.items():
            if kind == "a" and orb in occ:
                o = list(occ)
                sg = (-1) ** o.index(orb)
                o.remove(orb)
            elif kind == "c" and orb not in occ:
                o = list(occ)
                pos = sum(1 for x in o if x < orb)
                sg = (-1) ** pos
                o.insert(pos, orb)
            else:
                continue
            k = tuple(o)
            out[k] = out.get(k, 0.0) + sg * amp
        s = out
    return s


def expect(ops):
    s = ap(st, ops)
    return float(sum(g[ix[o]] * a for o, a in s.items() if o in ix))


# ---- exact D-blocks in the repo's index conventions ----
UP = lambda i: i  # noqa: E731
DN = lambda i: L + i  # noqa: E731


def aSymBas(i, j, r):
    n = 0
    for a in range(i):
        n += r - a - 1
    return n + j - i - 1


pairs = list(combinations(range(r), 2))
rA = len(pairs)
D1a = np.array([[expect([("c", UP(i)), ("a", UP(j))]) for j in range(r)] for i in range(r)])
D1b = np.array([[expect([("c", DN(i)), ("a", DN(j))]) for j in range(r)] for i in range(r)])


def D2c(f):
    M = np.zeros((rA, rA))
    for i, j in pairs:
        for k, l in pairs:
            M[aSymBas(i, j, r), aSymBas(k, l, r)] = expect([("c", f(i)), ("c", f(j)), ("a", f(l)), ("a", f(k))])
    return M


D2aa, D2bb = D2c(UP), D2c(DN)
D2ab = np.zeros((r * r, r * r))
for i in range(r):
    for j in range(r):
        for k in range(r):
            for l in range(r):
                D2ab[i * r + j, k * r + l] = expect([("c", UP(i)), ("c", DN(j)), ("a", DN(l)), ("a", UP(k))])

# ---- ask the repo's own constraints what Q2aa they force for this physical state ----
with redirect_stdout(io.StringIO()):
    sdp = makeSDPAB.makeSDPConstraints(("DQ", r, (Na, Nb)))
    A, b, blocks = sdp.makeAB()
si, mp = sdp.startInds, sdp.matParams
x = np.zeros(sdp.numVars)
for nm, M in [("D2aa", D2aa), ("D2ab", D2ab), ("D2bb", D2bb), ("D1a", D1a), ("D1b", D1b)]:
    s = si[nm]
    n = mp[nm][0]
    x[s : s + n * n] = M.reshape(-1)
lo, hi = si["Q2aa"], si["Q2aa"] + mp["Q2aa"][0] ** 2
for rr in range(A.shape[0]):
    nz = np.nonzero(A[rr])[0]
    qc = [c for c in nz if lo <= c < hi and abs(A[rr, c] + 1.0) < 1e-12]
    if len(qc) == 1:
        c = qc[0]
        x[c] = sum(A[rr, cc] * x[cc] for cc in nz if cc != c) - b[rr]
Q2aa = x[lo:hi].reshape(mp["Q2aa"][0], -1)
mineig = np.linalg.eigvalsh(0.5 * (Q2aa + Q2aa.T)).min()

print(f"exact ground-state energy (ED): {float(w[0]):.6f}")
print("physical 2-RDM is N-representable by construction (traces & PSD all hold).")
print(f"Q2aa implied by the repo's DQ constraints: min eigenvalue = {mineig:+.3e}")
if mineig < -1e-6:
    print("  >>> BUG: a PHYSICAL 2-RDM is infeasible (Q2aa not PSD) -> v2-RDM bound is invalid for r>=3.")
else:
    print("  OK: physical 2-RDM is feasible (Q2aa PSD) -> fix is in place.")
