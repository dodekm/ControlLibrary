#!/usr/bin/env python3
"""Independent exact rational identities for proposed matrix-free pivoted Cholesky.

No ControlLibrary or floating eigensolver. Floating values appear only as
explicitly represented candidate factors and binary64 range witnesses; all
matrix references/check comparisons are Fraction arithmetic.
"""
from fractions import Fraction as F
from random import Random
import math


def mat(rows):
    return [[F(v) for v in row] for row in rows]


def zeros(n, m):
    return [[F(0) for _ in range(m)] for _ in range(n)]


def eye(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def tr(a):
    return sum((a[i][i] for i in range(len(a))), F(0))


def trans(a):
    return list(map(list, zip(*a)))


def mm(a, b):
    return [[sum((x*y for x, y in zip(row, col)), F(0)) for col in trans(b)] for row in a]


def minus(a, b):
    return [[x-y for x, y in zip(row, other)] for row, other in zip(a,b)]


def scale(a, s):
    return [[s*x for x in row] for row in a]


def inverse(a):
    k = len(a)
    t = [row[:] + eye(k)[i] for i,row in enumerate(a)]
    for i in range(k):
        p = next(j for j in range(i,k) if t[j][i])
        t[i], t[p] = t[p], t[i]
        d = t[i][i]
        t[i] = [v/d for v in t[i]]
        for j in range(k):
            if i != j:
                c = t[j][i]
                t[j] = [x-c*y for x,y in zip(t[j], t[i])]
    return [row[k:] for row in t]


def psd(a):
    # Independent exact nonpivoted PSD Schur recursion; zero diagonal requires
    # its complete off-diagonal row zero. No floating cutoff or determinant.
    a = [r[:] for r in a]
    for k in range(len(a)):
        d = a[k][k]
        if d < 0: return False
        if d == 0:
            if any(a[k][j] for j in range(k+1,len(a))): return False
            continue
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                a[i][j] -= a[i][k]*a[k][j]/d
    return True


def schur(a, cap):
    # Ideal exact pivoted algorithm in residual-matrix form, no sqrt or L.
    # Independent direct Nystrom reference checked at every accepted prefix.
    n = len(a)
    r = [row[:] for row in a]
    p = []
    prefixes = []
    for _ in range(cap):
        i = min((j for j in range(n) if j not in p), key=lambda j: (-r[j][j],j), default=None)
        if i is None or r[i][i] <= 0: break
        assert all(r[j][j] >= 0 for j in range(n))
        col = [row[i] for row in r]
        d = col[i]
        r = [[r[u][v]-col[u]*col[v]/d for v in range(n)] for u in range(n)]
        p.append(i)
        c = [[row[j] for j in p] for row in a]
        w = [[a[i][j] for j in p] for i in p]
        direct = minus(a, mm(mm(c,inverse(w)),trans(c)))
        assert direct == r
        assert psd(r)
        assert psd(minus(scale(eye(n),tr(r)),r))
        assert all(r[j][k] == 0 for j in p for k in range(n))
        prefixes.append((tuple(p),tr(r),tuple(r[i][i] for i in range(n))))
    return p,r,prefixes


def norm1_entries(a):
    # Sum absolute entries is a rational upper bound on Frobenius norm.
    return sum((abs(x) for row in a for x in row), F(0))


def conditional_bound(a, l, p):
    """Use direct exact Nystrom and exact PSD checks to validate theorem.
    Upper estimates deliberately rational sum-of-abs, NOT production bound.
    """
    n, k = len(a), len(p)
    t = [l[i][:] for i in p]
    assert all(t[i][i] > 0 and all(t[i][j] == 0 for j in range(i+1,k)) for i in range(k))
    c = [[row[j] for j in p] for row in a]
    w = [[a[i][j] for j in p] for i in p]
    d = minus(c,mm(l,trans(t)))
    dp = [d[i][:] for i in p]
    q = []
    ti = inverse(t)
    for i in range(k):
        q.append((1+sum((abs(t[i][j])*q[j] for j in range(i)),F(0)))/t[i][i])
        assert sum(abs(x) for x in ti[i]) <= q[i]
    K = sum(q,F(0))
    assert sum(x*x for row in ti for x in row) <= K*K
    rho = K*K*norm1_entries(dp)
    if rho >= 1: return None
    assert psd(w)
    e = K*norm1_entries(d)
    h = norm1_entries(l)
    z = h+e
    delta = rho*z*z/(1-rho)+2*h*e+e*e
    direct = mm(mm(c,inverse(w)),trans(c))
    ll = mm(l,trans(l))
    E = minus(direct,ll)
    assert abs(tr(E)) <= delta
    assert psd(minus(scale(eye(n),delta),E))
    assert psd(minus(scale(eye(n),delta),scale(E,-1)))
    assert psd(minus(a,direct))
    residual = minus(a,ll)
    upper = tr(residual)+2*delta
    assert upper >= 0
    assert psd(minus(scale(eye(n),upper),residual))
    assert psd(minus(scale(eye(n),upper),scale(residual,-1)))
    return rho,delta,upper,tr(residual)


def gram(x): return mm(x,trans(x))

# Exact physical rank1 and tied rank2 factors, plus diagonal prefix.
v = mat([[2],[-1],[F(1,2)]])
a = gram(v)
p,r,refs = schur(a,3)
assert p == [0] and tr(r) == 0
assert conditional_bound(a,v,p) == (0,0,0,0)
x = mat([[2,0],[1,1],[0,2],[1,-1]])
a = gram(x)
p,r,refs = schur(a,4)
assert p == [0,2] and tr(r) == 0 and refs[0][1] == 6
assert conditional_bound(a,x,p) == (0,0,0,0)
a = mat([[9,0,0],[0,4,0],[0,0,1]])
p,r,refs = schur(a,3)
assert p == [0,1,2] and [v[1] for v in refs] == [5,1,0]
for k in range(1,4):
    l = [[F(int(i==j)*(3-j)) for j in range(k)] for i in range(3)]
    assert conditional_bound(a,l,p[:k])[2] == refs[k-1][1]
print('analytic exact pivots rank1=[0], tie rank2=[0,2], diagonal=[0,1,2]; traces=5,1,0')

# Positive-diagonal and hidden-indefinite matrices: PSD cannot be certified
# from a strict subset of queried columns, even with exact local checks.
bad = mat([[1,2],[2,1]])
assert not psd(bad) and bad[0][1]**2 > bad[0][0]*bad[1][1]
hidden = mat([[4,0,0],[0,1,2],[0,2,1]])
indist = mat([[4,0,0],[0,1,0],[0,0,1]])
assert not psd(hidden) and psd(indist)
assert [r[i] for i,r in enumerate(hidden)] == [r[i] for i,r in enumerate(indist)]
assert [r[0] for r in hidden] == [r[0] for r in indist]
assert not psd(mat([[0,1],[1,0]]))
print('indefinite first queried Cauchy violation; hidden trailing block indistinguishable after one query; zero diagonal not certification')

# Floating represented L can overshoot even on true SPD/PSD inputs; raw
# signed trace is NOT a valid numerical spectral error bound.
a = mat([[2]])
l = mat([[F.from_float(math.sqrt(2.0))]])
assert tr(minus(a,gram(l))) < 0
b = conditional_bound(a,l,[0]); assert b and b[2] > 0
print('sqrt(2) represented trace', float(b[3]), 'corrected conditional upper', float(b[2]))
a = eye(2)
eps = F(1,2**40)
l = mat([[1+eps],[0]])
r = minus(a,gram(l))
assert tr(r) < 1 and not psd(minus(scale(eye(2),tr(r)),r))
b = conditional_bound(a,l,[0]); assert b and b[2] >= 1
print('signed trace positive but smaller than spectral residual',float(tr(r)), 'corrected upper',float(b[2]))

rng = Random(20261229)
exact_prefixes = 0
bounds = 0
nonzero_remainder = 0
unresolved = 0
for sample in range(96):
    n = 3 + sample % 4
    rank = 1 + sample % min(3,n)
    x = mat([[F(rng.randrange(-7,8),8) for _ in range(rank)] for _ in range(n)])
    a = gram(x)
    p,r,refs = schur(a,n)
    exact_prefixes += len(refs)
    # Construct represented L in exact pivot order with ordinary rounded sqrt
    # and direct exact rational division; independent theorem still uses only
    # exact represented L. Include deliberate legal structural perturbations.
    l = [[] for _ in range(n)]
    chosen = []
    for k,j in enumerate(p):
        d = a[j][j] - sum((v*v for v in l[j]),F(0))
        if d <= 0: break
        pivot = F.from_float(math.sqrt(float(d)))
        if not pivot: break
        col = []
        for i in range(n):
            if i in chosen: value = F(0)
            elif i == j: value = pivot
            else:
                raw = a[i][j]-sum((u*v for u,v in zip(l[i],l[j])),F(0))
                value = F.from_float(float(raw/pivot))
            # Exact dyadic perturbation only on permitted nonpivot rows.
            if i not in chosen and i != j and (i+sample+k)%3 == 0:
                value += F((-1)**i,2**35)
            col.append(value)
        for i in range(n): l[i].append(col[i])
        chosen.append(j)
        b = conditional_bound(a,l,chosen)
        if b is None: unresolved += 1
        else:
            bounds += 1
            nonzero_remainder += b[1] > 0
# Severe comparison triangle amplification must be unavailable, not clamped.
a = eye(2)
l = mat([[F(1,2**40),0],[0,1]])
assert conditional_bound(a,l,[0,1]) is None
unresolved += 1
assert exact_prefixes >= 180 and bounds >= 180 and nonzero_remainder >= 150
print('seeded exact Schur/PSD/Nystrom prefixes', exact_prefixes,
      'conditional rational represented-factor bounds', bounds,
      'nonzero defects',nonzero_remainder,'unresolved',unresolved)

# Exact scale congruence and loss: even scales preserve factors and trace
# arithmetically; binary64 roundtrip can reject a mixed-scale input honestly.
x = mat([[2,0],[1,1],[0,2],[1,-1]])
a = gram(x)
for e in (-500,-400,0,400,500):
    s = F(2)**(2*e)
    p,r,refs = schur(scale(a,s),4)
    assert p == [0,2] and refs[0][1] == 6*s and tr(r) == 0
# maxdiag 2^1000 and minsub mixed -> even scale destroys represented minsub.
tiny = math.ulp(0.0)
assert math.ldexp(tiny,-1000) == 0.0
# Exact equal rounded pivot ordering, requires exact sign when intervals tie.
# Two residuals 1-(2^-27)^2 and 1 satisfy same rounded nearest binary64.
a0=F(1)-F(1,2**54)
a1=F(1)
assert a0 < a1 and float(a0)==float(a1)
# Actual PSD Gram witness: first pivot (2,0,0) then the rounded-tie rows.
x=mat([[2,0,0],[F(1,2**27),1,0],[0,0,1]])
# Explicit diagonal exactly 1 under PSD via independent rational determinant:
A=mat([[4,F(1,2**26),0],[F(1,2**26),1,0],[0,0,1]])
assert psd(A)
p,r,refs=schur(A,3)
assert p==[0,2,1] and refs[0][2][1]==a0 and refs[0][2][2]==a1
# Product tails below minsub can alter an exact comparison even when both
# residuals materialize identically. Exact scaled nonzero/sign must survive.
eta=F.from_float(tiny)
assert eta*eta > 0 and float(eta*eta)==0.0
print('five exact scale congruences, mixed-scale roundtrip loss, exact pivot alias order [0,2,1], sub-minsub square tail')
print('ALL INDEPENDENT EXACT REFERENCES PASS')
