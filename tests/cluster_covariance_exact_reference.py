#!/usr/bin/env python3
"""Independent exact-rational CR0/CR1 references, not a production solver.

Small exact Gram inversion is deliberate in this oracle. Production must not
form normal equations. Compare grouped scores with independent ordered
within-label row-influence pairs, and test congruence and rank conditions.
"""
from fractions import Fraction as F
from random import Random


def transpose(a):
    return list(map(list, zip(*a)))


def matmul(a, b):
    return [[sum((x*y for x, y in zip(row, col)), F(0))
             for col in transpose(b)] for row in a]


def inverse(m):
    n = len(m)
    a = [[F(x) for x in row] + [F(i == j) for j in range(n)]
         for i, row in enumerate(m)]
    for j in range(n):
        k = next((k for k in range(j, n) if a[k][j]), None)
        if k is None:
            return None
        a[j], a[k] = a[k], a[j]
        v = a[j][j]
        a[j] = [x/v for x in a[j]]
        for i in range(n):
            if i != j:
                v = a[i][j]
                a[i] = [x-v*y for x, y in zip(a[i], a[j])]
    return [row[n:] for row in a]


def rank(a):
    a = [[F(x) for x in row] for row in a]
    m, n = len(a), len(a[0])
    k = 0
    for col in range(n):
        i = next((i for i in range(k, m) if a[i][col]), None)
        if i is None:
            continue
        a[k], a[i] = a[i], a[k]
        piv = a[k][col]
        a[k] = [x/piv for x in a[k]]
        for i in range(k+1, m):
            v = a[i][col]
            a[i] = [x-v*y for x, y in zip(a[i], a[k])]
        k += 1
    return k


def cr1_factor(n, p, groups):
    g = len(set(groups))
    if n <= p or g <= 1:
        raise ValueError("CR1 requires n>p and at least two groups")
    return F(g, g-1)*F(n-1, n-p)


def multiply_scalar(a, s):
    return [[s*x for x in row] for row in a]


def cluster_covariance(x, e, groups):
    """Independent reference for full-column-rank, finite rational data."""
    x = [[F(v) for v in row] for row in x]
    e = list(map(F, e))
    n, p = len(x), len(x[0])
    h = inverse(matmul(transpose(x), x))
    if h is None:
        return None, None
    a = {}
    for i, label in enumerate(groups):
        score = a.setdefault(label, [F(0)]*p)
        for j in range(p):
            score[j] += x[i][j]*e[i]
    s = matmul(transpose(list(a.values())), list(a.values()))
    c = matmul(matmul(h, s), h)
    # Independent ordered row-influence-pair formula: do not aggregate groups.
    z = matmul(x, h)
    ref = [[sum((z[i][a]*e[i]*z[j][b]*e[j]
                 for i in range(n) for j in range(n) if groups[i] == groups[j]), F(0))
            for b in range(p)] for a in range(p)]
    assert c == ref
    assert c == transpose(c)
    assert rank(c) <= min(p, len(set(groups)))
    if all(v == 0 for row in matmul(transpose(x), [[v] for v in e]) for v in row):
        assert rank(c) <= min(p, len(set(groups))-1)
    return c, a


def assert_value_error(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("expected undefined CR1 degrees of freedom")


def fixtures():
    x = [[1, k] for k in [-2, -1, 0, 1, 2]]
    e = [1, -2, 2, -2, 1]
    g = [17, 17, 908, 908, 2]
    c, s = cluster_covariance(x, e, g)
    assert s == {17: [F(-1), F(0)], 908: [F(0), F(-2)], 2: [F(1), F(2)]}
    assert c == [[F(2, 25), F(1, 25)], [F(1, 25), F(2, 25)]]
    assert cr1_factor(5, 2, g) == 2
    assert multiply_scalar(c, cr1_factor(5, 2, g)) == [[F(4, 25), F(2, 25)], [F(2, 25), F(4, 25)]]
    assert cluster_covariance(x, e, list(range(5)))[0] == [[F(14, 25), F(0)], [F(0), F(4, 25)]]
    assert cr1_factor(5, 2, list(range(5))) == F(5, 3)  # singleton CR1 == HC1
    # Noncontiguous sparse unsigned labels, arbitrary row permutation.
    ix = [0, 4, 2, 1, 3]
    assert cluster_covariance([x[i] for i in ix], [e[i] for i in ix],
                              [g[i]+2**60 for i in ix])[0] == c
    assert cluster_covariance(x, e, [0]*5)[0] == [[F(0), F(0)], [F(0), F(0)]]
    assert_value_error(lambda: cr1_factor(5, 2, [0]*5))
    # Supplied residual need not be from an OLS stationary point; purely descriptive.
    assert cluster_covariance([[1], [1]], [1, 1], [4, 4])[0] == [[F(1)]]
    # Full rank n=p, algebraic CR0 exists, CR1 undefined.
    assert cluster_covariance([[1, 0], [0, 1]], [1, 2], [4, 5])[0] == [[F(1), F(0)], [F(0), F(4)]]
    assert_value_error(lambda: cr1_factor(2, 2, [4, 5]))
    assert cluster_covariance([[1, 1], [2, 2], [3, 3]], [1, 2, 3], [0, 1, 1])[0] is None
    assert cluster_covariance(x, [0]*5, g)[0] == [[F(0), F(0)], [F(0), F(0)]]
    print("dense stationary CR0=[[2,1],[1,2]]/25; CR1=2*CR0; singleton HC0/HC1 identity; 1-group/n=p/rank/zero-score controls PASS")

    m = 2**53
    x = [[1, 0]]*4 + [[0, 1]]*4
    e = [m, 1, -m, -1, m, -1, -m, 1]
    g = [9, 9, 9, 1, 9, 9, 9, 1]
    c, s = cluster_covariance(x, e, g)
    assert s == {9: [F(1), F(-1)], 1: [F(-1), F(1)]}
    assert c == [[F(1, 8), -F(1, 8)], [-F(1, 8), F(1, 8)]]
    assert cr1_factor(8, 2, g) == F(7, 3)
    print("ordinary group-score severe cancellation CR0=[[1,-1],[-1,1]]/8; exact covariance rank1 despite design rank2 PASS")

    for exp in (53, 500, 900):
        m = 2**exp
        gs = [(m, m), (m, -m), (-m, m), (-m, -m), (1, 1), (-1, -1)]
        x = [[1, 0], [0, 1]]*6
        e = [a for pair in gs for a in pair]
        g = [k for k in range(6) for _ in range(2)]
        c, _ = cluster_covariance(x, e, g)
        d = F(4*m*m+2, 36)
        assert c == [[d, F(1, 18)], [F(1, 18), d]]
        t = [[F(2)**450, F(0)], [F(0), F(2)**-450]]
        dc, _ = cluster_covariance(matmul(x, t), e, g)
        ti = inverse(t)
        assert dc == matmul(matmul(ti, c), transpose(ti)) and dc[0][1] == F(1, 18)
        # Group score itself has an unrepresentable trailing +1 or -1. Collapsing
        # each exact score to one float before Gram makes the surviving cross term vanish.
        x = [[1, 0], [1, 0], [0, 1]]*4
        e = [m, 1, 1, -m, -1, -1, m, 0, -1, -m, 0, 1]
        g = [k for k in range(4) for _ in range(3)]
        c, s = cluster_covariance(x, e, g)
        assert s == {0:[F(m+1),F(1)],1:[F(-m-1),F(-1)],2:[F(m),F(-1)],3:[F(-m),F(1)]}
        d0 = F(2*(m+1)**2+2*m*m, 64)
        assert c == [[d0, F(1, 16)], [F(1, 16), F(1, 4)]]
        rounded = [[F(float(v)) for v in row] for row in s.values()]
        if exp >= 53:
            assert matmul(transpose(rounded), rounded)[0][1] == 0
        print(f"M=2^{exp}: signed pair cancellation cross=1/18; recoded cross=1/18; retained group-tail cross=1/16 vs rounded-score cross=0 PASS")
    # Zero original design rows contribute nothing even with very large residuals.
    x = [[1, 0], [0, 1], [0, 0], [1, 0], [0, 1]]
    e = [1, 2, 2**900, -1, -2]
    c, _ = cluster_covariance(x, e, [7, 7, 9, 8, 8])
    assert c == [[F(1, 2), F(1)], [F(1), F(2)]]
    print("zero-design row huge residual ignored in score only; exact rank-one covariance PASS")


def reviewed_fixtures():
    # True QR pivot in dense design; exact recoding covariance congruence.
    x = [[1, 1], [1, 1], [0, 1], [0, 1]]
    e, g = [1, -1, 2, -2], [9, 7, 9, 7]
    c, _ = cluster_covariance(x, e, g)
    assert c == [[F(1, 2), F(-1)], [F(-1), F(2)]]
    assert cr1_factor(4, 2, g) == 3
    t = [[F(2)**500, F(0)], [F(0), F(2)**-500]]
    ci, _ = cluster_covariance(matmul(x, t), e, g)
    assert ci == matmul(matmul(inverse(t), c), transpose(inverse(t))) and ci[0][1] == -1
    # Tiny shared score support; physical recoding rescues its covariance.
    d = F(2)**-1074
    x = [[F(2)**-1000, F(0)], [F(0), F(2)**-1000]]*3
    c, _ = cluster_covariance(x, [1, 0, 0, 1, d, d], [0, 0, 1, 1, 2, 2])
    assert c[0][1] == F(2)**-148/9
    assert c[0][0] > F(2)**1024
    # Exact half-minimum-subnormal boundaries for SE (squared inequalities).
    c, _ = cluster_covariance([[1], [1]], [d, -d], [0, 1])
    assert c[0][0] == d*d/2 and d*d/4 < c[0][0] < d*d
    assert c[0][0]*cr1_factor(2, 1, [0, 1]) == d*d
    c, _ = cluster_covariance([[1]]*4, [d, 0, -d, 0], [0, 0, 1, 1])
    assert c[0][0] == d*d/8 < d*d/4
    assert c[0][0]*cr1_factor(4, 1, [0, 0, 1, 1]) == d*d/4
    # Irreversible scaling loses a finite physically relevant covariance.
    c, _ = cluster_covariance([[F(2)**100], [d]], [0, F(2)**1023], [0, 1])
    assert F(2)**-503 < c[0][0] < F(2)**-501
    print("reviewed exact dense pivot/CR1/recoding, tiny overlap 2^-148/9, squared SE ties, and finite lost-scale covariance PASS")


def seeded():
    rng = Random(170431)
    for case in range(256):
        p = 1+case % 3
        n = p+3+case % 4
        x = [[rng.randint(-4, 4) for _ in range(p)] for _ in range(n)]
        for i in range(p):
            x[i] = [int(i == j) for j in range(p)]  # exact full rank
        e = [F(rng.randint(-9, 9), rng.randint(1, 4)) for i in range(n)]
        g = [rng.randrange(4) for i in range(n)]
        g[0], g[1] = 1, 0
        c, _ = cluster_covariance(x, e, g)
        ix = list(range(n))
        rng.shuffle(ix)
        d, _ = cluster_covariance([x[i] for i in ix], [e[i] for i in ix],
                                  [17+23*g[i] for i in ix])
        assert c == d
        t = [[F(i == j) if j <= i else F(rng.randint(-2, 2)) for j in range(p)] for i in range(p)]
        ti = inverse(t)
        d, _ = cluster_covariance(matmul(x, t), e, g)
        assert d == matmul(matmul(ti, c), transpose(ti))
        for v in ([[int(i == j) for i in range(p)] for j in range(p)]
                  + [[rng.randint(-3, 3) for _ in range(p)] for _ in range(4)]):
            assert matmul(matmul([v], c), transpose([v]))[0][0] >= 0
        # Exact CR1 factor and singleton relation under arbitrary supplied residuals.
        assert cr1_factor(n, p, list(range(n))) == F(n, n-p)
        assert cr1_factor(n, p, g) > 0
    print("256 seeded exact Fraction group-vs-row-pair, label/row permutation, parameter congruence, PSD and CR1 identity references PASS")


if __name__ == '__main__':
    fixtures()
    reviewed_fixtures()
    seeded()
