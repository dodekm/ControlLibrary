"""R57 independent exact rational mathematics, not a C++ implementation.
Exact determinants via elimination, inverses via independent Gauss-Jordan,
direct posterior reconstruction, simplex-lattice transfers and exact global
AM-GM ratio inequality. No production code, QR path, or floating timing.
"""
from fractions import Fraction as F
import random

def I(p): return [[F(int(i==j)) for j in range(p)] for i in range(p)]
def trans(A): return [list(row) for row in zip(*A)]
def mm(A,B):
    return [[sum((a*b for a,b in zip(row,col)),F(0)) for col in trans(B)] for row in A]
def dot(a,b): return sum((x*y for x,y in zip(a,b)),F(0))
def mv(A,x): return [dot(row,x) for row in A]
def det(A):
    a=[list(map(F,row)) for row in A];n=len(a);out=F(1)
    for k in range(n):
        pos=next((i for i in range(k,n) if a[i][k]),None)
        if pos is None:return F(0)
        if pos!=k:a[k],a[pos]=a[pos],a[k];out=-out
        pivot=a[k][k];out*=pivot
        for i in range(k+1,n):
            c=a[i][k]/pivot
            for j in range(k+1,n):a[i][j]-=c*a[k][j]
            a[i][k]=0
    return out
def inverse(A):
    n=len(A);a=[list(map(F,row))+eye for row,eye in zip(A,I(n))]
    for k in range(n):
        pos=next(i for i in range(k,n) if a[i][k])
        a[k],a[pos]=a[pos],a[k];d=a[k][k];a[k]=[x/d for x in a[k]]
        for i in range(n):
            if i==k:continue
            c=a[i][k]
            a[i]=[x-c*y for x,y in zip(a[i],a[k])]
    return [row[n:] for row in a]
def precision(R):return mm(trans(R),R)
def make_problem(P,H,sigma=None,scales=None,B=F(1)):
    p=len(P);a=[list(map(F,row)) for row in H]
    sigma=list(map(F,sigma if sigma is not None else [1]*len(H)))
    scales=list(map(F,scales if scales is not None else [1]*p))
    a=[[x*s/sigma[i] for x,s in zip(row,scales)] for i,row in enumerate(a)]
    return [list(map(F,row)) for row in P],a,F(B)
def feasible(w):return all(x>=0 for x in w) and sum(w,F(0))==1
def information(problem,w):
    P,a,B=problem;assert feasible(w)
    return [[P[r][s]+B*sum((x*row[r]*row[s] for x,row in zip(w,a)),F(0))
             for s in range(len(P))] for r in range(len(P))]
def evaluate(problem,w):
    P,a,B=problem;M=information(problem,w);Mi=inverse(M);d=det(M)
    assert d>0
    y=[mv(Mi,row) for row in a]
    g=[B*dot(row,v) for row,v in zip(a,y)]
    G=max(g)-dot(w,g);assert G>=0
    return d,g,G,y
def ratio_coeff(problem,w,i,j):
    d,g,G,y=evaluate(problem,w);_,a,B=problem
    p,q=g[j],g[i];c=B*dot(a[j],y[i]);D=p*q-c*c
    assert D>=0
    return d,p-q,D
def move(w,i,j,t):
    v=w[:];v[i]-=t;v[j]+=t;assert feasible(v);return v
def optimum_step(w,i,j,diff,D):
    assert diff>=0
    return min(w[i],diff/(2*D)) if D else w[i] if diff else F(0)
def check_line(problem,w,i,j):
    d,diff,D=ratio_coeff(problem,w,i,j);assert diff>=0
    t=optimum_step(w,i,j,diff,D)
    best=det(information(problem,move(w,i,j,t)))
    assert best/d==1+t*diff-t*t*D
    for s in [F(0),w[i]/3,w[i]/2,w[i],t]:
        direct=det(information(problem,move(w,i,j,s)))
        assert direct/d==1+s*diff-s*s*D
        assert best>=direct
    if 0<t<w[i]:assert diff-2*t*D==0
    if t==w[i]:assert diff-2*t*D>=0
    return t,best
def check_gap(problem,w,v):
    a,_,gap,_=evaluate(problem,w);b=det(information(problem,v));p=len(problem[0])
    assert b/a<=(1+gap/p)**p
def wmass(masses,Q):
    assert all(x>=0 for x in masses) and sum(masses)==Q
    return [F(x,Q) for x in masses]
def neigh(t,Q,limit):
    x=t*Q;lo=x.numerator//x.denominator
    return sorted(set([min(limit,max(0,lo)),min(limit,max(0,lo+(x.denominator!=1)))]))
def small_lattice_check(problem,masses,Q):
    w=wmass(masses,Q);_,g,_,_=evaluate(problem,w)
    j=max(range(len(g)),key=lambda k:(g[k],-k))
    i=min((k for k,x in enumerate(masses) if x),key=lambda k:(g[k],k))
    if i==j:return
    d,diff,D=ratio_coeff(problem,w,i,j)
    t=optimum_step(w,i,j,diff,D)
    opts=neigh(t,Q,masses[i]);assert opts
    def d_at(k):return det(information(problem,move(w,i,j,F(k,Q))))
    best=max(d_at(k) for k in opts)
    assert best==max(d_at(k) for k in range(masses[i]+1))
def exact_lattice_reference(problem,Q=1<<53,tol=F(1,10**12),cap=200):
    m=len(problem[1]);q,r=divmod(Q,m)
    masses=[q+(i<r) for i in range(m)];moves=0
    for _ in range(cap+1):
        w=wmass(masses,Q)
        d,g,gap,_=evaluate(problem,w)
        if gap<=tol:return w,d,gap,moves,'gap'
        if moves==cap:return w,d,gap,moves,'cap'
        j=max(range(m),key=lambda k:(g[k],-k));i=min((k for k,x in enumerate(masses) if x),key=lambda k:(g[k],k))
        assert i!=j and g[j]>g[i]
        _,diff,D=ratio_coeff(problem,w,i,j)
        t=optimum_step(w,i,j,diff,D)
        opts=neigh(t,Q,masses[i])
        ranked=sorted([(det(information(problem,move(w,i,j,F(k,Q)))),k) for k in opts],key=lambda item:(-item[0],item[1]))
        value,k=ranked[0]
        if k==0 or value<=d:return w,d,gap,moves,'lattice_unresolved'
        masses[i]-=k;masses[j]+=k;moves+=1
    raise AssertionError("unreachable")
# Exact closed-form anchors.
diagonal=make_problem(I(2),[[2,0],[0,1]])
w=[F(7,8),F(1,8)]
assert evaluate(diagonal,w)[:3]==(F(81,16),[F(8,9),F(8,9)],F(0))
t,best=check_line(diagonal,[F(1,2),F(1,2)],1,0);assert t==F(3,8) and best==F(81,16)
assert exact_lattice_reference(diagonal,tol=F(0))==(w,F(81,16),F(0),1,'gap')
coupled=make_problem(I(2),[[5,0],[3,4],[3,-4]])
wc=[F(7,32),F(25,64),F(25,64)]
assert information(coupled,wc)==[[F(27,2),F(0)],[F(0),F(27,2)]]
assert evaluate(coupled,wc)[:3]==(F(729,4),[F(50,27)]*3,F(0))
# Multiple exact distinct optimum weights, same information.
dup=make_problem(I(2),[[1,0],[1,0],[0,1]])
for a in [F(0),F(1,8),F(1,4),F(1,2)]:
    vv=[a,F(1,2)-a,F(1,2)]
    assert evaluate(dup,vv)[:3]==(F(9,4),[F(2,3)]*3,F(0))
rankdef=make_problem(I(2),[[2,0],[1,0],[0,0]])
assert evaluate(rankdef,[F(1),F(0),F(0)])[:3]==(F(5),[F(4,5),F(1,5),F(0)],F(0))
noise=make_problem([[F(4)]],[[1],[1],[-1]],sigma=[2,1,1],scales=[3],B=2)
for v in [[F(0),F(1),F(0)],[F(0),F(0),F(1)]]:
    d,g,gap,_=evaluate(noise,v);assert d==22 and g==[F(9,44),F(9,11),F(9,11)] and gap==0
zero=make_problem([[2,1],[1,3]],[[4,2],[-1,3]],B=0)
assert evaluate(zero,[F(1,3),F(2,3)])[:3]==(F(5),[F(0),F(0)],F(0))
zeros=make_problem(I(2),[[0,0],[0,0]],B=5)
assert evaluate(zeros,[F(1,2),F(1,2)])[:3]==(F(1),[F(0),F(0)],F(0))
# Congruence recoding: arbitrary upper rational prior R, known noise, scales.
prior=precision([[2,F(1,2)],[0,F(3,2)]])
problem=make_problem(prior,[[1,3],[2,-1],[-2,4]],sigma=[2,3,1],scales=[F(1,2),2],B=F(5,2))
weights=[F(1,4),F(1,4),F(1,2)]
P,a,B=problem;d,g,G,_=evaluate(problem,weights)
for k in [-900,-400,0,400,900]:
    T=[[F(2)**k,F(0)],[F(0),F(2)**(-k)]]
    rec=(mm(mm(trans(T),P),T),mm(a,T),B)
    dd,gg,GG,_=evaluate(rec,weights)
    assert dd/det(rec[0])==d/det(P) and gg==g and GG==G
# Near-collinear represented binary64 directions: exact D positive,
# conventional floating p*q - c*c may lose its sign.
near=make_problem(I(2),[[1,1],[1,1+F(2)**-52]])
dd,df,D=ratio_coeff(near,[F(1,2),F(1,2)],0,1)
assert D>0 and df>0
_,gg,_,yy=evaluate(near,[F(1,2),F(1,2)])
cc=dot(near[1][1],yy[0]);float_D=float(gg[1])*float(gg[0])-float(cc)**2
# Non-dyadic optimum: exact continuous gap remains positive for either
# adjacent Q=2^53 mass. Don't relabel lattice stagnation as global success.
nondyadic=make_problem(I(2),[[2,0],[0,3]])
target=F(31,72);Q=1<<53
assert evaluate(nondyadic,[target,1-target])[2]==0
adj=neigh(target,Q,Q)
assert len(adj)==2 and all(evaluate(nondyadic,[F(k,Q),1-F(k,Q)])[2]>0 for k in adj)
w_nd,d_nd,g_nd,m_nd,status_nd=exact_lattice_reference(nondyadic,tol=F(0))
assert status_nd=='lattice_unresolved' and g_nd>0
# Coupled exact vertex exchange from exact represented uniform masses,
# independently reconstructed objective and actual global mathematical gap.
w_c,d_c,g_c,m_c,status_c=exact_lattice_reference(coupled)
assert status_c=='gap' and g_c<=F(1,10**12)
assert all(abs(a-b)<F(1,10**11) for a,b in zip(w_c,wc))
assert exact_lattice_reference(coupled,cap=0)[4]=='cap'
# Seeded independent rational cases, small lattice exhaustive line checks,
# and stronger determinant-ratio AM-GM global gap inequality.
rng=random.Random(20261230);cases=0;gap_cases=0;line_checks=0;grid_checks=0
for k in range(256):
    p=rng.randint(1,4);m=rng.randint(2,6)
    R=[[F(0) if c<r else F(rng.randint(1,5),rng.randint(1,4)) if c==r else F(rng.randint(-3,3),rng.randint(1,4))
        for c in range(p)] for r in range(p)]
    P=precision(R)
    H=[[F(rng.randint(-5,5),rng.randint(1,4)) for _ in range(p)] for _ in range(m)]
    prob=make_problem(P,H,sigma=[F(rng.randint(1,4),rng.randint(1,4)) for _ in range(m)],
                      scales=[F(rng.randint(1,4),rng.randint(1,4)) for _ in range(p)],B=F(rng.randint(0,5),rng.randint(1,3)))
    mass=[0]*m
    for _ in range(32):mass[rng.randrange(m)]+=1
    w0=wmass(mass,32);_,scores,gap,_=evaluate(prob,w0)
    for _ in range(4):
        mmass=[0]*m
        for __ in range(32):mmass[rng.randrange(m)]+=1
        check_gap(prob,w0,wmass(mmass,32));gap_cases+=1
    j=max(range(m),key=lambda x:(scores[x],-x))
    i=min((x for x in range(m) if mass[x]),key=lambda x:(scores[x],x))
    if i!=j:
        check_line(prob,w0,i,j);line_checks+=5
        small_lattice_check(prob,mass,32);grid_checks+=1
    elif gap!=0:raise AssertionError("nonzero gap with same min/max active")
    cases+=1
print("R57 independent rational determinant/gradient/AM-GM/vertex exchange reference (no C++ implementation)")
print("diagonal exact weights 7/8,1/8 det",F(81,16),"scores",F(8,9),"single exact exchange")
print("coupled exact weights 7/32,25/64,25/64 det",F(729,4),"scores",F(50,27))
print("coupled 2^53 integer-mass exact reference",status_c,"moves",m_c,"gap approx",float(g_c),"det approx",float(d_c))
print("duplicate four exact optimum splits; rank-def prior SPD; p=1 known noise, B=0, zero rows exact")
print("prior/sensitivity congruence invariant 5 dyadic recodes k=-900,-400,0,400,900")
print("near-collinear D exact positive approx",float(D),"ordinary rounded p*q-c^2",float_D)
print("non-dyadic optimum 31/72 both adjacent representable masses gap>0; exact reference",status_nd,"moves",m_nd,"gap approx",float(g_nd))
print(cases,"seeded exact problems;",gap_cases,"independent rational AM-GM gap bounds;",line_checks,"rank-two line points;",grid_checks,"exhaustive small-lattice maxima")
