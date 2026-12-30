"""Independent exact regression/observability references for finite-record
MOESP-style realization specification. No production solver or external deps.
The model is known to this oracle solely to generate/verify synthetic records.
Fraction elimination provides rank and exact independent nullspace checks.
"""
from fractions import Fraction as F
from math import ldexp, isfinite

def mat(a): return [[F(x) for x in row] for row in a]
def tr(a): return list(map(list,zip(*a)))
def mm(a,b): return [[sum(x*y for x,y in zip(r,c)) for c in zip(*b)] for r in a]
def add(a,b): return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def z(r,c): return [[F(0)]*c for _ in range(r)]
def eye(n): return mat([[i==j for j in range(n)] for i in range(n)])
def rref(a):
    if not a: return [],[],[]
    w=[r[:] for r in a];i=0;cols=[];rows=list(range(len(w)));pivrows=[]
    for j in range(len(w[0])):
        k=next((k for k in range(i,len(w)) if w[k][j]),None)
        if k is None: continue
        w[i],w[k]=w[k],w[i];rows[i],rows[k]=rows[k],rows[i]
        x=w[i][j];w[i]=[y/x for y in w[i]]
        for k in range(len(w)):
            if k!=i:
                x=w[k][j];w[k]=[y-x*t for y,t in zip(w[k],w[i])]
        cols.append(j);pivrows.append(rows[i]);i+=1
        if i==len(w): break
    return w,cols,pivrows
def rank(a): return len(rref(a)[1])
def det(a):
    w=[r[:] for r in a];d=F(1);n=len(w)
    for i in range(n):
        j=next((k for k in range(i,n) if w[k][i]),None)
        if j is None:return F(0)
        if j!=i:w[i],w[j]=w[j],w[i];d=-d
        p=w[i][i];d*=p;w[i]=[v/p for v in w[i]]
        for j in range(i+1,n):
            x=w[j][i];w[j]=[v-x*t for v,t in zip(w[j],w[i])]
    return d
def inv(a):
    n=len(a);w,piv,_=rref([r+e for r,e in zip(a,eye(n))]);assert piv==list(range(n));return [r[n:] for r in w]
def hankel(seq,h):
    j=len(seq)-h+1;d=len(seq[0]);return [[seq[k+l][i][0] for k in range(j)] for l in range(h) for i in range(d)]
def record(A,B,C,D,x0,us):
    U=[mat([[x] for x in u]) for u in us];xs=[];ys=[];x=x0
    for u in U:
        xs.append(x);ys.append(add(mm(C,x),mm(D,u)));x=add(mm(A,x),mm(B,u))
    return U,xs,ys
def exact_nullspace(w,J):
    R,piv,_=rref(w);free=[j for j in range(J) if j not in piv];N=z(J,len(free))
    for j,f in enumerate(free):
        N[f][j]=1
        for i,q in enumerate(piv):N[q][j]=-R[i][f]
    assert all(v==0 for row in mm(w,N) for v in row)
    return N

def fit_design(A,C,U):
    n,p,m=len(A),len(C),len(U[0]);d=n+n*m+p*m
    basis=[r+[F(0)]*(d-n) for r in eye(n)];G=[]
    for k,uk in enumerate(U):
        H=mm(C,basis)
        for a in range(p):
            for b in range(m):H[a][n+n*m+a*m+b]+=uk[b][0]
        G+=H
        if k+1==len(U):break
        basis=mm(A,basis)
        for a in range(n):
            for b in range(m):basis[a][n+a*m+b]+=uk[b][0]
    return G

def analyze(label,A,B,C,D,x0,us,h,held):
    U,xs,ys=record(A,B,C,D,x0,us);Uf=hankel(U,h);Yf=hankel(ys,h);J=len(U)-h+1
    X=tr([tr(x)[0] for x in xs[:J]]);stack=Uf+X;sc=rref(stack)[1]
    N=exact_nullspace(Uf,J);proj=mm(Yf,N);pp=rref(proj)[1]
    # Transparent alternative state coordinates z=Cx, not a demanded solver basis.
    T=C;Ai=mm(mm(T,A),inv(T));Bi=mm(T,B);Ci=mm(C,inv(T));z0=mm(T,x0)
    G=fit_design(Ai,Ci,U);fitrows=rref(tr(G))[1]
    parameters=z0+[ [x] for row in Bi for x in row]+[[x] for row in D for x in row]
    assert mm(G,parameters)==[r for y in ys for r in y]
    _,_,held_y=record(A,B,C,D,x0,held);_,_,held_recode=record(Ai,Bi,Ci,D,z0,held)
    assert held_y==held_recode
    marks=[D,mm(C,B),mm(mm(C,A),B),mm(mm(mm(C,A),A),B)]
    imarks=[D,mm(Ci,Bi),mm(mm(Ci,Ai),Bi),mm(mm(mm(Ci,Ai),Ai),Bi)];assert marks==imarks
    result=dict(U_rank=rank(Uf),stack_rank=rank(stack),stack_det=det([[r[j] for j in sc] for r in stack]),proj_rank=rank(proj),fit_rank=rank(G),fit_det=det([G[j] for j in fitrows]),marks=marks)
    print(label);print('U=',us);print('Y=',[tr(y)[0] for y in ys]);print('ranks and determinants=',result)
    print('projected nullspace independent columns=',[[r[j] for r in proj] for j in pp])
    print('similarity transparent A,B,C,D,x0=',Ai,Bi,Ci,D,z0)
    print('held U=',held,'held Y=',[tr(y)[0] for y in held_y])
    return result

s=analyze('SISO',mat([[F(1,2)]]),mat([[1]]),mat([[2]]),mat([[F(1,4)]]),mat([[F(1,2)]]),
          [(1,),(0,),(2,),(-1,),(0,),(1,),(-2,),(1,)],2,[(0,),(1,),(-1,),(2,),(0,)])
assert (s['U_rank'],s['stack_rank'],s['stack_det'],s['proj_rank'],s['fit_rank'],s['fit_det'])==(2,3,F(1,2),1,3,2)
assert s['marks']==[mat([[F(1,4)]]),mat([[2]]),mat([[1]]),mat([[F(1,2)]])]
m=analyze('MIMO',mat([[F(1,2),F(1,4)],[-F(1,4),F(3,4)]]),mat([[1,F(1,2)],[F(1,4),-1]]),
          mat([[1,F(1,2)],[-F(1,4),1]]),mat([[F(1,4),-F(1,2)],[0,F(1,8)]]),mat([[F(1,2)],[-F(1,4)]]),
          [(1,0),(0,1),(2,-1),(-1,2),(0,-2),(1,1),(-2,0),(1,-1),(0,2),(-1,0),(2,1),(0,-1)],2,
          [(0,0),(1,-1),(-2,1),(0,2),(1,0),(-1,-1)])
assert (m['U_rank'],m['stack_rank'],m['stack_det'],m['proj_rank'],m['fit_rank'],m['fit_det'])==(4,6,F(96425121,4194304),2,10,9)
assert m['marks']==[mat([[F(1,4),-F(1,2)],[0,F(1,8)]]),mat([[F(9,8),0],[0,-F(9,8)]]),
                    mat([[F(17,32),-F(7,16)],[-F(13,64),-F(7,8)]]),mat([[F(11,64),-F(35,64)],[-F(65,256),-F(77,128)]])]
# Nonidentifiable experiment despite full future input row rank.
U,X,Y=record(mat([[0]]),mat([[1]]),mat([[1]]),mat([[0]]),mat([[0]]),[(1,),(0,),(-1,),(0,),(1,),(0,),(-1,),(0,)])
Uf,Yf=hankel(U,2),hankel(Y,2);J=len(U)-1;N=exact_nullspace(Uf,J);assert rank(Uf)==2 and rank(mm(Yf,N))==0
print('full-input-rank but no projected state rank:',rank(Uf),rank(mm(Yf,N)))
# Optional autonomous output-only rank-resolved realization.
y=[mat([[F(1,2)**k+F(1,4)**k]]) for k in range(8)]
assert rank(hankel(y,3))==2
assert rank(hankel([mat([[F(1,2)**k]]) for k in range(8)],3))==1
print('autonomous two-mode rank',rank(hankel(y,3)),'hidden-mode rank',rank(hankel([mat([[F(1,2)**k]]) for k in range(8)],3)))
# Physical unit recoding: y'=2^e_y y, u'=2^e_u u. Exact invariant
# MIMO Markovs gain block multiplier 2^(e_y-e_u); direct D cannot be hidden
# by state-coordinate similarity. SISO exponents -600,+600 produce D'=2^1198.
assert F(1,4)*2**1200==2**1198
try: physical_D=float(F(1,4)*2**1200)
except OverflowError: physical_D=float('inf')
assert not isfinite(physical_D)
assert ldexp(ldexp(1.,-900),-901)==0. # one channel's exact normalization loses nonzero sample
assert ldexp(ldexp(1.,-900),900)==1. # separate representable unit recovery control
print('nonrepresentable physical D=2^1198, exact normalization lost 2^-900 by scaling -901')
# Exact binary-rational controls for natural computed affine underflow.
# These are mathematical references, not an execution of private C++ replay.
eta=F(1,2**1074); half=eta/2
assert float(half)==0. and float(half+half)==float(eta)
assert eta-half-half==0 and float(eta-half-half)==0.
assert F(float(3*eta/2))*2==4*eta and F(float(3*eta/2))*2!=3*eta
print("half-minsub rounds zero, two half-minsub terms sum to minsub, exact cancellation zero, 3*minsub/2 rounds nonzero but is not reversible")
print('All exact independent mathematical references PASS; no C++ implementation tested.')
