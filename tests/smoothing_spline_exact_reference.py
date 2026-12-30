#!/usr/bin/env python3
"""Independent exact rational natural smoothing spline witnesses.

This is a small mathematical reference, not a production solver. Compare
reduced Q/R equations against a full local cubic constraint system, directly
integrated curvature bilinear form, and dense exact primal solution.
"""
from fractions import Fraction as F
from random import Random


def transpose(a):
    return list(map(list, zip(*a)))


def mm(a,b):
    return [[sum((x*y for x,y in zip(r,c)),F(0)) for c in transpose(b)] for r in a]


def mv(a,b):
    return [sum((x*y for x,y in zip(r,b)),F(0)) for r in a]


def solve(a,b):
    n=len(a)
    t=[[F(v) for v in r]+[F(z)] for r,z in zip(a,b)]
    for j in range(n):
        k=next(k for k in range(j,n) if t[k][j])
        t[j],t[k]=t[k],t[j]
        v=t[j][j]
        t[j]=[x/v for x in t[j]]
        for i in range(n):
            if i!=j:
                v=t[i][j]
                t[i]=[x-v*y for x,y in zip(t[i],t[j])]
    return [r[-1] for r in t]


def reduced(x,y,w,lam):
    n=len(x);h=[x[i+1]-x[i] for i in range(n-1)];m=n-2
    if m==0:
        return list(y),[F(0),F(0)]
    q=[[F(0)]*m for _ in range(n)]
    r=[[F(0)]*m for _ in range(m)]
    for j in range(m):
        q[j][j]=1/h[j]
        q[j+1][j]=-1/h[j]-1/h[j+1]
        q[j+2][j]=1/h[j+1]
        r[j][j]=(h[j]+h[j+1])/3
        if j+1<m:r[j][j+1]=r[j+1][j]=h[j+1]/6
    b=mm(transpose(q),[[v/w[i] for v in row] for i,row in enumerate(q)])
    rhs=mv(transpose(q),y)
    c=solve([[r[i][j]+lam*b[i][j] for j in range(m)] for i in range(m)],rhs)
    if lam>0:
        # Check the alternative large-lambda variable d=lambda*c independently.
        d=solve([[r[i][j]/lam+b[i][j] for j in range(m)] for i in range(m)],rhs)
        assert d==[lam*v for v in c]
    f=[yi-lam*qi/wi for yi,qi,wi in zip(y,mv(q,c),w)]
    assert mv(transpose(q),f)==mv(r,c)
    assert all(wi*(fi-yi)+lam*qi==0 for wi,fi,yi,qi in zip(w,f,y,mv(q,c)))
    # Check every explicit half-band coefficient against dense exact product.
    for j in range(m):
        a,bb=1/h[j],1/h[j+1]
        assert b[j][j]==a*a/w[j]+(a+bb)**2/w[j+1]+bb*bb/w[j+2]
        if j+1<m:
            cc=1/h[j+2]
            assert b[j][j+1]==-(a+bb)*bb/w[j+1]-bb*(bb+cc)/w[j+2]
        if j+2<m:
            assert b[j][j+2]==bb/h[j+2]/w[j+2]
        assert all(b[j][k]==0 for k in range(m) if abs(k-j)>2)
    return f,[F(0)]+c+[F(0)]


def spline_basis(x):
    """Independent local cubic system in polynomial coefficients, no Q/R."""
    n=len(x);h=[x[i+1]-x[i] for i in range(n-1)];N=4*(n-1)
    a=[];b=[]
    def row(terms,rhs):
        v=[F(0)]*N
        for k,z in terms:v[k]+=z
        a.append(v);b.append(rhs)
    for i,t in enumerate(h):
        row([(4*i,1)],[F(j==i) for j in range(n)])
        row([(4*i+k,t**k) for k in range(4)],[F(j==i+1) for j in range(n)])
    for i,t in enumerate(h[:-1]):
        row([(4*i+1,1),(4*i+2,2*t),(4*i+3,3*t*t),(4*(i+1)+1,-1)],[F(0)]*n)
        row([(4*i+2,2),(4*i+3,6*t),(4*(i+1)+2,-2)],[F(0)]*n)
    row([(2,2)],[F(0)]*n)
    k=4*(n-2)
    row([(k+2,2),(k+3,6*h[-1])],[F(0)]*n)
    assert len(a)==N
    return [solve(a,col) for col in transpose(b)]


def primal_reference(x,y,w,lam):
    """Integrate curvature of polynomial basis directly, then solve primal."""
    n=len(x);basis=spline_basis(x);h=[x[i+1]-x[i] for i in range(n-1)]
    def integral(a,b):
        total=F(0)
        for i,t in enumerate(h):
            ac,ad=2*a[4*i+2],6*a[4*i+3]
            bc,bd=2*b[4*i+2],6*b[4*i+3]
            total+=ac*bc*t+(ac*bd+ad*bc)*t*t/2+ad*bd*t**3/3
        return total
    k=[[integral(a,b) for b in basis] for a in basis]
    assert k==transpose(k)
    assert not any(mv(k,[F(1)]*n)) and not any(mv(k,x))
    mu=solve([[lam*k[i][j]+(w[i] if i==j else 0) for j in range(n)] for i in range(n)],
             [wi*yi for wi,yi in zip(w,y)])
    coeff=[sum((mu[i]*basis[i][j] for i in range(n)),F(0)) for j in range(4*(n-1))]
    c=[2*coeff[4*i+2] for i in range(n-1)]+[2*coeff[-2]+6*h[-1]*coeff[-1]]
    rough=integral(coeff,coeff)
    assert rough==sum((t*(c[i]**2+c[i]*c[i+1]+c[i+1]**2)/3 for i,t in enumerate(h)),F(0))
    sse=sum((wi*(mi-yi)**2 for wi,mi,yi in zip(w,mu,y)),F(0))
    # Independent check of evaluated midpoint and first/second derivatives.
    for i,t in enumerate(h):
        u=F(1,2);z=t*u;a,b,cc,d=coeff[4*i:4*i+4]
        value=a+b*z+cc*z*z+d*z**3
        derivative=b+2*cc*z+3*d*z*z
        curvature=2*cc+6*d*z
        assert value==(1-u)*mu[i]+u*mu[i+1]+t*t/6*(((1-u)**3-(1-u))*c[i]+(u**3-u)*c[i+1])
        assert derivative==(mu[i+1]-mu[i])/t+t/6*((1-3*(1-u)**2)*c[i]+(3*u*u-1)*c[i+1])
        assert curvature==(1-u)*c[i]+u*c[i+1]
    return mu,c,sse,rough,sse+lam*rough


def check(x,y,w,lam):
    x,y,w=list(map(F,x)),list(map(F,y)),list(map(F,w));lam=F(lam)
    f,c=reduced(x,y,w,lam);a,b,s,r,o=primal_reference(x,y,w,lam)
    assert f==a and c==b
    return f,c,s,r,o


def fixtures():
    x=[0,1,2];y=[0,1,0];w=[1,1,1]
    a=check(x,y,w,F(0));assert a==([0,1,0],[0,-3,0],0,6,0)
    a=check(x,y,w,F(1,9))
    assert a==([F(1,6),F(2,3),F(1,6)],[F(0),F(-3,2),F(0)],F(1,6),F(3,2),F(1,3))
    a=check(x,y,w,F(1));assert a==([F(3,10),F(2,5),F(3,10)],[0,F(-3,10),0],F(27,50),F(3,50),F(3,5))
    print('3-knot lambda0,1/9,1: exact natural interpolation, fitted knots, curvature, SSE/penalty, objective PASS')
    x=[0,1,3,4];y=[0,2,-1,3];w=[1,2,4,1];lam=F(1,2)
    a=check(x,y,w,lam)
    assert a[0]==[F(1941,2222),F(1073,1111),F(-358,1111),F(3297,2222)]
    assert a[1]==[0,F(-1941,1111),F(3369,1111),0]
    assert a[2:]==(F(17375697,2468642),F(10758156,1234321),F(25323,2222))
    print('Unequal knots/weights lambda1/2 exact fit, curvatures, objective25323/2222 PASS')
    for s in (-200,200):
        scale=F(2)**s
        b=check([scale*t for t in x],y,w,lam*scale**3)
        assert b[0]==a[0] and [v*scale**2 for v in b[1]]==a[1] and b[4]==a[4]
    for s in (-300,300):
        z=F(2)**s;b=check(x,y,[z*t for t in w],lam*z)
        assert b[0]==a[0] and b[1]==a[1] and b[4]==z*a[4]
    for s in (-300,300):
        z=F(2)**s;b=check(x,[z*t for t in y],w,lam)
        assert b[0]==[z*v for v in a[0]] and b[1]==[z*v for v in a[1]] and b[4]==z*z*a[4]
    b=check([v+F(2)**40 for v in x],y,w,lam)
    assert b==a
    affine=[5+3*t for t in x]
    b=check(x,[yi+z for yi,z in zip(y,affine)],w,lam)
    assert b[0]==[v+z for v,z in zip(a[0],affine)] and b[1:]==a[1:]
    f,c,s,r,o=check([0,2,3,8],[5,11,14,29],[2,1,4,3],F(23,7))
    assert f==[5,11,14,29] and not any(c) and s==r==o==0
    assert check([1,4],[3,-2],[1,2],F(900))[0:2]==([3,-2],[0,0])
    print('6 exact unit recodes, large coordinate translation, affine equivariance, affine nullspace and n=2 PASS')


def extremes():
    # Binary64-representable knots, gaps with a 1000-exponent ratio, highly
    # unequal positive represented weights and very large physical lambda.
    x=[-F(2)**-500,F(0),F(2)**500]
    y=[F(0),F(1),F(0)]
    w=[F(2)**-400,F(2)**400,F(1)]
    lam=F(2)**900
    a=check(x,y,w,lam)
    # Do not print gigantic exact fractions; assert independently computed
    # physical signs/objective and report the input exponent range, not a
    # promise that any binary64 implementation resolves the case.
    assert len(a[0])==3 and a[1][0]==a[1][-1]==0 and a[4]>0 and a[2]>=0 and a[3]>0
    assert a[4]<sum((wi*yi*yi for wi,yi in zip(w,y)),F(0))
    print('Extreme represented x gaps 2^-500/2^500, weights 2^-400/2^400/1, lambda2^900: exact primal/reduced solution and objective identity PASS (binary64 may refuse)')
    for lam in (F(2)**-1000,F(2)**900):
        a=check([0,1,2],[0,1,0],[1,1,1],lam)
        c=-3/(1+9*lam);f=[3*lam/(1+9*lam),(1+3*lam)/(1+9*lam),3*lam/(1+9*lam)]
        assert a[0]==f and a[1]==[0,c,0]
        assert c!=0 and f!=[0,1,0]
    print('Positive lambda2^-1000 and 2^900: nonzero exact curvature and nonidentical fit, alternate d=lambda*c exact PASS (range/rounding-limited numerical outcome not assumed)')


def seeded():
    rng=Random(170432)
    for i in range(24):
        n=3+i%3;x=[F(-2)]
        for _ in range(n-1):x.append(x[-1]+F(rng.randrange(1,5),rng.randrange(1,4)))
        y=[F(rng.randrange(-7,8),rng.randrange(1,4)) for _ in range(n)]
        w=[F(rng.randrange(1,6),rng.randrange(1,4)) for _ in range(n)]
        check(x,y,w,F(i%5,3))
    print('24 seeded exact reduced-banded vs full local cubic constraint / directly integrated curvature / dense primal cases, midpoint value+derivative+curvature, alternative d solve PASS')


def delivered_cases():
    # Actual values passed by a future binary64 C++ test, not the pre-rounding
    # rational ideals. Every input float becomes its exact delivered Fraction.
    rng=Random(170432)
    for i in range(24):
        n=3+i%3;x=[F(-2)]
        for _ in range(n-1):x.append(x[-1]+F(rng.randrange(1,5),rng.randrange(1,4)))
        y=[F(rng.randrange(-7,8),rng.randrange(1,4)) for _ in range(n)]
        w=[F(rng.randrange(1,6),rng.randrange(1,4)) for _ in range(n)]
        xx,yy,ww=list(map(float,x)),list(map(float,y)),list(map(float,w));lam=float(F(i%5,3))
        result=check(list(map(F.from_float,xx)),list(map(F.from_float,yy)),list(map(F.from_float,ww)),F.from_float(lam))
        yield xx,yy,ww,lam,result


def delivered_controls():
    a=check([0,1,2],[0,1,0],[1,1,1],F.from_float(1./9.))
    assert a[0][0]>0 and a[1][1]<0
    d=F(2)**-51
    a=check([0,1,2],[0,1,F.from_float(2.+2.**-51)],[1,1,1],F(1))
    assert a[1]==[0,3*d/20,0]
    eta=F.from_float(float.fromhex('0x0.0000000000001p-1022'))
    a=check([0,1,2],[0,F(1,2),0],[eta]*3,eta)
    assert a==([F(3,20),F(1,5),F(3,20)],[0,F(-3,20),0],27*eta/200,F(3,200),3*eta/20)
    assert float(a[4])==0. and a[4]>0
    x=[-F(2)**100,F(2)**100];coeff=spline_basis(x);y=x
    z=F(1)-x[0]
    line=[sum((y[i]*coeff[i][j] for i in range(2)),F(0)) for j in range(4)]
    assert sum((line[j]*z**j for j in range(4)),F(0))==1 and line[1]==1 and line[2:]==[0,0]
    print('Actual binary64 lambda1/9, near-affine nonzero curvature, minsub weights/lambda positive scaled objective, affine ±2^100 query1: exact independent controls PASS')
    assert len(list(delivered_cases()))==24
    print('24 seeded actual delivered binary64 datasets, Fraction.from_float full polynomial/primal references PASS')


def emit_cpp():
    def v(values):return '{'+','.join(float(a).hex() for a in values)+'}'
    for x,y,w,lam,r in delivered_cases():
        print('    delivered('+v(x)+','+v(y)+','+v(w)+','+lam.hex()+','+v(r[0])+','+v(r[1])+','+float(r[2]).hex()+','+float(r[3]).hex()+','+float(r[4]).hex()+');')


if __name__=='__main__':
    import sys
    if len(sys.argv)==2 and sys.argv[1]=='--emit-cpp':
        emit_cpp()
    else:
        fixtures()
        extremes()
        seeded()
        delivered_controls()
