#!/usr/bin/env python3
"""Independent exact-rational bounded linear least squares oracle.

Usage: python tests/bounded_least_squares_exact_reference.py /path/to/test_bounded_least_squares
Standard Python only. Enumerates all box faces for small full-rank designs
and solves each unrestricted face by exact rational normal equations,
independent of the C++ QR/SVD and active-set correction. Inputs and outputs
are hexadecimal binary64 values. The physical KKT test is exact rational.
"""
from fractions import Fraction as F
import itertools
import math
import random
import subprocess
import sys

if len(sys.argv)!=2:
    raise SystemExit(__doc__)
rng=random.Random(2026)
cases=[]
for k in range(384):
    n=rng.randrange(2,6);m=n+2
    exps=[rng.randrange(-900,901) for _ in range(n)]
    base=[]
    for i in range(m):
        base.append([float(n+4 if i==j else rng.randrange(-2,3)) for j in range(n)])
    A=[[math.ldexp(base[i][j],exps[j]) for j in range(n)] for i in range(m)]
    b=[rng.randrange(-24,25)/8 for _ in range(m)]
    lower=[rng.randrange(-12,10)/8 for _ in range(n)]
    upper=[lower[j]+rng.randrange(1,17)/8 for j in range(n)]
    if k%4==0:lower[0]=-math.inf
    if k%5==0:upper[1]=math.inf
    if k%7==0 and math.isfinite(lower[-1]):upper[-1]=lower[-1]
    lo=[math.ldexp(lower[j],-exps[j]) for j in range(n)]
    hi=[math.ldexp(upper[j],-exps[j]) for j in range(n)]
    warm=None
    if k%2:
        z=[]
        for j in range(n):
            t=rng.randrange(-16,17)/8
            if math.isfinite(lower[j]) and rng.randrange(3)==0:t=lower[j]
            if math.isfinite(upper[j]) and rng.randrange(3)==0:t=upper[j]
            z.append(min(upper[j],max(lower[j],t)))
        warm=[math.ldexp(z[j],-exps[j]) for j in range(n)]
    cases.append((A,b,lo,hi,warm,base,lower,upper,exps))

def solve(M,r):
    n=len(r)
    for k in range(n):
        pivot=next((i for i in range(k,n) if M[i][k]),None)
        if pivot is None:raise AssertionError("Full rank face unexpectedly singular")
        M[k],M[pivot]=M[pivot],M[k];r[k],r[pivot]=r[pivot],r[k]
        factor=M[k][k];M[k]=[v/factor for v in M[k]];r[k]/=factor
        for i in range(n):
            if i==k:continue
            factor=M[i][k]
            if factor:
                M[i]=[u-factor*v for u,v in zip(M[i],M[k])]
                r[i]-=factor*r[k]
    return r

def oracle(case):
    A,b,lo,hi,warm,base,lower,upper,exps=case
    C=[list(map(F,row)) for row in base];bb=list(map(F,b));n=len(lo);m=len(b)
    ll=[F(t) if math.isfinite(t) else None for t in lower]
    hh=[F(t) if math.isfinite(t) else None for t in upper]
    states=[]
    for l,h in zip(ll,hh):
        if l==h and l is not None:states.append((0,))
        else:states.append(tuple(([0] if l is not None else [])+[1]+([2] if h is not None else [])))
    for state in itertools.product(*states):
        z=[ll[j] if s==0 else hh[j] if s==2 else None for j,s in enumerate(state)]
        free=[j for j,s in enumerate(state) if s==1]
        if free:
            rhs=[bb[i]-sum(C[i][j]*z[j] for j in range(n) if z[j] is not None) for i in range(m)]
            M=[[sum(C[i][j]*C[i][k] for i in range(m)) for k in free] for j in free]
            r=[sum(C[i][j]*rhs[i] for i in range(m)) for j in free]
            zz=solve(M,r)
            for j,t in zip(free,zz):z[j]=t
        if any((ll[j] is not None and z[j]<ll[j]) or (hh[j] is not None and z[j]>hh[j]) for j in range(n)):
            continue
        residual=[sum(C[i][j]*z[j] for j in range(n))-bb[i] for i in range(m)]
        g=[sum(C[i][j]*residual[i] for i in range(m)) for j in range(n)]
        if any((s==0 and ll[j]!=hh[j] and g[j]<0) or (s==2 and g[j]>0) or
               (s==1 and g[j]!=0) for j,s in enumerate(state)):continue
        return [float(z[j]/F(2)**exps[j]) for j in range(n)]
    raise AssertionError("No exhaustive rational optimum face")

def certify(x,case):
    A,b,lo,hi,*_=case;n=len(x);m=len(A)
    if any(not(lo[j]<=x[j]<=hi[j]) for j in range(n)):return False
    aa=[list(map(F,row)) for row in A];bb=list(map(F,b));xx=list(map(F,x))
    residual=[sum(aa[i][j]*xx[j] for j in range(n))-bb[i] for i in range(m)]
    forward=[sum(abs(aa[i][j]*xx[j]) for j in range(n))+abs(bb[i]) for i in range(m)]
    tol=F(1e-10)
    for j in range(n):
        if lo[j]==hi[j]:continue
        g=sum(aa[i][j]*residual[i] for i in range(m))
        d=sum(abs(aa[i][j])*forward[i] for i in range(m))
        if x[j]==lo[j]:g=max(F(0),-g)
        elif x[j]==hi[j]:g=max(F(0),g)
        else:g=abs(g)
        if g>tol*d:return False
    return True

data=[str(len(cases))]
for A,b,lo,hi,warm,*_ in cases:
    data.append(f"{len(A)} {len(lo)} {int(warm is not None)}")
    for row in A:data.append(" ".join(t.hex() for t in row))
    for vec in (b,lo,hi):data.append(" ".join(t.hex() for t in vec))
    if warm is not None:data.append(" ".join(t.hex() for t in warm))
p=subprocess.run([sys.argv[1],"--rational-reference"],input="\n".join(data),text=True,capture_output=True,check=True)
lines=p.stdout.splitlines();assert len(lines)==len(cases)
false_success=missed=oracle_uncertifiable=exact_coordinates=0
worst_scaled_error=0.;worst_ulp=0.;total=0
for k,(case,line) in enumerate(zip(cases,lines)):
    n=len(case[2]);exps=case[-1];fields=line.split();a,c=map(int,fields[:2])
    expected=oracle(case);oq=certify(expected,case)
    if not oq:oracle_uncertifiable+=1
    for status,offset in ((a,2),(c,2+n)):
        x=[float.fromhex(t)for t in fields[offset:offset+n]]
        correct=certify(x,case)
        if status==0 and not correct:
            false_success+=1;print("FALSE_CERT",k,case,x,expected)
        if status!=0:
            if oq:missed+=1;print("MISSED",k,case,x,expected,status)
            continue
        for j,(t,u) in enumerate(zip(x,expected)):
            total+=1
            if t==u:exact_coordinates+=1
            else:
                worst_scaled_error=max(worst_scaled_error,abs(math.ldexp(t,exps[j])-math.ldexp(u,exps[j])))
                worst_ulp=max(worst_ulp,abs(t-u)/math.ulp(u))
print("Exact rational BVLS cases",len(cases),"oracle_uncertifiable",oracle_uncertifiable,
      "false_success",false_success,"missed_certifiable",missed,
      "exact_coordinates",exact_coordinates,"total",total,
      "max_column_scaled_error",worst_scaled_error,"max_ulp_error",worst_ulp)
assert false_success==0 and missed==0 and worst_scaled_error<=1e-9
