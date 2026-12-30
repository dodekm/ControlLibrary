#!/usr/bin/env python3
"""Independent exact-rational capped simplex projection oracle.

Usage: python tests/capped_simplex_exact_reference.py /path/to/test_capped_simplex_projection
No dependencies beyond Python standard libraries. Exact Fraction arithmetic
enumerates box faces (not a breakpoint sweep) and verifies physical budget
and common multiplier certificates on the represented C++ projections.
"""
from fractions import Fraction as F
import itertools
import math
import random
import subprocess
import sys

if len(sys.argv)!=2:
    raise SystemExit(__doc__)
rng=random.Random(741)
cases=[]
for k in range(384):
    n=rng.randrange(2,7)
    mass=math.ldexp(1.,rng.randrange(-900,901))
    lo=[mass*(rng.randrange(0,4)/64) for i in range(n)]
    hi=[lo[i]+mass*(rng.randrange(1,17)/16) for i in range(n)]
    hi[rng.randrange(n)]=math.inf
    if k%4==0:
        i=rng.randrange(n)
        if math.isfinite(hi[i]):
            hi[i]=lo[i]
    if k%3==0:
        # Exact common gradient offsets with disparate inverse metric.
        center=rng.randrange(-100,101)
        exps=[rng.randrange(-900,901) for i in range(n)]
        w=[math.ldexp(1.,e) for e in exps]
        v=[math.ldexp(1.,center-e) for e in exps]
    elif k%3==1:
        v=[math.ldexp(float(rng.choice([-3,-1,1,3])),rng.randrange(-1000,1001)) for i in range(n)]
        w=[math.ldexp(float(rng.randrange(1,8)),rng.randrange(-1000,1001)) for i in range(n)]
    else:
        # Very large common v with sub-ULP caps and budgets.
        v=[math.ldexp(1.,rng.randrange(800,1001))]*n
        w=[math.ldexp(1.,rng.randrange(-900,901)) for i in range(n)]
    cases.append((v,mass,w,lo,hi))

def oracle(v,mass,w,lo,hi):
    vv=list(map(F,v));ww=list(map(F,w));ll=list(map(F,lo))
    hh=[F(x) if math.isfinite(x) else None for x in hi]
    m=F(mass);n=len(v)
    states=[(0,) if hh[i]==ll[i] else ((0,1,2) if hh[i] is not None else (0,1)) for i in range(n)]
    for state in itertools.product(*states):
        x=[ll[i] if s==0 else hh[i] if s==2 else None for i,s in enumerate(state)]
        fixed=sum(t for t in x if t is not None)
        free=[i for i,s in enumerate(state) if s==1]
        if free:
            lam=(fixed+sum(vv[i] for i in free)-m)/sum(1/ww[i] for i in free)
            for i in free:x[i]=vv[i]-lam/ww[i]
            if any(x[i]<ll[i] or (hh[i] is not None and x[i]>hh[i]) for i in range(n)):
                continue
            if any((state[i]==0 and hh[i]!=ll[i] and lam<ww[i]*(vv[i]-x[i])) or
                   (state[i]==2 and lam>ww[i]*(vv[i]-x[i])) for i in range(n)):
                continue
        else:
            if fixed!=m:continue
            lower=[ww[i]*(vv[i]-x[i]) for i,s in enumerate(state) if s==0 and hh[i]!=ll[i]]
            upper=[ww[i]*(vv[i]-x[i]) for i,s in enumerate(state) if s==2]
            if lower and upper and max(lower)>min(upper):continue
        assert sum(x)==m
        return [float(t) for t in x]
    raise AssertionError("No exhaustive rational feasible face")

def certify(x,v,mass,w,lo,hi):
    if any(not(lo[i]<=x[i]<=hi[i]) for i in range(len(x))):return False
    m=F(mass);tau=F(64*2**-52)*m
    xx=list(map(F,x));vv=list(map(F,v));ww=list(map(F,w))
    if abs(sum(xx)-m)>tau:return False
    lower=[];upper=[]
    for i in range(len(x)):
        if lo[i]==hi[i]:continue
        g=ww[i]*(vv[i]-xx[i]);t=ww[i]*tau
        if x[i]!=hi[i]:lower.append(g-t)
        if x[i]!=lo[i]:upper.append(g+t)
    return not lower or not upper or max(lower)<=min(upper)

data=[str(len(cases))]
for v,mass,w,lo,hi in cases:
    data.append(f"{len(v)} {mass.hex()}")
    for vec in (v,w,lo,hi):data.append(" ".join(t.hex() for t in vec))
process=subprocess.run([sys.argv[1],"--rational-reference"],input="\n".join(data),text=True,capture_output=True,check=True)
lines=process.stdout.splitlines();assert len(lines)==len(cases)
false_success=missed=oracle_uncertifiable=fallback=exact_coordinates=0
worst_normalized=0.;worst_ulp=0.;total=0
for k,(case,line) in enumerate(zip(cases,lines)):
    n=len(case[0]);mass=case[1];fields=line.split()
    a,b,fb=map(int,fields[:3]);fallback+=fb
    oracle_fit=oracle(*case);oq=certify(oracle_fit,*case)
    if not oq:oracle_uncertifiable+=1
    for status,offset in ((a,3),(b,3+n)):
        x=[float.fromhex(t) for t in fields[offset:offset+n]]
        correct=certify(x,*case)
        if status==0 and not correct:
            false_success+=1;print("FALSE_CERT",k,case,x,oracle_fit)
        if status!=0 and oq:
            missed+=1;print("MISSED",k,case,x,oracle_fit,status,correct)
        for t,u in zip(x,oracle_fit):
            total+=1
            if t==u:exact_coordinates+=1
            else:
                worst_normalized=max(worst_normalized,abs(t-u)/mass)
                d=abs(t-u)/math.ulp(u)
                worst_ulp=max(worst_ulp,d)
print("Fraction exhaustive cases",len(cases),"fallback",fallback,
      "oracle_uncertifiable",oracle_uncertifiable,"false_success",false_success,
      "missed",missed,"exact_coordinates",exact_coordinates,"total",total,
      "max_normalized_error",worst_normalized,"max_ulp_error",worst_ulp)
assert false_success==0 and missed==0 and worst_normalized<=1e-12 and worst_ulp<=4
