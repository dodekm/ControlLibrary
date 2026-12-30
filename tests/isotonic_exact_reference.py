#!/usr/bin/env python3
"""Independent exact-rational oracle for weighted isotonic regression.

Usage: python tests/isotonic_exact_reference.py /path/to/test_isotonic_regression
Only standard Python libraries are needed. The C++ test executable exposes
an optional hexadecimal binary64 input/output probe; ordinary CTest is
unchanged. This max-min formula and physical directional-KKT verification
use exact Fraction arithmetic, not the C++ accumulator or PAVA.
"""
import math
import random
import subprocess
import sys
from fractions import Fraction as F

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
random.seed(9821)
cases=[]
for k in range(512):
    n=random.randrange(3,29)
    y=[];w=[]
    for i in range(n):
        exponent=random.randrange(-1000,1001)
        if k%8==0 and i%3==0:exponent=-1074
        m=random.randrange(1,1024)
        y.append(math.ldexp(m*random.choice([-1,1]),exponent))
        exponent=random.randrange(-1000,1001)
        if k%9==0 and i%4==0:exponent=-1074
        w.append(math.ldexp(random.randrange(1,1024),exponent))
    inc=k%2==0
    lo=-math.inf;hi=math.inf
    if k%5==0:lo=-math.ldexp(1,random.randrange(-900,901));hi=math.ldexp(1,random.randrange(-900,901))
    cases.append((y,w,inc,lo,hi))
# Additional deliberately cancellation-sensitive adjacent observations:
# the opposite-sign products have exactly equal magnitude, and small tails
# can survive even when two large weighted moments cancel.
for k in range(256):
    y=[];w=[]
    for b in range(1+k%8):
        a=random.randrange(200,881)
        c=random.randrange(-400,401)
        d=random.randrange(-120,121)
        y.append(math.ldexp(1,a));w.append(math.ldexp(1,c))
        y.append(math.ldexp(random.choice([-3,-1,1,3]),random.randrange(-950,150)))
        w.append(math.ldexp(1,random.randrange(-500,501)))
        y.append(-math.ldexp(1,a+d));w.append(math.ldexp(1,c-d))
    if k%2:
        y=[-v for v in y]
    cases.append((y,w,k%2==0,-math.inf,math.inf))
# Comparisons around representable level ties.
for k in range(128):
    n=random.randrange(3,30)
    e=random.randrange(-1000,1001)
    center=math.ldexp(random.choice([-1,1]),e)
    step=math.ulp(center)
    y=[center+random.randrange(-10,11)*step for i in range(n)]
    w=[math.ldexp(1,random.randrange(-900,901)) for i in range(n)]
    cases.append((y,w,k%2==0,-math.inf,math.inf))

def oracle(y,w,inc,lo,hi):
    yy=[F(x)*(1 if inc else -1) for x in y];ww=list(map(F,w));n=len(y)
    z=[None]*n
    for a in range(n):
        means=[];num=F(0);den=F(0)
        for b in range(a,n):
            num+=ww[b]*yy[b];den+=ww[b];means.append(num/den)
        m=None
        for i in range(n-1,a-1,-1):
            t=means[i-a];m=t if m is None else min(m,t)
            z[i]=m if z[i] is None else max(z[i],m)
    return [min(hi,max(lo,float(t if inc else -t))) for t in z]

def certify(x,y,w,inc,lo,hi):
    if any(not(lo<=a<=hi) for a in x) or any((x[i+1]<x[i] if inc else x[i+1]>x[i]) for i in range(len(x)-1)):return False
    if lo==hi:return True
    if not inc:x=[-a for a in x];y=[-a for a in y];lo,hi=-hi,-lo
    n=len(x);i=0
    tol=F(64*2**-52)
    while i<n:
        j=i+1
        while j<n and x[j]==x[i]:j+=1
        c=F(x[i]);a=F(abs(x[i]))
        for pref in [True,False]:
            if pref and x[i]==lo or not pref and x[i]==hi:continue
            g=F(0);weight=F(0);scale=a
            for k in (range(i,j) if pref else range(j-1,i-1,-1)):
                wk=F(w[k]);yk=F(y[k]);weight+=wk;g+=wk*(c-yk);scale=max(scale,abs(yk))
                if (g if pref else -g)>tol*scale*weight:return False
        i=j
    return True

inp=[str(len(cases))]
for y,w,inc,lo,hi in cases:
    inp.append(f'{len(y)} {int(inc)} {lo.hex()} {hi.hex()}')
    inp.append(' '.join(t.hex() for t in y))
    inp.append(' '.join(t.hex() for t in w))
p=subprocess.run([sys.argv[1], '--rational-reference'],input='\n'.join(inp),text=True,capture_output=True,check=True)
worst_ulp=0.;worst_relative=0.;wrong_pass=0;missed=0;fallback=0;exact_equal=0;case_count=0;fail_oracle=0
output=p.stdout.splitlines()
assert len(output)==len(cases)
for k,(case,line) in enumerate(zip(cases,output)):
    y,w,inc,lo,hi=case;n=len(y);fields=line.split()
    astatus,bstatus,fb=map(int,fields[:3]);fallback+=fb
    x=[float.fromhex(t)for t in fields[3:3+n]];z=[float.fromhex(t)for t in fields[3+n:]]
    q=oracle(*case);case_count+=1
    oq=certify(q,*case)
    if not oq:fail_oracle+=1
    for status,fit in [(astatus,x),(bstatus,z)]:
        cert=certify(fit,*case)
        if status==0 and not cert:
            wrong_pass+=1;print("FALSE CERT",k,status,fit,q)
        if status!=0 and oq:
            missed+=1;print("MISSED",k,status,"cert",cert,fit,q)
        for t,u in zip(fit,q):
            if t==u:exact_equal+=1;continue
            diff=abs(t-u)
            if math.isfinite(diff):
                worst_ulp=max(worst_ulp,diff/math.ulp(u))
                worst_relative=max(worst_relative,diff/max(abs(u),math.ulp(u)))
    if x!=z:print("DEFAULT_EXACT_DIFFER",k)
print("exact rational independent:",case_count,"fallback",fallback,"oracle_uncertifiable",fail_oracle,"false_success",wrong_pass,"missed_certifiable",missed,"exact_coordinates",exact_equal,"total_coordinates",2*sum(len(c[0]) for c in cases),"worst_ulp",worst_ulp,"worst_relative",worst_relative)
assert wrong_pass==0 and missed==0 and worst_ulp<=4
