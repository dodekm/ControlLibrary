"""External reference cross-check; SciPy is not a ControlLibrary dependency."""
import sys
import numpy as np
import scipy
from scipy import linalg, sparse
from scipy.sparse import linalg as sl

counts = dict(G=0, M=0, S=0)
worst = {c: 0.0 for c in counts}
max_residual_ratio = 0.0
max_cg_iterations = 0
for line in open(sys.argv[1], encoding="utf-8-sig"):
    key, case, *fields = line.split()
    k = int(case)
    x = np.asarray(list(map(float, fields)))
    if key == "G":
        n = 17 + 4*k
        assert x.size == n+3 and x[0] == 1
        i = np.arange(n)
        w = np.ldexp(np.ones(n), (i+k)%9-4)
        d = 2.3+.02*((i+2*k)%23)
        b = w*((i*19+k*11)%41-20)/13.
        K = sparse.diags([-0.45*np.ones(n-1), d, -0.45*np.ones(n-1)], [-1,0,1], format="csr")
        D = sparse.diags(w, format="csr")
        A = D@K@D
        precondition = sparse.diags(1./(d*w*w), format="csr")
        ref, status = sl.cg(A,b,M=precondition,rtol=1e-11,atol=0.0,maxiter=200)
        assert status == 0
        residual = np.linalg.norm(b - A@x[3:])
        scale = np.linalg.norm(b)
        assert residual <= 1.001e-11*scale, (k,residual,scale)
        assert abs(residual-x[2]) <= 6e-14*scale
        err = np.linalg.norm(w*(x[3:]-ref))/max(1.,np.linalg.norm(w*ref))
        assert err < 2e-8, (k,err)
        max_residual_ratio = max(max_residual_ratio,residual/scale)
        max_cg_iterations = max(max_cg_iterations,int(x[1]))
    elif key == "M":
        A = np.array([[.45+.02*k,.12,-.04],[0.,.62+.01*k,.15],[0.,0.,.79-.01*k]])
        B = np.array([[1.,.3],[-.25,.6],[.18+.03*k,.1]])
        C = np.array([[.90,.15+.01*k,.45],[.36,-.20,.53]])
        Pc = linalg.solve_discrete_lyapunov(A, B@B.T, method="direct")
        Po = linalg.solve_discrete_lyapunov(A.T, C.T@C, method="direct")
        Sv = linalg.svdvals(linalg.cholesky(Po, lower=True).T @ linalg.cholesky(Pc, lower=True))
        ref = np.r_[2*Sv[2],Sv]
        err = np.max(np.abs(x-ref))/max(1.,np.max(np.abs(ref)))
        assert x.size == 4 and err < 1e-10, (k,err)
    else:
        n = 8
        m = np.zeros(n)
        m[0] = .12
        G = np.zeros((n,n))
        G[0,0] = .7
        for i in range(1,n):
            a = .6 + .025*i + .01*(k % 3)
            q = .05 + .02*(i % 4)
            off = .1*(i % 3) - .08
            m[i] = a*m[i-1]+off
            G[i,:i] = a*G[i-1,:i]
            G[:i,i] = G[i,:i]
            G[i,i] = a*a*G[i-1,i-1]+q
        idx = np.arange(n)
        R = .2+.05*((idx+k)%3)
        y = ((idx*11+k*7)%29-14)/9.
        posterior_m = m + G@linalg.solve(G+np.diag(R), y-m, assume_a="pos")
        posterior_cov = G - G@linalg.solve(G+np.diag(R), G, assume_a="pos")
        ref = np.r_[np.column_stack([posterior_m,posterior_cov.diagonal()]).ravel(),
                    posterior_cov.diagonal(1)]
        assert x.size == 3*n and x[0] == 1
        err = np.max(np.abs(x[1:]-ref))/max(1.,np.max(np.abs(ref)))
        assert err < 1e-11, (k,err)
    counts[key]+=1
    worst[key]=max(worst[key],float(err))
assert counts == dict(G=24, M=16, S=20)
print("SciPy", scipy.__version__, "NumPy", np.__version__)
print("PCG, balancing and RTS passed:",counts,"worst scaled differences:",worst)
print("PCG maximum true relative residual:",max_residual_ratio,"maximum iterations:",max_cg_iterations)
