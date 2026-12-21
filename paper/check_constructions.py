"""Dense-matrix check (kron-built gates, wire 0 = leftmost factor) of
(i) the exact block-count constructions of Table I with their signs (-1)^{k/2}, (-1)^{(n-k+1)/2},
(-1)^{(k-1)/2} and the sign correction of the last rotation, (ii) the single-edge cos(gamma) law,
(iii) the even-degree-graph symmetry z(-x)=z(x) at pi/2 couplings."""
import numpy as np, itertools, functools
I2=np.eye(2); Hd=np.array([[1,1],[1,-1]])/2**.5; Zp=np.diag([1.,-1.])
def kron(ops): return functools.reduce(np.kron, ops)
def one(n,w,g): return kron([g if i==w else I2 for i in range(n)])
def ry(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-s],[s,c]])
def rz(t): return np.diag([np.exp(-.5j*t),np.exp(.5j*t)])
def zdiag(n,w): return np.diag(one(n,w,Zp)).real
def circuit(x,enc,rot,gam):           # gam: dict block -> dict edge -> angle
    n=len(x); L=len(enc); psi=np.zeros(2**n,complex); psi[0]=1
    for l in range(L):
        for w in range(n): psi=one(n,w,Hd)@psi
        for w in range(n): psi=one(n,w,rz(enc[l][w]*x[w]))@psi
        ph=np.zeros(2**n)
        for (i,j),g in gam[l].items(): ph+=g*zdiag(n,i)*zdiag(n,j)
        psi=np.exp(-.5j*ph)*psi
        for w in range(n): psi=one(n,w,ry(rot[l][w]))@psi
    p=abs(psi)**2; return np.array([p@zdiag(n,w) for w in range(n)])
a=np.pi/2
def complete(n,L,g=a): return [{(i,j):g for i in range(n) for j in range(i+1,n)} for _ in range(L)]
def schedule(n,S,r,L):               # sites set to pi/2, forward order; from the reviewer's angle table
    C=[i for i in range(n) if i not in S]; D=[i for i in S if i!=r]
    if L==2: E=[D,[r]]; R=[C,[r]]
    elif L==4: E=[[],[r],list(S),[r]]; R=[[r],[r],C+[r],[r]]
    elif L==3: E=[[],D,[r]]; R=[list(S),C+[r],[r]]
    enc=[[a if w in E[l] else 0 for w in range(n)] for l in range(L)]
    rot=[[a if w in R[l] else 0 for w in range(n)] for l in range(L)]
    return enc,rot
def walsh(f,X,S): return np.mean(f*np.prod(X[:,S],1))
def signed(n,S,r,L,sgn,G,X,amp):
    """read-out of the Table I construction before and after multiplying the last rotation on r by sgn"""
    enc,rot=schedule(n,S,r,L); chi=np.prod(X[:,S],1)
    f=np.array([circuit(x,enc,rot,G)[r] for x in X]); rot[L-1][r]*=sgn
    f2=np.array([circuit(x,enc,rot,G)[r] for x in X])
    return max(np.abs(f-sgn*amp*chi).max(),np.abs(f2-amp*chi).max())
worst=0
for n in (4,6):
    X=np.array(list(itertools.product([1,-1],repeat=n)),float)
    for k in range(2,n+1):
        for S in itertools.combinations(range(n),k):
            S=list(S); r=S[0]
            if k%2==0:
                worst=max(worst,signed(n,S,r,2,(-1)**(k//2),complete(n,2),X,1.))
            else:
                worst=max(worst,signed(n,S,r,4,(-1)**((n-k+1)//2),complete(n,4),X,1.))
                if len(S)<n:
                    d=[i for i in range(n) if i not in S][0]
                    for g in (0,.4,a-.01,a,2.2,np.pi):
                        G=complete(n,3); G[1][tuple(sorted((r,d)))]=g
                        worst=max(worst,signed(n,S,r,3,(-1)**((k-1)//2),G,X,np.cos(g)))
    print('n',n,'signed constructions + single edge: worst deviation',worst)
# lower bound side: L=1 readouts are input independent (any couplings)
rng=np.random.default_rng(1)
for n in (4,5):
    X=np.array(list(itertools.product([1,-1],repeat=n)),float)
    enc=rng.uniform(0,6.3,(1,n)); rot=rng.uniform(0,6.3,(1,n)); G=[{(i,j):rng.uniform(0,6.3) for i in range(n) for j in range(i+1,n)}]
    F=np.array([circuit(x,enc,rot,G) for x in X]); print('L=1 n',n,'max spread over inputs',np.ptp(F,0).max())
# even-degree graphs at pi/2: z(-x)=z(x) at any depth, any n
for n,edges in [(6,[(i,(i+1)%6) for i in range(6)]),(5,[(i,(i+1)%5) for i in range(5)]),(5,[(i,j) for i in range(5) for j in range(i+1,5)]),
                (6,[(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(0,3),(3,1),(1,4),(4,0)])]:
    deg=np.bincount(np.array(edges).ravel(),minlength=n)
    X=np.array(list(itertools.product([1,-1],repeat=n)),float); L=5
    enc=rng.uniform(0,6.3,(L,n)); rot=rng.uniform(0,6.3,(L,n)); G=[{e:a for e in edges} for _ in range(L)]
    F=np.array([circuit(x,enc,rot,G) for x in X]); print('n',n,'degrees',deg,'max |z(x)-z(-x)|',np.abs(F-F[::-1]).max())
