import numpy as np, warnings
warnings.filterwarnings('ignore')
def fourier(n,L,zz,rng,kind='pi2'):
    N=1<<n; idx=np.arange(N)
    Z=np.array([1.-2*((idx>>(n-1-w))&1) for w in range(n)]).T
    enc=rng.uniform(0,2*np.pi,(L,n)); rot=rng.uniform(0,2*np.pi,(L,n))
    psi=np.zeros((N,N),complex); psi[:,0]=1
    S=Z.sum(1); ZZ=(S**2-n)/2
    for l in range(L):
        for w in range(n):
            v=psi.reshape(N,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy()
            v[:,:,0]=(a+b)/2**.5; v[:,:,1]=(a-b)/2**.5
        psi*=np.exp(-.5j*(np.einsum('xw,zw->xz',Z*enc[l],Z)))
        psi*=np.exp(-.5j*zz*ZZ)
        for w in range(n):
            c,s=np.cos(rot[l,w]/2),np.sin(rot[l,w]/2)
            v=psi.reshape(N,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy()
            v[:,:,0]=c*a-s*b; v[:,:,1]=s*a+c*b
    z=np.einsum('xz,zw->xw',np.abs(psi)**2,Z)
    f=z.T.copy()
    for w in range(n):
        v=f.reshape(n,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=a+b; v[:,:,1]=a-b
    return f/N,Z
rng=np.random.default_rng(1); np.set_printoptions(precision=1,linewidth=170)
for n in (5,6,7,8):
    for L in (1,2,3,4,5):
        N=1<<n; pc=np.array([bin(i).count('1') for i in range(N)])
        m=np.zeros(n+1); off1=0
        for _ in range(6):
            f,_Z=fourier(n,L,np.pi/2,rng)
            for d in range(n+1): m[d]=max(m[d],np.abs(f[:,pc==d]).max())
            for w in range(n):
                for j in range(n):
                    if j!=w: off1=max(off1,abs(f[w,1<<(n-1-j)]))
        print(n,L,m,'offdiag deg1',f'{off1:.0e}')
