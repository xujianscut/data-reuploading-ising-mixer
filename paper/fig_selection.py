import numpy as np,os,json,warnings; from common import *; warnings.filterwarnings('ignore')
n=12; N=1<<n; idx=np.arange(N); Z=np.array([1-2*((idx>>(n-1-w))&1) for w in range(n)],dtype=np.float32).T
pc=np.array([bin(i).count('1') for i in range(N)]); P=[(i,j) for i in range(n) for j in range(i+1,n)]
def weights(L,fixed,rng):
    enc,rot=rng.uniform(0,2*np.pi,(2,L,n)); psi=np.zeros((N,N),np.complex64); psi[:,0]=1
    for l in range(L):
        for w in range(n):
            v=psi.reshape(N,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=(a+b)/2**.5; v[:,:,1]=(a-b)/2**.5
        g=np.full(len(P),np.pi/2) if fixed else rng.uniform(0,2*np.pi,len(P))
        psi*=np.exp(-.5j*((Z*enc[l].astype(np.float32))@Z.T))
        psi*=np.exp(-.5j*sum(t*Z[:,i]*Z[:,j] for t,(i,j) in zip(g,P)))[None]
        for w in range(n):
            c,s=np.float32(np.cos(rot[l,w]/2)),np.float32(np.sin(rot[l,w]/2))
            v=psi.reshape(N,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=c*a-s*b; v[:,:,1]=s*a+c*b
    f=((np.abs(psi)**2)@Z).T.astype(np.float64)
    for w in range(n):
        v=f.reshape(n,1<<w,2,-1); a=v[:,:,0].copy(); b=v[:,:,1].copy(); v[:,:,0]=a+b; v[:,:,1]=a-b
    f/=N; return np.array([(f[:,pc==d]**2).sum()/n for d in range(n+1)])
c=HERE+'selection.json'
if not os.path.exists(c):
    rng=np.random.default_rng(0); R=10
    out={k:np.mean([weights(L,fx,rng) for _ in range(R)],0).tolist() for k,L,fx in [('rand3',3,False),('cl3',3,True),('cl4',4,True)]}; json.dump(out,open(c,'w'))
o=json.load(open(c)); [print(k,np.array2string(np.array(v),precision=1)) for k,v in o.items()]
fig,ax=plt.subplots(figsize=(3.4,2.35)); x=np.arange(1,11); fl=1e-10
for k,col,m,l in [('rand3',GREY,'^','random couplings, $L=3$'),('cl3',BLUE,'o',r'$\gamma=\pi/2$, $L=3$'),('cl4',ORANGE,'s',r'$\gamma=\pi/2$, $L=4$')]:
    y=np.array(o[k])[1:11]; ok=y>1e-11; assert ok.all() or k=='cl3'; ax.plot(x[ok],y[ok],ls='none' if k=='cl3' else '-',lw=1,color=col,marker=m,label=l,mec='white',mew=.4)
    if (~ok).any(): ax.plot(x[~ok],np.full((~ok).sum(),fl),ls='none',marker=m,mfc='white',mec=col,mew=1)
ax.set_yscale('log'); ax.set_ylim(3e-11,3e0); ax.axhline(fl,color=GREY,lw=.6,ls=':'); ax.set_yticks([1e-10,1e-8,1e-6,1e-4,1e-2]); ax.set_yticklabels(['0','$10^{-8}$','$10^{-6}$','$10^{-4}$','$10^{-2}$']); ax.minorticks_off()
ax.set_xticks(x); ax.set_xlabel('Fourier degree $|S|$'); ax.set_ylabel('Fourier weight'); ax.legend(loc='upper right',ncol=1,fontsize=7,borderaxespad=0); fig.tight_layout(); fig.savefig(OUT+'selection.pdf')
