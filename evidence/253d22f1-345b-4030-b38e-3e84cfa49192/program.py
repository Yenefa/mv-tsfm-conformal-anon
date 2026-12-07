H=r'''
import math,random,bisect,statistics
from collections import deque
def qs(a,p):
    n=len(a)
    if n==0:return 0.
    if n==1:return a[0]
    x=p*(n-1);i=int(x);f=x-i
    return a[-1] if i>=n-1 else a[i]*(1-f)+a[i+1]*f
def t3(r):
    while True:
        g=r.gauss(0,1);c=r.gauss(0,1)**2+r.gauss(0,1)**2+r.gauss(0,1)**2
        if c>1e-9:return g/math.sqrt(c)
class World:
    def __init__(s,D=38,nc=10,rho=0.7,seed=0,heavy=(2,),glitch=None,gl_mag=1.0,scales=(0.3,1.,3.)):
        s.D=D;s.nc=nc;s.rho=rho;s.nb=4;s.bsz=max(1,(D-nc)//4);s.r=random.Random(seed)
        s.heavy=set(heavy);s.cs=[0.]*D
        for d in range(nc,D):s.cs[d]=scales[(d-nc)%len(scales)]
        s.glitch=glitch;s.gl_mag=gl_mag
    def step(s):
        r=s.r;D=s.D;nc=s.nc;z=[r.gauss(0,1) for _ in range(s.nb)]
        sr=math.sqrt(s.rho);s1=math.sqrt(1-s.rho);o=[0.]*D
        for d in range(nc,D):
            b=min(s.nb-1,(d-nc)//s.bsz)
            e=t3(r) if b in s.heavy else r.gauss(0,1)
            o[d]=s.cs[d]*(sr*z[b]+s1*e)
        if s.glitch:
            for d in range(nc):
                if r.random()<s.glitch:o[d]=s.gl_mag*r.choice((-1,1))
        return o
class Win:
    def __init__(s,N):s.N=N;s.v=deque();s.a=[];s.tot=0.
    def push(s,v):
        if len(s.v)==s.N:
            o=s.v.popleft();s.tot-=o;i=bisect.bisect_left(s.a,o);del s.a[i]
        s.v.append(v);s.tot+=v;bisect.insort(s.a,v)
    def st(s,x):
        a=s.a;n=len(a)
        if n==0:return dict(n=0,u=1.,ng=0,ne=0,q90=0.,iqr=0.,mean=0.,mx=0.,med=0.)
        ge=n-bisect.bisect_left(a,x);gt=n-bisect.bisect_right(a,x)
        return dict(n=n,u=(ge+1)/(n+1),ng=gt,ne=ge-gt,q90=qs(a,.9),iqr=qs(a,.75)-qs(a,.25),
                    mean=s.tot/n,mx=a[-1],med=qs(a,.5))
class OC:
    def __init__(s,N,a):s.N=N;s.a=a;s.b=[];s.dq=deque()
    def thr(s,al=None):
        a=s.a if al is None else al;n=len(s.b)
        if n<60:return float('inf')
        return s.b[min(n,math.ceil((n+1)*(1-a)))-1]
    def push(s,A):
        if len(s.dq)==s.N:
            o=s.dq.popleft();i=bisect.bisect_left(s.b,o);del s.b[i]
        s.dq.append(A);bisect.insort(s.b,A)
'''
exec(H)

# ---------- EXP3: constant (zero-IQR) channel spikes -> does eps blow up? ----------
print('### EXP3: ZERO-IQR CONSTANT CHANNELS + benign single-sample glitches')
print('### anomaly-free world; glitch prob p per constant channel per step, glitch mag g')
print('### Nch=64, Nsys=256, alpha=0.05, D=38 (10 constant). All FARs should be ~0.05.\n')
VAR=['rex_eps','rex_pool','rex_poolmed','rex_cap','rex_winsor','rex_long','maxrank']
def trial(p,gl_mag,Nch=64,T=8000,seed=3,kap=0.1,tau=3.0,L=512):
    w=World(seed=seed,glitch=p,gl_mag=gl_mag,heavy=())
    D=w.D;sw=[Win(Nch) for _ in range(D)];lw=[Win(L) for _ in range(D)]
    ocs={v:OC(256,0.05) for v in VAR};rng=random.Random(1)
    far={v:0 for v in VAR};nn=0;warm=Nch+316
    for t in range(T):
        r=w.step()
        sc=[abs(r[d]-(qs(sw[d].a,.5) if sw[d].a else 0.)) for d in range(D)]
        S=[sw[d].st(sc[d]) for d in range(D)];Lg=[lw[d].st(sc[d]) for d in range(D)]
        iqrs=[x['iqr'] for x in S];means=[x['mean'] for x in S]
        nz=[m for m in means if m>1e-12];poolM=statistics.median(nz) if nz else 1e-12
        nzi=[q for q in iqrs if q>1e-12];poolI=statistics.median(nzi) if nzi else 1e-12
        fp=max(1e-12,kap*poolM);fpi=max(1e-12,kap*poolI)
        A={v:0. for v in VAR};mrk=0.
        for d in range(D):
            x=S[d];lx=Lg[d];s=sc[d];b=-math.log(x['u'])
            if b>mrk:mrk=b
            num=max(0.,s-x['q90'])
            for v in VAR:
                if v=='rex_eps':e=num/(x['iqr']+1e-8)
                elif v=='rex_pool':e=min(tau,num/(x['iqr']+fp))
                elif v=='rex_poolmed':e=min(tau,num/max(x['iqr'],fpi))
                elif v=='rex_cap':e=min(tau,num/(x['iqr']+1e-8))
                elif v=='rex_winsor':
                    z=num/max(x['iqr'],fpi);e=tau*z/(1.+z)
                elif v=='rex_long':
                    e=min(tau,max(0.,s-lx['q90'])/max(lx['iqr'],kap*max(1e-12,statistics.median([y['iqr'] for y in Lg if y['iqr']>1e-12] or [1e-12]))))
                if b+e>A[v]:A[v]=b+e
        A['maxrank']=mrk
        al={v:A[v]>ocs[v].thr() for v in VAR}
        if t>=warm:
            nn+=1
            for v in VAR:
                if al[v]:far[v]+=1
        for v in VAR:ocs[v].push(A[v])
        for d in range(D):sw[d].push(sc[d]);lw[d].push(sc[d])
    return {v:far[v]/nn for v in VAR},{v:ocs[v].thr() for v in VAR}
print(f"{'glitch p/ch/step':>17s} {'g':>5s} |"+''.join(f'{v:>13s}' for v in VAR))
for p in (0.0,0.001,0.005,0.02,0.08):
    for g in (0.5,):
        f,th=trial(p,g)
        print(f'{p:17.3f} {g:5.1f} |'+''.join(f'{f[v]:13.4f}' for v in VAR))
print()
print('thresholds (p=0.005, g=0.5):',{k:(round(v,3) if abs(v)<1e9 else f'{v:.3e}') for k,v in trial(0.005,0.5)[1].items()})
print('thresholds (p=0.08,  g=0.5):',{k:(round(v,3) if abs(v)<1e9 else f'{v:.3e}') for k,v in trial(0.08,0.5)[1].items()})
