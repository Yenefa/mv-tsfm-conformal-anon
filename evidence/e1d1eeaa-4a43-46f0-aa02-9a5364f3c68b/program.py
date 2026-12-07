exec(open('harness.py').read())
# ---------------- EXP2: detection horizon within a prolonged burst ----------------
# add robust long-window variants + per-channel freeze
import math
def run_horizon(world, burst_starts, Lb, mag, k, Nch=64, L=512, Nsys=256, alpha=0.05,
                kappa=0.1, tau=10.0, freeze=False, T=6000, seed=5):
    D=world.D
    rng=random.Random(seed); rr=random.Random(seed+1)
    ch=[Chan(Nch,L) for _ in range(D)]
    ocs={a:OC(Nsys,alpha) for a in ('maxraw','rex_q90','rex_robust','rex_q90_freeze')}
    pool=list(range(world.nc,D))
    anom={}
    for st in burst_starts:
        chans=rr.sample(pool,k)
        for t in range(st,st+Lb):
            anom[t]=[(d,mag*world.cs[d]) for d in chans]
    pos_al={a:[0]*Lb for a in ocs}; pos_n=[0]*Lb
    far={a:0 for a in ocs}; nnull=0
    warm=Nch+Nsys+40
    for t in range(T):
        r=world.step(); a=anom.get(t)
        if a:
            for (d,m) in a: r[d]+=m
        sc=[ch[d].score(r[d]) for d in range(D)]
        st=[ch[d].sw.stats(sc[d]) for d in range(D)]
        LG=[ch[d].lw.stats(sc[d]) for d in range(D)]
        means=[x['mean'] for x in st]; nz=[m for m in means if m>1e-12]
        pool_m=statistics.median(nz) if nz else 1e-12
        fpool=max(1e-8,kappa*pool_m)
        maxraw=max(sc); q90v=0.0; robv=0.0
        for d in range(D):
            x=st[d]; lg=LG[d]; base=-math.log(x['u'])
            num=max(0.0,sc[d]-x['q90'])
            v=base+min(tau,num/(x['iqr']+fpool))
            if v>q90v: q90v=v
            # robust: long-window median/MAD-based
            med_l=lg['med']; mad_l=1.4826*0.5*(lg['q90']-lg['med']) if False else 1.4826*(lg['q90']-lg['med'])/1.2816
            fl=max(1e-8,kappa*pool_m)
            v2=base+min(tau,max(0.0,sc[d]-lg['q90'])/(1.4826*max(1e-12,(lg['q90']-lg['med']))+fl))
            if v2>robv: robv=v2
        A=dict(maxraw=maxraw,rex_q90=q90v,rex_robust=robv,rex_q90_freeze=q90v)
        al={n_:A[n_]>ocs[n_].thr() for n_ in ocs}
        if t>=warm:
            if a is None:
                nnull+=1
                for n_ in ocs:
                    if al[n_]: far[n_]+=1
            else:
                # position inside which burst?
                for st0 in burst_starts:
                    if st0<=t<st0+Lb:
                        p=t-st0; pos_n[p]+=1
                        for n_ in ocs:
                            if al[n_]: pos_al[n_][p]+=1
                        break
        for n_ in ocs: ocs[n_].push(A[n_])
        do_push = not (freeze and al['rex_q90_freeze'])
        if do_push:
            for d in range(D): ch[d].push(r[d],sc[d])
    return far, nnull, pos_al, pos_n, {k:ocs[k].thr() for k in ocs}

print('### EXP2: recall by POSITION inside a prolonged burst (k=1, mag=8 sigma, Nch=64)')
print('###  theoretical q90-contamination horizon = ceil((1-0.90)*Nch) =', math.ceil(0.10*64),'steps\n')
w=World(seed=21)
for Lb in (20,100):
    far,nn,pa,pn,thr=run_horizon(w,[1200,2600,4000],Lb,8.0,1)
    print(f'--- burst length Lb={Lb}  (null FAR: '+', '.join(f'{k}={far[k]/nn:.3f}' for k in far)+')')
    hdr='pos   '+''.join(f'{a:>18s}' for a in pa)
    print(hdr)
    for p in list(range(0,min(Lb,14)))+([15,20,30,40,60,80,99] if Lb==100 else []):
        if p<len(pn) and pn[p]>0:
            print(f'{p:<6d}'+''.join(f'{pa[a][p]/pn[p]:18.2f}' for a in pa))
    print('  thr:',{k:round(v,2) for k,v in thr.items()}); print()
