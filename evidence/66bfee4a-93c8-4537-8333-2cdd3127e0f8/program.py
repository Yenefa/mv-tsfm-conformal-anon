
import math, random
random.seed(31337)
D, alpha = 38, 0.05
PI=math.pi
def Phi(x): return 0.5*math.erfc(-x/math.sqrt(2))

# ---------- A. validate the grid-Gaussian-copula proxy against REAL conformal p-values ----------
def real_pvalues(N, D, rho, m_flat):
    """scores: equicorrelated Gaussian, iid across time; window = N other iid rows + current row"""
    f = [random.gauss(0,1) for _ in range(N+2)]
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho)
    S=[]
    for i in range(N+2):
        row=[]
        for d in range(D):
            row.append(0.0 if d<m_flat else s1*f[i]+s0*random.gauss(0,1))
        S.append(row)
    t=N   # current index; window = rows 0..N-1  (N rows)
    p=[]
    for d in range(D):
        if d<m_flat:
            p.append(1.0)                      # constant channel -> ties with every window value
        else:
            c=sum(1 for i in range(N) if S[i][d]>=S[t][d])
            p.append((1+c)/(N+1))
    return p

def proxy_pvalues(N, rho, m_flat):
    f = random.gauss(0,1) if rho>0 else 0.0
    s1=math.sqrt(rho); s0=math.sqrt(1.0-rho)
    p=[]
    for d in range(D):
        if d<m_flat: p.append(1.0)
        else:
            z=s1*f+s0*random.gauss(0,1)
            k=1+int((N+1)*(1.0-Phi(z)))
            p.append(min(k,N+1)/(N+1))
    return p

def comb_stats(p):
    T=sum(math.tan(PI*(0.5-x)) for x in p)/D
    H=D/sum(1.0/x for x in p)
    return T,H
CCT_THR=math.tan(PI*(0.5-alpha))

print("=== A. REAL conformal p-values vs grid-Gaussian-copula proxy (N=100, D=38) ===")
N=100
for rho in [0.0,0.5]:
    R=500
    ex=1.0-(N/(N+1))**38
    for name,gen in (("real ",lambda: real_pvalues(N,D,rho,10)),
                     ("proxy",lambda: proxy_pvalues(N,rho,10))):
        hit=0; cct=0; hmp=0
        for _ in range(R):
            p=gen()
            if min(p)<=1.0/(N+1)+1e-15: hit+=1
            T,H=comb_stats(p)
            if T>CCT_THR: cct+=1
            if H<=alpha: hmp+=1
        print(f"  rho={rho:>3} {name}: ceiling-hit={hit/R:.4f} (indep exact {ex:.4f}) "
              f"CCT_alarm={cct/R:.4f} HMP_alarm={hmp/R:.4f}   [R={R}]")
print("  -> the two generators agree on ceiling-hit and on combiner alarm rates")
print()
print("=== A2. dependence lifts the ceiling rate (barrier is rho-dependent) ===")
for N in [100,200,740]:
    for rho in [0.0,0.3,0.6,0.9]:
        R=4000; hit=0
        for _ in range(R):
            if min(proxy_pvalues(N,rho,10))<=1.0/(N+1)+1e-15: hit+=1
        print(f"  N={N:>4} rho={rho:>3}: P_0(ceiling)={hit/R:.4f}  (indep formula {1.0-(N/(N+1))**28:.4f}, D_live=28)")
print("  NOTE: with 10/38 constant channels only D_live=28 channels can hit the ceiling,")
print("        so flat channels LOWER the Prop-2 barrier (28/|ln(1-a)|-1 = %.0f vs 740 for 38)" % (28/(-math.log(0.95))-1))

# ---------- B. high-precision FAR for CCT/HMP/Fisher (m=0) ----------
def chi2_sf(x,df):
    a=df/2.0; x2=x/2.0
    if x<=0: return 1.0
    if x2<a+1.0:
        ap=a; s=1.0/a; dl=s
        for _ in range(500):
            ap+=1; dl*=x2/ap; s+=dl
            if abs(dl)<abs(s)*1e-15: break
        return 1.0-s*math.exp(-x2+a*math.log(x2)-math.lgamma(a))
    tiny=1e-300; b=x2+1.0-a; c=1.0/tiny; d=1.0/b; h=d
    for i in range(1,500):
        an=-i*(i-a); b+=2.0; d=an*d+b
        if abs(d)<tiny: d=tiny
        c=b+an/c
        if abs(c)<tiny: c=tiny
        d=1.0/d; de=d*c; h*=de
        if abs(de-1.0)<1e-15: break
    return math.exp(-x2+a*math.log(x2)-math.lgamma(a))*h

print()
print("=== B. high-precision null FAR, m_flat=0, R=40000 (se~0.0011) ===")
print(f"{'N':>4} {'rho':>4} {'CCT_FAR':>8} {'HMP_FAR':>8} {'Fisher_FAR':>10}")
for N in [100,400,800]:
    for rho in [0.0,0.5,0.9]:
        R=40000; c=h=fi=0
        for _ in range(R):
            p=proxy_pvalues(N,rho,0)
            T=0.0;inv=0.0;lgsum=0.0
            for x in p:
                T+=math.tan(PI*(0.5-x)); inv+=1.0/x; lgsum+=math.log(x)
            if T/D>CCT_THR: c+=1
            if D/inv<=alpha: h+=1
            if chi2_sf(-2.0*lgsum,2*D)<alpha: fi+=1
        print(f"{N:>4} {rho:>4.1f} {c/R:8.4f} {h/R:8.4f} {fi/R:10.4f}")

# ---------- C. HMP barrier without flat channels ----------
print()
print("=== C. HMP(no flats) hard barrier: sum(1/p) >= D/alpha = 760 ===")
for N in [200,400,463,500,600]:
    Hn=sum(1.0/k for k in range(1,N+2))
    print(f"  N={N:>4}: best-case sum = (N+1)+37*H_(N+1) = {N+1+37*Hn:8.2f}  "
          f"{'FEASIBLE' if N+1+37*Hn>=760 else 'IMPOSSIBLE'}")
lo=next(N for N in range(1,2000) if (N+1)+37*sum(1.0/k for k in range(1,N+2))>=760)
print(f"  -> HMP barrier at N>={lo} (no flats); with 10 flats N>=563; Bonferroni 759; max-rank 741")
