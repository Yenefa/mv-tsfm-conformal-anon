
import math, random
random.seed(4242)
D, alpha = 38, 0.05
PI = math.pi
CCT_THR = math.tan(PI*(0.5-alpha))       # reject CCT if T > CCT_THR

def Phi(x): return 0.5*math.erfc(-x/math.sqrt(2))

# ---- regularized upper incomplete gamma (Numerical Recipes) for Fisher ----
def _gser(a,x):
    if x<=0: return 0.0
    ap=a; s=1.0/a; dl=s
    for _ in range(1000):
        ap+=1; dl*=x/ap; s+=dl
        if abs(dl)<abs(s)*1e-14: break
    return s*math.exp(-x+a*math.log(x)-math.lgamma(a))
def _gcf(a,x):
    tiny=1e-300; b=x+1.0-a; c=1.0/tiny; d=1.0/b; h=d
    for i in range(1,1000):
        an=-i*(i-a); b+=2.0; d=an*d+b
        if abs(d)<tiny: d=tiny
        c=b+an/c
        if abs(c)<tiny: c=tiny
        d=1.0/d; de=d*c; h*=de
        if abs(de-1.0)<1e-14: break
    return math.exp(-x+a*math.log(x)-math.lgamma(a))*h
def chi2_sf(x, df):
    a=df/2.0; x2=x/2.0
    return 1.0-_gser(a,x2) if x2 < a+1.0 else _gcf(a,x2)

# ---- discrete conformal p-values via grid-Gaussian-copula ----
def draw_p(N, rho, m_flat, variant, anom, rng=random):
    f = rng.gauss(0,1) if rho>0 else 0.0
    p=[]
    for d in range(D):
        if d < m_flat:
            p.append(1.0 if variant=='raw' else N/(N+1))       # flat channel: s_t ties ALL window
        elif (d == m_flat) and anom:
            p.append(1.0/(N+1))                               # inf-SNR anomaly, clean window
        else:
            z = math.sqrt(rho)*f + math.sqrt(1-rho)*rng.gauss(0,1)
            w = 1.0-Phi(z)
            k = 1+int((N+1)*w)
            if k>N+1: k=N+1
            p.append(k/(N+1))
    return p

def stats(p):
    T=0.0; inv=0.0; lg=0.0
    for x in p:
        T += math.tan(PI*(0.5-x))
        inv += 1.0/x
        lg += math.log(x)
    return T/D, D/inv, chi2_sf(-2.0*lg, 2*D)

def rate(N, rho, m_flat, variant, anom, R):
    c=h=fi=0
    for _ in range(R):
        p=draw_p(N,rho,m_flat,variant,anom)
        T,H,pF=stats(p)
        if T>CCT_THR: c+=1
        if H<=alpha:  h+=1
        if pF<alpha:  fi+=1
    return c/R, h/R, fi/R

print("### PART A: right-endpoint singularity at p=1.0 (CCT) ###")
for m in [0,1,10]:
    p=draw_p(100,0.0,m,'raw',True)
    T,H,pF=stats(p)
    print(f"  m_flat={m:>2} (raw p=1): CCT T={T:12.4e}  p_CCT={0.5-math.atan(T)/PI:.6f}  HMP={H:.4f}  pF={pF:.3e}")
print("  -> tan(pi(0.5-1.0)) = -inf (float %.3e); a SINGLE flat channel drives T -> -inf, p_CCT -> 1" % math.tan(-PI/2))
print()
print("### PART B: clipped flat channels (p capped at N/(N+1)), m_flat=10 of 38 ###")
print(f"CCT reject iff T > {CCT_THR:.4f};  HMP reject iff D/sum(1/p) <= {alpha};  Fisher reject iff pF<{alpha}")
print(f"{'N':>4} {'rho':>4} | {'CCT_FAR':>8} {'CCT_pow':>8} | {'HMP_FAR':>8} {'HMP_pow':>8} | {'Fis_FAR':>8} {'Fis_pow':>8}")
for N in [50,100,200,400,800]:
    for rho in [0.0,0.5,0.9]:
        F=rate(N,rho,10,'clip',False,6000); P=rate(N,rho,10,'clip',True,1500)
        print(f"{N:>4} {rho:>4.1f} | {F[0]:8.4f} {P[0]:8.4f} | {F[1]:8.4f} {P[1]:8.4f} | {F[2]:8.4f} {P[2]:8.4f}")
print()
print("### PART C: no flat channels (m=0), clipped == raw; dependence effect on size ###")
print(f"{'N':>4} {'rho':>4} | {'CCT_FAR':>8} {'CCT_pow':>8} | {'HMP_FAR':>8} {'HMP_pow':>8} | {'Fis_FAR':>8} {'Fis_pow':>8}")
for N in [100,400]:
    for rho in [0.0,0.5,0.9]:
        F=rate(N,rho,0,'clip',False,6000); P=rate(N,rho,0,'clip',True,1500)
        print(f"{N:>4} {rho:>4.1f} | {F[0]:8.4f} {P[0]:8.4f} | {F[1]:8.4f} {P[1]:8.4f} | {F[2]:8.4f} {P[2]:8.4f}")

print()
print("### PART D: HMP closed-form detectability barrier (m_flat=10) ###")
print("  HMP can fire at all only if sum(1/p) >= D/alpha = 760.")
print("  best case (1 anomalous at 1/(N+1), flats at 1/p=1, nulls at E[1/p]=H_{N+1}):")
D_alpha=D/alpha
for N in [50,100,200,400,600,700,800,1000]:
    Hn = sum(1.0/k for k in range(1,N+2))
    best = (N+1) + (D-10-1)*Hn + 10
    print(f"  N={N:>4}: sum_max~{best:8.2f}  {'FEASIBLE' if best>=D_alpha else 'IMPOSSIBLE'}")
lo=1
for N in range(1,2001):
    Hn=sum(1.0/k for k in range(1,N+2))
    if (N+1)+(D-11)*Hn+10 >= D_alpha: lo=N; break
print(f"  -> HMP hard barrier at N >= {lo} (vs 759 for Bonferroni, vs 741 for max-rank ceiling)")
print()
print("### PART E: CCT structural rule with m flat channels (clipped) ###")
print("  anomaly contributes +cot(pi/(N+1)) ~ (N+1)/pi ; each clipped flat channel contributes -cot(pi/(N+1))")
print("  => CCT fires only if (n_anom - m_flat)*cot(pi/(N+1)) > (D-?)*CCT_THR ... test empirically:")
for N in [100,200,400]:
    cot = 1.0/math.tan(PI/(N+1))
    print(f"  N={N}: cot(pi/(N+1))={cot:8.3f}, need sum of tan> {38*CCT_THR:8.2f}; "
          f"net per (anom-flat) pair = {cot:8.3f} -> n_anom - m_flat must be >= {-(-38*CCT_THR//cot):.0f}")
    for na in [10,11,12,15,20]:
        m=10
        p=[1.0/(N+1)]*na+[N/(N+1)]*m+[0.5]*(D-na-m)
        T,H,pF=stats(p)
        print(f"      n_anom={na:>2}: T={T:8.3f} -> {'FIRE' if T>CCT_THR else 'miss'}")
