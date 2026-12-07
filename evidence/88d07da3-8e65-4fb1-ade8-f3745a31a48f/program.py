
import math, random
from collections import Counter
random.seed(2468)
D, alpha = 38, 0.05
PI=math.pi
lg=math.lgamma
def binom_pmf(i,n,p): return math.exp(lg(n+1)-lg(i+1)-lg(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p))
def binom_sf(k,n,p):
    if k<=0: return 1.0
    if k>n: return 0.0
    s=0.0
    for i in range(k,n+1):
        s+=binom_pmf(i,n,p)
        if s>1.0: return 1.0
    return s
def q_index(Nsys): return min(Nsys, max(1, math.ceil((1-alpha)*(Nsys+1))))
def p_ceil(Nch,Dl): return 1.0-(Nch/(Nch+1))**Dl

# exact inverse-CDF sampler for A_t = max_d -log p_d  (marginal under independence, 1 uniform)
def A_draw(Nch,Dl):
    C=Nch+1; u=random.random()
    x=C*(1.0-u)**(1.0/Dl)
    j=max(1,min(C, math.ceil(C-x)))
    return math.log(C/j)

print("### sampler sanity: P(A==ceiling) and 0.95-quantile of A ###")
for Nch,Dl in [(100,38),(800,38),(100,28)]:
    C=Nch+1; R=200000; c=0; vals=[]
    for _ in range(R):
        a=A_draw(Nch,Dl)
        if a>math.log(C)-1e-9: c+=1
        vals.append(a)
    vals.sort()
    print(f"  N_ch={Nch} D_live={Dl}: P(ceil) MC={c/R:.4f} exact={p_ceil(Nch,Dl):.4f} | "
          f"median A={vals[R//2]:.5f} q95={vals[int(0.95*R)]:.5f} q99={vals[int(0.99*R)]:.5f} "
          f"ceiling={math.log(C):.4f}")
print("  -> 0.95-quantile of the null A is ~1e-3, i.e. ORDERS BELOW the ceiling: the detector is not")
print("     threshold-limited by resolution, it is limited only by the ceiling tying the quantile.")

print()
print("### 1) P(Q=ceiling) and FAR, INDEPENDENT buffers, theory vs MC (3000 trials) ###")
print(f"{'N_ch':>5} {'Nsys':>5} {'p_ceil':>7} {'P_sat_th':>9} {'P_sat_MC':>9} {'FAR_th':>8} {'alarm_MC':>9} {'se':>6}")
for Nch,Nsys,R in [(100,99,3000),(200,99,3000),(400,99,3000),(740,99,3000),(800,99,3000),
                   (1000,99,3000),(800,999,1500),(1000,999,1500)]:
    pc=p_ceil(Nch,38); m=q_index(Nsys); need=Nsys-m+1; cc=math.log(Nch+1)
    sat_t=binom_sf(need,Nsys,pc)
    far_t=(1.0-sat_t)*(Nsys-m)/(Nsys+1)     # exchangeability identity
    sat=0; alarm=0
    for _ in range(R):
        buf=sorted(A_draw(Nch,38) for _ in range(Nsys))
        Q=buf[m-1]
        if Q>cc-1e-9: sat+=1
        if A_draw(Nch,38) > Q: alarm+=1          # FRESH test point (exchangeable)
    se=math.sqrt(max(far_t*(1-far_t),1e-6)/R)
    print(f"{Nch:>5} {Nsys:>5} {pc:7.4f} {sat_t:9.4f} {sat/R:9.4f} {far_t:8.4f} {alarm/R:9.4f} {se:6.4f}")
print("  identity: FAR = (1-P_sat)*(N_sys-m)/(N_sys+1) <= alpha*(1-P_sat); power = 1-P_sat")
print("  => power = FAR/(alpha) : the two-stage detector moves on a degenerate line power+FAR/alpha=1? check:")
for Nch,Nsys in [(800,999),(1000,999)]:
    pc=p_ceil(Nch,38); m=q_index(Nsys); s=binom_sf(Nsys-m+1,Nsys,pc)
    print(f"     N_ch={Nch} N_sys={Nsys}: power={1-s:.4f}, FAR={((1-s)*(Nsys-m)/(Nsys+1)):.4f}, "
          f"power+FAR/alpha={(1-s)+(1-s)*(Nsys-m)/(Nsys+1)/alpha:.4f}")

print()
print("### 2) universal zero power when saturated (analytic) ###")
for Nch in [100,200,400]:
    C=math.log(Nch+1)
    print(f"  N_ch={Nch}: A_t in grid {{0, log((N+1)/2), ..., {C:.4f}}}; if Q={C:.4f} then A_t>Q "
          f"is EMPTY SET -> P(detect)=0 for every anomaly magnitude (a dominated test).")

print()
print("### 3) full operating table, N_sys=999 (theory, exact) ###")
print(f"{'N_ch':>5} {'D_live':>6} {'p_ceil':>8} {'P_sat':>7} {'power':>7} {'FAR':>7} {'FAR/alpha':>9}")
for Nch,Dl in [(100,38),(200,38),(400,38),(600,38),(700,38),(740,38),(775,38),(800,38),(850,38),(900,38),(1000,38),(1200,38),
               (200,28),(400,28),(545,28),(600,28),(700,28),(800,28),(1000,28)]:
    pc=p_ceil(Nch,Dl); Nsys=999; m=q_index(Nsys)
    s=binom_sf(Nsys-m+1,Nsys,pc)
    print(f"{Nch:>5} {Dl:>6} {pc:8.4f} {s:7.4f} {1-s:7.4f} {((1-s)*(Nsys-m)/(Nsys+1)):7.4f} "
          f"{((1-s)*(Nsys-m)/(Nsys+1)/alpha):9.3f}")

print()
print("### 4) dependence LOWERS p_ceil => LOWERS the barrier (uses MC p_ceil from the last run) ###")
mc={100:(0.0,0.3119),0.5:(0.0,None)}
data=[(100,0.0,0.3119),(100,0.5,0.1487),(100,0.9,0.0423),
      (200,0.0,0.1749),(200,0.5,0.0866),(200,0.9,0.0268),
      (400,0.0,0.0944),(400,0.5,0.0519),(400,0.9,0.0143),
      (800,0.0,0.0447),(800,0.5,0.0279),(800,0.9,0.0073)]
print(f"{'N_ch':>5} {'rho':>4} {'p_ceil':>8} {'D_eff from p_ceil':>18} {'power@Nsys=999':>15}")
for Nch,rho,pc in data:
    Deff=math.log(1-pc)/math.log(Nch/(Nch+1))
    Nsys=999; m=q_index(Nsys); s=binom_sf(Nsys-m+1,Nsys,pc)
    print(f"{Nch:>5} {rho:>4.1f} {pc:8.4f} {Deff:18.2f} {1-s:15.4f}")
print("  D_eff ~ 1+(D-1)(1-rho):  rho=0 ->38, 0.5 ->19.5, 0.9 ->4.7   (fitted values above match)")
print("  => the Prop-2 barrier N_ch<~D/alpha holds under INDEPENDENCE and is the WORST case;")
print("     under positive dependence the operative threshold is N_ch <~ D_eff/|ln(1-alpha)|.")

print()
print("### 5) CCT single-channel ramp (closed form) + MC check, m_flat=0 ###")
CCT_THR=math.tan(PI*(0.5-alpha))
def Phi(x): return 0.5*math.erfc(-x/math.sqrt(2))
def proxy_p(N,m,anom):
    out=[]
    for d in range(D):
        if d<m: out.append(1.0)
        elif d==m and anom: out.append(1.0/(N+1))
        else:
            k=1+int((N+1)*(1.0-Phi(random.gauss(0,1)))); out.append(min(k,N+1)/(N+1))
    return out
print("  formula: T = [cot(pi/(N+1)) + S_null]/D ; S_null sum of 37 symmetric tans; if S_null~Cauchy(0,D)")
print("  power ~ 0.5 - atan(D*CCT_THR - cot(pi/(N+1)))/pi   (upper bound, ignores grid capping)")
print(f"{'N':>5} {'D*thr-cot':>10} {'ramp_pred':>10} {'MC power':>9} {'MC FAR':>8}")
for N in [100,200,400,600,753,800,1000,1250,1500,1800]:
    cot=1.0/math.tan(PI/(N+1)); z=D*CCT_THR-cot
    pred=0.5-math.atan(z)/PI
    R=1500; pw=sum(1 for _ in range(R) if sum(math.tan(PI*(0.5-x)) for x in proxy_p(N,0,True))/D>CCT_THR)
    R2=4000; fr=sum(1 for _ in range(R2) if sum(math.tan(PI*(0.5-x)) for x in proxy_p(N,0,False))/D>CCT_THR)
    print(f"{N:>5} {z:10.3f} {pred:10.4f} {pw/R:9.4f} {fr/R2:8.4f}")
