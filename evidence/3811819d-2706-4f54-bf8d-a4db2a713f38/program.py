
import math, random, statistics
random.seed(20240607)

have_np = False
try:
    import numpy as np
    have_np = True
    print("numpy available:", np.__version__)
except Exception as e:
    print("numpy NOT available:", e)

D = 38
alpha = 0.05
th = alpha / D                     # Bonferroni per-channel threshold
print(f"D={D} alpha={alpha} per-channel threshold alpha/D = {th:.8g}")
print(f"D/alpha = {D/alpha}   (claim: det collapse for N < D/alpha - 1 = {D/alpha-1})")
print()

# ---------- exact theory (grid-valued conformal p-values) ----------
# det Bonferroni: p in {1/(N+1),...,1};  alarm iff min_d p_d <= alpha/D
def n_grid_ok(N):                  # #grid points  k/(N+1) <= alpha/D
    return math.floor((N + 1) * th + 1e-12)

def det_theory(N, n_anom):
    if 1.0 / (N + 1) <= th + 1e-15:      # anomalous channel alone triggers
        return 1.0
    p0 = n_grid_ok(N) / (N + 1)          # null channel hit prob
    return 1.0 - (1.0 - p0) ** (D - n_anom)

# randomized Bonferroni: p^rand = (U + #{s_i > s_t})/(N+1)
#   null channel -> exactly Uniform(0,1); infinite-SNR anomaly -> U/(N+1)
def rand_theory(N, n_anom):
    q = min(1.0, (N + 1) * th)           # = min(1, alpha*(N+1)/D)  <-- Prop-1 claim
    return 1.0 - (1.0 - q) ** n_anom * (1.0 - th) ** (D - n_anom)

# ---------- Monte Carlo ----------
def mc(N, n_anom, R=200000):
    hit_d = hit_r = 0
    for _ in range(R):
        pd_min = 2.0; pr_min = 2.0
        for d in range(D):
            if d < n_anom:
                pd = 1.0 / (N + 1)
                pr = random.random() / (N + 1)
            else:
                pd = (1 + random.randrange(N + 1)) / (N + 1)   # uniform on grid
                pr = random.random()                            # continuous uniform
            if pd < pd_min: pd_min = pd
            if pr < pr_min: pr_min = pr
        if pd_min <= th + 1e-15: hit_d += 1
        if pr_min <= th: hit_r += 1
    return hit_d / R, hit_r / R

print("=== Monte Carlo R=200000, k=1 infinite-SNR anomaly on channel 0 ===")
print(f"{'N':>5} {'det_null':>9} {'det_anom':>9} | {'rnd_null':>9} {'rnd_anom':>9} {'rnd_anom-th':>11} | "
      f"{'th:min(1,a(N+1)/D)':>18} {'det_th_anom':>11}")
hdr = []
for N in [50, 100, 200, 400, 800]:
    dn, da = mc(N, 1, R=60000)
    rn, ra = mc(N, 1, R=60000)
    # note: same R reused for null/anom in one pass below (kept separate for clarity)
    print(f"{N:>5} {dn:9.4f} {da:9.4f} | {rn:9.4f} {ra:9.4f} {ra-rn:11.4f} | "
          f"{min(1.0, alpha*(N+1)/D):18.4f} {det_theory(N,1):11.6f}")

print()
print("=== exact theory + MC check of null rates ===")
for N in [50, 100, 200, 400, 800]:
    dn = det_theory(N, 0); rn = rand_theory(N, 0)
    da = det_theory(N, 1); ra = rand_theory(N, 1)
    print(f"N={N:>4}: det null={dn:.6f} anom={da:.6f} | rnd null={rn:.6f} anom={ra:.6f} "
          f"(attributable={min(1.0,alpha*(N+1)/D):.6f}, excess over null={ra-rn:+.6f})")

print()
print("=== knife-edge scan: transition of det power 0 -> 1 and rnd power -> 1 ===")
print(f"{'N':>5} {'1/(N+1)':>10} {'alpha/D':>10} {'det_anom':>9} {'rnd_anom':>9}")
for N in [735, 738, 739, 740, 745, 750, 755, 757, 758, 759, 760, 761, 765, 770]:
    print(f"{N:>5} {1/(N+1):10.6f} {th:10.6f} {det_theory(N,1):9.4f} {rand_theory(N,1):9.4f}")

print()
print("=== N required for rnd power = 1.0 (and det power = 1.0) ===")
for N in range(755, 762):
    print(f"  N={N}: rnd power = {rand_theory(N,1):.6f}, det power = {det_theory(N,1):.1f}")

print()
print("=== sensitivity: number of anomalous channels needed at N=100/200 with det Bonferroni ===")
for N in [100, 200]:
    for m in [1, 2, 5, 10, 20, 38]:
        print(f"  N={N} m_anom={m:>2}: det alarm={det_theory(N,m):.6f}  rnd alarm={rand_theory(N,m):.6f}")
