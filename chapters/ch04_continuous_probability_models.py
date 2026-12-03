"""Chapter 04: Continuous Probability Models (Normal, LogNormal, Beta)

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_04_01():
    """Chapter 04, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    mu, sigma = 300.0, 50.0
    for n_strips in [10, 100, 1000]:
        edges = np.linspace(200.0, 400.0, n_strips + 1)
        dx = edges[1] - edges[0]
        mids = 0.5 * (edges[:-1] + edges[1:])
        area = np.sum(stats.norm.pdf(mids, loc=mu, scale=sigma) * dx)
        print(f"N = {n_strips:4d} (dx={dx:5.2f} ms) -> Riemann Area = {area:.6f}")

    exact = stats.norm.cdf(400.0, loc=mu, scale=sigma) - stats.norm.cdf(200.0, loc=mu, scale=sigma)
    print(f"Exact CDF F(400) - F(200)          = {exact:.6f}")

def listing_04_02():
    """Chapter 04, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    for name, mu, sd in [("P1", 0.0, 0.5), ("P2", 0.0, 1.5), ("P3", -2.0, 1.5)]:
        d = stats.norm(loc=mu, scale=sd)
        print(f"{name} Normal({mu:4.1f}, {sd}): P(|X|<=0.5)={d.cdf(0.5)-d.cdf(-0.5):.4f}, P(0.5<X<=1.5)={d.cdf(1.5)-d.cdf(0.5):.4f}")

    rt = stats.norm(loc=300.0, scale=50.0)
    print(f"\nNormal(300, 50): pdf(300)={rt.pdf(300):.6f}, pdf(400)={rt.pdf(400):.6f}")
    print(f"P(300 < RT <= 400) = {rt.cdf(400) - rt.cdf(300):.4f}")
    print(f"Exact 95% quantiles = {np.round(rt.ppf([0.025, 0.975]), 4)} ms")

    rng = np.random.default_rng(42)
    sim = rt.rvs(size=10_000, random_state=rng)
    print(f"10,000 draws -> mean={sim.mean():.2f}, sd={sim.std(ddof=1):.2f}")

def listing_04_03():
    """Chapter 04, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    mu_ln, sigma_ln = 5.8, 0.38
    ln_dist = stats.lognorm(s=sigma_ln, scale=np.exp(mu_ln))

    print(f"LogNormal(5.8, 0.38) -> Mode={np.exp(mu_ln-sigma_ln**2):.1f}, Median={np.exp(mu_ln):.1f}, Mean={np.exp(mu_ln+0.5*sigma_ln**2):.1f}, SD={ln_dist.std():.1f} ms")
    print(f"95% interval         -> {np.round(ln_dist.ppf([0.025, 0.975]), 1)} ms | P(RT>800)={1-ln_dist.cdf(800):.4f}")

    norm_fit = stats.norm(loc=352.0, scale=140.0)
    print(f"Normal(352, 140)     -> P(RT<0)={norm_fit.cdf(0):.4f} (impossible!) | P(RT>800)={1-norm_fit.cdf(800):.4f}")

    rng = np.random.default_rng(42)
    sim_rts = ln_dist.rvs(size=500, random_state=rng)
    log_rts = np.log(sim_rts)
    print(f"500 Simon RTs        -> min={sim_rts.min():.1f}, median={np.median(sim_rts):.1f}, mean={sim_rts.mean():.1f}, max={sim_rts.max():.1f} ms")
    print(f"log(RT) recovery     -> mean={log_rts.mean():.3f} (5.8), sd={log_rts.std(ddof=1):.3f} (0.38)")

def listing_04_04():
    """Chapter 04, Code Listing 4."""
    # [Verified Python — Executed]
    from scipy import stats

    for a, b in [(1, 1), (2, 2), (6, 4), (20, 20), (9, 1)]:
        bd = stats.beta(a, b)
        lo, hi = bd.ppf([0.025, 0.975])
        print(f"Beta({a:2d}, {b:2d}) | mean={bd.mean():.3f} | sd={bd.std():.3f} | pdf(0.5)={bd.pdf(0.5):.3f} | 95%=[{lo:.3f}, {hi:.3f}]")

    print(f"Beta(9, 1) P(theta>=0.8) = {1-stats.beta(9,1).cdf(0.8):.4f} | Beta(6, 4) P(0.4<=theta<=0.8) = {stats.beta(6,4).cdf(0.8)-stats.beta(6,4).cdf(0.4):.4f}")

    # Careful: SciPy uniform takes loc=lower, scale=(upper - lower)!
    u = stats.uniform(loc=2.0, scale=5.0 - 2.0)
    print(f"Uniform(2, 5): pdf(3.5)={u.pdf(3.5):.4f}, P(2.5<=X<=4.0)={u.cdf(4.0)-u.cdf(2.5):.4f}")

def listing_04_05():
    """Chapter 04, Code Listing 5."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    hn = stats.halfnorm(loc=0.0, scale=0.5)
    gam = stats.gamma(a=6.0, scale=1.0 / 2.0)  # Gamma(alpha_g=6, beta_g=2)
    print(f"HalfNormal(0.5)  -> median={hn.median():.3f}, 95th pct={hn.ppf(0.95):.3f}")
    print(f"Gamma(6, rate=2) -> mean={gam.mean():.3f}, sd={gam.std():.3f}, 95%={np.round(gam.ppf([0.025, 0.975]), 3)}")

    rng = np.random.default_rng(7)
    clean = stats.lognorm(s=0.30, scale=np.exp(5.7)).rvs(size=49, random_state=rng)
    lapsed = np.append(clean, 2200.0)
    print(f"\nClean (n=49)     -> Normal({clean.mean():.1f}, {clean.std(ddof=1):.1f}) | LogNormal med={np.exp(np.log(clean).mean()):.1f}")
    print(f"With 1 lapse(50) -> Normal({lapsed.mean():.1f}, {lapsed.std(ddof=1):.1f}) | LogNormal med={np.exp(np.log(lapsed).mean()):.1f}")
    print(f"Normal P(RT < 0) after 1 lapse = {stats.norm.cdf(0, lapsed.mean(), lapsed.std(ddof=1)):.4f} (12.92% impossible!)")

def listing_04_06():
    """Chapter 04, Code Listing 6."""
    import numpy as np
    from scipy import stats
    rt_draws = stats.lognorm(s=0.4, loc=5.5).rvs(size=1000)
    p_int = stats.norm.pdf(400, loc=300, scale=2500) - stats.norm.pdf(200, loc=300, scale=2500)
    print(np.median(rt_draws), p_int)

def listing_04_07():
    """Chapter 04, Code Listing 7."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    rt_draws = stats.lognorm(s=0.4, scale=np.exp(5.5)).rvs(size=1000, random_state=rng)
    p_int = stats.norm.cdf(400, loc=300, scale=50) - stats.norm.cdf(200, loc=300, scale=50)
    print(f"Median RT = {np.median(rt_draws):.2f} ms, P(200 <= X <= 400) = {p_int:.4f}")

if __name__ == "__main__":
    print("Chapter 04: Continuous Probability Models (Normal, LogNormal, Beta) — 7 verified Python listings available.")
    print("Available functions:", ['listing_04_01', 'listing_04_02', 'listing_04_03', 'listing_04_04', 'listing_04_05', 'listing_04_06', 'listing_04_07'])
