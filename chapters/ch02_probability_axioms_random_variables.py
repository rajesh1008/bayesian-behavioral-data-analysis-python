"""Chapter 02: Probability Axioms & Random Variables

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_02_01():
    """Chapter 02, Code Listing 1."""
    # [Verified Python — Executed]
    import itertools
    import numpy as np
    import pandas as pd

    # 1. Construct Omega and full Event Space F = P(Omega) for 2 coin tosses
    omega = ("HH", "HT", "TH", "TT")
    event_space = [
        frozenset(subset)
        for r in range(len(omega) + 1)
        for subset in itertools.combinations(omega, r)
    ]
    elem_probs = {"HH": 0.25, "HT": 0.25, "TH": 0.25, "TT": 0.25}

    def prob_event(event: frozenset[str], p_map: dict[str, float]) -> float:
        return sum(p_map[w] for w in event)

    # 2. Verify all three Kolmogorov axioms across all 16 events in F
    axiom1 = all(prob_event(E, elem_probs) >= 0.0 for E in event_space)
    axiom2 = np.isclose(prob_event(frozenset(omega), elem_probs), 1.0)
    axiom3 = all(
        np.isclose(
            prob_event(A | B, elem_probs),
            prob_event(A, elem_probs) + prob_event(B, elem_probs),
        )
        for A in event_space
        for B in event_space
        if A.isdisjoint(B)
    )
    print(f"|Omega| = {len(omega)}, |F| = {len(event_space)}")
    print(f"Axiom 1 (Non-negativity): {axiom1}")
    print(f"Axiom 2 (Unit Measure):   {axiom2}")
    print(f"Axiom 3 (Disjoint Add.):  {axiom3}")

    # 3. Compare naive categorical parameters vs. 1-parameter Binomial
    rows = []
    for n in [1, 2, 3, 5, 10, 20, 100]:
        rows.append({
            "Trials (n)": n,
            "|Omega| = 2^n": f"{2**n:,}" if n <= 20 else f"{2**n:.2e}",
            "Naive Params (2^n - 1)": f"{2**n - 1:,}" if n <= 20 else f"{2**n - 1:.2e}",
            "Binomial Params": 1,
        })
    print(pd.DataFrame(rows).to_string(index=False))

def listing_02_02():
    """Chapter 02, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # 1. Prof. Yadav's L03 BKTR dataset: 7 'yes' and 3 'no' in n = 10 trials
    thetas = np.array([0.2, 0.6, 0.7, 0.8, 0.9])
    liks = stats.binom.pmf(k=7, n=10, p=thetas)
    for t, l in zip(thetas, liks):
        print(f"theta = {t:.1f} -> L(theta | 7 Yes, 3 No) = {l:.5f}")

    # 2. Kanpur daily road accidents: identity map X(w) vs threshold map Y(w)
    accidents = rng.poisson(lam=12.0, size=30)
    high_rate = (accidents > 10).astype(int)
    print(f"First 10 days accidents X(w): {accidents[:10].tolist()}")
    print(f"High-rate indicator Y(w):     {high_rate[:10].tolist()}")
    print(f"Proportion high-rate (>10):   {high_rate.mean():.3f}")

    # 3. Continuous Reaction Times: RT ~ LogNormal(mu=5.8, sigma=0.35) in ms
    mu_rt, sigma_rt = 5.8, 0.35
    rt_dist = stats.lognorm(s=sigma_rt, scale=np.exp(mu_rt))
    print(f"Median RT = exp(5.8) = {np.exp(mu_rt):.1f} ms")
    print(f"P(250 <= RT <= 400)  = {rt_dist.cdf(400) - rt_dist.cdf(250):.4f}")
    print(f"Density f(550 ms)    = {rt_dist.pdf(550):.6f} ms^-1 (NOT a probability!)")

    for delta in [50.0, 5.0, 0.5, 0.005, 1e-6]:
        p_win = rt_dist.cdf(550 + delta) - rt_dist.cdf(550 - delta)
        print(f"P(550 +/- {delta:<6g} ms) = {p_win:.8f}")

def listing_02_03():
    """Chapter 02, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng_edge = np.random.default_rng(42)

    # Failure A: Simplex violation in 2-trial categorical assigner
    theta_bad = np.array([0.45, 0.35, 0.30])
    print(f"Simplex sum = {theta_bad.sum():.2f} -> P(TT) = {1.0 - theta_bad.sum():.2f} (Violates Axiom 1!)")

    # Failure B: Response perseveration (correlated trials) breaks i.i.d. Binomial
    n_sim = 50_000
    t1 = rng_edge.binomial(1, 0.5, size=n_sim)
    stay = rng_edge.binomial(1, 0.85, size=n_sim)
    t2 = np.where(stay == 1, t1, 1 - t1)
    emp_probs = np.bincount(t1 + t2, minlength=3) / n_sim
    binom_probs = stats.binom.pmf([0, 1, 2], n=2, p=0.5)
    for x in [0, 1, 2]:
        print(f"X={x}: Perseveration={emp_probs[x]:.3f} vs. i.i.d. Binomial={binom_probs[x]:.3f}")

    # Failure C: Normal distribution leaks mass onto negative reaction times
    rt_dist = stats.lognorm(s=0.35, scale=np.exp(5.8))
    rt_samples = rt_dist.rvs(size=5_000, random_state=rng_edge)
    wrong_norm = stats.norm(loc=rt_samples.mean(), scale=rt_samples.std())
    print(f"LogNormal P(RT < 0) = {rt_dist.cdf(0):.6f}")
    print(f"Normal    P(RT < 0) = {wrong_norm.cdf(0):.6f} (Impossible negative RT mass!)")

def listing_02_04():
    """Chapter 02, Code Listing 4."""
    # [Verified Python — Executed]
    import numpy as np

    def validate_discrete_assigner(
        p_map: dict[str, float], tol: float = 1e-9
    ) -> tuple[bool, list[str]]:
        errors: list[str] = []
        if not p_map:
            return False, ["Sample space cannot be empty."]
        negatives = {k: v for k, v in p_map.items() if v < -tol}
        if negatives:
            errors.append(f"Axiom 1 violated (negative probabilities): {negatives}")
        total = sum(p_map.values())
        if not np.isclose(total, 1.0, atol=tol):
            errors.append(f"Axiom 2 violated (sum = {total:.6f} != 1.0)")
        return (len(errors) == 0), errors

    print("Valid:",  validate_discrete_assigner({"A": 0.2, "B": 0.5, "C": 0.3}))
    print("Bad A1:", validate_discrete_assigner({"A": 0.6, "B": 0.5, "C": -0.1}))
    print("Bad A2:", validate_discrete_assigner({"A": 0.4, "B": 0.4}))

def listing_02_05():
    """Chapter 02, Code Listing 5."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rt_dist = stats.lognorm(s=0.35, scale=np.exp(5.8))
    p_interval = rt_dist.cdf(450) - rt_dist.cdf(300)
    p_neg_norm = stats.norm(loc=350, scale=150).cdf(0)
    print(f"Correct P(300 <= RT <= 450):       {p_interval:.4f}")
    print(f"Normal(350, 150) leaks P(RT <= 0): {p_neg_norm:.5f}")

if __name__ == "__main__":
    print("Chapter 02: Probability Axioms & Random Variables — 5 verified Python listings available.")
    print("Available functions:", ['listing_02_01', 'listing_02_02', 'listing_02_03', 'listing_02_04', 'listing_02_05'])
