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

def listing_02_06():
    """Chapter 02, Code Listing 6."""
    # [Verified Python — Executed]
    import itertools
    import numpy as np
    import pandas as pd

    # 1. Define Sample Space Omega and elementary probability weights
    omega = ("Pos", "Neu", "Neg")
    p_elem = {"Pos": 0.50, "Neu": 0.30, "Neg": 0.20}

    # 2. Construct the full Event Space F = P(Omega) (all 2^3 = 8 subsets)
    event_space = [
        frozenset(subset)
        for r in range(len(omega) + 1)
        for subset in itertools.combinations(omega, r)
    ]

    def assign_prob(event, elem_probs):
        """Additivity assigner: sum elementary weights over outcomes in event."""
        return sum(elem_probs[w] for w in event)

    def audit_probability_space(omega_set, f_space, prob_map):
        """Exhaustively test Kolmogorov's three axioms across all events in F."""
        # Axiom 1: P(E) >= 0 for every E in F
        ax1 = all(prob_map[e] >= -1e-12 for e in f_space)
        # Axiom 2: P(Omega) == 1
        ax2 = bool(np.isclose(prob_map[frozenset(omega_set)], 1.0))
        # Axiom 3: P(E1 u E2) == P(E1) + P(E2) for every disjoint pair (E1, E2)
        ax3 = True
        for e1, e2 in itertools.combinations(f_space, 2):
            if e1.isdisjoint(e2):
                if not np.isclose(prob_map[e1 | e2], prob_map[e1] + prob_map[e2]):
                    ax3 = False
                    break
        return {
            "axiom1_nonneg": ax1,
            "axiom2_unit": ax2,
            "axiom3_additivity": ax3,
            "valid": ax1 and ax2 and ax3,
        }

    # 3. Print all 8 events and verify the overlap sum identity 2^(|Omega| - 1)
    P_valid = {e: assign_prob(e, p_elem) for e in event_space}
    rows = [
        {
            "Event E": "∅" if len(e) == 0 else "{" + ", ".join(sorted(e)) + "}",
            "|E|": len(e),
            "P(E)": round(P_valid[e], 4),
        }
        for e in event_space
    ]
    df_events = pd.DataFrame(rows)
    print(df_events.to_string(index=False))
    print(
        f"Total events |F| = {len(event_space)}; "
        f"Sum of P(E) over ALL E in F = {df_events['P(E)'].sum():.4f} "
        f"(exact 2^(|Omega|-1) = {2**(len(omega) - 1)})"
    )

    # 4. Inclusion-Exclusion check on overlapping events A={Pos,Neu}, B={Neu,Neg}
    A, B = frozenset({"Pos", "Neu"}), frozenset({"Neu", "Neg"})
    lhs = P_valid[A | B]
    rhs = P_valid[A] + P_valid[B] - P_valid[A & B]
    print(f"Inclusion-Exclusion: P(A u B) = {lhs:.4f}, P(A)+P(B)-P(A n B) = {rhs:.4f}")

    # 5. Stress-test the auditor with 3 deliberate axiom violations
    print("Audit valid P:          ", audit_probability_space(omega, event_space, P_valid))

    P_neg = dict(P_valid)
    P_neg[frozenset({"Neg"})] = -0.10
    print("Audit negative mass:    ", audit_probability_space(omega, event_space, P_neg))

    P_unnorm = {
        e: assign_prob(e, {"Pos": 0.55, "Neu": 0.35, "Neg": 0.25})
        for e in event_space
    }
    print("Audit total mass=1.15:  ", audit_probability_space(omega, event_space, P_unnorm))

    P_superadd = dict(P_valid)
    P_superadd[frozenset({"Pos", "Neu"})] = 0.90  # Violates 0.50 + 0.30 = 0.80
    print("Audit super-additive:   ", audit_probability_space(omega, event_space, P_superadd))

def listing_02_07():
    """Chapter 02, Code Listing 7."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)

    # Part 1: Combinatorial explosion vs. Binomial compression table
    n_vals = [2, 5, 10, 20, 50]
    comp_df = pd.DataFrame({
        "Trials (n)": n_vals,
        "Raw Outcomes |Omega| = 2^n": [2**n for n in n_vals],
        "Naive Free Params (2^n - 1)": [2**n - 1 for n in n_vals],
        "Binomial Free Params": [1 for _ in n_vals],
        "Support Size |Omega_X| = n+1": [n + 1 for n in n_vals],
    })
    print(comp_df.to_string(index=False))

    # Part 2: 50,000 simulated 10-trial sessions across 3 cognitive mechanisms
    n_sessions = 50_000
    n_trials = 10

    # Mechanism B: Progressive fatigue (trial accuracy drops linearly from 0.92 to 0.48)
    fatigue_probs = np.linspace(0.92, 0.48, n_trials)
    mean_theta = fatigue_probs.mean()  # Exactly 0.70

    # Mechanism A: i.i.d. Binomial(10, 0.70)
    iid_seq = rng.binomial(1, mean_theta, size=(n_sessions, n_trials))
    iid_totals = iid_seq.sum(axis=1)

    # Simulate Mechanism B (independent trials, non-identical probabilities)
    fat_seq = (rng.random((n_sessions, n_trials)) < fatigue_probs).astype(int)
    fat_totals = fat_seq.sum(axis=1)

    # Mechanism C: Markov sticky lapses (stationary P(1) = 0.70, lag-1 corr rho = 0.50)
    # Check stationarity: 0.70 * P(1->0) = 0.30 * P(0->1) => 0.70 * 0.15 = 0.30 * 0.35 = 0.105
    markov_seq = np.zeros((n_sessions, n_trials), dtype=int)
    markov_seq[:, 0] = rng.binomial(1, 0.70, size=n_sessions)
    for t in range(1, n_trials):
        prev = markov_seq[:, t - 1]
        p_hit = np.where(prev == 1, 0.85, 0.35)
        markov_seq[:, t] = (rng.random(n_sessions) < p_hit).astype(int)
    markov_totals = markov_seq.sum(axis=1)

    summary_sim = pd.DataFrame({
        "Process": [
            "i.i.d. Binomial(10, 0.70)",
            "Fatigue (0.92 -> 0.48)",
            "Markov Sticky (rho = 0.50)",
        ],
        "Mean E[X]": [iid_totals.mean(), fat_totals.mean(), markov_totals.mean()],
        "Var(X)": [
            iid_totals.var(ddof=1),
            fat_totals.var(ddof=1),
            markov_totals.var(ddof=1),
        ],
        "P(X = 10)": [
            (iid_totals == 10).mean(),
            (fat_totals == 10).mean(),
            (markov_totals == 10).mean(),
        ],
        "P(First5 - Last5 >= 3)": [
            ((iid_seq[:, :5].sum(axis=1) - iid_seq[:, 5:].sum(axis=1)) >= 3).mean(),
            ((fat_seq[:, :5].sum(axis=1) - fat_seq[:, 5:].sum(axis=1)) >= 3).mean(),
            ((markov_seq[:, :5].sum(axis=1) - markov_seq[:, 5:].sum(axis=1)) >= 3).mean(),
        ],
    })
    print("\nSimulation Comparison (50,000 sessions of n = 10 trials):")
    print(summary_sim.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    var_iid_exact = n_trials * mean_theta * (1 - mean_theta)
    var_fat_exact = np.sum(fatigue_probs * (1 - fatigue_probs))
    print(f"Exact theoretical Var(X): i.i.d. = {var_iid_exact:.4f}, Fatigue = {var_fat_exact:.4f}")

def listing_02_08():
    """Chapter 02, Code Listing 8."""
    # [Verified Python — Executed]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy import stats

    rng = np.random.default_rng(42)

    # Parameterization check: X ~ LogNormal(mu=5.8, sigma=0.35) in milliseconds
    mu_ms, sigma_rt = 5.8, 0.35
    rt_dist_ms = stats.lognorm(s=sigma_rt, scale=np.exp(mu_ms))

    # 1. Zero-Point-Mass Zoom around x0 = 350.0 ms
    x0 = 350.0
    f_x0 = rt_dist_ms.pdf(x0)
    widths = [100.0, 10.0, 1.0, 0.1, 0.01, 1e-4, 1e-6]
    zoom_rows = []
    for dx in widths:
        exact_p = rt_dist_ms.cdf(x0 + dx / 2) - rt_dist_ms.cdf(x0 - dx / 2)
        approx_p = f_x0 * dx
        zoom_rows.append({
            "Width dx (ms)": dx,
            "Exact P([x0-dx/2, x0+dx/2])": exact_p,
            "Linear Approx f(x0)*dx": approx_p,
            "Ratio Exact/Approx": exact_p / approx_p,
        })
    print(f"Density at x0 = {x0:.1f} ms: f_X(350) = {f_x0:.8f} ms^-1")
    print(pd.DataFrame(zoom_rows).to_string(index=False))

    # 2. Unit-Scaling Audit: convert ms -> seconds (Y = X / 1000)
    mu_sec = mu_ms - np.log(1000.0)
    rt_dist_sec = stats.lognorm(s=sigma_rt, scale=np.exp(mu_sec))
    y0 = x0 / 1000.0
    f_y0 = rt_dist_sec.pdf(y0)
    p_ms_win = rt_dist_ms.cdf(400.0) - rt_dist_ms.cdf(300.0)
    p_sec_win = rt_dist_sec.cdf(0.400) - rt_dist_sec.cdf(0.300)

    print("\nUnit Scaling Audit (ms -> s):")
    print(f"  Point density in ms: f_X(350 ms)  = {f_x0:.6f} ms^-1")
    print(f"  Point density in s:  f_Y(0.350 s) = {f_y0:.6f} s^-1  (> 1.0, completely legal!)")
    print(f"  Exact Jacobian ratio f_Y / f_X    = {f_y0 / f_x0:.6f}")
    print(f"  P(300 <= X <= 400 ms)             = {p_ms_win:.10f}")
    print(f"  P(0.300 <= Y <= 0.400 s)          = {p_sec_win:.10f}")

    # 3. Hardware Quantization Audit (100,000 continuous trials)
    rt_true = rt_dist_ms.rvs(size=100_000, random_state=rng)
    rt_1ms = np.round(rt_true)  # 1000 Hz keyboard
    frame_ms = 1000.0 / 60.0    # 16.6667 ms (60 Hz monitor)
    rt_60hz = np.round(rt_true / frame_ms) * frame_ms

    exact_hits = int(np.sum(rt_true == 350.0))
    emp_1ms = float(np.mean(rt_1ms == 350.0))
    th_1ms = float(rt_dist_ms.cdf(350.5) - rt_dist_ms.cdf(349.5))
    emp_60hz = float(np.mean(np.isclose(rt_60hz, 350.0)))
    th_60hz = float(rt_dist_ms.cdf(350.0 + frame_ms / 2) - rt_dist_ms.cdf(350.0 - frame_ms / 2))

    print("\nHardware Quantization Audit (100,000 simulated trials):")
    print(f"  Exact float hits == 350.0 ms: {exact_hits}")
    print(f"  1 ms bin (350 ms):    empirical = {emp_1ms:.5f}, integral = {th_1ms:.5f}")
    print(f"  60 Hz bin (350.0 ms): empirical = {emp_60hz:.5f}, integral = {th_60hz:.5f}")

    # 4. Generate side-by-side visual check (milliseconds vs. seconds PDF)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x_grid = np.linspace(50, 900, 400)
    axes[0].plot(x_grid, rt_dist_ms.pdf(x_grid), lw=2, color="#1f4e79")
    axes[0].fill_between(
        x_grid, rt_dist_ms.pdf(x_grid),
        where=(x_grid >= 300) & (x_grid <= 400), alpha=0.35, color="#2a9d8f"
    )
    axes[0].set(title="RT in Milliseconds (ms)", xlabel="RT (ms)", ylabel="Density f_X (ms^-1)")

    y_grid = x_grid / 1000.0
    axes[1].plot(y_grid, rt_dist_sec.pdf(y_grid), lw=2, color="#6a4c93")
    axes[1].fill_between(
        y_grid, rt_dist_sec.pdf(y_grid),
        where=(y_grid >= 0.300) & (y_grid <= 0.400), alpha=0.35, color="#e76f51"
    )
    axes[1].set(title="Same RT in Seconds (s) — Peak > 3.6!", xlabel="RT (s)", ylabel="Density f_Y (s^-1)")
    plt.tight_layout()
    plt.close(fig)

def listing_02_09():
    """Chapter 02, Code Listing 9."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    # Fix 1 & 2: Correct LogNormal scale=exp(mu) and integrate over 1 ms bin [349.5, 350.5]
    mu, sigma = 5.8, 0.35
    rt_dist = stats.lognorm(s=sigma, scale=np.exp(mu))
    p_rt_350_bin = rt_dist.cdf(350.5) - rt_dist.cdf(349.5)
    print(f"P(349.5 <= RT <= 350.5 ms): {p_rt_350_bin:.6f}")

    # Fix 3: Check Axiom 2 on Omega and Additivity on the disjoint partition {Y}, {N}
    event_probs = {"empty": 0.0, "Y": 0.7, "N": 0.3, "Y_or_N": 1.0}
    assert np.isclose(event_probs["Y_or_N"], 1.0), "Axiom 2 failed!"
    assert np.isclose(event_probs["Y"] + event_probs["N"], event_probs["Y_or_N"]), "Axiom 3 failed!"
    assert np.isclose(sum(event_probs.values()), 2**(2 - 1)), "Full event-space sum identity failed!"
    print("Kolmogorov Axioms 2 & 3 verified cleanly!")

    # Fix 4: Discrete upper tail P(K >= 7) = 1 - P(K <= 6)
    p_at_least_7 = 1.0 - stats.binom.cdf(6, n=10, p=0.7)
    print(f"P(K >= 7): {p_at_least_7:.6f}")

if __name__ == "__main__":
    print("Chapter 02: Probability Axioms & Random Variables — 9 verified Python listings available.")
    print("Available functions:", ['listing_02_01', 'listing_02_02', 'listing_02_03', 'listing_02_04', 'listing_02_05', 'listing_02_06', 'listing_02_07', 'listing_02_08', 'listing_02_09'])
