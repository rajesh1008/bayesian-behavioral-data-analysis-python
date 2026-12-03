"""Chapter 05: Likelihood Functions, Conditional Probability & Bayes' Theorem

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_05_01():
    """Chapter 05, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import integrate, stats

    rng = np.random.default_rng(42)

    # L12 Normal RT model: RT ~ Normal(mu=300, sigma=50)
    sim_rt = stats.norm.rvs(loc=300, scale=50, size=10_000, random_state=rng)
    dens_300 = stats.norm.pdf(300, loc=300, scale=50)
    dens_400 = stats.norm.pdf(400, loc=300, scale=50)
    prob_300_400 = stats.norm.cdf(400, 300, 50) - stats.norm.cdf(300, 300, 50)
    q_025, q_975 = stats.norm.ppf([0.025, 0.975], loc=300, scale=50)

    print(f"Simulated RT (n=10,000): mean = {sim_rt.mean():.2f} ms, sd = {sim_rt.std(ddof=1):.2f} ms")
    print(f"PDF density at 300 ms = {dens_300:.6f}, at 400 ms = {dens_400:.6f}")
    print(f"P(300 < RT <= 400) = {prob_300_400:.4f}")
    print(f"Exact central 95% interval = [{q_025:.2f}, {q_975:.2f}] ms\n")

    # L13 PMF sum vs. Likelihood integral & sample-size precision
    pmf_vals = stats.binom.pmf(np.arange(0, 11), n=10, p=0.7)
    theta_grid = np.linspace(0, 1, 10_001)
    lik_10 = stats.binom.pmf(7, n=10, p=theta_grid)
    lik_100 = stats.binom.pmf(70, n=100, p=theta_grid)

    print(f"PMF sum (theta=0.7 fixed): {pmf_vals.sum():.6f}")
    print(f"Integral L(theta | 7/10)   = {integrate.trapezoid(lik_10, theta_grid):.6f} (exact 1/11  = {1/11:.6f})")
    print(f"Integral L(theta | 70/100) = {integrate.trapezoid(lik_100, theta_grid):.6f} (exact 1/101 = {1/101:.6f})")
    print(f"Raw peak height: n=10 -> {lik_10.max():.6f}, n=100 -> {lik_100.max():.6f}")
    print(f"LR L(0.7)/L(0.5): n=10 -> {stats.binom.pmf(7,10,0.7)/stats.binom.pmf(7,10,0.5):.2f}x, "
          f"n=100 -> {stats.binom.pmf(70,100,0.7)/stats.binom.pmf(70,100,0.5):.2f}x")

def listing_05_02():
    """Chapter 05, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np

    rng = np.random.default_rng(42)
    n_participants, n_trials = 50_000, 50

    # Case A: Truly i.i.d. trials (theta = 0.75)
    iid = rng.binomial(1, 0.75, size=(n_participants, n_trials))
    p10, p45, p_both_iid = iid[:, 9].mean(), iid[:, 44].mean(), (iid[:, 9] & iid[:, 44]).mean()

    # Case B: Sequential Markov carryover (stationary accuracy = 0.75)
    # P(T_t=1 | T_{t-1}=1) = 0.85, P(T_t=1 | T_{t-1}=0) = 0.45
    mk = np.zeros((n_participants, n_trials), dtype=int)
    mk[:, 0] = rng.binomial(1, 0.75, size=n_participants)
    for t in range(1, n_trials):
        mk[:, t] = rng.binomial(1, np.where(mk[:, t - 1] == 1, 0.85, 0.45))

    p44_m, p45_m = mk[:, 43].mean(), mk[:, 44].mean()
    p_both_m = (mk[:, 43] & mk[:, 44]).mean()
    p45_g1 = mk[mk[:, 43] == 1, 44].mean()
    p45_g0 = mk[mk[:, 43] == 0, 44].mean()

    print(f"i.i.d. Case:  Product={p10 * p45:.4f}, Actual Joint={p_both_iid:.4f}")
    print(f"Markov Case:  P(T44=1)={p44_m:.4f}, P(T45=1)={p45_m:.4f}, "
          f"Naive Product={p44_m * p45_m:.4f}, Actual Joint={p_both_m:.4f}")
    print(f"Markov Cond.: P(T45=1 | T44=1)={p45_g1:.4f}, P(T45=1 | T44=0)={p45_g0:.4f}")

def listing_05_03():
    """Chapter 05, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import integrate, stats

    # Part 1: Discrete 5-hypothesis update (Figure 5.2B, x0=7, n=10)
    thetas = np.array([0.2, 0.4, 0.6, 0.8, 0.9])
    prior_unif = np.full(len(thetas), 0.20)
    prior_inf = np.array([0.05, 0.15, 0.40, 0.30, 0.10])
    lik_disc = stats.binom.pmf(7, n=10, p=thetas)

    def bayes_update_discrete(prior, likelihood):
        unnorm = likelihood * prior
        marg = unnorm.sum()
        return unnorm / marg, marg

    post_unif, marg_unif = bayes_update_discrete(prior_unif, lik_disc)
    post_inf, marg_inf = bayes_update_discrete(prior_inf, lik_disc)

    print("Discrete 5-hypothesis update (x0=7, n=10):")
    for th, lk, pu, pi in zip(thetas, lik_disc, post_unif, post_inf):
        print(f"  theta={th:.1f} | L={lk:.5f} | Post(Unif)={pu:.4f} | Post(Informative)={pi:.4f}")
    print(f"Marginal likelihoods: Unif={marg_unif:.5f}, Inf={marg_inf:.5f}\n")

    # Part 2: Continuous Bayes update: Beta(2, 2) prior + Binomial(10, theta)
    theta_cont = np.linspace(0, 1, 10_001)
    unnorm_post = stats.binom.pmf(7, n=10, p=theta_cont) * stats.beta.pdf(theta_cont, a=2, b=2)
    marg_lik = integrate.trapezoid(unnorm_post, theta_cont)
    post_pdf = unnorm_post / marg_lik

    # Cross-check against exact analytical conjugate posterior Beta(9, 5)
    post_exact = stats.beta.pdf(theta_cont, a=9, b=5)
    post_mean = integrate.trapezoid(theta_cont * post_pdf, theta_cont)
    print(f"Continuous Bayes: P(x0)={marg_lik:.6f}, Integral={integrate.trapezoid(post_pdf, theta_cont):.6f}")
    print(f"Posterior mean={post_mean:.4f} (exact 9/14={9/14:.4f}), Max error={np.max(np.abs(post_pdf - post_exact)):.2e}")

def listing_05_04():
    """Chapter 05, Code Listing 4."""
    import numpy as np
    from scipy import stats

    theta = np.linspace(0, 1, 10_001)
    prior = stats.beta.cdf(theta, a=2, b=2)   # Bug 1
    lik = stats.binom.pmf(7, n=10, p=theta)
    unnorm = lik * prior
    posterior = unnorm / unnorm.sum()         # Bug 2

def listing_05_05():
    """Chapter 05, Code Listing 5."""
    import numpy as np
    from scipy import integrate, stats

    theta = np.linspace(0, 1, 10_001)
    prior = stats.beta.pdf(theta, a=2, b=2)
    lik = stats.binom.pmf(7, n=10, p=theta)
    unnorm = lik * prior
    posterior = unnorm / integrate.trapezoid(unnorm, theta)
    print(f"Integral check: {integrate.trapezoid(posterior, theta):.6f}")  # 1.000000

def listing_05_06():
    """Chapter 05, Code Listing 6."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import integrate, stats

    x_acc = np.array([2, 4, 1])
    lam_grid = np.linspace(0.01, 10.0, 10_000)
    lik = np.exp(np.sum(stats.poisson.logpmf(x_acc[:, None], mu=lam_grid[None, :]), axis=0))
    prior = stats.gamma.pdf(lam_grid, a=2, scale=1.0)  # rate beta_g=1 -> scale=1/beta_g
    unnorm = lik * prior
    marg_lik = integrate.trapezoid(unnorm, lam_grid)
    post_pdf = unnorm / marg_lik
    post_mean = integrate.trapezoid(lam_grid * post_pdf, lam_grid)
    print(f"MLE={lam_grid[np.argmax(lik)]:.4f}, MargLik={marg_lik:.6f}, PostMean={post_mean:.4f}")

def listing_05_07():
    """Chapter 05, Code Listing 7."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats, optimize
    import pandas as pd


    def binom_loglik(theta, x, n):
        """Natural log-likelihood (omitting constant log C(n, x)) for Binomial(n, theta)."""
        t1 = 0.0 if x == 0 else x * np.log(theta)
        t2 = 0.0 if x == n else (n - x) * np.log(1.0 - theta)
        return t1 + t2


    def norm_loglik(theta, x, n):
        """Normalized log-likelihood l(theta) - l(theta_hat) <= 0."""
        p_hat = x / n
        return binom_loglik(theta, x, n) - binom_loglik(p_hat, x, n)


    def numerical_curvature(x, n, h=1e-5):
        """Central finite-difference estimate of Observed Fisher Information -l''(p_hat)."""
        p_hat = x / n
        if p_hat <= h or p_hat >= 1.0 - h:
            return np.nan  # Boundary: interior two-sided derivative does not exist
        d2 = (
            binom_loglik(p_hat + h, x, n)
            - 2.0 * binom_loglik(p_hat, x, n)
            + binom_loglik(p_hat - h, x, n)
        ) / (h ** 2)
        return -d2


    cutoff_95 = -0.5 * stats.chi2.ppf(0.95, df=1)  # -1.920729
    z_95 = stats.norm.ppf(0.975)                   #  1.959964

    cases = [
        ("Fig 5.3A (n=10)", 7, 10),
        ("Fig 5.3A (n=40)", 28, 40),
        ("Fig 5.3A (n=160)", 112, 160),
        ("Near-Boundary (n=40)", 38, 40),
        ("Exact Boundary (n=10)", 10, 10),
    ]

    rows = []
    for label, x, n in cases:
        p_hat = x / n
        J_exact = np.inf if (x == 0 or x == n) else n / (p_hat * (1.0 - p_hat))
        J_num = numerical_curvature(x, n)
        se_wald = np.sqrt(p_hat * (1.0 - p_hat) / n)
        wald_lo, wald_hi = p_hat - z_95 * se_wald, p_hat + z_95 * se_wald

        lr_lo = 0.0 if x == 0 else optimize.brentq(
            lambda t: norm_loglik(t, x, n) - cutoff_95, 1e-12, p_hat
        )
        lr_hi = 1.0 if x == n else optimize.brentq(
            lambda t: norm_loglik(t, x, n) - cutoff_95, p_hat, 1.0 - 1e-12
        )
        rows.append({
            "Case": label,
            "p_hat": p_hat,
            "J_exact": J_exact,
            "J_num": J_num,
            "Wald_95%": f"[{wald_lo:.3f}, {wald_hi:.3f}]",
            "Exact_LR_95%": f"[{lr_lo:.3f}, {lr_hi:.3f}]",
        })

    df_lab1 = pd.DataFrame(rows)
    print(f"95% Likelihood-Ratio Cutoff: {cutoff_95:.4f} (relative likelihood = {np.exp(cutoff_95):.4f})\n")
    print(df_lab1.to_string(index=False))

def listing_05_08():
    """Chapter 05, Code Listing 8."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    import pandas as pd

    rng = np.random.default_rng(42)
    n_trials = 40
    n_sims = 20_000
    z_95 = stats.norm.ppf(0.975)
    thetas = [0.50, 0.70, 0.90, 0.98]

    sim_rows = []
    for th in thetas:
        x_sim = rng.binomial(n=n_trials, p=th, size=n_sims)
        p_hat_sim = x_sim / n_trials
        emp_se = np.sqrt(np.var(p_hat_sim, ddof=1))

        # Analytical Expected Fisher Information on probability vs. logit scales
        I_theta = n_trials / (th * (1.0 - th))
        crlb_se = 1.0 / np.sqrt(I_theta)
        I_logit = n_trials * th * (1.0 - th)

        # Check empirical 95% coverage of the naive plug-in Wald interval
        se_hat = np.sqrt(p_hat_sim * (1.0 - p_hat_sim) / n_trials)
        covered = ((p_hat_sim - z_95 * se_hat) <= th) & (th <= (p_hat_sim + z_95 * se_hat))

        sim_rows.append({
            "theta_true": th,
            "I(theta)": round(I_theta, 2),
            "I(logit)": round(I_logit, 3),
            "CRLB_SE": round(crlb_se, 4),
            "Emp_SE": round(emp_se, 4),
            "Wald_95%_Cov": f"{covered.mean() * 100:.2f}%",
            "Boundary_Hits": int(np.sum(x_sim == n_trials)),
        })

    df_lab2 = pd.DataFrame(sim_rows)
    print(df_lab2.to_string(index=False))

def listing_05_09():
    """Chapter 05, Code Listing 9."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    N_pop = 100_000
    se, sp = 0.95, 0.90
    fpr = 1.0 - sp
    prevalences = [0.005, 0.01, 0.05, 0.10, 0.20, 0.50]

    # Part A — Reproduce Figure 5.3B via 100,000-person Natural Frequency Simulation
    bayes_rows = []
    for prev in prevalences:
        has_cond = rng.random(N_pop) < prev
        test1_pos = np.where(has_cond, rng.random(N_pop) < se, rng.random(N_pop) < fpr)

        tp = int(np.sum(has_cond & test1_pos))
        fp = int(np.sum((~has_cond) & test1_pos))
        emp_ppv = tp / (tp + fp)
        exact_ppv = (prev * se) / (prev * se + (1.0 - prev) * fpr)

        bayes_rows.append({
            "Prev_%": prev * 100,
            "TP_of_100k": tp,
            "FP_of_100k": fp,
            "Emp_PPV_%": round(emp_ppv * 100, 2),
            "Exact_PPV_%": round(exact_ppv * 100, 2),
        })

    df_lab3 = pd.DataFrame(bayes_rows)
    print("Part A — Exact vs. Simulated Single-Test PPV (Se=95%, Sp=90%, N=100,000):")
    print(df_lab3.to_string(index=False))

    # Part B — Sequential Two-Test Confirmation at 1% Base Rate: Independent vs. Correlated
    prev = 0.01
    has_cond = rng.random(N_pop) < prev

    # Scenario 1: Conditionally independent second test (identical Se=0.95, Sp=0.90)
    t1 = np.where(has_cond, rng.random(N_pop) < se, rng.random(N_pop) < fpr)
    t2_indep = np.where(has_cond, rng.random(N_pop) < se, rng.random(N_pop) < fpr)
    ppv_2_indep = np.mean(has_cond[t1 & t2_indep])

    # Scenario 2: Correlated false positives — 8% of healthy people carry a stable
    # confounding trait (e.g., high baseline anxiety) triggering BOTH tests 90% of the time;
    # remaining 92% of healthy people trigger each test at ~3.04% (exact marginal FPR = 10%).
    healthy = ~has_cond
    confounder = healthy & (rng.random(N_pop) < 0.08)
    p_fp_conf = 0.90
    p_fp_clean = (fpr - 0.08 * p_fp_conf) / 0.92  # 0.030435 -> exact marginal FPR = 0.10

    t1_corr = np.where(
        has_cond,
        rng.random(N_pop) < se,
        np.where(confounder, rng.random(N_pop) < p_fp_conf, rng.random(N_pop) < p_fp_clean),
    )
    t2_corr = np.where(
        has_cond,
        rng.random(N_pop) < se,
        np.where(confounder, rng.random(N_pop) < p_fp_conf, rng.random(N_pop) < p_fp_clean),
    )
    ppv_2_corr = np.mean(has_cond[t1_corr & t2_corr])

    print("\nPart B — Sequential Two-Test Confirmation at 1% Base Rate (N=100,000):")
    print(f"  Exact marginal FPR of correlated Test 1: {np.mean(t1_corr[healthy])*100:.2f}% (target: 10.00%)")
    print(f"  Two INDEPENDENT positive tests -> Empirical PPV = {ppv_2_indep*100:.2f}% (exact Bayes: 47.69%)")
    print(f"  Two CORRELATED  positive tests -> Empirical PPV = {ppv_2_corr*100:.2f}% "
          f"(naive independence overestimates by {(ppv_2_indep - ppv_2_corr)*100:+.2f} pp!)")

    # Optional quick diagnostic plot comparing simulated vs. exact PPV curve
    fig, ax = plt.subplots(figsize=(6, 4))
    p_grid = np.linspace(0.002, 0.50, 200)
    ax.plot(p_grid * 100, (p_grid * se) / (p_grid * se + (1 - p_grid) * fpr) * 100,
            lw=2.5, label="Exact Bayes PPV (Se=95%, Sp=90%)")
    ax.scatter(df_lab3["Prev_%"], df_lab3["Emp_PPV_%"], color="coral", zorder=5,
               label="Simulated PPV (N=100,000)")
    ax.set(xlabel="Prior Prevalence (%)", ylabel="Posterior PPV (%)",
           title="Exact vs. Monte Carlo Natural-Frequency PPV")
    ax.legend()
    plt.close(fig)  # Replace with plt.show() when running interactively

def listing_05_10():
    """Chapter 05, Code Listing 10."""
    import numpy as np

    x, n = 28, 40
    p_hat = x / n
    h = 1e-4

    def ll_buggy(theta):
        return x * np.log10(theta) + (n - x) * np.log10(1 - theta)

    # Part (a): Compare against 95% LR cutoff (-1.9207)
    diff_05 = ll_buggy(0.50) - ll_buggy(p_hat)
    print("Normalized log-lik at 0.50:", round(diff_05, 4), "-> Inside 95% LR?", diff_05 >= -1.9207)

    # Part (b): Estimate Observed Fisher Information J(p_hat)
    J_est = (ll_buggy(p_hat + h) - 2 * ll_buggy(p_hat) + ll_buggy(p_hat - h)) / h
    print("Estimated J(p_hat):", round(J_est, 4))

    # Part (c): Compute PPV for prevalence=2%, Se=90%, Sp=95%
    prev, se, sp = 0.02, 0.90, 0.95
    ppv = (se * prev) / (se * prev + sp * (1 - prev))
    print(f"Posterior PPV: {ppv*100:.2f}%")

def listing_05_11():
    """Chapter 05, Code Listing 11."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    x, n = 28, 40
    p_hat = x / n
    h = 1e-4
    cutoff_95 = -0.5 * stats.chi2.ppf(0.95, df=1)  # -1.9207

    def ll_fixed(theta):
        # Fix 1: natural logarithm (base e)
        return x * np.log(theta) + (n - x) * np.log(1.0 - theta)

    # Part (a): Exact natural log-likelihood drop at 0.50
    diff_05 = ll_fixed(0.50) - ll_fixed(p_hat)
    print(f"Normalized log-lik at 0.50: {diff_05:.4f} -> Inside 95% LR? {diff_05 >= cutoff_95}")

    # Part (b): Fix 2 — negative second finite difference divided by h**2
    J_fixed = -(ll_fixed(p_hat + h) - 2.0 * ll_fixed(p_hat) + ll_fixed(p_hat - h)) / (h ** 2)
    se_fixed = 1.0 / np.sqrt(J_fixed)
    print(f"Estimated J(p_hat): {J_fixed:.4f} (exact: {n/(p_hat*(1-p_hat)):.4f}), SE: {se_fixed:.4f}")

    # Part (c): Fix 3 — use False Positive Rate (1 - sp) for unaffected individuals
    prev, se, sp = 0.02, 0.90, 0.95
    ppv_fixed = (se * prev) / (se * prev + (1.0 - sp) * (1.0 - prev))
    print(f"Posterior PPV: {ppv_fixed*100:.2f}%")

if __name__ == "__main__":
    print("Chapter 05: Likelihood Functions, Conditional Probability & Bayes' Theorem — 11 verified Python listings available.")
    print("Available functions:", ['listing_05_01', 'listing_05_02', 'listing_05_03', 'listing_05_04', 'listing_05_05', 'listing_05_06', 'listing_05_07', 'listing_05_08', 'listing_05_09', 'listing_05_10', 'listing_05_11'])
