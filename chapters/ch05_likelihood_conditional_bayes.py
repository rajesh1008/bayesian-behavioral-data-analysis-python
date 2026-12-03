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

if __name__ == "__main__":
    print("Chapter 05: Likelihood Functions, Conditional Probability & Bayes' Theorem — 6 verified Python listings available.")
    print("Available functions:", ['listing_05_01', 'listing_05_02', 'listing_05_03', 'listing_05_04', 'listing_05_05', 'listing_05_06'])
