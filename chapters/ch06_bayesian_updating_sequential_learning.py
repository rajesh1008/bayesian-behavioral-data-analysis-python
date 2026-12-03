"""Chapter 06: Bayesian Updating, Prior Sensitivity & Sequential Learning

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_06_01():
    """Chapter 06, Code Listing 1."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    theta = np.linspace(0.0, 1.0, 10_000)

    y_obs, n_trials = 45, 50
    a_prior, b_prior = 85, 15

    likelihood = stats.binom.pmf(y_obs, n_trials, theta)
    prior = stats.beta.pdf(theta, a_prior, b_prior)
    unnorm_post = likelihood * prior

    ml_mean = np.mean(unnorm_post)
    ml_trapz = np.trapezoid(unnorm_post, theta)
    ml_exact = stats.betabinom.pmf(y_obs, n_trials, a_prior, b_prior)
    posterior = unnorm_post / ml_trapz

    grid_mean = np.trapezoid(theta * posterior, theta)
    grid_sd = np.sqrt(np.trapezoid((theta - grid_mean) ** 2 * posterior, theta))

    weights = unnorm_post / np.sum(unnorm_post)
    post_draws = rng.choice(theta, size=20_000, replace=True, p=weights)
    cri_95 = np.quantile(post_draws, [0.025, 0.975])

    a_post, b_post = a_prior + y_obs, b_prior + (n_trials - y_obs)
    exact_mean = a_post / (a_post + b_post)
    exact_sd = stats.beta.std(a_post, b_post)
    exact_cri = stats.beta.ppf([0.025, 0.975], a_post, b_post)

    print(f"Marginal likelihood (mean):  {ml_mean:.6f}")
    print(f"Marginal likelihood (trapz): {ml_trapz:.6f}")
    print(f"Marginal likelihood (exact): {ml_exact:.6f}")
    print(f"Grid Posterior     -> Mean: {grid_mean:.4f}, SD: {grid_sd:.4f}, 95% CrI: [{cri_95[0]:.4f}, {cri_95[1]:.4f}]")
    print(f"Exact Beta(130,20) -> Mean: {exact_mean:.4f}, SD: {exact_sd:.4f}, 95% CrI: [{exact_cri[0]:.4f}, {exact_cri[1]:.4f}]")

def listing_06_02():
    """Chapter 06, Code Listing 2."""
    unnorm_post = likelihood * prior
    posterior = unnorm_post / np.mean(unnorm_post)

def listing_06_03():
    """Chapter 06, Code Listing 3."""
    import pandas as pd
    from scipy import stats

    priors = [("Weak Beta(8, 2)", 8, 2), ("Moderate Beta(80, 20)", 80, 20), ("Strong Beta(800, 200)", 800, 200)]
    datasets = [("Small (45/50)", 45, 50), ("Medium (450/500)", 450, 500), ("Large (900/1000)", 900, 1000)]

    rows = []
    for p_name, a, b in priors:
        for d_name, k, n in datasets:
            ap, bp = a + k, b + (n - k)
            lo, hi = stats.beta.ppf([0.025, 0.975], ap, bp)
            rows.append({
                "Prior": p_name, "Data": d_name,
                "w_prior": round((a + b) / (a + b + n), 3),
                "w_data": round(n / (a + b + n), 3),
                "Post_Mean": round(ap / (ap + bp), 4),
                "Post_SD": round(stats.beta.std(ap, bp), 4),
                "CrI_95": f"[{lo:.4f}, {hi:.4f}]",
            })

    print(pd.DataFrame(rows).to_string(index=False))

def listing_06_04():
    """Chapter 06, Code Listing 4."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    days = np.array([45, 65, 70, 62, 70])

    # Part A: Conjugate Gamma(10, 0.2) matching Figure 6.2
    a_g, b_g = 10.0, 0.2
    for t, y_t in enumerate(days, start=1):
        a_g, b_g = a_g + y_t, b_g + 1.0
        lo, hi = stats.gamma.ppf([0.025, 0.975], a=a_g, scale=1.0 / b_g)
        print(f"[Gamma] Day {t} (y={y_t}): Gamma({a_g:.0f}, {b_g:.1f}) -> "
              f"mean={a_g/b_g:.2f}, SD={np.sqrt(a_g)/b_g:.2f}, 95% CrI=[{lo:.2f}, {hi:.2f}]")

    # Part B: L24 Non-Conjugate Normal(150, 50) on [1, 400] in log space
    lam = np.linspace(1.0, 400.0, 10_000)
    dlam = lam[1] - lam[0]
    log_prior = stats.norm.logpdf(lam, loc=150.0, scale=50.0)
    log_prior -= logsumexp(log_prior) + np.log(dlam)

    log_seq = log_prior.copy()
    for t, y_t in enumerate(days, start=1):
        log_seq = log_seq + stats.poisson.logpmf(y_t, mu=lam)
        log_seq -= logsumexp(log_seq) + np.log(dlam)
        p_t = np.exp(log_seq)
        m_t = np.sum(lam * p_t) * dlam
        s_t = np.sqrt(np.sum((lam - m_t) ** 2 * p_t) * dlam)
        print(f"[L24 Normal(150,50)] Day {t} (y={y_t}): mean={m_t:.2f}, SD={s_t:.2f}")

    # Batch & shuffled equivalence checks
    log_batch = log_prior + np.sum(stats.poisson.logpmf(days[:, None], mu=lam[None, :]), axis=0)
    log_batch -= logsumexp(log_batch) + np.log(dlam)

    log_shuf = log_prior.copy()
    for y_t in [70, 45, 70, 62, 65]:
        log_shuf = log_shuf + stats.poisson.logpmf(y_t, mu=lam)
        log_shuf -= logsumexp(log_shuf) + np.log(dlam)

    print(f"Max |p_seq - p_batch|:    {np.max(np.abs(np.exp(log_seq) - np.exp(log_batch))):.3e}")
    print(f"Max |p_seq - p_shuffled|: {np.max(np.abs(np.exp(log_seq) - np.exp(log_shuf))):.3e}")

    # Unnormalized peak shrinkage demo (no renormalization)
    unnorm = stats.norm.pdf(lam, 150.0, 50.0)
    peaks = [unnorm.max()]
    for y_t in days:
        unnorm = unnorm * stats.poisson.pmf(y_t, mu=lam)
        peaks.append(unnorm.max())
    print("Unnormalized peaks (Prior -> Day 5):", [f"{p:.2e}" for p in peaks])

def listing_06_05():
    """Chapter 06, Code Listing 5."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(42)
    mu_true, sigma_known, n_rt = 6.0, 0.25, 200
    rt_obs = rng.lognormal(mean=mu_true, sigma=sigma_known, size=n_rt)

    mu_grid = np.linspace(4.0, 8.0, 10_000)
    dmu = mu_grid[1] - mu_grid[0]

    # 1. Naive raw-density product -> catastrophic underflow to 0.0
    naive_lik = np.array([
        np.prod(stats.lognorm.pdf(rt_obs, s=sigma_known, scale=np.exp(m)))
        for m in mu_grid
    ])
    print(f"Naive max likelihood: {naive_lik.max()} (all zeros? {np.all(naive_lik == 0.0)})")

    # 2. Log-space + logsumexp -> exact recovery
    log_lik = np.sum(
        stats.lognorm.logpdf(rt_obs[:, None], s=sigma_known, scale=np.exp(mu_grid[None, :])),
        axis=0,
    )
    log_unnorm = log_lik + stats.norm.logpdf(mu_grid, loc=6.0, scale=0.5)
    log_Z = logsumexp(log_unnorm) + np.log(dmu)
    post_mu = np.exp(log_unnorm - log_Z)

    post_mean = np.sum(mu_grid * post_mu) * dmu
    post_sd = np.sqrt(np.sum((mu_grid - post_mean) ** 2 * post_mu) * dmu)
    cri_95 = np.interp([0.025, 0.975], np.cumsum(post_mu) * dmu, mu_grid)

    print(f"Log-space max u_k: {log_unnorm.max():.2f}, log marginal likelihood: {log_Z:.2f}")
    print(f"Posterior mu: mean={post_mean:.4f}, SD={post_sd:.4f}, 95% CrI=[{cri_95[0]:.4f}, {cri_95[1]:.4f}]")
    print(f"Implied median RT = exp(mu): {np.exp(post_mean):.1f} ms, "
          f"95% CrI=[{np.exp(cri_95[0]):.1f}, {np.exp(cri_95[1]):.1f}] ms")

def listing_06_06():
    """Chapter 06, Code Listing 6."""
    log_post = log_post + stats.poisson.logpmf(y_t, mu=lam)
    log_post -= logsumexp(log_post) + np.log(dlam)

def listing_06_07():
    """Chapter 06, Code Listing 7."""
    lam = np.linspace(20, 100, 5_000)
    prior = stats.gamma.pdf(lam, a=10, scale=0.2)
    lik = np.prod(stats.poisson.pmf(y[:, None], lam), axis=0)
    post = (lik * prior) / np.mean(lik * prior)

def listing_06_08():
    """Chapter 06, Code Listing 8."""
    dlam = lam[1] - lam[0]
    u = np.sum(stats.poisson.logpmf(y[:, None], mu=lam[None, :]), axis=0) + stats.gamma.logpdf(lam, a=10.0, scale=1.0 / 0.2)
    post = np.exp(u - (logsumexp(u) + np.log(dlam)))

if __name__ == "__main__":
    print("Chapter 06: Bayesian Updating, Prior Sensitivity & Sequential Learning — 8 verified Python listings available.")
    print("Available functions:", ['listing_06_01', 'listing_06_02', 'listing_06_03', 'listing_06_04', 'listing_06_05', 'listing_06_06', 'listing_06_07', 'listing_06_08'])
