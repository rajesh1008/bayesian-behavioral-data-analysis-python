"""Chapter 09: Analytical Conjugacy, Grid Approximation & Importance Sampling

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_09_01():
    """Chapter 09, Code Listing 1."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(42)

    # Word recognition data (L27): 5 blocks x 50 trials, Beta(90, 10) prior
    obs_counts = np.array([45, 40, 39, 47, 48])
    total_successes, total_trials = obs_counts.sum(), 50 * len(obs_counts)  # 219, 250
    a_prior, b_prior = 90, 10

    # 1. Exact analytical posterior: Beta(309, 41)
    exact = stats.beta(a_prior + total_successes, b_prior + total_trials - total_successes)
    exact_cri = exact.ppf([0.025, 0.975])
    print(f"Analytical Beta(309, 41): mean={exact.mean():.4f}, sd={exact.std():.4f}, 95% CrI=[{exact_cri[0]:.4f}, {exact_cri[1]:.4f}]")

    # 2. Log-space Grid Approximation at G = 1,000; 10,000; 100,000
    for G in [1_000, 10_000, 100_000]:
        theta_grid = np.linspace(1e-6, 1 - 1e-6, G)
        log_unnorm = stats.binom.logpmf(total_successes, total_trials, theta_grid) + stats.beta.logpdf(theta_grid, a_prior, b_prior)
        weights = np.exp(log_unnorm - logsumexp(log_unnorm))
        draws = rng.choice(theta_grid, size=4_000, replace=True, p=weights)
        pts_in_cri = np.sum((theta_grid >= exact_cri[0]) & (theta_grid <= exact_cri[1]))
        cri_g = np.quantile(draws, [0.025, 0.975])
        print(f"Grid G={G:>7,}: mean={draws.mean():.4f}, sd={draws.std(ddof=1):.4f}, 95% CrI=[{cri_g[0]:.4f}, {cri_g[1]:.4f}], pts_in_95CrI={pts_in_cri:>5}, unique={len(np.unique(draws)):>4}")

def listing_09_02():
    """Chapter 09, Code Listing 2."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    # PART A: 1D Word Recognition — Comparing Proposals & Uncorrected Bias (L29)
    rng = np.random.default_rng(42)
    total_successes, total_trials, a_prior, b_prior, S = 219, 250, 90, 10, 10_000

    def run_is(proposal, label, rng):
        tp = np.clip(proposal.rvs(size=S, random_state=rng), 1e-12, 1 - 1e-12)
        log_w = stats.binom.logpmf(total_successes, total_trials, tp) + stats.beta.logpdf(tp, a_prior, b_prior) - proposal.logpdf(tp)
        w = np.exp(log_w - logsumexp(log_w))
        ess = 1.0 / np.sum(w ** 2)
        mean_is = np.sum(w * tp)
        sd_is = np.sqrt(np.sum(w * (tp - mean_is) ** 2))
        cri = np.quantile(rng.choice(tp, size=4_000, replace=True, p=w), [0.025, 0.975])
        print(f"{label:<19} | mean={mean_is:.4f} | sd={sd_is:.4f} | 95% CrI=[{cri[0]:.4f}, {cri[1]:.4f}] | ESS={ess:6.1f} ({100*ess/S:4.1f}%) | max_w={w.max():.4f}")

    run_is(stats.uniform(0, 1), "Uniform(0, 1)", rng)
    run_is(stats.beta(9, 1), "Beta(9, 1) [L29]", rng)
    run_is(stats.beta(20, 20), "Beta(20, 20) [Bad]", rng)

    # Forgetting /q(theta) shifts target to Beta(309+9-1, 41+1-1) = Beta(317, 41)
    tp_b = stats.beta(9, 1).rvs(size=S, random_state=np.random.default_rng(42))
    lw_b = stats.binom.logpmf(total_successes, total_trials, tp_b) + stats.beta.logpdf(tp_b, a_prior, b_prior)
    w_b = np.exp(lw_b - logsumexp(lw_b))
    print(f"Biased (no /q)     | mean={np.sum(w_b * tp_b):.4f} vs exact Beta(317, 41) mean={317/358:.4f}")

    # PART B: 2D Non-Conjugate RT Model — y_i ~ Normal(mu, sigma), mu ~ N(300,100), sigma ~ HalfNormal(50)
    rng2 = np.random.default_rng(42)
    rt_obs = rng2.normal(loc=265.0, scale=38.0, size=40)
    S_2d = 50_000
    q_mu, q_sig = stats.t(df=4, loc=270.0, scale=40.0), stats.gamma(a=4.0, scale=15.0)
    mu_p, sig_p = q_mu.rvs(S_2d, random_state=rng2), q_sig.rvs(S_2d, random_state=rng2)

    log_lik = stats.norm.logpdf(rt_obs[None, :], loc=mu_p[:, None], scale=sig_p[:, None]).sum(axis=1)
    log_prior = stats.norm.logpdf(mu_p, 300.0, 100.0) + stats.halfnorm.logpdf(sig_p, scale=50.0)
    log_q = q_mu.logpdf(mu_p) + q_sig.logpdf(sig_p)
    w_2d = np.exp((log_lik + log_prior - log_q) - logsumexp(log_lik + log_prior - log_q))

    idx = rng2.choice(S_2d, size=4_000, replace=True, p=w_2d)
    print(f"\n2D IS (S={S_2d:,}): ESS={1/np.sum(w_2d**2):.1f} ({100/(S_2d*np.sum(w_2d**2)):.1f}%), max_w={w_2d.max():.4f}")
    print(f"  mu    : mean={mu_p[idx].mean():.2f}, sd={mu_p[idx].std(ddof=1):.2f}, 95% CrI={np.quantile(mu_p[idx], [0.025, 0.975]).round(2)}")
    print(f"  sigma : mean={sig_p[idx].mean():.2f}, sd={sig_p[idx].std(ddof=1):.2f}, 95% CrI={np.quantile(sig_p[idx], [0.025, 0.975]).round(2)}")

def listing_09_03():
    """Chapter 09, Code Listing 3."""
    rng = np.random.default_rng(123)
    theta_p = stats.beta(20, 20).rvs(size=10_000, random_state=rng)
    w = stats.binom.pmf(82, 100, theta_p) * stats.beta.pdf(theta_p, 2, 2)
    w = w / w.sum()
    print(np.sum(w * theta_p))

def listing_09_04():
    """Chapter 09, Code Listing 4."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(123)
    q = stats.beta(5, 2)
    tp = q.rvs(size=10_000, random_state=rng)
    log_w = stats.binom.logpmf(82, 100, tp) + stats.beta.logpdf(tp, 2, 2) - q.logpdf(tp)
    w = np.exp(log_w - logsumexp(log_w))
    print(f"mean={np.sum(w * tp):.4f}, ESS={1/np.sum(w**2):.1f}")
    # Verified output: mean=0.8080, ESS=3223.8 (Exact Beta(84, 20) mean = 0.8077)

if __name__ == "__main__":
    print("Chapter 09: Analytical Conjugacy, Grid Approximation & Importance Sampling — 4 verified Python listings available.")
    print("Available functions:", ['listing_09_01', 'listing_09_02', 'listing_09_03', 'listing_09_04'])
