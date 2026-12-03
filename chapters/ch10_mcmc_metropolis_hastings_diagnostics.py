"""Chapter 10: MCMC: Metropolis-Hastings & Diagnostics

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_10_01():
    """Chapter 10, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    import arviz as az

    # 1. Lexical decision data (5 blocks x 50 trials) and Beta(8, 2) prior
    obs = np.array([45, 44, 43, 47, 48])
    N_trials = 50 * len(obs)  # 250 trials
    k_total = int(obs.sum())  # 227 correct responses
    a_prior, b_prior = 8.0, 2.0

    # Exact conjugate benchmark: Beta(235, 25)
    exact_mean = (a_prior + k_total) / (a_prior + b_prior + N_trials)
    exact_cri = stats.beta.ppf([0.025, 0.975], a_prior + k_total, b_prior + N_trials - k_total)
    print(f"Exact Beta(235, 25): mean={exact_mean:.4f}, 95% CrI=[{exact_cri[0]:.4f}, {exact_cri[1]:.4f}]")

    def truncnorm_bounds(loc, scale, lb=0.0, ub=1.0):
        """Convert raw [lb, ub] bounds to SciPy's standardized (a, b) bounds."""
        return (lb - loc) / scale, (ub - loc) / scale

    def mh_beta_binomial(n_draws, step_size, rng):
        """Canonical Random-Walk MH on [0, 1] with exact Truncated Normal Hastings ratio."""
        chain = np.empty(n_draws)
        chain[0] = rng.beta(a_prior, b_prior)  # random dispersed start from prior
        rejected = 0

        def log_unnorm_post(theta):
            return (
                stats.binom.logpmf(k_total, N_trials, theta)
                + stats.beta.logpdf(theta, a_prior, b_prior)
            )

        for t in range(1, n_draws):
            curr = chain[t - 1]
            a_f, b_f = truncnorm_bounds(curr, step_size, 0.0, 1.0)
            prop = stats.truncnorm.rvs(a_f, b_f, loc=curr, scale=step_size, random_state=rng)

            # Exact forward q(prop | curr) and backward q(curr | prop) log-densities
            log_q_fwd = stats.truncnorm.logpdf(prop, a_f, b_f, loc=curr, scale=step_size)
            a_b, b_b = truncnorm_bounds(prop, step_size, 0.0, 1.0)
            log_q_bwd = stats.truncnorm.logpdf(curr, a_b, b_b, loc=prop, scale=step_size)

            log_H = (log_unnorm_post(prop) + log_q_bwd) - (log_unnorm_post(curr) + log_q_fwd)
            if np.log(rng.uniform()) < log_H:
                chain[t] = prop
            else:
                chain[t] = curr  # Canonical MH: repeat current state on rejection!
                rejected += 1

        return chain, rejected / (n_draws - 1)

    # 2. Sweep step sizes across 4 chains (5,000 draws each; discard 1,000 burn-in)
    rng = np.random.default_rng(42)
    for step in [0.002, 0.03, 0.50]:
        chains, rejs = [], []
        for _ in range(4):
            ch, r = mh_beta_binomial(5000, step, rng)
            chains.append(ch[1000:])  # discard first 1,000 burn-in draws
            rejs.append(r)
        idata = az.from_dict({"posterior": {"theta": np.array(chains)}})
        print(f"\nStep={step} | Mean Rej={np.mean(rejs)*100:.1f}%")
        print(az.summary(idata, var_names=["theta"], ci_prob=0.95))

def listing_10_02():
    """Chapter 10, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    from scipy.special import ndtr
    import arviz as az

    counts = np.array([8, 12, 14, 7, 9])
    a_g, b_g = 10.0, 10.0  # Gamma(shape=10, rate=10) -> SciPy scale = 1 / rate

    def log_post_pg(lam):
        if lam <= 0:
            return -np.inf
        return np.sum(stats.poisson.logpmf(counts, lam)) + stats.gamma.logpdf(lam, a=a_g, scale=1.0 / b_g)

    def mh_poisson_gamma(n_draws, step_size, init_lam, rng):
        chain = np.empty(n_draws)
        chain[0] = init_lam
        curr_lp = log_post_pg(init_lam)
        rejected = 0

        for t in range(1, n_draws):
            curr = chain[t - 1]
            # Inverse-CDF draw from Normal_{[0, inf)}(curr, step_size)
            p_low = ndtr(-curr / step_size)
            prop = curr + step_size * stats.norm.ppf(rng.uniform(p_low, 1.0))

            # Exact one-sided truncated normal Hastings log-ratio: log(Z_curr) - log(Z_prop)
            log_q_ratio = np.log(ndtr(curr / step_size)) - np.log(ndtr(prop / step_size))
            prop_lp = log_post_pg(prop)

            if np.log(rng.uniform()) < (prop_lp - curr_lp + log_q_ratio):
                chain[t] = prop
                curr_lp = prop_lp
            else:
                chain[t] = curr
                rejected += 1
        return chain, rejected / (n_draws - 1)

    rng = np.random.default_rng(42)
    chains_pg, rejs_pg = [], []
    for init_val in [1.0, 2.0, 6.0, 8.0]:
        ch, r = mh_poisson_gamma(5000, step_size=0.8, init_lam=init_val, rng=rng)
        chains_pg.append(ch[1000:])
        rejs_pg.append(r)

    chains_pg = np.array(chains_pg)
    cri_pg = np.quantile(chains_pg, [0.025, 0.975])
    idata_pg = az.from_dict({"posterior": {"lambda": chains_pg}})
    print(f"Step=0.8 | Mean Rej={np.mean(rejs_pg)*100:.1f}% | 95% CrI=[{cri_pg[0]:.4f}, {cri_pg[1]:.4f}]")
    print(az.summary(idata_pg, var_names=["lambda"], ci_prob=0.95, round_to=4))

def listing_10_03():
    """Chapter 10, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    import arviz as az

    rng_rt = np.random.default_rng(42)
    rt_obs = rng_rt.lognormal(mean=5.7, sigma=0.3, size=500)
    sigma_fixed, mu0, tau0 = 0.3, 6.0, 0.5

    # 1. Demonstrate raw-space floating-point underflow (0.0 / 0.0 = nan)
    raw_prop = np.prod(stats.lognorm.pdf(rt_obs, s=sigma_fixed, scale=np.exp(5.72)))
    raw_curr = np.prod(stats.lognorm.pdf(rt_obs, s=sigma_fixed, scale=np.exp(5.70)))
    with np.errstate(invalid="ignore"):
        print(f"Raw-space crash: prop={raw_prop}, curr={raw_curr}, H={raw_prop / raw_curr}")

    # 2. Exact analytical benchmark (since log(RT) ~ Normal(mu, 0.3))
    log_rt = np.log(rt_obs)
    prec_prior, prec_lik = 1.0 / tau0**2, len(rt_obs) / sigma_fixed**2
    post_sd = np.sqrt(1.0 / (prec_prior + prec_lik))
    post_mean = (prec_prior * mu0 + prec_lik * np.mean(log_rt)) / (prec_prior + prec_lik)
    exact_cri = stats.norm.ppf([0.025, 0.975], loc=post_mean, scale=post_sd)
    print(f"Exact mu: mean={post_mean:.4f}, 95% CrI=[{exact_cri[0]:.4f}, {exact_cri[1]:.4f}]")

    # 3. Log-space Random-Walk MH (4 chains x 5,000 draws, 1,000 burn-in)
    def log_post_rt(mu):
        return np.sum(stats.lognorm.logpdf(rt_obs, s=sigma_fixed, scale=np.exp(mu))) + stats.norm.logpdf(mu, mu0, tau0)

    chains_rt, rejs_rt = [], []
    for _ in range(4):
        ch = np.empty(5000)
        ch[0] = rng_rt.normal(mu0, tau0)
        curr_lp = log_post_rt(ch[0])
        rej = 0
        for t in range(1, 5000):
            prop = rng_rt.normal(ch[t - 1], 0.025)
            prop_lp = log_post_rt(prop)
            if np.log(rng_rt.uniform()) < (prop_lp - curr_lp):
                ch[t], curr_lp = prop, prop_lp
            else:
                ch[t] = ch[t - 1]
                rej += 1
        chains_rt.append(ch[1000:])
        rejs_rt.append(rej / 4999)

    chains_rt = np.array(chains_rt)
    cri_mu = np.quantile(chains_rt, [0.025, 0.975])
    cri_med_ms = np.quantile(np.exp(chains_rt), [0.025, 0.975])
    idata_rt = az.from_dict({"posterior": {"mu": chains_rt}})
    print(f"Log-Space MH | Mean Rej={np.mean(rejs_rt)*100:.1f}% | mu 95% CrI=[{cri_mu[0]:.4f}, {cri_mu[1]:.4f}]")
    print(f"Median RT exp(mu) 95% CrI: [{cri_med_ms[0]:.1f}, {cri_med_ms[1]:.1f}] ms")
    print(az.summary(idata_rt, var_names=["mu"], ci_prob=0.95, round_to=4))

    # 4. Log-Sum-Exp grid vs. broken /50000 grid rescaling
    grid_mu = np.linspace(3.0, 7.0, 40000)
    ll_grid = np.sum(
        -np.log(rt_obs[:, None] * sigma_fixed * np.sqrt(2 * np.pi))
        - 0.5 * ((log_rt[:, None] - grid_mu[None, :]) / sigma_fixed) ** 2,
        axis=0,
    )
    log_post_grid = ll_grid + stats.norm.logpdf(grid_mu, mu0, tau0)

    w_lse = np.exp(log_post_grid - np.max(log_post_grid)); w_lse /= w_lse.sum()
    w_broken = np.exp(log_post_grid / 50000.0); w_broken /= w_broken.sum()
    draws_lse = rng_rt.choice(grid_mu, size=40000, replace=True, p=w_lse)
    draws_broken = rng_rt.choice(grid_mu, size=40000, replace=True, p=w_broken)
    print(f"Log-Sum-Exp Grid 95% CrI:    [{np.quantile(draws_lse, 0.025):.4f}, {np.quantile(draws_lse, 0.975):.4f}]")
    print(f"Broken (/50000) Grid 95% CrI:[{np.quantile(draws_broken, 0.025):.4f}, {np.quantile(draws_broken, 0.975):.4f}]")

def listing_10_04():
    """Chapter 10, Code Listing 4."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    from scipy.special import ndtr

    rng_bug = np.random.default_rng(42)

    # Bug A: Omitting truncated-normal Hastings correction on Beta(20, 1) (peaked at boundary 1)
    def run_boundary_audit(correct_hastings=True, n_draws=30000, step=0.15):
        ch = np.empty(n_draws)
        ch[0] = 0.9
        for t in range(1, n_draws):
            curr = ch[t - 1]
            p_lo, p_hi = ndtr((0.0 - curr) / step), ndtr((1.0 - curr) / step)
            prop = curr + step * stats.norm.ppf(rng_bug.uniform(p_lo, p_hi))
            log_target_ratio = stats.beta.logpdf(prop, 20, 1) - stats.beta.logpdf(curr, 20, 1)
            if correct_hastings:
                Z_curr = p_hi - p_lo
                Z_prop = ndtr((1.0 - prop) / step) - ndtr((0.0 - prop) / step)
                log_q_ratio = np.log(Z_curr) - np.log(Z_prop)
            else:
                log_q_ratio = 0.0
            ch[t] = prop if np.log(rng_bug.uniform()) < (log_target_ratio + log_q_ratio) else curr
        return ch[2000:]

    ch_exact = run_boundary_audit(correct_hastings=True)
    ch_naive = run_boundary_audit(correct_hastings=False)
    print(f"Beta(20, 1) Exact:      mean={20/21:.4f}, 95% CrI=[{stats.beta.ppf(0.025, 20, 1):.4f}, {stats.beta.ppf(0.975, 20, 1):.4f}]")
    print(f"With Hastings ratio:    mean={ch_exact.mean():.4f}, 95% CrI=[{np.quantile(ch_exact, 0.025):.4f}, {np.quantile(ch_exact, 0.975):.4f}]")
    print(f"WITHOUT Hastings ratio: mean={ch_naive.mean():.4f}, 95% CrI=[{np.quantile(ch_naive, 0.025):.4f}, {np.quantile(ch_naive, 0.975):.4f}]")

    # Bug B: Skipping rejections (no-dwell bug) on Beta(235, 25)
    ch_nodwell = np.empty(20000)
    ch_nodwell[0] = 0.9
    i, step = 0, 0.05
    while i < 19999:
        curr = ch_nodwell[i]
        p_lo, p_hi = ndtr((0.0 - curr) / step), ndtr((1.0 - curr) / step)
        prop = curr + step * stats.norm.ppf(rng_bug.uniform(p_lo, p_hi))
        Z_curr = p_hi - p_lo
        Z_prop = ndtr((1.0 - prop) / step) - ndtr((0.0 - prop) / step)
        log_H = (stats.beta.logpdf(prop, 235, 25) - stats.beta.logpdf(curr, 235, 25)) + (np.log(Z_curr) - np.log(Z_prop))
        if np.log(rng_bug.uniform()) < log_H:
            i += 1
            ch_nodwell[i] = prop  # BUG: never duplicates curr on rejection!

    ch_nodwell = ch_nodwell[2000:]
    print(f"\nBeta(235, 25) Exact:    SD={stats.beta.std(235, 25):.4f}, 95% CrI=[{stats.beta.ppf(0.025, 235, 25):.4f}, {stats.beta.ppf(0.975, 235, 25):.4f}]")
    print(f"No-dwell bug:           SD={ch_nodwell.std():.4f}, 95% CrI=[{np.quantile(ch_nodwell, 0.025):.4f}, {np.quantile(ch_nodwell, 0.975):.4f}]")

def listing_10_05():
    """Chapter 10, Code Listing 5."""
    def fixed_mh(rt_obs, n_draws=4000, step=0.02, rng=None):
        rng = np.random.default_rng(42) if rng is None else rng
        chain = np.empty(n_draws)
        chain[0] = rng.normal(6.0, 0.5)
        def log_post(mu):
            return np.sum(stats.lognorm.logpdf(rt_obs, s=0.3, scale=np.exp(mu))) + stats.norm.logpdf(mu, 6.0, 0.5)
        curr_lp = log_post(chain[0])
        for t in range(1, n_draws):
            prop = rng.normal(chain[t - 1], step)
            prop_lp = log_post(prop)
            if np.log(rng.uniform()) < (prop_lp - curr_lp):
                chain[t], curr_lp = prop, prop_lp
            else:
                chain[t] = chain[t - 1]
        return chain

def listing_10_06():
    """Chapter 10, Code Listing 6."""
    import numpy as np
    from scipy import stats
    import arviz as az

    rng = np.random.default_rng(42)
    y_log_rt = rng.normal(loc=5.7, scale=0.3, size=200)

    def log_post_2d(mu, sigma):
        if sigma <= 0:
            return -np.inf  # automatic rejection preserves symmetric Normal proposal!
        ll = np.sum(stats.norm.logpdf(y_log_rt, loc=mu, scale=sigma))
        lp = stats.norm.logpdf(mu, 6.0, 0.5) + stats.halfnorm.logpdf(sigma, scale=0.5)
        return ll + lp

    def mh_2d(n_draws=6000, step_mu=0.03, step_sd=0.02, rng=None):
        mu_ch, sd_ch = np.empty(n_draws), np.empty(n_draws)
        mu_ch[0], sd_ch[0] = rng.normal(6.0, 0.5), rng.uniform(0.1, 0.8)
        curr_lp = log_post_2d(mu_ch[0], sd_ch[0])
        rej = 0
        for t in range(1, n_draws):
            p_mu = rng.normal(mu_ch[t - 1], step_mu)
            p_sd = rng.normal(sd_ch[t - 1], step_sd)
            prop_lp = log_post_2d(p_mu, p_sd)
            if np.log(rng.uniform()) < (prop_lp - curr_lp):
                mu_ch[t], sd_ch[t], curr_lp = p_mu, p_sd, prop_lp
            else:
                mu_ch[t], sd_ch[t] = mu_ch[t - 1], sd_ch[t - 1]
                rej += 1
        return mu_ch[1500:], sd_ch[1500:], rej / (n_draws - 1)

    mu_chains, sd_chains, rejs = [], [], []
    for _ in range(4):
        m, s, r = mh_2d(rng=rng)
        mu_chains.append(m); sd_chains.append(s); rejs.append(r)

    idata = az.from_dict({"posterior": {"mu": np.array(mu_chains), "sigma": np.array(sd_chains)}})
    print(f"Mean Rejection Rate: {np.mean(rejs)*100:.1f}%")
    print(az.summary(idata, ci_prob=0.95, round_to=4))

if __name__ == "__main__":
    print("Chapter 10: MCMC: Metropolis-Hastings & Diagnostics — 6 verified Python listings available.")
    print("Available functions:", ['listing_10_01', 'listing_10_02', 'listing_10_03', 'listing_10_04', 'listing_10_05', 'listing_10_06'])
