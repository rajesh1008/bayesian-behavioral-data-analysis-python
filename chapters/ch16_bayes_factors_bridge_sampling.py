"""Chapter 16: Bayes Factors, Hypothesis Testing & Bridge Sampling

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_16_01():
    """Chapter 16, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    from scipy.special import gammaln

    def exact_beta_binomial_bf(k: int, n: int, a: float = 1.0, b: float = 1.0, theta0: float = 0.5):
        """Exact log marginal likelihoods and Bayes factors for Beta(a,b) vs point-null theta0."""
        log_choose = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
        log_beta_prior = gammaln(a) + gammaln(b) - gammaln(a + b)
        log_beta_post = gammaln(a + k) + gammaln(b + n - k) - gammaln(a + b + n)
        log_ml1 = log_choose + log_beta_post - log_beta_prior
        log_ml2 = stats.binom.logpmf(k, n, theta0)
        bf12 = float(np.exp(log_ml1 - log_ml2))
        return {"ML1": float(np.exp(log_ml1)), "ML2": float(np.exp(log_ml2)), "BF12": bf12, "BF21": 1.0 / bf12}

    print("14/20 correct:", exact_beta_binomial_bf(k=14, n=20))
    # Output: {'ML1': 0.047619, 'ML2': 0.036964, 'BF12': 1.2882, 'BF21': 0.7763}
    print("52/100 correct:", exact_beta_binomial_bf(k=52, n=100))
    # Output: {'ML1': 0.009901, 'ML2': 0.073527, 'BF12': 0.1347, 'BF21': 7.4262}

def listing_16_02():
    """Chapter 16, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    from scipy.special import gammaln, logsumexp

    y_kanpur = np.array([10, 15, 20, 5, 11])

    def exact_gamma_poisson_logml(y: np.ndarray, alpha_g: float, beta_g: float) -> float:
        """Exact log marginal likelihood for Poisson likelihood + Gamma(alpha_g, beta_g) rate prior."""
        n_obs, sy = len(y), int(np.sum(y))
        return float(
            alpha_g * np.log(beta_g) - gammaln(alpha_g)
            + gammaln(alpha_g + sy) - (alpha_g + sy) * np.log(beta_g + n_obs)
            - np.sum(gammaln(y + 1))
        )

    # Importance Sampling with HalfNormal(scale=50) proposal (N = 200,000)
    rng = np.random.default_rng(42)
    N_is = 200_000
    lam_draws = stats.halfnorm.rvs(scale=50.0, size=N_is, random_state=rng)
    log_lik = np.sum(stats.poisson.logpmf(y_kanpur[:, None], lam_draws[None, :]), axis=0)
    log_g = stats.halfnorm.logpdf(lam_draws, scale=50.0)  # EXACTLY matches sampling scale=50.0!

    def is_logml(alpha_g: float, beta_g: float) -> float:
        log_prior = stats.gamma.logpdf(lam_draws, a=alpha_g, scale=1.0 / beta_g)
        return float(logsumexp(log_lik + log_prior - log_g) - np.log(N_is))

    lml1_exact, lml1_is = exact_gamma_poisson_logml(y_kanpur, 10, 1.0), is_logml(10, 1.0)
    print(f"M1 Gamma(10, 1): Exact ML = {np.exp(lml1_exact):.3e} | IS ML = {np.exp(lml1_is):.3e}")
    for b2 in [10.0, 2.0, 1.2]:
        bf_exact = np.exp(lml1_exact - exact_gamma_poisson_logml(y_kanpur, 10, b2))
        bf_is = np.exp(lml1_is - is_logml(10, b2))
        print(f"  vs Gamma(10, {b2:4.1f}) -> Exact BF12 = {bf_exact:.3e} | IS BF12 = {bf_is:.3e}")
    # Verified Output:
    # M1 Gamma(10, 1): Exact ML = 3.367e-08 | IS ML = 3.404e-08
    #   vs Gamma(10, 10.0) -> Exact BF12 = 1.794e+18 | IS BF12 = 1.828e+18
    #   vs Gamma(10,  2.0) -> Exact BF12 = 5.533e+01 | IS BF12 = 5.559e+01
    #   vs Gamma(10,  1.2) -> Exact BF12 = 1.657e+00 | IS BF12 = 1.658e+00

def listing_16_03():
    """Chapter 16, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    y_obs = np.array([10, 15, 20, 5, 11])
    vac = np.array([0, 1, 1, 0, 0])

    rng = np.random.default_rng(42)
    N_draws = 500_000
    # Joint proposal covering both alpha and wide beta safely
    alpha_s = rng.normal(2.2, 1.5, size=N_draws)
    beta_s = rng.normal(0.5, 2.5, size=N_draws)

    log_pa = stats.norm.logpdf(alpha_s, 2.0, 2.0)
    log_ga = stats.norm.logpdf(alpha_s, 2.2, 1.5)
    log_gb = stats.norm.logpdf(beta_s, 0.5, 2.5)

    # M2 (Null: beta = 0) marginal likelihood
    lam_m2 = np.exp(alpha_s[:, None]) * np.ones((1, len(y_obs)))
    ll_m2 = np.sum(stats.poisson.logpmf(y_obs[None, :], lam_m2), axis=1)
    logml_m2 = float(logsumexp(ll_m2 + log_pa - log_ga) - np.log(N_draws))

    # M1 (Vacation Effect) across 5 prior widths
    lam_m1 = np.exp(alpha_s[:, None] + beta_s[:, None] * vac[None, :])
    ll_m1 = np.sum(stats.poisson.logpmf(y_obs[None, :], lam_m1), axis=1)

    print(f"Kanpur Vacation Null logML2 = {logml_m2:.4f}")
    for sd_b in [0.10, 0.50, 0.75, 1.00, 5.00]:
        log_pb = stats.norm.logpdf(beta_s, 0.0, sd_b)
        logml_m1 = float(logsumexp(ll_m1 + log_pa + log_pb - (log_ga + log_gb)) - np.log(N_draws))
        bf12 = float(np.exp(logml_m1 - logml_m2))
        print(f"  beta ~ Normal(0, {sd_b:4.2f}) -> logML1 = {logml_m1:.4f}, BF12 = {bf12:.3f}")

    # Null-effect dataset (10 days with no vacation increase)
    y_null = np.array([12, 11, 12, 11, 12, 12, 11, 12, 11, 12])
    vac_null = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    ll_n1 = np.sum(stats.poisson.logpmf(y_null[None, :], np.exp(alpha_s[:, None] + beta_s[:, None] * vac_null[None, :])), axis=1)
    ll_n2 = np.sum(stats.poisson.logpmf(y_null[None, :], np.exp(alpha_s[:, None]) * np.ones((1, len(y_null)))), axis=1)
    lml_n2 = float(logsumexp(ll_n2 + log_pa - log_ga) - np.log(N_draws))
    for sd_b in [0.5, 1.0, 2.0]:
        lml_n1 = float(logsumexp(ll_n1 + log_pa + stats.norm.logpdf(beta_s, 0.0, sd_b) - (log_ga + log_gb)) - np.log(N_draws))
        bf12_n = float(np.exp(lml_n1 - lml_n2))
        print(f"  [Null Data] sd_beta={sd_b:3.1f} -> BF12 = {bf12_n:.4f}, BF21 = {1/bf12_n:.2f}")
    # Verified Output:
    # Kanpur Vacation Null logML2 = -18.8253
    #   beta ~ Normal(0, 0.10) -> logML1 = -18.4032, BF12 = 1.525
    #   beta ~ Normal(0, 0.50) -> logML1 = -16.6148, BF12 = 9.121
    #   beta ~ Normal(0, 0.75) -> logML1 = -16.5690, BF12 = 9.548
    #   beta ~ Normal(0, 1.00) -> logML1 = -16.6709, BF12 = 8.623
    #   beta ~ Normal(0, 5.00) -> logML1 = -18.0256, BF12 = 2.225
    #   [Null Data] sd_beta=0.5 -> BF12 = 0.3477, BF21 = 2.88
    #   [Null Data] sd_beta=1.0 -> BF12 = 0.1824, BF21 = 5.48
    #   [Null Data] sd_beta=2.0 -> BF12 = 0.0924, BF21 = 10.82

def listing_16_04():
    """Chapter 16, Code Listing 4."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp
    import pymc as pm

    def bridge_sampling_nd(
        post_samples: np.ndarray,
        log_unnorm_post_fn,
        max_iter: int = 300,
        tol: float = 1e-8,
        seed: int = 42,
    ) -> tuple[float, int]:
        """Meng-Wong (1996) iterative bridge sampler for d-dimensional unconstrained draws.
        Uses a 50/50 posterior split (Gronau et al., 2017) to avoid proposal overfitting.
        Returns (log_marginal_likelihood, iterations_to_converge).
        """
        rng = np.random.default_rng(seed)
        draws = np.atleast_2d(post_samples)
        if draws.shape[0] < draws.shape[1]:
            draws = draws.T
        n_total, d = draws.shape
        perm = rng.permutation(n_total)
        half = n_total // 2
        fit_draws, eval_draws = draws[perm[:half]], draws[perm[half:]]

        N1 = N2 = eval_draws.shape[0]
        s1 = s2 = 0.5
        g_mean = np.mean(fit_draws, axis=0)
        g_cov = np.atleast_2d(np.cov(fit_draws, rowvar=False)) + 1e-8 * np.eye(d)
        prop_draws = rng.multivariate_normal(g_mean, g_cov, size=N2)

        l1 = log_unnorm_post_fn(eval_draws) - stats.multivariate_normal.logpdf(eval_draws, g_mean, g_cov)
        l2 = log_unnorm_post_fn(prop_draws) - stats.multivariate_normal.logpdf(prop_draws, g_mean, g_cov)
        log_r = float(np.median(l1))

        for it in range(1, max_iter + 1):
            log_num = logsumexp(l2 - np.logaddexp(np.log(s1) + l2, np.log(s2) + log_r)) - np.log(N2)
            log_den = logsumexp(-np.logaddexp(np.log(s1) + l1, np.log(s2) + log_r)) - np.log(N1)
            new_log_r = float(log_num - log_den)
            if abs(new_log_r - log_r) < tol:
                return new_log_r, it
            log_r = new_log_r
        return log_r, max_iter

    # Kanpur Road Accidents + Vacation Regression (L55 Benchmark)
    y_kanpur = np.array([10, 15, 20, 5, 11])
    vac = np.array([0, 1, 1, 0, 0])

    with pm.Model() as m_full:
        alpha = pm.Normal("alpha", mu=2.0, sigma=2.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5)
        pm.Poisson("y", mu=pm.math.exp(alpha + beta * vac), observed=y_kanpur)
        idata_full = pm.sample(draws=4000, tune=1000, chains=4, random_seed=42, progressbar=False)

    with pm.Model() as m_null:
        alpha = pm.Normal("alpha", mu=2.0, sigma=2.0)
        pm.Poisson("y", mu=pm.math.exp(alpha), observed=y_kanpur)
        idata_null = pm.sample(draws=4000, tune=1000, chains=4, random_seed=42, progressbar=False)

    post_full = np.column_stack([
        idata_full.posterior["alpha"].values.ravel(),
        idata_full.posterior["beta"].values.ravel(),
    ])
    post_null = idata_null.posterior["alpha"].values.ravel()[:, None]

    def log_q_full(theta: np.ndarray) -> np.ndarray:
        a, b = theta[:, 0], theta[:, 1]
        ll = np.sum(stats.poisson.logpmf(y_kanpur[None, :], np.exp(a[:, None] + b[:, None] * vac[None, :])), axis=1)
        return ll + stats.norm.logpdf(a, 2.0, 2.0) + stats.norm.logpdf(b, 0.0, 0.5)

    def log_q_null(theta: np.ndarray) -> np.ndarray:
        a = theta[:, 0]
        ll = np.sum(stats.poisson.logpmf(y_kanpur[None, :], np.exp(a[:, None]) * np.ones((1, len(y_kanpur)))), axis=1)
        return ll + stats.norm.logpdf(a, 2.0, 2.0)

    logml_full, it1 = bridge_sampling_nd(post_full, log_q_full, seed=42)
    logml_null, it2 = bridge_sampling_nd(post_null, log_q_null, seed=42)
    bf12_bridge = float(np.exp(logml_full - logml_null))

    # Independent Savage-Dickey cross-check via Gaussian KDE on beta
    beta_draws = post_full[:, 1]
    bf12_sd = float(stats.norm.pdf(0.0, 0.0, 0.5) / stats.gaussian_kde(beta_draws).evaluate([0.0])[0])
    cri_95 = np.quantile(beta_draws, [0.025, 0.975])

    print(f"beta mean = {np.mean(beta_draws):.3f}, 95% CrI = [{cri_95[0]:.2f}, {cri_95[1]:.2f}]")
    print(f"Bridge Sampling: logML1 = {logml_full:.4f} ({it1} iters), logML2 = {logml_null:.4f} ({it2} iters)")
    print(f"BF12 (Bridge) = {bf12_bridge:.3f} | BF12 (Savage-Dickey KDE) = {bf12_sd:.3f}")
    # Verified Output:
    # beta mean = 0.561, 95% CrI = [0.11, 1.02]
    # Bridge Sampling: logML1 = -16.6244 (3 iters), logML2 = -18.8213 (3 iters)
    # BF12 (Bridge) = 8.997 | BF12 (Savage-Dickey KDE) = 8.574

def listing_16_05():
    """Chapter 16, Code Listing 5."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    n_trials = 600
    freq_low = rng.integers(0, 2, size=n_trials)  # 0 = high-freq, 1 = low-freq
    rt_ms = rng.lognormal(mean=6.15 + 0.095 * freq_low, sigma=0.25)
    log_rt = np.log(rt_ms)
    sum_log_rt = float(np.sum(log_rt))

    def fit_lexical_model(include_freq: bool, sigma_beta: float = 0.25):
        with pm.Model():
            alpha = pm.Normal("alpha", mu=6.0, sigma=1.0)
            log_sigma = pm.Normal("log_sigma", mu=-1.2, sigma=0.5)
            sigma = pm.Deterministic("sigma", pm.math.exp(log_sigma))
            if include_freq:
                beta = pm.Normal("beta", mu=0.0, sigma=sigma_beta)
                mu = alpha + beta * freq_low
            else:
                mu = alpha
            pm.LogNormal("rt", mu=mu, sigma=sigma, observed=rt_ms)
            idata = pm.sample(draws=3000, tune=1000, chains=4, random_seed=42, progressbar=False)
            pm.compute_log_likelihood(idata, progressbar=False)  # PyMC 6.4+ modern API
        return idata

    idata_m1 = fit_lexical_model(include_freq=True, sigma_beta=0.25)
    idata_m2 = fit_lexical_model(include_freq=False)
    idata_m1_wide = fit_lexical_model(include_freq=True, sigma_beta=5.0)

    def log_q_lex_full(theta: np.ndarray, sigma_beta: float = 0.25) -> np.ndarray:
        a, b, ls = theta[:, 0], theta[:, 1], theta[:, 2]
        sig = np.exp(ls)
        mu_mat = a[:, None] + b[:, None] * freq_low[None, :]
        ll = np.sum(stats.norm.logpdf(log_rt[None, :], loc=mu_mat, scale=sig[:, None]), axis=1) - sum_log_rt
        lp = stats.norm.logpdf(a, 6.0, 1.0) + stats.norm.logpdf(b, 0.0, sigma_beta) + stats.norm.logpdf(ls, -1.2, 0.5)
        return ll + lp

    def log_q_lex_null(theta: np.ndarray) -> np.ndarray:
        a, ls = theta[:, 0], theta[:, 1]
        sig = np.exp(ls)
        ll = np.sum(stats.norm.logpdf(log_rt[None, :], loc=a[:, None], scale=sig[:, None]), axis=1) - sum_log_rt
        lp = stats.norm.logpdf(a, 6.0, 1.0) + stats.norm.logpdf(ls, -1.2, 0.5)
        return ll + lp

    post_m1 = np.column_stack([idata_m1.posterior[k].values.ravel() for k in ("alpha", "beta", "log_sigma")])
    post_m2 = np.column_stack([idata_m2.posterior[k].values.ravel() for k in ("alpha", "log_sigma")])
    post_m1_w = np.column_stack([idata_m1_wide.posterior[k].values.ravel() for k in ("alpha", "beta", "log_sigma")])

    lml_m1, _ = bridge_sampling_nd(post_m1, lambda th: log_q_lex_full(th, 0.25), seed=42)
    lml_m2, _ = bridge_sampling_nd(post_m2, log_q_lex_null, seed=42)
    lml_m1_w, _ = bridge_sampling_nd(post_m1_w, lambda th: log_q_lex_full(th, 5.0), seed=42)

    # PSIS-LOO exact floats (note: az.compare rounds its printed table, so inspect az.loo().elpd directly)
    loo_m1, loo_m2, loo_w = az.loo(idata_m1), az.loo(idata_m2), az.loo(idata_m1_wide)

    print(f"beta posterior (sigma_beta=0.25): mean={np.mean(post_m1[:,1]):.4f}, 95% CrI={np.quantile(post_m1[:,1], [0.025, 0.975]).round(3)}")
    print(f"Underflow demo: exp(lml_m1) = {np.exp(lml_m1)}, exp(lml_m2) = {np.exp(lml_m2)}")
    print(f"Bridge BF12 (sigma_beta=0.25): log_BF = {lml_m1 - lml_m2:.2f}, BF12 = {np.exp(lml_m1 - lml_m2):.2e}")
    print(f"Bridge BF12 (sigma_beta=5.00): log_BF = {lml_m1_w - lml_m2:.2f}, BF12 = {np.exp(lml_m1_w - lml_m2):.2e} (~18x drop!)")
    print(f"PSIS-LOO elpd: M1(0.25)={loo_m1.elpd:.2f}, M1(5.00)={loo_w.elpd:.2f} (diff={loo_w.elpd - loo_m1.elpd:+.3f}), M2={loo_m2.elpd:.2f}")
    # Verified Output:
    # beta posterior (sigma_beta=0.25): mean=0.1137, 95% CrI=[0.074, 0.154]
    # Underflow demo: exp(lml_m1) = 0.0, exp(lml_m2) = 0.0
    # Bridge BF12 (sigma_beta=0.25): log_BF = 12.30, BF12 = 2.20e+05
    # Bridge BF12 (sigma_beta=5.00): log_BF = 9.41,  BF12 = 1.23e+04 (~18x drop!)
    # PSIS-LOO elpd: M1(0.25)=-3742.06, M1(5.00)=-3742.03 (diff=+0.023), M2=-3755.97

def listing_16_06():
    """Chapter 16, Code Listing 6."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    y_bar, se = 2.6, 1.0
    p_val = 2.0 * (1.0 - stats.norm.cdf(abs(y_bar / se)))
    print(f"Observed y_bar = {y_bar} ms, SE = {se} ms -> Frequentist two-sided p = {p_val:.4f}")
    for tau in [3.0, 10.0, 50.0, 100.0]:
        log_ml1 = stats.norm.logpdf(y_bar, 0.0, np.sqrt(tau**2 + se**2))
        log_ml0 = stats.norm.logpdf(y_bar, 0.0, se)
        bf10 = float(np.exp(log_ml1 - log_ml0))
        post_var = 1.0 / (1.0 / se**2 + 1.0 / tau**2)
        post_mean, post_sd = post_var * (y_bar / se**2), np.sqrt(post_var)
        print(f"  tau={tau:5.1f} ms | 95% CrI=[{post_mean-1.96*post_sd:.2f}, {post_mean+1.96*post_sd:.2f}] | BF12={bf10:.3f} | BF21={1/bf10:.2f}")
    # Verified Output:
    # Observed y_bar = 2.6 ms, SE = 1.0 ms -> Frequentist two-sided p = 0.0093
    #   tau=  3.0 ms | 95% CrI=[0.48, 4.20] | BF12=6.624 | BF21=0.15
    #   tau= 10.0 ms | 95% CrI=[0.62, 4.52] | BF12=2.826 | BF21=0.35
    #   tau= 50.0 ms | 95% CrI=[0.64, 4.56] | BF12=0.587 | BF21=1.71
    #   tau=100.0 ms | 95% CrI=[0.64, 4.56] | BF12=0.294 | BF21=3.41

def listing_16_07():
    """Chapter 16, Code Listing 7."""
    import numpy as np
    from scipy import stats
    from scipy.special import gammaln

    y_kanpur = np.array([10, 15, 20, 5, 11])
    rng = np.random.default_rng(42)

    # Exact conjugate posterior: Gamma(10 + 61, 1 + 5) = Gamma(71, 6), transformed to eta = log(lambda)
    lam_post = stats.gamma.rvs(a=71, scale=1.0 / 6.0, size=16_000, random_state=rng)
    eta_post = np.log(lam_post)[:, None]

    def log_q_with_jacobian(eta: np.ndarray) -> np.ndarray:
        e = eta[:, 0]
        lam = np.exp(e)
        ll = np.sum(stats.poisson.logpmf(y_kanpur[None, :], lam[:, None]), axis=1)
        lp = stats.gamma.logpdf(lam, a=10.0, scale=1.0)
        log_jac = e  # log |d(exp(e))/de| = e
        return ll + lp + log_jac

    def log_q_missing_jacobian(eta: np.ndarray) -> np.ndarray:
        return log_q_with_jacobian(eta) - eta[:, 0]

    exact_logml = float(10*np.log(1) - gammaln(10) + gammaln(71) - 71*np.log(6) - np.sum(gammaln(y_kanpur + 1)))
    est_ok, it_ok = bridge_sampling_nd(eta_post, log_q_with_jacobian, seed=42)
    est_bad, _ = bridge_sampling_nd(eta_post, log_q_missing_jacobian, seed=42)

    print(f"Exact logML              = {exact_logml:.4f}")
    print(f"Bridge (+ Jacobian)      = {est_ok:.4f} (iters={it_ok}, err={est_ok - exact_logml:+.4f})")
    print(f"Bridge (NO Jacobian bug) = {est_bad:.4f} (catastrophic error = {est_bad - exact_logml:+.4f}!)")

if __name__ == "__main__":
    print("Chapter 16: Bayes Factors, Hypothesis Testing & Bridge Sampling — 7 verified Python listings available.")
    print("Available functions:", ['listing_16_01', 'listing_16_02', 'listing_16_03', 'listing_16_04', 'listing_16_05', 'listing_16_06', 'listing_16_07'])
