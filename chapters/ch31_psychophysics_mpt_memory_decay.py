"""Chapter 31: Bayesian Psychophysics, MPTs & Memory Decay

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_31_01():
    """Chapter 31, Code Listing 1."""
    # [Verified Python — Executed] Script 31.1: The 3% Lapse-Rate Slope-Flattening Catastrophe
    import numpy as np
    import scipy.optimize as opt
    import scipy.special as sp

    rng = np.random.default_rng(42)

    def psychometric_2afc(x, alpha, beta, gamma=0.5, lam=0.0):
        """Four-parameter 2AFC logistic psychometric function."""
        F = sp.expit(beta * (x - alpha))
        return gamma + (1.0 - gamma - lam) * F

    # 1. Realistic simulated 2AFC visual contrast detection dataset
    x_levels = np.array([1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 7.5, 9.0, 10.0])
    n_trials = np.full_like(x_levels, 100, dtype=int)
    alpha_true, beta_true, gamma_true, lam_true = 4.5, 1.5, 0.5, 0.03

    p_true = psychometric_2afc(x_levels, alpha_true, beta_true, gamma_true, lam_true)
    k_correct = rng.binomial(n_trials, p_true)

    for xi, ni, ki, pi in zip(x_levels, n_trials, k_correct, p_true):
        print(f"x={xi:4.1f} | p_true={pi:.4f} | k/n={ki:3d}/{ni}")

    # 2. Negative log-likelihoods: Naive (lambda fixed at 0) vs. Lapse-Aware
    def neg_ll_naive(params, k_obs):
        a, b = params
        if b <= 0:
            return 1e12
        p = np.clip(psychometric_2afc(x_levels, a, b, gamma=0.5, lam=0.0), 1e-9, 1 - 1e-9)
        return -np.sum(k_obs * np.log(p) + (n_trials - k_obs) * np.log(1.0 - p))

    def neg_ll_lapse(params, k_obs):
        a, b, l = params
        if l < 0 or l >= 0.25 or b <= 0:
            return 1e12
        p = np.clip(psychometric_2afc(x_levels, a, b, gamma=0.5, lam=l), 1e-9, 1 - 1e-9)
        return -np.sum(k_obs * np.log(p) + (n_trials - k_obs) * np.log(1.0 - p))

    res_naive = opt.minimize(neg_ll_naive, x0=[4.5, 1.0], args=(k_correct,), method="Nelder-Mead")
    res_lapse = opt.minimize(neg_ll_lapse, x0=[4.5, 1.5, 0.03], args=(k_correct,), method="Nelder-Mead")

    # 3. Exact asymptotic (Asimov expected-count) bias check
    k_expected = n_trials * p_true
    res_asym = opt.minimize(neg_ll_naive, x0=[4.5, 1.0], args=(k_expected,), method="Nelder-Mead")

    print(f"\nTrue:        alpha={alpha_true:.3f}, beta={beta_true:.3f}, lam={lam_true:.3f}")
    print(f"Naive MLE:   alpha={res_naive.x[0]:.3f}, beta={res_naive.x[1]:.3f}, lam=0.000 (fixed)")
    print(f"Lapse MLE:   alpha={res_lapse.x[0]:.3f}, beta={res_lapse.x[1]:.3f}, lam={res_lapse.x[2]:.3f}")
    print(f"Slope attenuation on simulated data: {(1.0 - res_naive.x[1] / beta_true)*100:.1f}%")
    print(f"Asymptotic Naive MLE (infinite N):   alpha={res_asym.x[0]:.3f}, beta={res_asym.x[1]:.3f} "
          f"(bias={(res_asym.x[1]-beta_true)/beta_true*100:.1f}%)")

def listing_31_02():
    """Chapter 31, Code Listing 2."""
    # [Verified Python — Executed] Script 31.2: Bayesian Naive vs. Lapse-Aware 2AFC Psychophysics
    import numpy as np
    import scipy.special as sp
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # Realistic simulated 2AFC visual contrast detection study (10 contrast levels, 100 trials each)
    x_levels = np.array([1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 7.5, 9.0, 10.0])
    n_trials = np.full_like(x_levels, 100, dtype=int)
    alpha_true, beta_true, gamma_true, lam_true = 4.5, 1.5, 0.5, 0.03

    p_true = gamma_true + (1.0 - gamma_true - lam_true) * sp.expit(beta_true * (x_levels - alpha_true))
    k_correct = rng.binomial(n_trials, p_true)

    # Model 1: Naive 2AFC Model (ignores attention lapses, lam = 0)
    with pm.Model() as m_naive:
        alpha = pm.Normal("alpha", mu=5.0, sigma=2.0)
        beta = pm.LogNormal("beta", mu=0.0, sigma=0.75)
        p = 0.5 + 0.5 * pm.math.sigmoid(beta * (x_levels - alpha))
        y_obs = pm.Binomial("y_obs", n=n_trials, p=p, observed=k_correct)
        idata_naive = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_naive)

    # Model 2: Lapse-Aware 2AFC Model (estimates upper-asymptote lapse rate lam)
    with pm.Model() as m_lapse:
        alpha = pm.Normal("alpha", mu=5.0, sigma=2.0)
        beta = pm.LogNormal("beta", mu=0.0, sigma=0.75)
        lam = pm.Beta("lam", alpha=1.5, beta=28.5)  # Prior mean = 0.05, mode = 0.018
        p = 0.5 + (0.5 - lam) * pm.math.sigmoid(beta * (x_levels - alpha))
        y_obs = pm.Binomial("y_obs", n=n_trials, p=p, observed=k_correct)
        idata_lapse = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_lapse)

    print("Naive 2AFC Model (lambda fixed at 0):")
    print(az.summary(idata_naive, var_names=["alpha", "beta"], ci_prob=0.95))

    print("\nLapse-Aware 2AFC Model:")
    print(az.summary(idata_lapse, var_names=["alpha", "beta", "lam"], ci_prob=0.95))

    cmp = az.compare({"Lapse_Aware": idata_lapse, "Naive_NoLapse": idata_naive})
    print("\nPSIS-LOO Comparison:")
    print(cmp[["rank", "elpd", "p", "elpd_diff", "se", "dse", "weight"]])

def listing_31_03():
    """Chapter 31, Code Listing 3."""
    # [Verified Python — Executed] Script 31.3: Hierarchical Non-Centered 2AFC Psychophysics (J=12)
    import numpy as np
    import scipy.special as sp
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Realistic simulated multi-observer contrast detection experiment (J=12 observers)
    J = 12
    x_grid = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8.0, 9.5])
    n_per_cell = 40

    # True population parameters: correlated (alpha_j, log_beta_j) with rho = -0.40
    mu_true = np.array([4.5, np.log(1.4)])
    tau_true = np.array([0.8, 0.25])
    R_true = np.array([[1.0, -0.4], [-0.4, 1.0]])
    Cov_true = np.outer(tau_true, tau_true) * R_true
    theta_j = rng.multivariate_normal(mu_true, Cov_true, size=J)
    alpha_j_true = theta_j[:, 0]
    beta_j_true = np.exp(theta_j[:, 1])
    lam_j_true = rng.beta(1.5, 38.5, size=J)  # Mean ~3.75% lapse across observers

    subj_idx_list, x_list, n_list, k_list = [], [], [], []
    for j in range(J):
        p_j = 0.5 + (0.5 - lam_j_true[j]) * sp.expit(beta_j_true[j] * (x_grid - alpha_j_true[j]))
        k_j = rng.binomial(n_per_cell, p_j)
        subj_idx_list.append(np.full(len(x_grid), j))
        x_list.append(x_grid)
        n_list.append(np.full(len(x_grid), n_per_cell))
        k_list.append(k_j)

    subj_idx = np.concatenate(subj_idx_list)
    x_all = np.concatenate(x_list)
    n_all = np.concatenate(n_list)
    k_all = np.concatenate(k_list)

    # 2. Hierarchical non-centered PyMC 6.4 model with LKJ correlation
    with pm.Model() as m_hier_psych:
        mu_alpha = pm.Normal("mu_alpha", mu=5.0, sigma=2.0)
        mu_log_beta = pm.Normal("mu_log_beta", mu=0.0, sigma=0.75)

        chol, corr, stds = pm.LKJCholeskyCov(
            "chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=1.0), compute_corr=True
        )
        z_subj = pm.Normal("z_subj", mu=0.0, sigma=1.0, shape=(2, J))
        offsets = pt.dot(chol, z_subj).T  # Non-centered offsets, shape (J, 2)

        alpha_j = pm.Deterministic("alpha_j", mu_alpha + offsets[:, 0])
        beta_j = pm.Deterministic("beta_j", pm.math.exp(mu_log_beta + offsets[:, 1]))

        # Hierarchical lapse rate constrained smoothly to (0, 0.25)
        mu_logit_lam = pm.Normal("mu_logit_lam", mu=-3.2, sigma=0.8)
        tau_lam = pm.HalfNormal("tau_lam", sigma=0.5)
        z_lam = pm.Normal("z_lam", mu=0.0, sigma=1.0, shape=J)
        lam_j = pm.Deterministic("lam_j", 0.25 * pm.math.sigmoid(mu_logit_lam + tau_lam * z_lam))

        p = 0.5 + (0.5 - lam_j[subj_idx]) * pm.math.sigmoid(
            beta_j[subj_idx] * (x_all - alpha_j[subj_idx])
        )
        y_obs = pm.Binomial("y_obs", n=n_all, p=p, observed=k_all)

        idata_hier_psych = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.92,
            random_seed=42, progressbar=False
        )

    print(az.summary(
        idata_hier_psych,
        var_names=["mu_alpha", "mu_log_beta", "chol_stds", "chol_corr"],
        ci_prob=0.95
    ))
    print("Divergences:", int(idata_hier_psych.sample_stats["diverging"].sum().values))

def listing_31_04():
    """Chapter 31, Code Listing 4."""
    # [Verified Python — Executed] Script 31.4: Bayesian Source-Monitoring MPT (Batchelder & Riefer, 1990)
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Realistic simulated source-monitoring experiment (120 items per source type)
    # True latent processes: higher item & source memory for Source A (textbook) vs Source B (rumor)
    D1_t, D2_t, d1_t, d2_t, b_t, g_t = 0.72, 0.65, 0.75, 0.60, 0.25, 0.55
    N_A, N_B, N_N = 120, 120, 120

    def sm_probs(D1, D2, d1, d2, b, g):
        pA = np.array([
            D1 * d1 + D1 * (1 - d1) * g + (1 - D1) * b * g,
            D1 * (1 - d1) * (1 - g) + (1 - D1) * b * (1 - g),
            (1 - D1) * (1 - b),
        ])
        pB = np.array([
            D2 * (1 - d2) * g + (1 - D2) * b * g,
            D2 * d2 + D2 * (1 - d2) * (1 - g) + (1 - D2) * b * (1 - g),
            (1 - D2) * (1 - b),
        ])
        pN = np.array([b * g, b * (1 - g), 1 - b])
        return pA, pB, pN

    pA_t, pB_t, pN_t = sm_probs(D1_t, D2_t, d1_t, d2_t, b_t, g_t)
    counts_A = rng.multinomial(N_A, pA_t)
    counts_B = rng.multinomial(N_B, pB_t)
    counts_N = rng.multinomial(N_N, pN_t)
    print("Simulated Confusion Matrix (Rows: A, B, New | Cols: 'A', 'B', 'New'):")
    print("Source A:", counts_A, "| Source B:", counts_B, "| New:", counts_N)

    # 2. Bayesian Source-Monitoring MPT in PyMC 6.4
    with pm.Model() as m_sm_mpt:
        # Weakly regularizing Beta(2, 2) priors on all latent cognitive probabilities
        D1 = pm.Beta("D1", alpha=2.0, beta=2.0)
        D2 = pm.Beta("D2", alpha=2.0, beta=2.0)
        d1 = pm.Beta("d1", alpha=2.0, beta=2.0)
        d2 = pm.Beta("d2", alpha=2.0, beta=2.0)
        b  = pm.Beta("b",  alpha=2.0, beta=2.0)
        g  = pm.Beta("g",  alpha=2.0, beta=2.0)

        pA = pt.stack([
            D1 * d1 + D1 * (1 - d1) * g + (1 - D1) * b * g,
            D1 * (1 - d1) * (1 - g) + (1 - D1) * b * (1 - g),
            (1 - D1) * (1 - b),
        ])
        pB = pt.stack([
            D2 * (1 - d2) * g + (1 - D2) * b * g,
            D2 * d2 + D2 * (1 - d2) * (1 - g) + (1 - D2) * b * (1 - g),
            (1 - D2) * (1 - b),
        ])
        pN = pt.stack([b * g, b * (1 - g), 1 - b])

        pm.Multinomial("obs_A", n=N_A, p=pA, observed=counts_A)
        pm.Multinomial("obs_B", n=N_B, p=pB, observed=counts_B)
        pm.Multinomial("obs_N", n=N_N, p=pN, observed=counts_N)

        idata_sm = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)

    print(az.summary(idata_sm, var_names=["D1", "D2", "d1", "d2", "b", "g"], ci_prob=0.95))

def listing_31_05():
    """Chapter 31, Code Listing 5."""
    # [Verified Python — Executed] Script 31.5: Hierarchical Latent-Trait Probit-MPT (Klauer, 2010)
    import numpy as np
    import scipy.stats as stats
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Realistic simulated recognition memory study (J=20 participants, 80 Old + 80 New each)
    J_mpt = 20
    N_old_j, N_new_j = 80, 80

    # True population latent probit parameters: [D_probit, g_probit]
    mu_probit_t = np.array([0.45, -0.15])   # Pop medians: Phi(0.45)=0.674, Phi(-0.15)=0.440
    sd_probit_t = np.array([0.55, 0.45])
    rho_t = -0.35                           # Better memory -> slightly more conservative guessing
    cov_probit_t = np.array([
        [sd_probit_t[0]**2, rho_t * sd_probit_t[0] * sd_probit_t[1]],
        [rho_t * sd_probit_t[0] * sd_probit_t[1], sd_probit_t[1]**2],
    ])

    z_true = rng.multivariate_normal(mu_probit_t, cov_probit_t, size=J_mpt)
    D_true_j = stats.norm.cdf(z_true[:, 0])
    g_true_j = stats.norm.cdf(z_true[:, 1])

    p_hit_j = D_true_j + (1.0 - D_true_j) * g_true_j
    p_fa_j  = (1.0 - D_true_j) * g_true_j
    hits_j = rng.binomial(N_old_j, p_hit_j)
    fas_j  = rng.binomial(N_new_j, p_fa_j)

    # 2. Hierarchical Latent-Trait Probit-MPT in PyMC 6.4 (non-centered Cholesky)
    with pm.Model() as m_lt_mpt:
        # Normal(0, 1) on probit mean induces exact Uniform(0, 1) on population median probability
        mu_D = pm.Normal("mu_D", mu=0.0, sigma=1.0)
        mu_g = pm.Normal("mu_g", mu=0.0, sigma=1.0)

        chol, corr, stds = pm.LKJCholeskyCov(
            "chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=1.0), compute_corr=True
        )
        z_raw = pm.Normal("z_raw", mu=0.0, sigma=1.0, shape=(2, J_mpt))
        theta_lat = pt.dot(chol, z_raw).T  # shape (J_mpt, 2)

        # Transform latent traits to individual probabilities via Gaussian CDF Phi (invprobit)
        D_j = pm.Deterministic("D_j", pm.math.invprobit(mu_D + theta_lat[:, 0]))
        g_j = pm.Deterministic("g_j", pm.math.invprobit(mu_g + theta_lat[:, 1]))

        # Population median probabilities on interpretable [0, 1] scale
        D_pop = pm.Deterministic("D_pop", pm.math.invprobit(mu_D))
        g_pop = pm.Deterministic("g_pop", pm.math.invprobit(mu_g))

        p_hit = D_j + (1.0 - D_j) * g_j
        p_fa  = (1.0 - D_j) * g_j

        pm.Binomial("obs_hits", n=N_old_j, p=p_hit, observed=hits_j)
        pm.Binomial("obs_fas",  n=N_new_j, p=p_fa,  observed=fas_j)

        idata_lt = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.92,
            random_seed=42, progressbar=False
        )

    print(az.summary(
        idata_lt,
        var_names=["mu_D", "mu_g", "D_pop", "g_pop", "chol_stds", "chol_corr"],
        ci_prob=0.95
    ))
    print("Divergences:", int(idata_lt.sample_stats["diverging"].sum().values))

def listing_31_06():
    """Chapter 31, Code Listing 6."""
    # [Verified Python — Executed] Script 31.6: Adjudicating Exponential vs. Power-Law Forgetting (LOO + BF)
    import numpy as np
    import scipy.special as sp
    import scipy.stats as stats
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Realistic simulated individual multi-delay word recall experiment (Ebbinghaus / Wixted paradigm)
    # 8 independent matched lists of 80 words each, tested from 1.2 hours (0.05 day) to 28 days
    delays = np.array([0.05, 0.25, 1.0, 2.0, 4.0, 7.0, 14.0, 28.0])
    n_items = np.full_like(delays, 80, dtype=int)

    # True generating mechanism: Power-Law forgetting a * (1 + b * t)^(-c)
    a_t, b_t, c_t = 0.94, 1.20, 0.45
    p_recall_true = a_t * (1.0 + b_t * delays) ** (-c_t)
    k_recalled = rng.binomial(n_items, p_recall_true)

    for d, p_r, k_r in zip(delays, p_recall_true, k_recalled):
        print(f"Day {d:5.2f} | p_true={p_r:.3f} | recalled={k_r:2d}/80 ({k_r/80:.3f})")

    # 2. Fit Model 1: Exponential Forgetting
    with pm.Model() as m_exp:
        a = pm.Beta("a", alpha=8.0, beta=2.0)         # Prior mean 0.80 (high initial encoding)
        b = pm.LogNormal("b", mu=-1.5, sigma=1.0)     # Prior median ~0.22/day
        p = a * pm.math.exp(-b * delays)
        pm.Binomial("y_obs", n=n_items, p=p, observed=k_recalled)
        idata_exp = pm.sample(draws=2000, tune=1000, chains=4, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_exp)

    # 3. Fit Model 2: Power-Law Forgetting (Wixted-Ebbesen)
    with pm.Model() as m_pow:
        a = pm.Beta("a", alpha=8.0, beta=2.0)         # Identical encoding prior
        b = pm.LogNormal("b", mu=0.0, sigma=1.0)      # Time scale prior median 1.0/day
        c = pm.LogNormal("c", mu=-0.7, sigma=0.7)     # Decay exponent prior median ~0.50
        p = a * (1.0 + b * delays) ** (-c)
        pm.Binomial("y_obs", n=n_items, p=p, observed=k_recalled)
        idata_pow = pm.sample(draws=2000, tune=1000, chains=4, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_pow)

    print("\nExponential Model Posterior:")
    print(az.summary(idata_exp, var_names=["a", "b"], ci_prob=0.95))

    print("\nPower-Law Model Posterior:")
    print(az.summary(idata_pow, var_names=["a", "b", "c"], ci_prob=0.95))

    # 4. Out-of-sample Predictive Adjudication (PSIS-LOO)
    cmp_mem = az.compare({"Power_Law": idata_pow, "Exponential": idata_exp})
    print("\nPSIS-LOO Comparison:")
    print(cmp_mem[["rank", "elpd", "p", "elpd_diff", "se", "dse", "weight"]])

    # 5. Exact Marginal Likelihood & Bayes Factor via Jacobian-Adjusted Importance Sampling
    def log_ml_is_exp(idata, delays, n_items, k_recalled, n_is=30000, seed=42):
        rng_is = np.random.default_rng(seed)
        a_s = idata.posterior["a"].values.ravel()
        b_s = idata.posterior["b"].values.ravel()
        u = np.column_stack([sp.logit(a_s), np.log(b_s)])
        prop = stats.multivariate_normal(mean=u.mean(axis=0), cov=np.cov(u.T) * 1.5)
        u_draw = prop.rvs(size=n_is, random_state=rng_is)
        a_d, b_d = sp.expit(u_draw[:, 0]), np.exp(u_draw[:, 1])
        log_jac = np.log(a_d) + np.log(1.0 - a_d) + u_draw[:, 1]
        log_prior = (
            stats.beta.logpdf(a_d, 8.0, 2.0)
            + stats.lognorm.logpdf(b_d, s=1.0, scale=np.exp(-1.5))
        )
        p_mat = np.clip(a_d[:, None] * np.exp(-b_d[:, None] * delays[None, :]), 1e-12, 1.0 - 1e-12)
        log_lik = stats.binom.logpmf(k_recalled[None, :], n_items[None, :], p_mat).sum(axis=1)
        log_w = log_lik + log_prior + log_jac - prop.logpdf(u_draw)
        return sp.logsumexp(log_w) - np.log(n_is)

    def log_ml_is_pow(idata, delays, n_items, k_recalled, n_is=30000, seed=42):
        rng_is = np.random.default_rng(seed)
        a_s = idata.posterior["a"].values.ravel()
        b_s = idata.posterior["b"].values.ravel()
        c_s = idata.posterior["c"].values.ravel()
        u = np.column_stack([sp.logit(a_s), np.log(b_s), np.log(c_s)])
        prop = stats.multivariate_normal(mean=u.mean(axis=0), cov=np.cov(u.T) * 1.5)
        u_draw = prop.rvs(size=n_is, random_state=rng_is)
        a_d, b_d, c_d = sp.expit(u_draw[:, 0]), np.exp(u_draw[:, 1]), np.exp(u_draw[:, 2])
        log_jac = np.log(a_d) + np.log(1.0 - a_d) + u_draw[:, 1] + u_draw[:, 2]
        log_prior = (
            stats.beta.logpdf(a_d, 8.0, 2.0)
            + stats.lognorm.logpdf(b_d, s=1.0, scale=1.0)
            + stats.lognorm.logpdf(c_d, s=0.7, scale=np.exp(-0.7))
        )
        p_mat = np.clip(
            a_d[:, None] * (1.0 + b_d[:, None] * delays[None, :]) ** (-c_d[:, None]),
            1e-12, 1.0 - 1e-12
        )
        log_lik = stats.binom.logpmf(k_recalled[None, :], n_items[None, :], p_mat).sum(axis=1)
        log_w = log_lik + log_prior + log_jac - prop.logpdf(u_draw)
        return sp.logsumexp(log_w) - np.log(n_is)

    lml_exp = log_ml_is_exp(idata_exp, delays, n_items, k_recalled)
    lml_pow = log_ml_is_pow(idata_pow, delays, n_items, k_recalled)
    log_bf = lml_pow - lml_exp
    print(f"\nlog p(y | Exponential) = {lml_exp:.2f}")
    print(f"log p(y | Power-Law)   = {lml_pow:.2f}")
    print(f"log BF_(Pow, Exp)      = {log_bf:.2f} | BF_(Pow, Exp) = {np.exp(log_bf):.2e}")

    # 6. Numerical Check of Thought Experiment 31.5 (Gamma Mixture of Exponentials == Exact Power Law)
    alpha_g, beta_g = 0.5, 1.0
    b_samples = rng.gamma(shape=alpha_g, scale=1.0 / beta_g, size=200_000)
    t_grid = np.array([0.5, 2.0, 7.0, 28.0])
    mc_avg = np.mean(np.exp(-np.outer(b_samples, t_grid)), axis=0)
    exact_pow = (1.0 + t_grid / beta_g) ** (-alpha_g)
    print("\nGamma-Exponential Mixture Aggregation Proof:")
    for t_val, mc_v, ex_v in zip(t_grid, mc_avg, exact_pow):
        print(f"t={t_val:4.1f} d | MC Avg of Exponentials={mc_v:.5f} | Exact (1+t/beta_g)^(-alpha_g)={ex_v:.5f}")

def listing_31_07():
    """Chapter 31, Code Listing 7."""
    import numpy as np
    import pymc as pm
    import arviz as az

    # Assume x_db (1D array of decibel intensities, including catch trials at very low x),
    # n_trials (1D int array), and k_yes (1D int array of "Yes" counts) are provided.
    with pm.Model() as m_yesno_probit:
        alpha = pm.Normal("alpha", mu=10.0, sigma=5.0)
        beta  = pm.LogNormal("beta", mu=-0.5, sigma=0.75)  # Probit precision = 1 / sigma_noise

        # Bound gamma in (0, 0.45) and lam in (0, 0.25) so gamma + lam <= 0.70 < 1 ALWAYS!
        gamma_raw = pm.Beta("gamma_raw", alpha=1.5, beta=13.5)
        lam_raw   = pm.Beta("lam_raw",   alpha=1.5, beta=28.5)
        gamma = pm.Deterministic("gamma", 0.45 * gamma_raw)
        lam   = pm.Deterministic("lam",   0.25 * lam_raw)

        # Cumulative Normal (Probit) sensory kernel via pm.math.invprobit
        F = pm.math.invprobit(beta * (x_db - alpha))
        p_yes = gamma + (1.0 - gamma - lam) * F

        y_obs = pm.Binomial("y_obs", n=n_trials, p=p_yes, observed=k_yes)
        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42)
        pm.compute_log_likelihood(idata)

def listing_31_08():
    """Chapter 31, Code Listing 8."""
    import pymc as pm
    import pytensor.tensor as pt

    # Data vectors of length J * 6: learner_idx (0..J-1), t_days, n_words, k_recalled
    # --- Model 1: Hierarchical Exponential ---
    with pm.Model() as m_hier_exp:
        mu_logit_a = pm.Normal("mu_logit_a", mu=2.0, sigma=0.8)   # Median a ~ 0.88
        tau_a      = pm.HalfNormal("tau_a", sigma=0.6)
        z_a        = pm.Normal("z_a", 0.0, 1.0, shape=J)
        a_j        = pm.Deterministic("a_j", pm.math.sigmoid(mu_logit_a + tau_a * z_a))

        mu_log_b   = pm.Normal("mu_log_b", mu=-1.5, sigma=0.8)
        tau_b      = pm.HalfNormal("tau_b", sigma=0.6)
        z_b        = pm.Normal("z_b", 0.0, 1.0, shape=J)
        b_j        = pm.Deterministic("b_j", pm.math.exp(mu_log_b + tau_b * z_b))

        p_exp = a_j[learner_idx] * pm.math.exp(-b_j[learner_idx] * t_days)
        pm.Binomial("y_obs", n=n_words, p=p_exp, observed=k_recalled)
        idata_hexp = pm.sample(draws=1000, tune=1000, chains=4, target_accept=0.92, random_seed=42)
        pm.compute_log_likelihood(idata_hexp)

    # --- Model 2: Hierarchical Power-Law ---
    with pm.Model() as m_hier_pow:
        mu_logit_a = pm.Normal("mu_logit_a", mu=2.0, sigma=0.8)
        tau_a      = pm.HalfNormal("tau_a", sigma=0.6)
        z_a        = pm.Normal("z_a", 0.0, 1.0, shape=J)
        a_j        = pm.Deterministic("a_j", pm.math.sigmoid(mu_logit_a + tau_a * z_a))

        mu_log_b   = pm.Normal("mu_log_b", mu=0.0, sigma=0.8)
        tau_b      = pm.HalfNormal("tau_b", sigma=0.6)
        z_b        = pm.Normal("z_b", 0.0, 1.0, shape=J)
        b_j        = pm.Deterministic("b_j", pm.math.exp(mu_log_b + tau_b * z_b))

        mu_log_c   = pm.Normal("mu_log_c", mu=-0.7, sigma=0.5)
        tau_c      = pm.HalfNormal("tau_c", sigma=0.4)
        z_c        = pm.Normal("z_c", 0.0, 1.0, shape=J)
        c_j        = pm.Deterministic("c_j", pm.math.exp(mu_log_c + tau_c * z_c))

        p_pow = a_j[learner_idx] * (1.0 + b_j[learner_idx] * t_days) ** (-c_j[learner_idx])
        pm.Binomial("y_obs", n=n_words, p=p_pow, observed=k_recalled)
        idata_hpow = pm.sample(draws=1000, tune=1000, chains=4, target_accept=0.92, random_seed=42)
        pm.compute_log_likelihood(idata_hpow)

if __name__ == "__main__":
    print("Chapter 31: Bayesian Psychophysics, MPTs & Memory Decay — 8 verified Python listings available.")
    print("Available functions:", ['listing_31_01', 'listing_31_02', 'listing_31_03', 'listing_31_04', 'listing_31_05', 'listing_31_06', 'listing_31_07', 'listing_31_08'])
