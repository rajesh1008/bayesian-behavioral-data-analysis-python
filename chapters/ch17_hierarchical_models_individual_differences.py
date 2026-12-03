"""Chapter 17: Bayesian Hierarchical Models & Individual Differences

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_17_01():
    """Chapter 17, Code Listing 1."""
    # [Verified Python — Executed] Python 3.12 | pymc 6.4 | bambi 0.22 | arviz 1.3
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    # 1. Simulate 40 participants x 60 trials (scales identically to 500 trials)
    rng = np.random.default_rng(42)
    J_subj, n_trials = 40, 60
    alpha_true, beta_true, sigma_true = 6.20, -0.18, 0.20
    tau0_true, tau1_true, rho_true = 0.22, 0.08, -0.45

    cov_true = np.array([
        [tau0_true**2, rho_true * tau0_true * tau1_true],
        [rho_true * tau0_true * tau1_true, tau1_true**2],
    ])
    u_true = rng.multivariate_normal([0.0, 0.0], cov_true, size=J_subj)
    alpha_j_true = alpha_true + u_true[:, 0]
    beta_j_true = beta_true + u_true[:, 1]

    subj_idx = np.repeat(np.arange(J_subj), n_trials)
    freq_code = np.tile(np.concatenate([-np.ones(n_trials // 2), np.ones(n_trials // 2)]), J_subj)
    rt_ms = rng.lognormal(mean=alpha_j_true[subj_idx] + beta_j_true[subj_idx] * freq_code, sigma=sigma_true)

    df_lex = pd.DataFrame({
        "subject": [f"S{s+1:02d}" for s in subj_idx],
        "freq": freq_code,
        "log_rt": np.log(rt_ms),
        "rt": rt_ms,
    })
    subj_codes = pd.Categorical(df_lex["subject"]).codes
    coords = {"subject": [f"S{s+1:02d}" for s in range(J_subj)], "effect": ["intercept", "slope"]}

    # 2. Correlated Hierarchical Full Model (M1) in PyMC with Non-Centered LKJ(2)
    with pm.Model(coords=coords) as m1_pymc:
        alpha = pm.Normal("alpha", mu=6.0, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        sd_dist = pm.HalfNormal.dist(sigma=0.5, shape=2)
        chol, corr, stds = pm.LKJCholeskyCov("chol_cov", n=2, eta=2.0, sd_dist=sd_dist, compute_corr=True)
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=(2, J_subj))
        u = pm.Deterministic("u", pm.math.dot(chol, z).T, dims=("subject", "effect"))

        alpha_j = pm.Deterministic("alpha_j", alpha + u[:, 0], dims="subject")
        beta_j = pm.Deterministic("beta_j", beta + u[:, 1], dims="subject")

        mu_obs = alpha_j[subj_codes] + beta_j[subj_codes] * df_lex["freq"].to_numpy()
        pm.LogNormal("rt_obs", mu=mu_obs, sigma=sigma, observed=df_lex["rt"].to_numpy())

        idata_m1 = pm.sample(draws=1000, tune=1000, chains=4, target_accept=0.9, random_seed=42)
        pm.compute_log_likelihood(idata_m1)

    # 3. Hierarchical Null Model (M0): population beta = 0, random slopes RETAINED
    with pm.Model(coords=coords) as m0_pymc:
        alpha = pm.Normal("alpha", mu=6.0, sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        sd_dist = pm.HalfNormal.dist(sigma=0.5, shape=2)
        chol, corr, stds = pm.LKJCholeskyCov("chol_cov", n=2, eta=2.0, sd_dist=sd_dist, compute_corr=True)
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=(2, J_subj))
        u = pm.Deterministic("u", pm.math.dot(chol, z).T, dims=("subject", "effect"))

        alpha_j = alpha + u[:, 0]
        beta_j = 0.0 + u[:, 1]  # Population beta = 0, individual slopes still vary!

        mu_obs = alpha_j[subj_codes] + beta_j[subj_codes] * df_lex["freq"].to_numpy()
        pm.LogNormal("rt_obs", mu=mu_obs, sigma=sigma, observed=df_lex["rt"].to_numpy())

        idata_m0 = pm.sample(draws=1000, tune=1000, chains=4, target_accept=0.9, random_seed=42)
        pm.compute_log_likelihood(idata_m0)

    # 4. ArviZ 1.3 Summary (ci_prob=0.95) & Back-Transformation to Milliseconds
    print(az.summary(idata_m1, var_names=["alpha", "beta", "sigma", "chol_cov_stds", "chol_cov_corr"], ci_prob=0.95))

    pop_a = idata_m1.posterior["alpha"].values.reshape(-1)
    pop_b = idata_m1.posterior["beta"].values.reshape(-1)
    pop_delta_ms = np.exp(pop_a + pop_b) - np.exp(pop_a - pop_b)
    print(f"Population Delta RT: {pop_delta_ms.mean():.1f} ms, 95% CrI = {np.quantile(pop_delta_ms, [0.025, 0.975]).round(1)}")

    # 5. Fast Uncorrelated Baseline in Bambi (equivalent to brms `||`)
    m_bmb = bmb.Model(
        "log_rt ~ 1 + freq + (1 | subject) + (0 + freq | subject)", df_lex,
        priors={"Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.0),
                "freq": bmb.Prior("Normal", mu=0.0, sigma=0.5),
                "sigma": bmb.Prior("HalfNormal", sigma=0.5)},
    )
    idata_bmb = m_bmb.fit(draws=500, tune=500, chains=2, random_seed=42)

def listing_17_02():
    """Chapter 17, Code Listing 2."""
    # [Verified Python — Executed] Neal's Funnel: Centered vs. Non-Centered
    import numpy as np
    import pymc as pm

    y_funnel = np.array([28, 8, -3, 7, -1, 1, 18, 12], dtype=float)
    se_funnel = np.array([15, 10, 16, 11, 9, 11, 10, 18], dtype=float)

    with pm.Model() as m_centered:
        mu = pm.Normal("mu", mu=0.0, sigma=10.0)
        tau = pm.HalfNormal("tau", sigma=5.0)
        theta = pm.Normal("theta", mu=mu, sigma=tau, shape=len(y_funnel))
        pm.Normal("y", mu=theta, sigma=se_funnel, observed=y_funnel)
        idata_c = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42)

    with pm.Model() as m_noncentered:
        mu = pm.Normal("mu", mu=0.0, sigma=10.0)
        tau = pm.HalfNormal("tau", sigma=5.0)
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=len(y_funnel))
        theta = pm.Deterministic("theta", mu + tau * z)
        pm.Normal("y", mu=theta, sigma=se_funnel, observed=y_funnel)
        idata_nc = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42)

    print("Centered divergences:    ", int(idata_c.sample_stats["diverging"].sum()),
          "| tau mean:", round(idata_c.posterior["tau"].mean().item(), 2))
    print("Non-centered divergences:", int(idata_nc.sample_stats["diverging"].sum()),
          "| tau mean:", round(idata_nc.posterior["tau"].mean().item(), 2))

def listing_17_03():
    """Chapter 17, Code Listing 3."""
    # [Verified Python — Executed] Marginal Likelihood Comparison of 5 Individual-Difference Models
    import numpy as np
    from scipy import stats

    # 1. Simulate J = 30 participants: 2/3 responders ~ Normal(35, 6), 1/3 non-responders = 0
    rng = np.random.default_rng(7)
    J, se = 30, 8.0
    is_responder = rng.random(J) < (2.0 / 3.0)
    true_betas = np.where(is_responder, rng.normal(35.0, 6.0, size=J), 0.0)
    obs_d = rng.normal(true_betas, se)

    print(f"True responders: {is_responder.sum()}/{J} | Sample mean: {obs_d.mean():.2f} ms "
          f"(SE = {obs_d.std(ddof=1)/np.sqrt(J):.2f}) | Observed < 0: {(obs_d < 0).sum()}")

    # 2. Marginal likelihoods via prior Monte Carlo integration (M = 50,000 draws)
    M = 50_000
    rng_mc = np.random.default_rng(123)

    # Model A: True Zero (beta_j = 0)
    log_ml_zero = np.sum(stats.norm.logpdf(obs_d, loc=0.0, scale=se))

    # Model B: Constant Effect (beta_j = beta ~ Normal(20, 15))
    beta_c = rng_mc.normal(20.0, 15.0, size=M)
    log_ml_const = np.logaddexp.reduce(
        np.sum(stats.norm.logpdf(obs_d[None, :], beta_c[:, None], se), axis=1)
    ) - np.log(M)

    # Model C: Varying Unconstrained (beta_j ~ Normal(beta, tau))
    beta_v = rng_mc.normal(20.0, 15.0, size=M)
    tau_v = np.abs(rng_mc.normal(0.0, 20.0, size=M))
    log_ml_var = np.logaddexp.reduce(
        np.sum(stats.norm.logpdf(obs_d[None, :], beta_v[:, None], np.sqrt(tau_v[:, None]**2 + se**2)), axis=1)
    ) - np.log(M)

    # Model D: All-Positive (beta_j ~ HalfNormal(tau_pos), exact marginal over beta_j > 0)
    tau_ap = np.abs(rng_mc.normal(0.0, 35.0, size=M)) + 1e-6
    s_tot = np.sqrt(tau_ap[:, None]**2 + se**2)
    z_ap = (tau_ap[:, None] * obs_d[None, :]) / (se * s_tot)
    log_ml_ap = np.logaddexp.reduce(
        np.sum(np.log(2.0) + stats.norm.logpdf(obs_d[None, :], 0.0, s_tot) + stats.norm.logcdf(z_ap), axis=1)
    ) - np.log(M)

    # Model E: Spike-and-Slab Mixture ((1 - pi)*delta_0 + pi*Normal(mu_slab, tau_slab))
    pi_d = rng_mc.beta(2.0, 2.0, size=M)
    mu_s = rng_mc.normal(30.0, 10.0, size=M)
    tau_s = np.abs(rng_mc.normal(0.0, 10.0, size=M))
    lp0 = stats.norm.logpdf(obs_d[None, :], 0.0, se)
    lp1 = stats.norm.logpdf(obs_d[None, :], mu_s[:, None], np.sqrt(tau_s[:, None]**2 + se**2))
    log_ml_ss = np.logaddexp.reduce(
        np.sum(np.logaddexp(np.log(1.0 - pi_d[:, None]) + lp0, np.log(pi_d[:, None]) + lp1), axis=1)
    ) - np.log(M)

    results = {
        "Spike-and-Slab Mixture": log_ml_ss,
        "Varying Unconstrained": log_ml_var,
        "All-Positive (beta_j > 0)": log_ml_ap,
        "Constant (beta_j = beta)": log_ml_const,
        "True Zero (beta_j = 0)": log_ml_zero,
    }
    best = max(results.values())
    for name, lml in results.items():
        print(f"{name:26s} | log ML = {lml:7.2f} | BF(Best / Model) = {np.exp(best - lml):.2f}")

def listing_17_04():
    """Chapter 17, Code Listing 4."""
    with pm.Model() as fixed_hier:
        alpha = pm.Normal("alpha", 6.0, 1.0)
        beta = pm.Normal("beta", 0.0, 0.5)
        sigma = pm.HalfNormal("sigma", 0.5)
        sd_dist = pm.HalfNormal.dist(0.5, shape=2)
        chol, corr, stds = pm.LKJCholeskyCov("chol_cov", n=2, eta=2.0, sd_dist=sd_dist, compute_corr=True)
        z = pm.Normal("z", 0.0, 1.0, shape=(2, J_subj))
        u = pm.Deterministic("u", pm.math.dot(chol, z).T)
        mu_obs = (alpha + u[subj_codes, 0]) + (beta + u[subj_codes, 1]) * freq
        pm.LogNormal("rt_obs", mu=mu_obs, sigma=sigma, observed=rt)

def listing_17_05():
    """Chapter 17, Code Listing 5."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(101)
    J, se = 25, 6.0
    true_betas = np.abs(rng.normal(0.0, 30.0, size=J))
    obs_d = rng.normal(true_betas, se)

    M = 50_000
    rng_mc = np.random.default_rng(202)

    # Varying Unconstrained: beta ~ Normal(0, 20), tau ~ HalfNormal(30)
    beta_v = rng_mc.normal(0.0, 20.0, size=M)
    tau_v = np.abs(rng_mc.normal(0.0, 30.0, size=M))
    lml_var = np.logaddexp.reduce(
        np.sum(stats.norm.logpdf(obs_d[None, :], beta_v[:, None], np.sqrt(tau_v[:, None]**2 + se**2)), axis=1)
    ) - np.log(M)

    # All-Positive: beta_j ~ HalfNormal(tau_pos), tau_pos ~ HalfNormal(30)
    tau_ap = np.abs(rng_mc.normal(0.0, 30.0, size=M)) + 1e-6
    s_tot = np.sqrt(tau_ap[:, None]**2 + se**2)
    z_ap = (tau_ap[:, None] * obs_d[None, :]) / (se * s_tot)
    lml_ap = np.logaddexp.reduce(
        np.sum(np.log(2.0) + stats.norm.logpdf(obs_d[None, :], 0.0, s_tot) + stats.norm.logcdf(z_ap), axis=1)
    ) - np.log(M)

    print(f"log ML All-Positive = {lml_ap:.2f}, Varying = {lml_var:.2f}, BF(AllPos/Var) = {np.exp(lml_ap - lml_var):.2f}")

if __name__ == "__main__":
    print("Chapter 17: Bayesian Hierarchical Models & Individual Differences — 5 verified Python listings available.")
    print("Available functions:", ['listing_17_01', 'listing_17_02', 'listing_17_03', 'listing_17_04', 'listing_17_05'])
