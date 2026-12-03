"""Chapter 22: Robust Student-t, Shifted LogNormal & Mixture Models

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_22_01():
    """Chapter 22, Code Listing 1."""
    import numpy as np

    rng = np.random.default_rng(42)

    n_sim = 500
    n_per_cond = 150
    psi_true = 180.0
    mu_cong, sigma_cong = np.log(220.0), 0.35
    mu_incong, sigma_incong = np.log(280.0), 0.42

    # Exact analytical population means of Shifted LogNormal: psi + exp(mu + 0.5 * sigma^2)
    true_mean_cong = psi_true + np.exp(mu_cong + 0.5 * sigma_cong**2)
    true_mean_incong = psi_true + np.exp(mu_incong + 0.5 * sigma_incong**2)
    true_diff = true_mean_incong - true_mean_cong

    raw_diffs, trimmed_diffs = [], []
    raw_ses, trimmed_ses = [], []
    prop_removed_cong, prop_removed_incong = [], []

    for _ in range(n_sim):
        rt_c = psi_true + rng.lognormal(mu_cong, sigma_cong, size=n_per_cond)
        rt_i = psi_true + rng.lognormal(mu_incong, sigma_incong, size=n_per_cond)

        raw_diffs.append(rt_i.mean() - rt_c.mean())
        raw_ses.append(np.sqrt(rt_i.var(ddof=1) / n_per_cond + rt_c.var(ddof=1) / n_per_cond))

        # Classic lab rule: remove trials outside Grand Mean +/- 2.5 SD
        all_rt = np.concatenate([rt_c, rt_i])
        cutoff_hi = all_rt.mean() + 2.5 * all_rt.std(ddof=1)
        cutoff_lo = all_rt.mean() - 2.5 * all_rt.std(ddof=1)

        keep_c = (rt_c >= cutoff_lo) & (rt_c <= cutoff_hi)
        keep_i = (rt_i >= cutoff_lo) & (rt_i <= cutoff_hi)
        prop_removed_cong.append(1.0 - keep_c.mean())
        prop_removed_incong.append(1.0 - keep_i.mean())

        tc, ti = rt_c[keep_c], rt_i[keep_i]
        trimmed_diffs.append(ti.mean() - tc.mean())
        trimmed_ses.append(np.sqrt(ti.var(ddof=1) / len(ti) + tc.var(ddof=1) / len(tc)))

    print(f"True Stroop effect (ms):         {true_diff:.2f}")
    print(f"Untrimmed mean estimate (ms):    {np.mean(raw_diffs):.2f} (avg SE: {np.mean(raw_ses):.2f})")
    print(f"2.5-SD trimmed estimate (ms):    {np.mean(trimmed_diffs):.2f} (avg SE: {np.mean(trimmed_ses):.2f})")
    print(f"Bias from 2.5-SD trimming (ms):  {np.mean(trimmed_diffs) - true_diff:.2f}")
    print(f"Trials deleted — Congruent:      {np.mean(prop_removed_cong) * 100:.2f}%")
    print(f"Trials deleted — Incongruent:    {np.mean(prop_removed_incong) * 100:.2f}%")

def listing_22_02():
    """Chapter 22, Code Listing 2."""
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate eye-tracking fixation durations with ~6% distraction lapses
    n_trials = 240
    word_freq_z = rng.normal(0.0, 1.0, size=n_trials)
    fix_clean = rng.normal(260.0 - 18.0 * word_freq_z, 32.0)
    is_lapse = rng.binomial(1, 0.06, size=n_trials).astype(bool)
    fix_obs = fix_clean.copy()
    fix_obs[is_lapse] += rng.uniform(350.0, 950.0, size=is_lapse.sum())

    df_eye = pd.DataFrame({
        "word_freq_z": word_freq_z,
        "fix_ms": fix_obs,
        "is_lapse": is_lapse,
    })
    print(f"Simulated {n_trials} trials ({is_lapse.sum()} lapses = {is_lapse.mean() * 100:.1f}%)")

    # 2. Fragile Gaussian regression (PyMC 6.4)
    with pm.Model() as m_gauss:
        alpha = pm.Normal("alpha", mu=250.0, sigma=60.0)
        beta = pm.Normal("beta", mu=0.0, sigma=30.0)
        sigma = pm.HalfNormal("sigma", sigma=50.0)
        mu = alpha + beta * word_freq_z
        pm.Normal("y", mu=mu, sigma=sigma, observed=fix_obs)
        idata_gauss = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )

    # 3. Robust Student-t regression with Juarez-Steel Gamma(2, 0.1) prior on nu
    with pm.Model() as m_student:
        alpha = pm.Normal("alpha", mu=250.0, sigma=60.0)
        beta = pm.Normal("beta", mu=0.0, sigma=30.0)
        sigma = pm.HalfNormal("sigma", sigma=50.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.1)
        mu = alpha + beta * word_freq_z
        pm.StudentT("y", nu=nu, mu=mu, sigma=sigma, observed=fix_obs)
        idata_student = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )

    print("\nGaussian Summary:")
    print(az.summary(idata_gauss, var_names=["alpha", "beta", "sigma"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])
    print("\nStudent-t Summary:")
    print(az.summary(idata_student, var_names=["alpha", "beta", "sigma", "nu"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

    loo_g = az.loo(idata_gauss)
    loo_t = az.loo(idata_student)
    print(f"\nLOO ELPD — Gaussian:  {loo_g.elpd:.1f} (SE={loo_g.se:.1f})")
    print(f"LOO ELPD — Student-t: {loo_t.elpd:.1f} (SE={loo_t.se:.1f})")

    # 4. Equivalent 5-line Bambi 0.22 formula specification (family="t")
    bmb_t = bmb.Model(
        "fix_ms ~ word_freq_z",
        data=df_eye,
        family="t",
        priors={
            "Intercept": bmb.Prior("Normal", mu=250.0, sigma=60.0),
            "word_freq_z": bmb.Prior("Normal", mu=0.0, sigma=30.0),
            "sigma": bmb.Prior("HalfNormal", sigma=50.0),
            "nu": bmb.Prior("Gamma", alpha=2.0, beta=0.1),
        },
    )
    idata_bmb = bmb_t.fit(draws=500, tune=500, chains=2, cores=1, random_seed=42, progressbar=False)
    print("\nBambi Student-t Summary:")
    print(az.summary(idata_bmb, var_names=["Intercept", "word_freq_z", "sigma", "nu"], ci_prob=0.95)[
        ["mean", "sd", "r_hat"]
    ])

def listing_22_03():
    """Chapter 22, Code Listing 3."""
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate Lexical Decision RTs (0 = High Freq, 1 = Low Freq)
    n_ldt = 300
    low_freq = np.concatenate([np.zeros(n_ldt // 2), np.ones(n_ldt // 2)])
    psi_true = 185.0
    alpha_true, beta_true, sigma_true = np.log(210.0), 0.35, 0.28
    rt_ldt = psi_true + rng.lognormal(alpha_true + beta_true * low_freq, sigma_true)
    y_min = float(rt_ldt.min())

    print(
        f"LDT data: n={n_ldt}, min RT={y_min:.1f} ms, "
        f"5%={np.quantile(rt_ldt, 0.05):.1f}, "
        f"50%={np.quantile(rt_ldt, 0.50):.1f}, "
        f"95%={np.quantile(rt_ldt, 0.95):.1f}"
    )

    # 2. Standard unshifted LogNormal model
    with pm.Model() as m_ln:
        alpha = pm.Normal("alpha", mu=6.0, sigma=0.5)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        pm.LogNormal("rt", mu=alpha + beta * low_freq, sigma=sigma, observed=rt_ldt)
        idata_ln = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )
        ppc_ln = pm.sample_posterior_predictive(idata_ln, random_seed=42, progressbar=False)

    # 3. Shifted LogNormal via pm.CustomDist (exact logp + random for PPCs)
    def shifted_lognormal_logp(value, mu, sigma, psi):
        shifted = value - psi
        return pt.switch(
            pt.gt(shifted, 0.0),
            -pt.log(shifted * sigma * np.sqrt(2.0 * np.pi))
            - 0.5 * ((pt.log(shifted) - mu) / sigma) ** 2,
            -np.inf,
        )

    def shifted_lognormal_random(mu, sigma, psi, rng=None, size=None):
        return psi + rng.lognormal(mean=mu, sigma=sigma, size=size)

    with pm.Model() as m_sln:
        alpha = pm.Normal("alpha", mu=5.5, sigma=0.5)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        psi_frac = pm.Beta("psi_frac", alpha=4.0, beta=2.0)
        psi = pm.Deterministic("psi", psi_frac * y_min)
        mu = alpha + beta * low_freq
        pm.CustomDist(
            "rt", mu, sigma, psi,
            logp=shifted_lognormal_logp,
            random=shifted_lognormal_random,
            observed=rt_ldt,
        )
        idata_sln = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )
        ppc_sln = pm.sample_posterior_predictive(idata_sln, random_seed=42, progressbar=False)

    print("\nStandard LogNormal Summary:")
    print(az.summary(idata_ln, var_names=["alpha", "beta", "sigma"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])
    print("\nShifted LogNormal Summary:")
    print(az.summary(idata_sln, var_names=["alpha", "beta", "sigma", "psi"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

    loo_ln = az.loo(idata_ln)
    loo_sln = az.loo(idata_sln)
    print(f"\nLOO ELPD — LogNormal: {loo_ln.elpd:.1f} (SE={loo_ln.se:.1f}) | "
          f"Shifted LogNormal: {loo_sln.elpd:.1f} (SE={loo_sln.se:.1f})")

    for name, ppc in [("LogNormal", ppc_ln), ("Shifted LogNormal", ppc_sln)]:
        draws = ppc.posterior_predictive["rt"].values.reshape(-1, n_ldt)
        q05 = np.quantile(draws, 0.05, axis=1).mean()
        q50 = np.quantile(draws, 0.50, axis=1).mean()
        q95 = np.quantile(draws, 0.95, axis=1).mean()
        print(f"  PPC {name:18s}: Q05={q05:.1f}, Q50={q50:.1f}, Q95={q95:.1f}")

def listing_22_04():
    """Chapter 22, Code Listing 4."""
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate pure Shifted Wald decision RTs (seconds): ONLY drift rate v changes!
    n_dec = 300
    cond_hard = np.concatenate([np.zeros(n_dec // 2), np.ones(n_dec // 2)])
    a_true = 1.6
    psi_true = 0.18
    v_true = np.where(cond_hard == 0, 3.6, 2.2)

    rt_sec = psi_true + rng.wald(mean=a_true / v_true, scale=a_true**2)
    y_min_sec = float(rt_sec.min())
    print(
        f"Decision RT (sec): min={y_min_sec:.3f}, Q05={np.quantile(rt_sec, 0.05):.3f}, "
        f"Q50={np.quantile(rt_sec, 0.50):.3f}, Q95={np.quantile(rt_sec, 0.95):.3f}"
    )

    # 2. Descriptive Ex-Gaussian model (remember: PyMC uses `nu` for exponential mean tau!)
    with pm.Model() as m_exg:
        mu0 = pm.Normal("mu0", mu=0.45, sigma=0.2)
        beta_mu = pm.Normal("beta_mu", mu=0.0, sigma=0.2)
        sigma = pm.HalfNormal("sigma", sigma=0.15)
        tau0 = pm.Exponential("tau0", lam=4.0)
        tau1 = pm.Exponential("tau1", lam=4.0)
        mu_vec = mu0 + beta_mu * cond_hard
        tau_vec = pt.where(pt.eq(cond_hard, 0), tau0, tau1)
        pm.ExGaussian("rt", mu=mu_vec, sigma=sigma, nu=tau_vec, observed=rt_sec)
        idata_exg = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )

    # 3. Mechanistic Shifted Wald model directly recovering (a, v_easy, v_hard, psi)
    with pm.Model() as m_wald:
        a = pm.HalfNormal("a", sigma=2.0)
        v_easy = pm.HalfNormal("v_easy", sigma=4.0)
        v_hard = pm.HalfNormal("v_hard", sigma=4.0)
        psi_frac = pm.Beta("psi_frac", alpha=3.0, beta=2.0)
        psi = pm.Deterministic("psi", psi_frac * y_min_sec)
        v_vec = pt.where(pt.eq(cond_hard, 0), v_easy, v_hard)
        pm.Wald("rt", mu=a / v_vec, lam=a**2, alpha=psi, observed=rt_sec)
        idata_wald = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )

    print("\nEx-Gaussian Summary:")
    print(az.summary(idata_exg, var_names=["mu0", "beta_mu", "sigma", "tau0", "tau1"], ci_prob=0.95)[
        ["mean", "sd", "r_hat"]
    ])
    print("\nShifted Wald Summary (true: a=1.6, v_easy=3.6, v_hard=2.2, psi=0.18):")
    print(az.summary(idata_wald, var_names=["a", "v_easy", "v_hard", "psi"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])
    print(f"LOO ELPD — Ex-Gaussian: {az.loo(idata_exg).elpd:.1f} | "
          f"Shifted Wald: {az.loo(idata_wald).elpd:.1f}")

def listing_22_05():
    """Chapter 22, Code Listing 5."""
    import numpy as np
    import scipy.stats as stats
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 300 trials: 86% attentive LogNormal + 14% Uniform fast-guess/lapse contaminants
    n_mix = 300
    z_true = rng.binomial(1, 0.14, size=n_mix)  # 0 = attentive, 1 = contaminant
    rt_mix = np.where(
        z_true == 0,
        rng.lognormal(np.log(410.0), 0.22, size=n_mix),
        rng.uniform(120.0, 1400.0, size=n_mix),
    )
    L_bound, U_bound = 100.0, 1500.0
    print(
        f"Simulated mixture: {z_true.sum()} contaminants ({z_true.mean() * 100:.1f}%), "
        f"min={rt_mix.min():.1f}, max={rt_mix.max():.1f}"
    )

    # 2. Marginalized two-component mixture in PyMC 6.4
    with pm.Model() as m_mix:
        # Weakly informative anchor prior: contaminants are a minority (prior mean = 2/14 = 14.3%)
        pi_contam = pm.Beta("pi_contam", alpha=2.0, beta=12.0)
        w = pt.stack([1.0 - pi_contam, pi_contam])

        mu_att = pm.Normal("mu_att", mu=6.0, sigma=0.4)
        sigma_att = pm.HalfNormal("sigma_att", sigma=0.4)

        comp_att = pm.LogNormal.dist(mu=mu_att, sigma=sigma_att)
        comp_con = pm.Uniform.dist(lower=L_bound, upper=U_bound)

        pm.Mixture("rt", w=w, comp_dists=[comp_att, comp_con], observed=rt_mix)
        idata_mix = pm.sample(
            draws=1000, tune=1000, chains=2, cores=1, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )

    print("\nContaminant Mixture Summary (true: pi_contam=0.14, mu_att=6.016, sigma_att=0.22):")
    print(az.summary(idata_mix, var_names=["pi_contam", "mu_att", "sigma_att"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

    # 3. Extract trial-level posterior contaminant probability via stable logaddexp
    post = idata_mix.posterior
    pi_s = post["pi_contam"].values.reshape(-1, 1)
    mu_s = post["mu_att"].values.reshape(-1, 1)
    sig_s = post["sigma_att"].values.reshape(-1, 1)

    y_row = rt_mix[None, :]
    lp_att = np.log(1.0 - pi_s) + stats.lognorm.logpdf(y_row, s=sig_s, scale=np.exp(mu_s))
    lp_con = np.log(pi_s) - np.log(U_bound - L_bound)
    log_denom = np.logaddexp(lp_att, lp_con)

    p_contam_trial = np.exp(lp_con - log_denom).mean(axis=0)
    classified = p_contam_trial > 0.5
    print(
        f"Trial-level detection: sensitivity={classified[z_true == 1].mean():.2f}, "
        f"specificity={(~classified[z_true == 0]).mean():.2f}"
    )

def listing_22_06():
    """Chapter 22, Code Listing 6."""
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 240 dual-strategy mental arithmetic log-RTs
    n_strat = 240
    z_s = rng.binomial(1, 0.45, size=n_strat)  # 0 = fast retrieval (~55%), 1 = slow counting (~45%)
    log_rt_strat = np.where(
        z_s == 0,
        rng.normal(5.85, 0.16, size=n_strat),  # median ~347 ms
        rng.normal(6.55, 0.20, size=n_strat),  # median ~699 ms
    )

    # 2. Unconstrained mixture: exchangeable priors -> severe label switching across 4 chains!
    with pm.Model() as m_unconstrained:
        w = pm.Dirichlet("w", a=np.array([2.0, 2.0]))
        mu = pm.Normal("mu", mu=6.2, sigma=0.6, shape=2)
        sigma = pm.HalfNormal("sigma", sigma=0.3, shape=2)
        pm.NormalMixture("y", w=w, mu=mu, sigma=sigma, observed=log_rt_strat)
        idata_uncon = pm.sample(
            draws=800, tune=800, chains=4, cores=1, random_seed=42,
            init="jitter+adapt_diag", progressbar=False,
        )

    # 3. Ordered mixture: transform=ordered enforces mu[0] < mu[1] -> instant identification!
    with pm.Model() as m_ordered:
        w = pm.Dirichlet("w", a=np.array([2.0, 2.0]))
        mu = pm.Normal(
            "mu",
            mu=np.array([5.8, 6.6]),
            sigma=0.5,
            shape=2,
            transform=pm.distributions.transforms.ordered,
        )
        sigma = pm.HalfNormal("sigma", sigma=0.3, shape=2)
        pm.NormalMixture("y", w=w, mu=mu, sigma=sigma, observed=log_rt_strat)
        idata_ord = pm.sample(
            draws=800, tune=800, chains=4, cores=1, random_seed=42,
            progressbar=False,
        )

    print("\nUnconstrained Mixture Summary (Label Switching Catastrophe):")
    print(az.summary(idata_uncon, var_names=["w", "mu", "sigma"], ci_prob=0.95)[
        ["mean", "sd", "r_hat", "ess_bulk"]
    ])

    print("\nOrdered Mixture Summary (Cleanly Identified):")
    print(az.summary(idata_ord, var_names=["w", "mu", "sigma"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat", "ess_bulk"]
    ])

def listing_22_07():
    """Chapter 22, Code Listing 7."""
    # Snippet A (Shifted LogNormal)
    with pm.Model():
        psi = pm.Normal("psi", mu=180.0, sigma=30.0)
        mu = pm.Normal("mu", mu=5.5, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.3)
        pm.LogNormal("rt", mu=mu, sigma=sigma, observed=rt_obs - psi)

    # Snippet B (Ex-Gaussian)
    with pm.Model():
        mu = pm.Normal("mu", mu=400.0, sigma=50.0)
        sigma = pm.HalfNormal("sigma", sigma=40.0)
        tau = pm.Exponential("tau", lam=1 / 100.0)
        pm.ExGaussian("rt", mu=mu, sigma=sigma, tau=tau, observed=rt_obs)

    # Snippet C (Two-Component Gaussian Mixture)
    with pm.Model():
        w = pm.Dirichlet("w", a=np.array([2.0, 2.0]))
        mu = pm.Normal("mu", mu=0.0, sigma=1.0, shape=2)
        sigma = pm.HalfNormal("sigma", sigma=1.0, shape=2)
        pm.NormalMixture("y", w=w, mu=mu, sigma=sigma, observed=y_obs)

def listing_22_08():
    """Chapter 22, Code Listing 8."""
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate hierarchical RT data (J=15 subjects, 20 trials each, 5% lapses)
    J, n_per_subj = 15, 20
    n = J * n_per_subj
    subj_idx = np.repeat(np.arange(J), n_per_subj)
    cond = np.tile(np.array([0, 1]), n // 2)

    u0_true = rng.normal(0.0, 45.0, size=J)
    rt_clean = rng.normal(420.0 + u0_true[subj_idx] + 55.0 * cond, 35.0)
    lapse = rng.binomial(1, 0.05, size=n).astype(bool)
    rt_obs = rt_clean + lapse * rng.uniform(400.0, 1100.0, size=n)

    # 2. Non-centered hierarchical Student-t model in PyMC 6.4
    coords = {"subject": np.arange(J), "obs_id": np.arange(n)}
    with pm.Model(coords=coords) as m_hier_t:
        alpha = pm.Normal("alpha", mu=420.0, sigma=80.0)
        beta = pm.Normal("beta", mu=0.0, sigma=60.0)
        tau0 = pm.HalfNormal("tau0", sigma=60.0)
        z0 = pm.Normal("z0", mu=0.0, sigma=1.0, dims="subject")
        u0 = pm.Deterministic("u0", tau0 * z0, dims="subject")

        sigma = pm.HalfNormal("sigma", sigma=50.0)
        nu = pm.Gamma("nu", alpha=2.0, beta=0.1)

        mu = alpha + u0[subj_idx] + beta * cond
        pm.StudentT("rt", nu=nu, mu=mu, sigma=sigma, observed=rt_obs, dims="obs_id")

        idata = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.9,
            random_seed=42, idata_kwargs={"log_likelihood": True},
        )
        ppc = pm.sample_posterior_predictive(idata, random_seed=42)

    print(az.summary(idata, var_names=["alpha", "beta", "tau0", "sigma", "nu"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

    # 3. Tail-Quantile PPC Audit (5%, 50%, 95%)
    rep = ppc.posterior_predictive["rt"].values.reshape(-1, n)
    for q in [0.05, 0.50, 0.95]:
        obs_q = np.quantile(rt_obs, q)
        rep_q = np.quantile(rep, q, axis=1)
        lo, hi = np.quantile(rep_q, [0.025, 0.975])
        print(f"Q{int(q*100):02d}: obs={obs_q:6.1f} ms | PPC mean={rep_q.mean():6.1f} ms (95% CrI [{lo:6.1f}, {hi:6.1f}])")

if __name__ == "__main__":
    print("Chapter 22: Robust Student-t, Shifted LogNormal & Mixture Models — 8 verified Python listings available.")
    print("Available functions:", ['listing_22_01', 'listing_22_02', 'listing_22_03', 'listing_22_04', 'listing_22_05', 'listing_22_06', 'listing_22_07', 'listing_22_08'])
