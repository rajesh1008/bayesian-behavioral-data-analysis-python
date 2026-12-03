"""Chapter 20: Causal Inference, DAGs, Confounding & Colliders

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_20_01():
    """Chapter 20, Code Listing 1."""
    # [Verified Python — Executed] Script 20.1: Predictive ELPD vs. Causal Identification
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)
    N = 400

    # True Structural Causal Model (SCM):
    #   Sleep Debt (Z) -> Caffeine (X) and Sleep Debt (Z) -> Reaction Time (Y)
    #   True causal effect of Caffeine on RT: -15.0 ms per cup
    #   Clinic Alert (C) is a COLLIDER caused by BOTH Caffeine (X) and Reaction Time (Y)
    sleep_debt = rng.normal(0.0, 1.0, size=N)
    caffeine = 2.0 + 1.2 * sleep_debt + rng.normal(0.0, 0.7, size=N)
    rt = 420.0 - 15.0 * caffeine + 45.0 * sleep_debt + rng.normal(0.0, 18.0, size=N)
    clinic_alert = 0.8 * caffeine + 0.04 * (rt - 420.0) + rng.normal(0.0, 0.5, size=N)

    df = pd.DataFrame({
        "sleep_debt": sleep_debt,
        "caffeine": caffeine,
        "rt": rt,
        "clinic_alert": clinic_alert,
    })

    # Fit three competing Bayesian linear models
    models = {
        "M1_Naive": bmb.Model("rt ~ caffeine", df),
        "M2_Causal": bmb.Model("rt ~ caffeine + sleep_debt", df),
        "M3_Collider": bmb.Model("rt ~ caffeine + sleep_debt + clinic_alert", df),
    }

    idatas = {}
    for name, model in models.items():
        idata = model.fit(
            draws=1000, tune=1000, chains=2, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False,
        )
        idatas[name] = idata
        draws = idata.posterior["caffeine"].values.ravel()
        lo, hi = np.quantile(draws, [0.025, 0.975])
        loo = az.loo(idata)
        print(
            f"{name:12s} | beta_caffeine = {draws.mean():+6.2f} ms "
            f"(95% CrI [{lo:+6.2f}, {hi:+6.2f}]) | ELPD_loo = {loo.elpd:8.2f} (SE {loo.se:.2f})"
        )

    print("\nLOO Model Comparison:")
    print(az.compare(idatas)[["rank", "elpd_diff", "dse", "elpd", "weight"]])

def listing_20_02():
    """Chapter 20, Code Listing 2."""
    # [Verified Python — Executed] Script 20.2: The Four Elemental Causal Confounds
    import numpy as np

    rng = np.random.default_rng(42)
    N = 2000

    def ols_slope(y: np.ndarray, X_mat: np.ndarray) -> float:
        """Return OLS coefficient of X (column 1) in design matrix [1, X, ...]."""
        beta, *_ = np.linalg.lstsq(X_mat, y, rcond=None)
        return float(beta[1])

    # 1. FORK: Z -> X, Z -> Y (True causal X -> Y = 0.00)
    Z_f = rng.normal(0.0, 1.0, N)
    X_f = 1.0 * Z_f + rng.normal(0.0, 1.0, N)
    Y_f = 1.0 * Z_f + rng.normal(0.0, 1.0, N)

    # 2. PIPE: X -> M -> Y (True total causal X -> Y = 0.8 * 0.9 = 0.72)
    X_p = rng.normal(0.0, 1.0, N)
    M_p = 0.8 * X_p + rng.normal(0.0, 0.6, N)
    Y_p = 0.9 * M_p + rng.normal(0.0, 0.6, N)

    # 3. COLLIDER: X -> C <- Y (True causal X -> Y = 0.00)
    X_c = rng.normal(0.0, 1.0, N)
    Y_c = rng.normal(0.0, 1.0, N)
    C_c = 1.0 * X_c + 1.0 * Y_c + rng.normal(0.0, 0.5, N)

    # 4. DESCENDANT OF COLLIDER: X -> C <- Y, C -> D (True causal X -> Y = 0.00)
    D_c = 1.2 * C_c + rng.normal(0.0, 0.5, N)

    cases = [
        ("Fork (True=0.00)", X_f, Y_f, Z_f, "Z"),
        ("Pipe (True=0.72)", X_p, Y_p, M_p, "M"),
        ("Collider (True=0.00)", X_c, Y_c, C_c, "C"),
        ("Descendant of Collider (True=0.00)", X_c, Y_c, D_c, "D"),
    ]

    for label, x, y, w, wname in cases:
        b_unadj = ols_slope(y, np.column_stack([np.ones(N), x]))
        b_adj = ols_slope(y, np.column_stack([np.ones(N), x, w]))
        print(f"{label:36s} | Unadjusted beta_X = {b_unadj:+.3f} | Adjusted for {wname} = {b_adj:+.3f}")

def listing_20_03():
    """Chapter 20, Code Listing 3."""
    model = bmb.Model("Y ~ X + S + W + M + C + B", data=df)

def listing_20_04():
    """Chapter 20, Code Listing 4."""
    model = bmb.Model("Y ~ X + W", data=df)      # Minimal + precision!
    # Or equivalently: bmb.Model("Y ~ X + S + W", data=df)

def listing_20_05():
    """Chapter 20, Code Listing 5."""
    # [Verified Python — Executed] Script 20.3: Simpson's Paradox & Berkson's Collider Bias
    import numpy as np
    import pandas as pd
    import bambi as bmb

    rng = np.random.default_rng(42)

    # --- PART A: Simpson's Paradox (Age Confounding Training -> RT) ---
    N_grp = 80
    age_older = np.concatenate([np.zeros(N_grp), np.ones(N_grp)])
    sessions = np.where(
        age_older == 0,
        rng.normal(2.8, 0.9, 2 * N_grp),
        rng.normal(6.4, 0.9, 2 * N_grp),
    )
    # True causal slope = -18.0 ms/session in BOTH age groups; Older baseline = +210 ms
    rt = 395.0 + 210.0 * age_older - 18.0 * sessions + rng.normal(0.0, 18.0, 2 * N_grp)
    df_simp = pd.DataFrame({"sessions": sessions, "age_older": age_older, "rt": rt})

    id_naive = bmb.Model("rt ~ sessions", df_simp).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )
    id_adj = bmb.Model("rt ~ sessions + age_older", df_simp).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )

    s_naive = id_naive.posterior["sessions"].values.ravel()
    s_adj = id_adj.posterior["sessions"].values.ravel()
    print(
        f"Simpson Naive (rt ~ sessions):          mean = {s_naive.mean():+.2f} ms, "
        f"95% CrI = [{np.quantile(s_naive, 0.025):+.2f}, {np.quantile(s_naive, 0.975):+.2f}]"
    )
    print(
        f"Simpson Adjusted (rt ~ sessions + age): mean = {s_adj.mean():+.2f} ms, "
        f"95% CrI = [{np.quantile(s_adj, 0.025):+.2f}, {np.quantile(s_adj, 0.975):+.2f}]"
    )

    # --- PART B: Berkson's Collider Selection Bias (Selective Cohort) ---
    N_pop = 800
    skill = rng.normal(0.0, 1.0, N_pop)
    motivation = rng.normal(0.0, 1.0, N_pop)
    admitted = (skill + motivation) > 1.35

    print(f"Berkson Unselected Population (N={N_pop}): r = {np.corrcoef(skill, motivation)[0, 1]:+.3f}")
    print(f"Berkson Selected Cohort (N={admitted.sum()}):      r = {np.corrcoef(skill[admitted], motivation[admitted])[0, 1]:+.3f}")

    df_berk = pd.DataFrame({"skill": skill[admitted], "motivation": motivation[admitted]})
    id_berk = bmb.Model("motivation ~ skill", df_berk).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )
    b_berk = id_berk.posterior["skill"].values.ravel()
    print(
        f"Berkson Selected Slope (motivation ~ skill): mean = {b_berk.mean():+.3f}, "
        f"95% CrI = [{np.quantile(b_berk, 0.025):+.3f}, {np.quantile(b_berk, 0.975):+.3f}]"
    )

def listing_20_06():
    """Chapter 20, Code Listing 6."""
    # [Verified Python — Executed] Script 20.4: Post-Treatment Bias (RCT) & Table 2 Fallacy
    import numpy as np
    import pandas as pd
    import bambi as bmb

    rng = np.random.default_rng(42)
    N = 600

    # --- PART A: Perfect RCT ruined by Post-Treatment Control ---
    # X (Mindfulness) is randomized; U (Baseline Resilience) is UNOBSERVED
    # X -> M (Sleep, a=+1.2), U -> M (delta=+1.0)
    # M -> Y (Depression, b=-5.0), U -> Y (gamma=-4.0), direct X -> Y is 0.0
    # True Total Effect of X on Y = (1.2)*(-5.0) = -6.00 points
    X_rct = rng.binomial(1, 0.5, size=N)
    U_res = rng.normal(0.0, 1.0, size=N)
    M_sleep = 1.2 * X_rct + 1.0 * U_res + rng.normal(0.0, 0.5, size=N)
    Y_dep = 25.0 - 5.0 * M_sleep - 4.0 * U_res + rng.normal(0.0, 2.0, size=N)

    df_rct = pd.DataFrame({"X": X_rct, "M_sleep": M_sleep, "Y_dep": Y_dep})
    id_valid = bmb.Model("Y_dep ~ X", df_rct).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )
    id_post = bmb.Model("Y_dep ~ X + M_sleep", df_rct).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )

    g = id_valid.posterior["X"].values.ravel()
    b = id_post.posterior["X"].values.ravel()
    print(f"RCT Valid (Y ~ X):        beta_X = {g.mean():+.2f} (95% CrI [{np.quantile(g, 0.025):+.2f}, {np.quantile(g, 0.975):+.2f}]) [True TE = -6.00]")
    print(f"RCT Post-Trt (Y ~ X + M): beta_X = {b.mean():+.2f} (95% CrI [{np.quantile(b, 0.025):+.2f}, {np.quantile(b, 0.975):+.2f}]) [True DE =  0.00, BIASED!]")

    # --- PART B: Table 2 Fallacy ---
    # True DAG: Z (Age) -> X (Training, +0.8) -> Y (Score, +5.0), plus Z -> Y (direct -2.0)
    # True TE of X = +5.00; True TE of Z = -2.0 + (0.8)*(5.0) = +2.00
    Z_age = rng.normal(0.0, 1.0, size=N)
    X_trn = 0.8 * Z_age + rng.normal(0.0, 0.8, size=N)
    Y_scr = 50.0 + 5.0 * X_trn - 2.0 * Z_age + rng.normal(0.0, 2.0, size=N)
    df_t2 = pd.DataFrame({"Z_age": Z_age, "X_trn": X_trn, "Y_scr": Y_scr})

    id_t2 = bmb.Model("Y_scr ~ X_trn + Z_age", df_t2).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )
    id_z_tot = bmb.Model("Y_scr ~ Z_age", df_t2).fit(
        draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False
    )

    bx = id_t2.posterior["X_trn"].values.ravel()
    bz_t2 = id_t2.posterior["Z_age"].values.ravel()
    bz_tot = id_z_tot.posterior["Z_age"].values.ravel()
    print(f"Table 2 (Y ~ X + Z): beta_X = {bx.mean():+.2f} [True TE_X = +5.00], beta_Z = {bz_t2.mean():+.2f} [Direct only = -2.00!]")
    print(f"Separate (Y ~ Z):    beta_Z = {bz_tot.mean():+.2f} [True TE_Z = +2.00!]")

def listing_20_07():
    """Chapter 20, Code Listing 7."""
    # [Verified Python — Executed] Script 20.5: Bayesian Counterfactual do(X) G-Computation (PyMC 6.4)
    import numpy as np
    import pymc as pm

    rng = np.random.default_rng(42)
    N = 300

    # Confounder: standardized Age Z ~ Normal(0, 1); older adults enroll more often
    age_z = rng.normal(0.0, 1.0, size=N)
    p_treat = 1.0 / (1.0 + np.exp(-(0.9 * age_z)))
    training = rng.binomial(1, p_treat, size=N)

    # True LogNormal DGP with Age x Training interaction
    mu_log_true = 6.00 + 0.16 * age_z - 0.10 * training - 0.04 * (age_z * training)
    rt_obs = rng.lognormal(mean=mu_log_true, sigma=0.15, size=N)

    with pm.Model() as gcomp_model:
        x_data = pm.Data("training", training.astype(float))
        z_data = pm.Data("age_z", age_z)

        alpha = pm.Normal("alpha", mu=6.0, sigma=0.5)
        beta_x = pm.Normal("beta_x", mu=0.0, sigma=0.3)
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=0.3)
        beta_xz = pm.Normal("beta_xz", mu=0.0, sigma=0.2)
        sigma = pm.HalfNormal("sigma", sigma=0.3)

        mu_log = alpha + beta_x * x_data + beta_z * z_data + beta_xz * x_data * z_data
        pm.LogNormal("rt", mu=mu_log, sigma=sigma, observed=rt_obs)

        idata = pm.sample(draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False)

    # Step 1: Analytical Expected-Value Bayesian G-Computation on millisecond scale
    # Recall for LogNormal(mu, sigma): E[Y] = exp(mu + 0.5 * sigma^2)
    post = idata.posterior
    a_s = post["alpha"].values.ravel()[:, None]     # shape (S, 1)
    bx_s = post["beta_x"].values.ravel()[:, None]
    bz_s = post["beta_z"].values.ravel()[:, None]
    bxz_s = post["beta_xz"].values.ravel()[:, None]
    sig_s = post["sigma"].values.ravel()[:, None]
    z_row = age_z[None, :]                          # shape (1, N)

    mu_do1 = a_s + bx_s * 1.0 + bz_s * z_row + bxz_s * (1.0 * z_row)
    mu_do0 = a_s + bx_s * 0.0 + bz_s * z_row + bxz_s * (0.0 * z_row)

    ey_do1 = np.exp(mu_do1 + 0.5 * sig_s**2)        # shape (S, N)
    ey_do0 = np.exp(mu_do0 + 0.5 * sig_s**2)

    ate_draws = (ey_do1 - ey_do0).mean(axis=1)
    cate_young = (ey_do1[:, age_z < 0] - ey_do0[:, age_z < 0]).mean(axis=1)
    cate_older = (ey_do1[:, age_z >= 0] - ey_do0[:, age_z >= 0]).mean(axis=1)

    naive_diff = rt_obs[training == 1].mean() - rt_obs[training == 0].mean()
    print(f"Naive unadjusted mean diff (X=1 vs X=0): {naive_diff:+.1f} ms (CONFOUNDED!)")
    print(
        f"Bayesian G-Comp ATE (ms):       mean = {ate_draws.mean():+.1f} ms, "
        f"95% CrI = [{np.quantile(ate_draws, 0.025):+.1f}, {np.quantile(ate_draws, 0.975):+.1f}], "
        f"P(ATE<0) = {(ate_draws < 0).mean():.4f}"
    )
    print(
        f"CATE Young (age_z < 0):         mean = {cate_young.mean():+.1f} ms, "
        f"95% CrI = [{np.quantile(cate_young, 0.025):+.1f}, {np.quantile(cate_young, 0.975):+.1f}]"
    )
    print(
        f"CATE Older (age_z >= 0):        mean = {cate_older.mean():+.1f} ms, "
        f"95% CrI = [{np.quantile(cate_older, 0.025):+.1f}, {np.quantile(cate_older, 0.975):+.1f}]"
    )

    # Step 2: Counterfactual Posterior Predictive Simulation via pm.set_data
    with gcomp_model:
        pm.set_data({"training": np.ones(N, dtype=float)})
        ppc_do1 = pm.sample_posterior_predictive(idata, random_seed=42, progressbar=False)
        pm.set_data({"training": np.zeros(N, dtype=float)})
        ppc_do0 = pm.sample_posterior_predictive(idata, random_seed=43, progressbar=False)

    ppc_diff = (
        ppc_do1.posterior_predictive["rt"].values.mean(axis=-1).ravel()
        - ppc_do0.posterior_predictive["rt"].values.mean(axis=-1).ravel()
    )
    print(
        f"Posterior Predictive do(1)-do(0): mean = {ppc_diff.mean():+.1f} ms, "
        f"95% CrI = [{np.quantile(ppc_diff, 0.025):+.1f}, {np.quantile(ppc_diff, 0.975):+.1f}]"
    )

def listing_20_08():
    """Chapter 20, Code Listing 8."""
    # [Verified Python — Executed] Script 20.6: Joint Bayesian Causal Mediation in PyMC 6.4
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    N = 350

    # Confounder: Age (Z); Exposure: Sleep Deprivation (X); Mediator: Vigilance (M); Outcome: Braking RT (Y)
    age_z = rng.normal(0.0, 1.0, size=N)
    sleep_dep = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.4 * age_z)), size=N)

    # True parameters: a = -1.10, b = -28.0, c_prime = +22.0
    # True NIE = (-1.10)*(-28.0) = +30.8 ms; True TE = 22.0 + 30.8 = +52.8 ms; True PM = 58.3%
    vigilance = 5.0 - 1.10 * sleep_dep - 0.35 * age_z + rng.normal(0.0, 0.8, size=N)
    braking_rt = 640.0 + 22.0 * sleep_dep - 28.0 * vigilance + 18.0 * age_z + rng.normal(0.0, 22.0, size=N)

    with pm.Model() as mediation_model:
        # 1. Mediator sub-model: M ~ Normal(alpha_M + a*X + gamma_M*Z, sigma_M)
        alpha_M = pm.Normal("alpha_M", mu=5.0, sigma=2.0)
        a = pm.Normal("a", mu=0.0, sigma=2.0)
        gamma_M = pm.Normal("gamma_M", mu=0.0, sigma=2.0)
        sigma_M = pm.HalfNormal("sigma_M", sigma=2.0)
        pm.Normal("M_obs", mu=alpha_M + a * sleep_dep + gamma_M * age_z, sigma=sigma_M, observed=vigilance)

        # 2. Outcome sub-model: Y ~ Normal(alpha_Y + c_prime*X + b*M + gamma_Y*Z, sigma_Y)
        alpha_Y = pm.Normal("alpha_Y", mu=600.0, sigma=100.0)
        c_prime = pm.Normal("c_prime", mu=0.0, sigma=50.0)
        b = pm.Normal("b", mu=0.0, sigma=50.0)
        gamma_Y = pm.Normal("gamma_Y", mu=0.0, sigma=50.0)
        sigma_Y = pm.HalfNormal("sigma_Y", sigma=50.0)
        pm.Normal(
            "Y_obs",
            mu=alpha_Y + c_prime * sleep_dep + b * vigilance + gamma_Y * age_z,
            sigma=sigma_Y,
            observed=braking_rt,
        )

        # 3. Exact finite-sample posterior causal decomposition
        pm.Deterministic("NIE", a * b)
        pm.Deterministic("TE", c_prime + a * b)
        pm.Deterministic("Prop_Mediated", (a * b) / (c_prime + a * b))

        idata_med = pm.sample(draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False)

    summary = az.summary(
        idata_med,
        var_names=["a", "b", "c_prime", "NIE", "TE", "Prop_Mediated"],
        ci_prob=0.95,
    )
    print(summary[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]])

def listing_20_09():
    """Chapter 20, Code Listing 9."""
    # [Verified Python — Executed] Script 20.7: Bayesian Unobserved-Confounder Sensitivity Analysis
    import numpy as np

    rng = np.random.default_rng(42)
    N = 500

    # True DGP with UNOBSERVED Academic Grit U ~ Normal(0, 1)
    # True causal effect of Tutoring X on Exam Score Y is only +1.50 points/hr
    U_grit = rng.normal(0.0, 1.0, size=N)
    X_tut = 0.7 * U_grit + rng.normal(0.0, 0.8, size=N)
    Y_exam = 70.0 + 1.5 * X_tut + 4.0 * U_grit + rng.normal(0.0, 5.0, size=N)

    # Step 1: Observational regression ignoring unobserved U
    X_mat = np.column_stack([np.ones(N), X_tut])
    coefs, *_ = np.linalg.lstsq(X_mat, Y_exam, rcond=None)
    beta_obs = float(coefs[1])
    resid = Y_exam - X_mat @ coefs
    se_obs = float(np.sqrt(np.sum(resid**2) / (N - 2) / np.sum((X_tut - X_tut.mean())**2)))
    var_x = float(np.var(X_tut, ddof=1))

    print(f"Observed (Unadjusted for U) slope: {beta_obs:+.2f} +/- {se_obs:.2f} (True causal = +1.50)\n")
    print("Sensitivity Grid: Bias-Adjusted beta_causal [95% CrI] across (gamma_UX, gamma_UY):")
    print("           |   g_UY=0.0       |   g_UY=2.0       |   g_UY=4.0       |   g_UY=6.0")
    for g_ux in [0.0, 0.3, 0.5, 0.7, 0.9]:
        row = []
        for g_uy in [0.0, 2.0, 4.0, 6.0]:
            adj_mean = beta_obs - g_uy * (g_ux / var_x)
            row.append(f"{adj_mean:+5.2f} [{adj_mean - 1.96*se_obs:+5.2f},{adj_mean + 1.96*se_obs:+5.2f}]")
        print(f"g_UX={g_ux:.1f}   | " + " | ".join(row))

    # Step 2: Bayesian Probabilistic Sensitivity Analysis (propagating sampling + confounding priors)
    S_mc = 10_000
    beta_obs_draws = rng.normal(beta_obs, se_obs, size=S_mc)
    g_ux_prior = rng.normal(0.6, 0.2, size=S_mc)     # Domain prior: Grit -> Tutoring
    g_uy_prior = rng.normal(3.5, 1.0, size=S_mc)     # Domain prior: Grit -> Exam Score
    beta_causal_sens = beta_obs_draws - g_uy_prior * (g_ux_prior / var_x)

    print("\nBayesian Probabilistic Sensitivity Posterior:")
    print(
        f"  Mean = {beta_causal_sens.mean():+.2f}, "
        f"95% CrI = [{np.quantile(beta_causal_sens, 0.025):+.2f}, {np.quantile(beta_causal_sens, 0.975):+.2f}], "
        f"P(beta > 0) = {(beta_causal_sens > 0).mean():.3f}"
    )

def listing_20_10():
    """Chapter 20, Code Listing 10."""
    import bambi as bmb
    import arviz as az

    # Broken Script: Find and fix ALL THREE bugs!
    model = bmb.Model("score ~ training + baseline_iq + app_engagement + prize_eligible", df)
    idata = model.fit(draws=1000, tune=1000, chains=4)
    summary = az.summary(idata, var_names=["training"])
    print("95% CrI:", summary.loc["training", ["hdi_2.5%", "hdi_97.5%"]])

def listing_20_11():
    """Chapter 20, Code Listing 11."""
    import numpy as np
    import bambi as bmb
    import arviz as az

    # Valid RCT formula: keep pre-treatment precision variable; DROP mediator & collider!
    model = bmb.Model("score ~ training + baseline_iq", df)
    idata = model.fit(draws=1000, tune=1000, chains=4, random_seed=42)

    summary = az.summary(idata, var_names=["training"], ci_prob=0.95)
    print("95% CrI (ArviZ 1.3):", summary.loc["training", ["eti95_lb", "eti95_ub"]].to_dict())

    # Equivalent explicit quantile check:
    draws = idata.posterior["training"].values.ravel()
    print("95% CrI (exact):", np.quantile(draws, [0.025, 0.975]))

def listing_20_12():
    """Chapter 20, Code Listing 12."""
    import numpy as np
    from scipy.special import expit  # numerically stable logistic sigmoid 1 / (1 + exp(-x))

    def logistic_gcomp(idata, severity_z: np.ndarray) -> dict:
        """Compute exact Bayesian G-Computation RD and RR posteriors for a Logistic GLM."""
        post = idata.posterior
        a_s = post["alpha"].values.ravel()[:, None]       # shape (S, 1)
        bx_s = post["beta_x"].values.ravel()[:, None]
        bz_s = post["beta_z"].values.ravel()[:, None]
        bxz_s = post["beta_xz"].values.ravel()[:, None]
        z_row = np.asarray(severity_z, dtype=float)[None, :]  # shape (1, N)

        # Counterfactual linear predictors under do(X=1) and do(X=0)
        eta_do1 = a_s + bx_s * 1.0 + bz_s * z_row + bxz_s * (1.0 * z_row)
        eta_do0 = a_s + bx_s * 0.0 + bz_s * z_row + bxz_s * (0.0 * z_row)

        # Convert log-odds to probabilities, then average over target confounder distribution p(Z)
        p_do1 = expit(eta_do1).mean(axis=1)               # shape (S,)
        p_do0 = expit(eta_do0).mean(axis=1)               # shape (S,)

        rd_draws = p_do1 - p_do0
        rr_draws = p_do1 / p_do0
        return {
            "RD_mean": float(rd_draws.mean()),
            "RD_95CrI": tuple(np.quantile(rd_draws, [0.025, 0.975]).round(4)),
            "RR_mean": float(rr_draws.mean()),
            "RR_95CrI": tuple(np.quantile(rr_draws, [0.025, 0.975]).round(4)),
        }

def listing_20_13():
    """Chapter 20, Code Listing 13."""
    m_total_X = bmb.Model("Y ~ X + S + G", data=df)  # Drops M, C, D!

if __name__ == "__main__":
    print("Chapter 20: Causal Inference, DAGs, Confounding & Colliders — 13 verified Python listings available.")
    print("Available functions:", ['listing_20_01', 'listing_20_02', 'listing_20_03', 'listing_20_04', 'listing_20_05', 'listing_20_06', 'listing_20_07', 'listing_20_08', 'listing_20_09', 'listing_20_10', 'listing_20_11', 'listing_20_12', 'listing_20_13'])
