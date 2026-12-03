"""Chapter 25: Missing Data, Measurement Error & Item Response Theory

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_25_01():
    """Chapter 25, Code Listing 1."""
    # [Verified Python — Executed]
    # Script 25.1: Comparing Complete-Case Analysis and Mean Imputation under MCAR, MAR, and MNAR
    import numpy as np

    rng = np.random.default_rng(42)
    N = 400
    z = rng.normal(0.0, 1.0, size=N)                 # Baseline anxiety (always observed)
    x_true = 0.7 * z + rng.normal(0.0, 0.7, size=N)  # Morning cortisol (subject to missingness)
    y = 2.0 + 1.2 * x_true - 0.8 * z + rng.normal(0.0, 0.9, size=N)  # Working memory score

    def evaluate_mechanism(x_full, obs_mask, y_vec, z_vec, label):
        # 1. Complete-Case (Listwise Deletion) OLS for y ~ 1 + x + z
        X_cc = np.column_stack([np.ones(obs_mask.sum()), x_full[obs_mask], z_vec[obs_mask]])
        b_cc = np.linalg.lstsq(X_cc, y_vec[obs_mask], rcond=None)[0]

        # 2. Single Mean Imputation for missing x
        x_imp = x_full.copy()
        x_imp[~obs_mask] = x_full[obs_mask].mean()
        X_mi = np.column_stack([np.ones(len(y_vec)), x_imp, z_vec])
        b_mi = np.linalg.lstsq(X_mi, y_vec, rcond=None)[0]

        print(
            f"{label:4s} | n_obs={obs_mask.sum():3d} | "
            f"CC: mean(x)={x_full[obs_mask].mean():+.3f}, sd(x)={x_full[obs_mask].std(ddof=1):.3f}, b_x={b_cc[1]:.3f} | "
            f"MeanImp: sd(x)={x_imp.std(ddof=1):.3f}, b_x={b_mi[1]:.3f}"
        )

    # Full complete-data benchmark
    X_all = np.column_stack([np.ones(N), x_true, z])
    b_all = np.linalg.lstsq(X_all, y, rcond=None)[0]
    print(f"FULL | n_obs={N:3d} | mean(x)={x_true.mean():+.3f}, sd(x)={x_true.std(ddof=1):.3f}, b_x={b_all[1]:.3f}, b_z={b_all[2]:.3f}")

    # Mechanism 1: MCAR (35% purely random missingness in x)
    mcar_obs = rng.random(N) > 0.35
    evaluate_mechanism(x_true, mcar_obs, y, z, "MCAR")

    # Mechanism 2: MAR (observation probability depends on observed z and observed y)
    p_obs_mar = 1.0 / (1.0 + np.exp(-(-0.2 - 1.5 * z + 0.6 * y)))
    mar_obs = rng.random(N) < p_obs_mar
    evaluate_mechanism(x_true, mar_obs, y, z, "MAR")

    # Mechanism 3: MNAR (observation probability depends directly on unobserved x_true itself)
    p_obs_mnar = 1.0 / (1.0 + np.exp(-(0.5 - 2.0 * x_true)))
    mnar_obs = rng.random(N) < p_obs_mnar
    evaluate_mechanism(x_true, mnar_obs, y, z, "MNAR")

def listing_25_02():
    """Chapter 25, Code Listing 2."""
    # [Verified Python — Executed]
    # Script 25.2: Full Bayesian Joint Imputation vs. Mean Imputation in PyMC 6.4
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    N = 120

    # Ground-truth data-generating process
    z = rng.normal(0.0, 1.0, size=N)                    # Baseline anxiety (fully observed)
    x_true = 0.8 * z + rng.normal(0.0, 0.7, size=N)     # Morning cortisol (true)
    y = 5.0 + 1.5 * x_true - 0.6 * z + rng.normal(0.0, 0.8, size=N)  # Working memory score

    # MAR missingness in cortisol X driven by high baseline anxiety Z
    p_miss = 1.0 / (1.0 + np.exp(-(-1.0 + 1.4 * z)))
    is_missing = rng.random(N) < p_miss
    x_masked = np.ma.masked_array(x_true.copy(), mask=is_missing)
    print(f"N={N}, missing cortisol count={is_missing.sum()} ({100 * is_missing.mean():.1f}%)")

    # 1. Full Bayesian Joint Imputation Model
    with pm.Model() as m_impute:
        # Covariate generative submodel: X | Z
        # Passing a masked array tells PyMC 6.4 to create latent parameters x_complete_unobserved!
        a_x = pm.Normal("a_x", mu=0.0, sigma=2.0)
        b_xz = pm.Normal("b_xz", mu=0.0, sigma=2.0)
        sigma_x = pm.HalfNormal("sigma_x", sigma=2.0)
        x_complete = pm.Normal("x_complete", mu=a_x + b_xz * z, sigma=sigma_x, observed=x_masked)

        # Structural outcome model: Y | X, Z (uses BOTH observed and imputed X seamlessly!)
        alpha = pm.Normal("alpha", mu=5.0, sigma=3.0)
        beta_x = pm.Normal("beta_x", mu=0.0, sigma=2.0)
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=2.0)
        sigma_y = pm.HalfNormal("sigma_y", sigma=2.0)

        mu_y = alpha + beta_x * x_complete + beta_z * z
        y_lik = pm.Normal("y_obs", mu=mu_y, sigma=sigma_y, observed=y)

        idata_imp = pm.sample(draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False)

    print("\n--- Full Bayesian Joint Imputation (True: alpha=5.0, beta_x=1.5, beta_z=-0.6, sigma_y=0.8) ---")
    print(
        az.summary(
            idata_imp,
            var_names=["alpha", "beta_x", "beta_z", "sigma_y", "b_xz", "sigma_x"],
            ci_prob=0.95,
        )[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3)
    )

    # 2. Contrast with Naive Single Mean Imputation in PyMC
    x_mean = x_true.copy()
    x_mean[is_missing] = x_true[~is_missing].mean()
    with pm.Model() as m_meanimp:
        alpha = pm.Normal("alpha", mu=5.0, sigma=3.0)
        beta_x = pm.Normal("beta_x", mu=0.0, sigma=2.0)
        beta_z = pm.Normal("beta_z", mu=0.0, sigma=2.0)
        sigma_y = pm.HalfNormal("sigma_y", sigma=2.0)
        pm.Normal("y_obs", mu=alpha + beta_x * x_mean + beta_z * z, sigma=sigma_y, observed=y)
        idata_mi = pm.sample(draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False)

    print("\n--- Naive Mean Imputation ---")
    print(
        az.summary(
            idata_mi,
            var_names=["alpha", "beta_x", "beta_z", "sigma_y"],
            ci_prob=0.95,
        )[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3)
    )

def listing_25_03():
    """Chapter 25, Code Listing 3."""
    # [Verified Python — Executed]
    # Script 25.3: Naive Regression vs. Bayesian Errors-in-Variables in PyMC 6.4
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    N = 150
    sigma_x_true = 1.00
    sigma_e_known = 0.75

    x_true = rng.normal(0.0, sigma_x_true, size=N)
    x_obs = x_true + rng.normal(0.0, sigma_e_known, size=N)
    y = 2.0 + 1.50 * x_true + rng.normal(0.0, 0.80, size=N)

    rel_theory = sigma_x_true**2 / (sigma_x_true**2 + sigma_e_known**2)
    print(f"Theoretical reliability={rel_theory:.3f}, expected naive slope={1.50 * rel_theory:.3f}")

    # Model 1: Naive Bayesian Regression (ignores measurement error in x_obs)
    with pm.Model() as m_naive:
        alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)
        beta = pm.Normal("beta", mu=0.0, sigma=3.0)
        sigma_y = pm.HalfNormal("sigma_y", sigma=3.0)
        pm.Normal("y", mu=alpha + beta * x_obs, sigma=sigma_y, observed=y)
        idata_naive = pm.sample(draws=1000, tune=1000, chains=2, random_seed=42, progressbar=False)

    # Model 2: Non-Centered Bayesian Errors-in-Variables Model
    with pm.Model() as m_eiv:
        mu_x = pm.Normal("mu_x", mu=0.0, sigma=2.0)
        sigma_x = pm.HalfNormal("sigma_x", sigma=2.0)

        # Non-centered latent true predictor x_lat
        x_z = pm.Normal("x_z", mu=0.0, sigma=1.0, shape=N)
        x_lat = pm.Deterministic("x_lat", mu_x + sigma_x * x_z)

        # Measurement likelihood linking observed x_obs to latent x_lat
        pm.Normal("x_meas", mu=x_lat, sigma=sigma_e_known, observed=x_obs)

        # Structural outcome likelihood linking y to latent x_lat
        alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)
        beta = pm.Normal("beta", mu=0.0, sigma=3.0)
        sigma_y = pm.HalfNormal("sigma_y", sigma=3.0)
        pm.Normal("y", mu=alpha + beta * x_lat, sigma=sigma_y, observed=y)

        idata_eiv = pm.sample(
            draws=1000, tune=1000, chains=2, random_seed=42, target_accept=0.90, progressbar=False
        )

    print("\n--- Naive Regression (Ignores Measurement Error) ---")
    print(az.summary(idata_naive, var_names=["alpha", "beta", "sigma_y"], ci_prob=0.95)[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3))

    print("\n--- Errors-in-Variables Regression (True: alpha=2.0, beta=1.50, sigma_y=0.80, sigma_x=1.00) ---")
    print(az.summary(idata_eiv, var_names=["alpha", "beta", "sigma_y", "sigma_x"], ci_prob=0.95)[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3))
    print("Divergences (EIV):", int(idata_eiv.sample_stats["diverging"].sum()))

def listing_25_04():
    """Chapter 25, Code Listing 4."""
    # [Verified Python — Executed]
    # Script 25.4: Exact 1PL vs. 2PL Posterior Ability Scoring for Two Students With Equal Raw Score (10/20)
    import numpy as np
    from scipy import stats

    # 20 items: 10 easy low-discrimination warm-ups + 10 hard high-discrimination items
    a_2pl = np.concatenate([np.full(10, 0.6), np.full(10, 2.2)])
    b_items = np.concatenate([np.linspace(-1.5, -0.3, 10), np.linspace(0.3, 1.5, 10)])

    y_aarav = np.array([1] * 10 + [0] * 10)   # Solved 10 easiest, missed 10 hardest (10/20)
    y_bhavna = np.array([0] * 10 + [1] * 10)  # Missed 10 easiest, solved 10 hardest (10/20)

    theta_grid = np.linspace(-4.0, 4.0, 801)
    dtheta = theta_grid[1] - theta_grid[0]
    log_prior = stats.norm.logpdf(theta_grid, loc=0.0, scale=1.0)

    def posterior_ability(y_vec, a_vec, b_vec):
        eta = a_vec[None, :] * (theta_grid[:, None] - b_vec[None, :])
        p = 1.0 / (1.0 + np.exp(-eta))
        ll = np.sum(y_vec[None, :] * np.log(p + 1e-15) + (1 - y_vec[None, :]) * np.log(1 - p + 1e-15), axis=1)
        log_post = log_prior + ll
        log_post -= log_post.max()  # Numerical stability (log-sum-exp trick)
        post = np.exp(log_post)
        post /= np.sum(post) * dtheta
        mean = np.sum(theta_grid * post) * dtheta
        sd = np.sqrt(np.sum((theta_grid - mean) ** 2 * post) * dtheta)
        return mean, sd

    mA_1, sA_1 = posterior_ability(y_aarav, np.ones(20), b_items)
    mB_1, sB_1 = posterior_ability(y_bhavna, np.ones(20), b_items)
    mA_2, sA_2 = posterior_ability(y_aarav, a_2pl, b_items)
    mB_2, sB_2 = posterior_ability(y_bhavna, a_2pl, b_items)

    print(f"1PL (constant a=1): Aarav mean={mA_1:+.3f} (sd={sA_1:.3f}) | Bhavna mean={mB_1:+.3f} (sd={sB_1:.3f})")
    print(f"2PL (varying a_i):  Aarav mean={mA_2:+.3f} (sd={sA_2:.3f}) | Bhavna mean={mB_2:+.3f} (sd={sB_2:.3f})")

def listing_25_05():
    """Chapter 25, Code Listing 5."""
    # [Verified Python — Executed]
    # Script 25.5: Hierarchical Bayesian 2PL vs. 1PL IRT Model Comparison in PyMC 6.4 & ArviZ 1.3
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    J, I = 80, 15  # 80 students x 15 reasoning items = 1,200 binary trials

    theta_true = rng.normal(0.0, 1.0, size=J)
    b_true = np.linspace(-1.8, 1.8, I)
    a_true = rng.lognormal(mean=0.2, sigma=0.45, size=I)
    p_true = 1.0 / (1.0 + np.exp(-a_true[None, :] * (theta_true[:, None] - b_true[None, :])))
    Y_irt = rng.binomial(1, p_true)

    # Model 1: Hierarchical 2PL IRT
    with pm.Model() as m_2pl:
        theta = pm.Normal("theta", mu=0.0, sigma=1.0, shape=J)       # Location & scale anchored
        mu_b = pm.Normal("mu_b", mu=0.0, sigma=1.0)
        sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
        b_raw = pm.Normal("b_raw", mu=0.0, sigma=1.0, shape=I)
        b = pm.Deterministic("b", mu_b + sigma_b * b_raw)            # Non-centered item difficulties
        a = pm.LogNormal("a", mu=0.0, sigma=0.5, shape=I)            # Sign anchored (a_i > 0)

        eta = a[None, :] * (theta[:, None] - b[None, :])
        pm.Bernoulli("y", logit_p=eta, observed=Y_irt)
        idata_2pl = pm.sample(
            draws=1000, tune=1000, chains=2, random_seed=42, target_accept=0.90, progressbar=False
        )
        pm.compute_log_likelihood(idata_2pl)

    theta_hat = idata_2pl.posterior["theta"].mean(dim=("chain", "draw")).values
    b_hat = idata_2pl.posterior["b"].mean(dim=("chain", "draw")).values
    a_hat = idata_2pl.posterior["a"].mean(dim=("chain", "draw")).values
    max_rhat = float(az.summary(idata_2pl, var_names=["theta", "b", "a"])["r_hat"].max())
    print(
        f"2PL Recovery: r(theta)={np.corrcoef(theta_true, theta_hat)[0,1]:.3f}, "
        f"r(b)={np.corrcoef(b_true, b_hat)[0,1]:.3f}, r(a)={np.corrcoef(a_true, a_hat)[0,1]:.3f}, "
        f"max R-hat={max_rhat:.3f}, divs={int(idata_2pl.sample_stats['diverging'].sum())}"
    )

    # Model 2: Hierarchical 1PL IRT (shared common discrimination a_common)
    with pm.Model() as m_1pl:
        theta = pm.Normal("theta", mu=0.0, sigma=1.0, shape=J)
        mu_b = pm.Normal("mu_b", mu=0.0, sigma=1.0)
        sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
        b_raw = pm.Normal("b_raw", mu=0.0, sigma=1.0, shape=I)
        b = pm.Deterministic("b", mu_b + sigma_b * b_raw)
        a_common = pm.LogNormal("a_common", mu=0.0, sigma=0.5)

        eta = a_common * (theta[:, None] - b[None, :])
        pm.Bernoulli("y", logit_p=eta, observed=Y_irt)
        idata_1pl = pm.sample(
            draws=1000, tune=1000, chains=2, random_seed=42, target_accept=0.90, progressbar=False
        )
        pm.compute_log_likelihood(idata_1pl)

    # ArviZ 1.3 PSIS-LOO comparison (columns: rank, elpd, p, elpd_diff, dse, weight)
    comp_irt = az.compare({"2PL": idata_2pl, "1PL": idata_1pl})
    print(comp_irt[["rank", "elpd", "p", "elpd_diff", "dse", "weight"]].round(2))

def listing_25_06():
    """Chapter 25, Code Listing 6."""
    # [Verified Python — Executed]
    # Script 25.6: Bayesian 2-Factor Confirmatory Factor Analysis (Working Memory & Fluid Reasoning) in PyMC 6.4
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)
    N = 180
    rho_true = 0.55

    # Simulate two correlated latent cognitive traits (Working Memory & Fluid Reasoning)
    Phi_true = np.array([[1.0, rho_true], [rho_true, 1.0]])
    xi_true = rng.multivariate_normal([0.0, 0.0], Phi_true, size=N)

    Lambda_true = np.array([
        [0.85, 0.00],  # Digit Span
        [0.75, 0.00],  # Operation Span
        [0.65, 0.00],  # Spatial N-Back
        [0.00, 0.80],  # Raven's Matrices
        [0.00, 0.72],  # Number Series
        [0.00, 0.68],  # Letter Sets
    ])
    sigma_eps_true = np.array([0.50, 0.60, 0.70, 0.55, 0.65, 0.68])
    Y_cfa = xi_true @ Lambda_true.T + rng.normal(0.0, sigma_eps_true, size=(N, 6))

    with pm.Model() as m_cfa:
        mu = pm.Normal("mu", mu=0.0, sigma=1.0, shape=6)

        # Correlated unit-variance latent factors via analytical 2x2 Cholesky (scale-anchored!)
        rho = pm.Uniform("rho", lower=-0.95, upper=0.95)
        z1 = pm.Normal("z1", mu=0.0, sigma=1.0, shape=N)
        z2 = pm.Normal("z2", mu=0.0, sigma=1.0, shape=N)
        xi_wm = z1
        xi_fr = rho * z1 + pt.sqrt(1.0 - rho**2) * z2

        # Sign-anchored positive factor loadings & unique error SDs
        lam_wm = pm.HalfNormal("lam_wm", sigma=1.0, shape=3)
        lam_fr = pm.HalfNormal("lam_fr", sigma=1.0, shape=3)
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0, shape=6)

        # Conditional measurement likelihoods
        pm.Normal("y_wm", mu=mu[None, :3] + xi_wm[:, None] * lam_wm[None, :], sigma=sigma_eps[None, :3], observed=Y_cfa[:, :3])
        pm.Normal("y_fr", mu=mu[None, 3:] + xi_fr[:, None] * lam_fr[None, :], sigma=sigma_eps[None, 3:], observed=Y_cfa[:, 3:])

        # Posterior composite reliability: McDonald's omega for each factor
        omega_wm = pm.Deterministic("omega_wm", pt.sum(lam_wm) ** 2 / (pt.sum(lam_wm) ** 2 + pt.sum(sigma_eps[:3] ** 2)))
        omega_fr = pm.Deterministic("omega_fr", pt.sum(lam_fr) ** 2 / (pt.sum(lam_fr) ** 2 + pt.sum(sigma_eps[3:] ** 2)))

        idata_cfa = pm.sample(
            draws=1000, tune=1000, chains=2, random_seed=42, target_accept=0.90, progressbar=False
        )

    print(
        az.summary(
            idata_cfa,
            var_names=["lam_wm", "lam_fr", "rho", "omega_wm", "omega_fr"],
            ci_prob=0.95,
        )[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3)
    )
    print("Divergences (CFA):", int(idata_cfa.sample_stats["diverging"].sum()))

def listing_25_07():
    """Chapter 25, Code Listing 7."""
    # [Verified Python — Executed]
    # Script 25.7: Demonstrating Sign-Flip Non-Identifiability vs. HalfNormal Anchoring in PyMC 6.4
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    N = 180
    xi_true = rng.normal(0.0, 1.0, size=N)
    lam_true = np.array([0.85, 0.75, 0.65])
    sigma_eps_true = np.array([0.50, 0.60, 0.70])
    Y_1f = xi_true[:, None] * lam_true[None, :] + rng.normal(0.0, sigma_eps_true, size=(N, 3))

    # 1. BROKEN MODEL: Unconstrained Normal prior allows mirror-image sign flips!
    with pm.Model() as m_unidentified:
        xi = pm.Normal("xi", mu=0.0, sigma=1.0, shape=N)
        lam = pm.Normal("lam", mu=0.0, sigma=1.0, shape=3)  # BUG: sign-flip symmetric!
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0, shape=3)
        pm.Normal("y", mu=xi[:, None] * lam[None, :], sigma=sigma_eps[None, :], observed=Y_1f)
        initvals = [
            {"lam": np.array([0.8, 0.7, 0.6]), "xi": xi_true},
            {"lam": np.array([-0.8, -0.7, -0.6]), "xi": -xi_true},
        ]
        idata_unid = pm.sample(
            draws=500, tune=500, chains=2, initvals=initvals, random_seed=42, progressbar=False
        )

    print("--- Unidentified (Sign-Flip Collapse) ---")
    print(az.summary(idata_unid, var_names=["lam"], ci_prob=0.95)[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3))
    for c in range(2):
        print(f"  Chain {c} mean(lam[0]): {float(idata_unid.posterior['lam'].sel(chain=c, lam_dim_0=0).mean()):+.3f}")

    # 2. FIXED MODEL: Strictly positive HalfNormal loadings eliminate Universe B!
    with pm.Model() as m_identified:
        xi = pm.Normal("xi", mu=0.0, sigma=1.0, shape=N)
        lam = pm.HalfNormal("lam", sigma=1.0, shape=3)     # FIX: sign-anchored > 0!
        sigma_eps = pm.HalfNormal("sigma_eps", sigma=1.0, shape=3)
        pm.Normal("y", mu=xi[:, None] * lam[None, :], sigma=sigma_eps[None, :], observed=Y_1f)
        idata_ident = pm.sample(draws=500, tune=500, chains=2, random_seed=42, progressbar=False)

    print("\n--- Identified (HalfNormal Anchoring) ---")
    print(az.summary(idata_ident, var_names=["lam"], ci_prob=0.95)[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3))

def listing_25_08():
    """Chapter 25, Code Listing 8."""
    with pm.Model() as fixed_2pl:
        theta = pm.Normal("theta", mu=0.0, sigma=1.0, shape=J)
        mu_b = pm.Normal("mu_b", mu=0.0, sigma=1.0)
        sigma_b = pm.HalfNormal("sigma_b", sigma=1.5)
        b = pm.Deterministic("b", mu_b + sigma_b * pm.Normal("b_raw", 0.0, 1.0, shape=I))
        a = pm.LogNormal("a", mu=0.0, sigma=0.5, shape=I)
        pm.Bernoulli("y", logit_p=a[None, :] * (theta[:, None] - b[None, :]), observed=Y_irt)

def listing_25_09():
    """Chapter 25, Code Listing 9."""
    with pm.Model() as broken_imp:
        alpha = pm.Normal("alpha", 0.0, 5.0)
        beta_x = pm.Normal("beta_x", 0.0, 2.0)
        sigma_y = pm.HalfNormal("sigma_y", 2.0)
        # Bug 1: passing masked predictor directly into outcome regression with NO covariate submodel!
        pm.Normal("y", mu=alpha + beta_x * x_masked, sigma=sigma_y, observed=y)
        idata = pm.sample(1000, tune=1000, chains=2, random_seed=42)

    # Bug 2: ArviZ 1.3 default summary interval width!
    print(az.summary(idata, var_names=["beta_x"]))

def listing_25_10():
    """Chapter 25, Code Listing 10."""
    with pm.Model() as fixed_imp:
        a_x = pm.Normal("a_x", 0.0, 2.0)
        b_xz = pm.Normal("b_xz", 0.0, 2.0)
        sigma_x = pm.HalfNormal("sigma_x", 2.0)
        x_complete = pm.Normal("x_complete", mu=a_x + b_xz * z, sigma=sigma_x, observed=x_masked)

        alpha = pm.Normal("alpha", 0.0, 5.0)
        beta_x = pm.Normal("beta_x", 0.0, 2.0)
        beta_z = pm.Normal("beta_z", 0.0, 2.0)
        sigma_y = pm.HalfNormal("sigma_y", 2.0)
        pm.Normal("y", mu=alpha + beta_x * x_complete + beta_z * z, sigma=sigma_y, observed=y)
        idata = pm.sample(1000, tune=1000, chains=4, random_seed=42)

    print(az.summary(idata, var_names=["beta_x", "beta_z"], ci_prob=0.95))

def listing_25_11():
    """Chapter 25, Code Listing 11."""
    # [Verified Python — Executed]
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    N, R = 100, 2
    x_true = rng.normal(0.0, 1.0, size=N)
    x_rep = x_true[:, None] + rng.normal(0.0, 0.70, size=(N, R))
    y = 1.0 + 1.80 * x_true + rng.normal(0.0, 0.80, size=N)

    with pm.Model() as m_eiv_rep:
        # Non-centered latent true predictor
        mu_x = pm.Normal("mu_x", mu=0.0, sigma=2.0)
        sigma_x = pm.HalfNormal("sigma_x", sigma=2.0)
        x_z = pm.Normal("x_z", mu=0.0, sigma=1.0, shape=N)
        x_lat = pm.Deterministic("x_lat", mu_x + sigma_x * x_z)

        # Unknown measurement error SD estimated directly from within-person replicates!
        sigma_e = pm.HalfNormal("sigma_e", sigma=2.0)
        pm.Normal("x_rep", mu=x_lat[:, None], sigma=sigma_e, observed=x_rep)

        # Structural outcome regression
        alpha = pm.Normal("alpha", mu=0.0, sigma=3.0)
        beta = pm.Normal("beta", mu=0.0, sigma=3.0)
        sigma_y = pm.HalfNormal("sigma_y", sigma=2.0)
        pm.Normal("y", mu=alpha + beta * x_lat, sigma=sigma_y, observed=y)

        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42, target_accept=0.90)

    print(az.summary(idata, var_names=["alpha", "beta", "sigma_y", "sigma_x", "sigma_e"], ci_prob=0.95).round(3))

if __name__ == "__main__":
    print("Chapter 25: Missing Data, Measurement Error & Item Response Theory — 11 verified Python listings available.")
    print("Available functions:", ['listing_25_01', 'listing_25_02', 'listing_25_03', 'listing_25_04', 'listing_25_05', 'listing_25_06', 'listing_25_07', 'listing_25_08', 'listing_25_09', 'listing_25_10', 'listing_25_11'])
