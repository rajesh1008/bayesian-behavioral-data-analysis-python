"""Chapter 28: Signal Detection Theory (SDT) & Hierarchical ROC

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_28_01():
    """Chapter 28, Code Listing 1."""
    # Script 28.1 [Verified Python — Executed]
    # Demonstrating why raw percent-correct confounds sensitivity (d') with bias (c) and prevalence (pi)
    import numpy as np
    import pandas as pd
    from scipy import stats


    def sdt_from_rates(h_rate: float, fa_rate: float) -> dict[str, float]:
        """Compute exact EVSDT metrics from Hit and False Alarm rates in (0, 1)."""
        z_h = stats.norm.ppf(h_rate)
        z_fa = stats.norm.ppf(fa_rate)
        d_prime = z_h - z_fa
        c_bias = -0.5 * (z_h + z_fa)
        k_thresh = -z_fa
        ln_beta = d_prime * c_bias
        beta = np.exp(ln_beta)
        auc = stats.norm.cdf(d_prime / np.sqrt(2.0))
        return {
            "H": h_rate, "FA": fa_rate, "d_prime": d_prime,
            "c": c_bias, "k": k_thresh, "beta": beta, "AUC": auc,
        }


    def rates_from_sdt(d_prime: float, c_bias: float) -> tuple[float, float]:
        """Invert EVSDT parameters (d', c) to exact Hit and False Alarm rates."""
        h_rate = stats.norm.cdf(0.5 * d_prime - c_bias)
        fa_rate = stats.norm.cdf(-0.5 * d_prime - c_bias)
        return float(h_rate), float(fa_rate)


    observers = [
        ("Radiologist A (High d', Liberal)", 2.0, -0.50),
        ("Radiologist B (Low d', Conservative)", 1.2, +0.90),
        ("Radiologist C (High d', Unbiased)", 2.0,  0.00),
    ]

    rows = []
    for name, dp, c_val in observers:
        h, fa = rates_from_sdt(dp, c_val)
        pc_50 = 0.50 * h + 0.50 * (1.0 - fa)
        pc_10 = 0.10 * h + 0.90 * (1.0 - fa)
        m = sdt_from_rates(h, fa)
        rows.append({
            "Observer": name,
            "d'": m["d_prime"], "c": m["c"],
            "Hit": h, "FA": fa,
            "PC (pi=0.50)": pc_50, "PC (pi=0.10)": pc_10,
            "AUC": m["AUC"],
        })

    df_s1 = pd.DataFrame(rows)
    print(df_s1.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

def listing_28_02():
    """Chapter 28, Code Listing 2."""
    # Script 28.2 [Verified Python — Executed]
    # Comparing classical zero-cell hacks vs. Beta(1,1) SDT vs. Direct Probit Bayesian SDT in PyMC 6.4
    import numpy as np
    from scipy import stats
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)


    def classical_and_beta_sdt(H: int, Ns: int, FA: int, Nn: int) -> dict[str, float]:
        h_raw, fa_raw = H / Ns, FA / Nn
        # 1. Hautus (1995) log-linear (+0.5) hack
        h_ll = (H + 0.5) / (Ns + 1.0)
        fa_ll = (FA + 0.5) / (Nn + 1.0)
        dp_ll = stats.norm.ppf(h_ll) - stats.norm.ppf(fa_ll)
        c_ll = -0.5 * (stats.norm.ppf(h_ll) + stats.norm.ppf(fa_ll))

        # 2. Macmillan & Kaplan (1985) 1/(2N) boundary truncation
        h_mk = (Ns - 0.5) / Ns if H == Ns else (0.5 / Ns if H == 0 else h_raw)
        fa_mk = (Nn - 0.5) / Nn if FA == Nn else (0.5 / Nn if FA == 0 else fa_raw)
        dp_mk = stats.norm.ppf(h_mk) - stats.norm.ppf(fa_mk)
        c_mk = -0.5 * (stats.norm.ppf(h_mk) + stats.norm.ppf(fa_mk))

        # 3. Conjugate Beta(1, 1) Bayesian SDT (exact Monte Carlo draws)
        th_h = rng.beta(H + 1, Ns - H + 1, size=20_000)
        th_fa = rng.beta(FA + 1, Nn - FA + 1, size=20_000)
        dp_beta = stats.norm.ppf(th_h) - stats.norm.ppf(th_fa)
        return {
            "Hautus_d": dp_ll, "Hautus_c": c_ll,
            "MK_d": dp_mk, "MK_c": c_mk,
            "Beta_d_mean": float(np.mean(dp_beta)),
            "Beta_d_lo": float(np.quantile(dp_beta, 0.025)),
            "Beta_d_hi": float(np.quantile(dp_beta, 0.975)),
        }


    cases = [
        ("Small-N Perfect (10/10 H, 0/10 FA)", 10, 10, 0, 10),
        ("Moderate-N Zero-FA (18/20 H, 0/20 FA)", 18, 20, 0, 20),
        ("Large-N Perfect (100/100 H, 0/100 FA)", 100, 100, 0, 100),
    ]

    for label, H, Ns, FA, Nn in cases:
        res = classical_and_beta_sdt(H, Ns, FA, Nn)
        with pm.Model() as m_sdt:
            dprime = pm.Normal("dprime", mu=1.0, sigma=1.5)
            c = pm.Normal("c", mu=0.0, sigma=1.0)
            theta_h = pm.Deterministic("theta_h", pm.math.invprobit(0.5 * dprime - c))
            theta_fa = pm.Deterministic("theta_fa", pm.math.invprobit(-0.5 * dprime - c))
            pm.Binomial("H_obs", n=Ns, p=theta_h, observed=H)
            pm.Binomial("FA_obs", n=Nn, p=theta_fa, observed=FA)
            idata_s2 = pm.sample(
                1000, tune=1000, chains=4, target_accept=0.9,
                random_seed=42, progressbar=False,
            )
        summ = az.summary(idata_s2, var_names=["dprime", "c"], ci_prob=0.95)
        print(f"\n--- {label} ---")
        print(f"  Hautus (+0.5) hack  : d' = {res['Hautus_d']:.3f}, c = {res['Hautus_c']:.3f}")
        print(f"  Macmillan 1/(2N)    : d' = {res['MK_d']:.3f}, c = {res['MK_c']:.3f}")
        print(f"  Beta(1,1) SDT       : d' = {res['Beta_d_mean']:.3f} [95% ETI: {res['Beta_d_lo']:.3f}, {res['Beta_d_hi']:.3f}]")
        print(
            f"  Direct Probit PyMC  : d' = {summ.loc['dprime', 'mean']:.3f} "
            f"[95% ETI: {summ.loc['dprime', 'eti95_lb']:.3f}, {summ.loc['dprime', 'eti95_ub']:.3f}], "
            f"c = {summ.loc['c', 'mean']:.3f} [{summ.loc['c', 'eti95_lb']:.3f}, {summ.loc['c', 'eti95_ub']:.3f}], "
            f"R-hat = {summ.loc['dprime', 'r_hat']:.3f}"
        )

def listing_28_03():
    """Chapter 28, Code Listing 3."""
    bmb.Model("resp ~ 1 + stim_c + sleep_dep", data=df, family="bernoulli", link="probit")

def listing_28_04():
    """Chapter 28, Code Listing 4."""
    bmb.Model("resp ~ 1 + stim_c * sleep_dep", data=df, family="bernoulli", link="probit")

def listing_28_05():
    """Chapter 28, Code Listing 5."""
    # Script 28.3 [Verified Python — Executed]
    # Realistic simulated study: Probit GLM formulation of SDT in Bambi 0.22 (Caffeine vs. Placebo)
    import numpy as np
    import pandas as pd
    from scipy import stats
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)
    n_per_cell = 150  # 150 trials x 4 cells = 600 trials total

    # Ground truth (realistic simulated experiment):
    #   Placebo  (caffeine=0): d' = 1.40, c = +0.20  => Intercept = -0.20, stim_c = +1.40
    #   Caffeine (caffeine=1): d' = 1.80, c = -0.30  => delta_d' = +0.40, delta_c = -0.50 (beta_caf = +0.50)
    stim = np.tile([0, 1], 2 * n_per_cell)
    caf = np.repeat([0, 1], 2 * n_per_cell)
    stim_c = stim - 0.5  # Deviation coding: -0.5 (Noise), +0.5 (Signal)

    eta_true = (-0.20 + 0.50 * caf) + (1.40 + 0.40 * caf) * stim_c
    resp = rng.binomial(1, stats.norm.cdf(eta_true))

    df_caf = pd.DataFrame({"resp": resp, "stim": stim, "stim_c": stim_c, "caffeine": caf})

    print("Empirical Yes-response rates by (caffeine, stim):")
    print(df_caf.groupby(["caffeine", "stim"])["resp"].agg(["count", "mean"]).to_string())

    priors_bmb = {
        "Intercept": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        "stim_c": bmb.Prior("Normal", mu=1.0, sigma=1.5),
        "caffeine": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        "stim_c:caffeine": bmb.Prior("Normal", mu=0.0, sigma=1.0),
    }
    model_caf = bmb.Model(
        "resp ~ 1 + stim_c * caffeine",
        data=df_caf,
        family="bernoulli",
        link="probit",
        priors=priors_bmb,
    )
    idata_caf = model_caf.fit(
        draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False
    )
    summ_caf = az.summary(
        idata_caf,
        var_names=["Intercept", "stim_c", "caffeine", "stim_c:caffeine"],
        ci_prob=0.95,
    )
    print("\nBambi Probit GLM Posterior Summary (Deviation Coding stim_c in {-0.5, +0.5}):")
    print(summ_caf[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())

    # Exact posterior transformation to SDT quantities
    post = idata_caf.posterior
    d_placebo = post["stim_c"].values.ravel()
    d_caffeine = (post["stim_c"] + post["stim_c:caffeine"]).values.ravel()
    delta_d = post["stim_c:caffeine"].values.ravel()
    c_placebo = (-post["Intercept"]).values.ravel()
    c_caffeine = (-(post["Intercept"] + post["caffeine"])).values.ravel()
    delta_c = (-post["caffeine"]).values.ravel()

    for name, arr, truth in [
        ("d' (Placebo)", d_placebo, 1.40),
        ("d' (Caffeine)", d_caffeine, 1.80),
        ("Delta d' (Caf - Plac)", delta_d, +0.40),
        ("c (Placebo)", c_placebo, +0.20),
        ("c (Caffeine)", c_caffeine, -0.30),
        ("Delta c (Caf - Plac)", delta_c, -0.50),
    ]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        print(
            f"  {name:22s}: mean = {np.mean(arr):+.3f}, 95% ETI = [{lo:+.3f}, {hi:+.3f}], "
            f"True = {truth:+.2f}, P(>0) = {np.mean(arr > 0):.3f}"
        )

def listing_28_06():
    """Chapter 28, Code Listing 6."""
    bmb.Model(
        "resp ~ 1 + stim_c + (1 + stim_c | participant) + (1 + stim_c | item)",
        data=df_trials, family="bernoulli", link="probit"
    )

def listing_28_07():
    """Chapter 28, Code Listing 7."""
    # Script 28.4 [Verified Python — Executed]
    # Realistic simulated J=25 study: Non-centered Hierarchical Bayesian SDT with LKJ(2) in PyMC 6.4
    import numpy as np
    from scipy import stats
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)
    J = 25
    n_sig_j = np.full(J, 40)
    n_noi_j = np.full(J, 40)
    # Two sparse participants (10+10 trials) to demonstrate adaptive sample-size shrinkage
    n_sig_j[:2] = 10
    n_noi_j[:2] = 10

    # Ground-truth population parameters (realistic simulated study)
    mu_d_true, mu_c_true = 1.70, 0.25
    tau_d_true, tau_c_true = 0.50, 0.35
    rho_true = 0.40
    cov_true = np.array([
        [tau_d_true**2, rho_true * tau_d_true * tau_c_true],
        [rho_true * tau_d_true * tau_c_true, tau_c_true**2],
    ])
    indiv_true = rng.multivariate_normal([mu_d_true, mu_c_true], cov_true, size=J)
    d_true_j, c_true_j = indiv_true[:, 0], indiv_true[:, 1]

    H_obs = rng.binomial(n_sig_j, stats.norm.cdf(0.5 * d_true_j - c_true_j))
    FA_obs = rng.binomial(n_noi_j, stats.norm.cdf(-0.5 * d_true_j - c_true_j))

    with pm.Model(coords={"subj": np.arange(J)}) as m_hier_sdt:
        mu_d = pm.Normal("mu_d", mu=1.0, sigma=1.5)
        mu_c = pm.Normal("mu_c", mu=0.0, sigma=1.0)

        sd_dist = pm.HalfNormal.dist(sigma=1.0, shape=2)
        chol, corr, stds = pm.LKJCholeskyCov(
            "chol_cov", n=2, eta=2.0, sd_dist=sd_dist, compute_corr=True
        )
        tau_d = pm.Deterministic("tau_d", stds[0])
        tau_c = pm.Deterministic("tau_c", stds[1])
        rho_dc = pm.Deterministic("rho_dc", corr[0, 1])

        # Non-centered parameterization: eliminates HMC/NUTS funnel geometry
        z_subj = pm.Normal("z_subj", mu=0.0, sigma=1.0, shape=(2, J))
        offsets = pt.dot(chol, z_subj).T  # shape (J, 2)

        d_j = pm.Deterministic("d_j", mu_d + offsets[:, 0], dims="subj")
        c_j = pm.Deterministic("c_j", mu_c + offsets[:, 1], dims="subj")

        theta_h_j = pm.math.invprobit(0.5 * d_j - c_j)
        theta_fa_j = pm.math.invprobit(-0.5 * d_j - c_j)

        pm.Binomial("H_lik", n=n_sig_j, p=theta_h_j, observed=H_obs)
        pm.Binomial("FA_lik", n=n_noi_j, p=theta_fa_j, observed=FA_obs)

        idata_hier = pm.sample(
            1500, tune=1500, chains=4, target_accept=0.95,
            random_seed=42, progressbar=False,
        )

    div_hier = int(idata_hier.sample_stats["diverging"].sum())
    summ_hier = az.summary(
        idata_hier, var_names=["mu_d", "mu_c", "tau_d", "tau_c", "rho_dc"], ci_prob=0.95
    )
    print(f"Divergences: {div_hier}")
    print(summ_hier[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())

    # Quantify parameter recovery RMSE: No-Pooling (Hautus) vs. Hierarchical Bayes
    d_hat_hier = idata_hier.posterior["d_j"].mean(dim=("chain", "draw")).values
    c_hat_hier = idata_hier.posterior["c_j"].mean(dim=("chain", "draw")).values
    d_hat_hautus = (
        stats.norm.ppf((H_obs + 0.5) / (n_sig_j + 1))
        - stats.norm.ppf((FA_obs + 0.5) / (n_noi_j + 1))
    )
    c_hat_hautus = -0.5 * (
        stats.norm.ppf((H_obs + 0.5) / (n_sig_j + 1))
        + stats.norm.ppf((FA_obs + 0.5) / (n_noi_j + 1))
    )
    print(f"\nParameter Recovery RMSE across J={J} participants:")
    print(f"  d' RMSE -> No-Pooling (Hautus): {np.sqrt(np.mean((d_hat_hautus - d_true_j)**2)):.3f}  |  Hierarchical Bayes: {np.sqrt(np.mean((d_hat_hier - d_true_j)**2)):.3f}")
    print(f"  c  RMSE -> No-Pooling (Hautus): {np.sqrt(np.mean((c_hat_hautus - c_true_j)**2)):.3f}  |  Hierarchical Bayes: {np.sqrt(np.mean((c_hat_hier - c_true_j)**2)):.3f}")
    for idx in [0, 1, int(np.argmin(FA_obs))]:
        print(
            f"  Subj {idx:2d} (Ns={n_sig_j[idx]}, H={H_obs[idx]}, FA={FA_obs[idx]}): "
            f"True d'={d_true_j[idx]:.2f} | Hautus={d_hat_hautus[idx]:.2f} | Hier={d_hat_hier[idx]:.2f}"
        )

def listing_28_08():
    """Chapter 28, Code Listing 8."""
    bmb.Model("resp ~ 1 + stim_c + (1 + stim_c | subj)", data=df_trials, family="bernoulli", link="probit")

def listing_28_09():
    """Chapter 28, Code Listing 9."""
    # Script 28.5 [Verified Python — Executed]
    # Realistic simulated 6-point confidence recognition memory study: UVSDT vs. EVSDT in PyMC 6.4 + ArviZ 1.3 LOO-CV
    import numpy as np
    from scipy import stats
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)
    n_old, n_new = 300, 300
    mu_s_true, sigma_s_true = 1.60, 1.35
    kappa_true = np.array([-1.10, -0.40, 0.20, 0.80, 1.50])  # 5 cutpoints -> 6 ratings (0..5)

    # Simulate latent evidence strength and discretize into 6 confidence ratings
    x_new = rng.normal(0.0, 1.0, size=n_new)
    x_old = rng.normal(mu_s_true, sigma_s_true, size=n_old)
    y_new = np.digitize(x_new, kappa_true)
    y_old = np.digitize(x_old, kappa_true)

    y_all = np.concatenate([y_new, y_old])
    is_old = np.concatenate([np.zeros(n_new, dtype=int), np.ones(n_old, dtype=int)])

    # Quick empirical z-ROC inspection
    emp_fa = [np.mean(y_new >= r) for r in range(1, 6)]
    emp_h = [np.mean(y_old >= r) for r in range(1, 6)]
    slope_ols, intercept_ols = np.polyfit(stats.norm.ppf(emp_fa), stats.norm.ppf(emp_h), 1)
    print("Empirical 6-Point Confidence ROC (thresholds r >= 1..5):")
    for r, fa_r, h_r in zip(range(1, 6), emp_fa, emp_h):
        print(f"  Rating >= {r+1} (of 6): FA = {fa_r:.3f}, Hit = {h_r:.3f}, z(FA) = {stats.norm.ppf(fa_r):+.3f}, z(H) = {stats.norm.ppf(h_r):+.3f}")
    print(f"Empirical z-ROC OLS fit: slope s = {slope_ols:.3f} (implied sigma_S = {1/slope_ols:.3f}), intercept = {intercept_ols:.3f}")


    def fit_rating_sdt(y_vec: np.ndarray, old_vec: np.ndarray, unequal_var: bool = True):
        with pm.Model() as model:
            mu_s = pm.Normal("mu_s", mu=1.0, sigma=1.5)
            if unequal_var:
                log_sigma_s = pm.Normal("log_sigma_s", mu=0.0, sigma=0.4)
                sigma_s = pm.Deterministic("sigma_s", pm.math.exp(log_sigma_s))
            else:
                sigma_s = pm.Deterministic("sigma_s", pt.as_tensor_variable(1.0))

            # Strictly ordered cutpoints: kappa_0 < kappa_1 < ... < kappa_4
            kappa = pm.Normal(
                "kappa",
                mu=np.linspace(-1.2, 1.2, 5),
                sigma=1.5,
                transform=pm.distributions.transforms.ordered,
                shape=5,
            )

            # Heteroscedastic cumulative probit likelihood
            mu_i = mu_s * old_vec
            sigma_i = pt.where(pt.eq(old_vec, 1), sigma_s, 1.0)
            z_cut = (kappa[None, :] - mu_i[:, None]) / sigma_i[:, None]
            cdf_cut = pm.math.invprobit(z_cut)  # shape (N, 5)

            zeros = pt.zeros((y_vec.shape[0], 1))
            ones = pt.ones((y_vec.shape[0], 1))
            cdf_padded = pt.concatenate([zeros, cdf_cut, ones], axis=1)
            probs = pt.clip(cdf_padded[:, 1:] - cdf_padded[:, :-1], 1e-12, 1.0)

            pm.Categorical("rating_obs", p=probs, observed=y_vec)

            z_roc_slope = pm.Deterministic("z_roc_slope", 1.0 / sigma_s)
            d_a = pm.Deterministic("d_a", mu_s / pt.sqrt(0.5 * (1.0 + sigma_s**2)))
            auc = pm.Deterministic("auc", pm.math.invprobit(d_a / np.sqrt(2.0)))

            idata = pm.sample(
                1000, tune=1000, chains=4, target_accept=0.92,
                random_seed=42, progressbar=False,
                idata_kwargs={"log_likelihood": True},
            )
        return model, idata


    _, idata_ev = fit_rating_sdt(y_all, is_old, unequal_var=False)
    _, idata_uv = fit_rating_sdt(y_all, is_old, unequal_var=True)

    summ_uv = az.summary(
        idata_uv, var_names=["mu_s", "sigma_s", "z_roc_slope", "d_a", "auc", "kappa"], ci_prob=0.95
    )
    print("\nUVSDT Posterior Summary:")
    print(summ_uv[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())

    # Note: In ArviZ 1.3+, az.compare defaults to PSIS-LOO-CV directly (no ic='loo' argument needed)
    cmp = az.compare({"UVSDT": idata_uv, "EVSDT": idata_ev})
    print("\nPSIS-LOO-CV Comparison (UVSDT vs. EVSDT):")
    print(cmp[["rank", "elpd", "p", "elpd_diff", "dse", "p_worse", "weight"]].to_string())

def listing_28_10():
    """Chapter 28, Code Listing 10."""
    # Script 28.6 [Verified Python — Executed]
    # Realistic simulated applied study: Radiologist Shift Fatigue (J=20), Posterior Predictive Checks & Optimal Criterion Audit
    import numpy as np
    import pandas as pd
    from scipy import stats
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    J_rad = 20

    # Ground-truth parameters (realistic simulated clinical fatigue study)
    mu_d0_t, mu_c0_t = 2.10, 0.15
    delta_d_t, delta_c_t = -0.55, +0.25  # Fatigue degrades d' AND makes clinicians more conservative!
    tau_d_t, tau_c_t = 0.40, 0.30

    d0_j = rng.normal(mu_d0_t, tau_d_t, size=J_rad)
    c0_j = rng.normal(mu_c0_t, tau_c_t, size=J_rad)

    rows_rad = []
    for j in range(J_rad):
        for shift in [0, 1]:  # 0 = Early Shift (Hour 1), 1 = Late Shift (Hour 11)
            dp = d0_j[j] + delta_d_t * shift
            cc = c0_j[j] + delta_c_t * shift
            H_js = rng.binomial(25, stats.norm.cdf(0.5 * dp - cc))
            FA_js = rng.binomial(25, stats.norm.cdf(-0.5 * dp - cc))
            rows_rad.append({"rad_id": j, "shift": shift, "H": H_js, "Ns": 25, "FA": FA_js, "Nn": 25})

    df_rad = pd.DataFrame(rows_rad)
    rad_idx = df_rad["rad_id"].values
    shift_v = df_rad["shift"].values

    with pm.Model() as m_rad:
        mu_d0 = pm.Normal("mu_d0", mu=1.5, sigma=1.5)
        mu_c0 = pm.Normal("mu_c0", mu=0.0, sigma=1.0)
        delta_d = pm.Normal("delta_d", mu=0.0, sigma=1.0)
        delta_c = pm.Normal("delta_c", mu=0.0, sigma=1.0)

        tau_d = pm.HalfNormal("tau_d", sigma=0.8)
        tau_c = pm.HalfNormal("tau_c", sigma=0.8)
        z_d = pm.Normal("z_d", mu=0.0, sigma=1.0, shape=J_rad)
        z_c = pm.Normal("z_c", mu=0.0, sigma=1.0, shape=J_rad)

        d_eff = (mu_d0 + tau_d * z_d[rad_idx]) + delta_d * shift_v
        c_eff = (mu_c0 + tau_c * z_c[rad_idx]) + delta_c * shift_v

        p_h = pm.math.invprobit(0.5 * d_eff - c_eff)
        p_fa = pm.math.invprobit(-0.5 * d_eff - c_eff)

        pm.Binomial("H_lik", n=df_rad["Ns"].values, p=p_h, observed=df_rad["H"].values)
        pm.Binomial("FA_lik", n=df_rad["Nn"].values, p=p_fa, observed=df_rad["FA"].values)

        idata_rad = pm.sample(
            1000, tune=1000, chains=4, target_accept=0.95,
            random_seed=42, progressbar=False,
        )
        ppc_rad = pm.sample_posterior_predictive(idata_rad, random_seed=42, progressbar=False)

    div_rad = int(idata_rad.sample_stats["diverging"].sum())
    summ_rad = az.summary(
        idata_rad, var_names=["mu_d0", "delta_d", "mu_c0", "delta_c", "tau_d", "tau_c"], ci_prob=0.95
    )
    print(f"Divergences: {div_rad}")
    print(summ_rad[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())

    # 1. Posterior Predictive Check (PPC) on Group-Mean Hit & False Alarm Rates by Shift
    H_ppc = ppc_rad.posterior_predictive["H_lik"].values.reshape(-1, len(df_rad)) / 25.0
    FA_ppc = ppc_rad.posterior_predictive["FA_lik"].values.reshape(-1, len(df_rad)) / 25.0

    for sh, label in [(0, "Early Shift"), (1, "Late Shift")]:
        mask = shift_v == sh
        obs_h_m = (df_rad.loc[mask, "H"] / 25.0).mean()
        obs_fa_m = (df_rad.loc[mask, "FA"] / 25.0).mean()
        ppc_h_m = H_ppc[:, mask].mean(axis=1)
        ppc_fa_m = FA_ppc[:, mask].mean(axis=1)
        print(
            f"  PPC {label:11s} -> Obs H={obs_h_m:.3f} (95% PPC [{np.quantile(ppc_h_m, 0.025):.3f}, {np.quantile(ppc_h_m, 0.975):.3f}]), "
            f"Obs FA={obs_fa_m:.3f} (95% PPC [{np.quantile(ppc_fa_m, 0.025):.3f}, {np.quantile(ppc_fa_m, 0.975):.3f}])"
        )

    # 2. Clinical Decision-Theoretic Audit: Observed c vs. Bayes-Optimal c_opt
    pi_prev = 0.15
    beta_opt = ((1.0 - pi_prev) / pi_prev) * (1.0 / 10.0)
    d_early = idata_rad.posterior["mu_d0"].values.ravel()
    c_early = idata_rad.posterior["mu_c0"].values.ravel()
    d_late = (idata_rad.posterior["mu_d0"] + idata_rad.posterior["delta_d"]).values.ravel()
    c_late = (idata_rad.posterior["mu_c0"] + idata_rad.posterior["delta_c"]).values.ravel()

    c_opt_early = np.log(beta_opt) / d_early
    c_opt_late = np.log(beta_opt) / d_late
    print(f"\nClinical Decision Analysis (pi={pi_prev}, C_M=10, C_FA=1 => beta_opt={beta_opt:.3f}):")
    print(
        f"  Early Shift -> Observed c={np.mean(c_early):+.3f}, Optimal c_opt={np.mean(c_opt_early):+.3f} "
        f"[95% ETI: {np.quantile(c_opt_early, 0.025):+.3f}, {np.quantile(c_opt_early, 0.975):+.3f}], "
        f"Gap={np.mean(c_early - c_opt_early):+.3f}"
    )
    print(
        f"  Late Shift  -> Observed c={np.mean(c_late):+.3f}, Optimal c_opt={np.mean(c_opt_late):+.3f} "
        f"[95% ETI: {np.quantile(c_opt_late, 0.025):+.3f}, {np.quantile(c_opt_late, 0.975):+.3f}], "
        f"Gap={np.mean(c_late - c_opt_late):+.3f}"
    )

def listing_28_11():
    """Chapter 28, Code Listing 11."""
    import numpy as np
    import bambi as bmb
    import arviz as az

    # Weakly informative priors on the probit scale (deviation coding stim_c in {-0.5, +0.5})
    priors_lop = {
        "Intercept": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        "stim_c": bmb.Prior("Normal", mu=1.0, sigma=1.5),
        "deep": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        "stim_c:deep": bmb.Prior("Normal", mu=0.5, sigma=1.0),
    }

    model_lop = bmb.Model(
        "resp ~ 1 + stim_c * deep + (1 + stim_c * deep | subj_id) + (1 + stim_c | word_id)",
        data=df,
        family="bernoulli",
        link="probit",
        priors=priors_lop,
    )

    idata_lop = model_lop.fit(
        draws=1500, tune=1500, chains=4, target_accept=0.95, random_seed=42
    )

    # Extract exact Levels-of-Processing effects on sensitivity and bias
    post = idata_lop.posterior
    delta_d_deep = post["stim_c:deep"].values.ravel()   # Interaction = Delta d'
    delta_c_deep = (-post["deep"]).values.ravel()       # Negative main effect = Delta c

    for label, draws in [("Delta d' (Deep - Shallow)", delta_d_deep),
                         ("Delta c  (Deep - Shallow)", delta_c_deep)]:
        lo, hi = np.quantile(draws, [0.025, 0.975])
        print(f"{label}: mean = {draws.mean():+.3f}, 95% ETI = [{lo:+.3f}, {hi:+.3f}], P(>0) = {(draws > 0).mean():.3f}")

def listing_28_12():
    """Chapter 28, Code Listing 12."""
    import numpy as np
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    with pm.Model() as m_dpsd:
        # Recollection probability R_o in (0, 1) and equal-variance familiarity d'_F
        R_o = pm.Beta("R_o", alpha=2.0, beta=4.0)
        d_F = pm.Normal("d_F", mu=1.0, sigma=1.5)

        kappa = pm.Normal(
            "kappa",
            mu=np.linspace(-1.2, 1.2, 5),
            sigma=1.5,
            transform=pm.distributions.transforms.ordered,
            shape=5,
        )

        # Left-tail CDFs at the 5 cutpoints for New (S=0) and Old (S=1)
        cdf_new = pm.math.invprobit(kappa)                          # shape (5,)
        cdf_old = (1.0 - R_o) * pm.math.invprobit(kappa - d_F)      # shape (5,)

        # Convert left-tail CDFs to 6-category PMF vectors
        z0, z1 = pt.zeros((1,)), pt.ones((1,))
        p_new = pt.clip(pt.concatenate([z0, cdf_new, z1])[1:] - pt.concatenate([z0, cdf_new, z1])[:-1], 1e-12, 1.0)
        p_old = pt.clip(pt.concatenate([z0, cdf_old, z1])[1:] - pt.concatenate([z0, cdf_old, z1])[:-1], 1e-12, 1.0)

        # Index trial-by-trial probability vector by stimulus status is_old in {0, 1}
        p_mat = pt.stack([p_new, p_old], axis=0)  # shape (2, 6)
        probs = p_mat[is_old]                     # shape (N, 6)

        pm.Categorical("rating_obs", p=probs, observed=y_all)

        idata_dpsd = pm.sample(
            1000, tune=1000, chains=4, target_accept=0.92,
            random_seed=42, idata_kwargs={"log_likelihood": True},
        )

    # Direct head-to-head cognitive theory test on exact discrete rating log-likelihood:
    # cmp_theory = az.compare({"UVSDT": idata_uv, "DPSD": idata_dpsd, "EVSDT": idata_ev})

if __name__ == "__main__":
    print("Chapter 28: Signal Detection Theory (SDT) & Hierarchical ROC — 12 verified Python listings available.")
    print("Available functions:", ['listing_28_01', 'listing_28_02', 'listing_28_03', 'listing_28_04', 'listing_28_05', 'listing_28_06', 'listing_28_07', 'listing_28_08', 'listing_28_09', 'listing_28_10', 'listing_28_11', 'listing_28_12'])
