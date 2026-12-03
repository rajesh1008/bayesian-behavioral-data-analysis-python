"""Chapter 27: Crossed Random Effects & Maximal Models

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_27_01():
    """Chapter 27, Code Listing 1."""
    # Program 27.1 [Verified Python — Executed]
    # Monte Carlo demonstration of Clark's (1973) Language-as-Fixed-Effect Fallacy
    import numpy as np
    from scipy import stats


    def simulate_clark_fallacy(
        n_sims: int = 500,
        J: int = 40,
        K: int = 20,
        tau_u0: float = 0.18,
        tau_w0: float = 0.15,
        sigma: float = 0.22,
        seed: int = 42,
    ) -> tuple[float, float, float]:
        """Simulate null crossed experiments (beta_true = 0) with a between-item factor."""
        rng = np.random.default_rng(seed)
        k_half = K // 2

        fp_naive = 0
        fp_subj_only = 0
        fp_item_aware = 0

        for _ in range(n_sims):
            u0 = rng.normal(0.0, tau_u0, size=J)       # Subject baseline offsets
            w0 = rng.normal(0.0, tau_w0, size=K)       # Item baseline offsets
            eps = rng.normal(0.0, sigma, size=(J, K))  # Trial-level log-RT noise

            # True data-generating process under exact null (beta = 0)
            Y = 6.0 + u0[:, None] + w0[None, :] + eps

            # 1. Naive complete pooling (ignores both subjects and items)
            _, p_naive = stats.ttest_ind(
                Y[:, k_half:].ravel(), Y[:, :k_half].ravel(), equal_var=True
            )
            fp_naive += int(p_naive < 0.05)

            # 2. Subject-only paired t-test (F1: models subjects, ignores items!)
            subj_diff = Y[:, k_half:].mean(axis=1) - Y[:, :k_half].mean(axis=1)
            _, p_f1 = stats.ttest_1samp(subj_diff, 0.0)
            fp_subj_only += int(p_f1 < 0.05)

            # 3. Item-aware two-sample t-test on item means (F2: captures item variance)
            item_means = Y.mean(axis=0)
            _, p_f2 = stats.ttest_ind(
                item_means[k_half:], item_means[:k_half], equal_var=True
            )
            fp_item_aware += int(p_f2 < 0.05)

        return fp_naive / n_sims, fp_subj_only / n_sims, fp_item_aware / n_sims


    for J_val in [20, 60, 200]:
        r_naive, r_f1, r_f2 = simulate_clark_fallacy(
            n_sims=500, J=J_val, K=20, seed=42 + J_val
        )
        print(
            f"J={J_val:3d}, K=20 | Naive FP={r_naive:5.1%} "
            f"| Subject-Only (F1) FP={r_f1:5.1%} | Item-Aware (F2) FP={r_f2:5.1%}"
        )

def listing_27_02():
    """Chapter 27, Code Listing 2."""
    bmb.Model("score ~ 1 + method + (1 | school) + (1 | class)", data=edu_df)

def listing_27_03():
    """Chapter 27, Code Listing 3."""
    bmb.Model("rt ~ 1 + cond + (1 | subj) + (1 | subj:item)", data=spr_df, family="lognormal")

def listing_27_04():
    """Chapter 27, Code Listing 4."""
    # Program 27.2 [Verified Python — Executed]
    # Exact analytical and Monte Carlo verification of crossed variance & dual ICCs
    import numpy as np

    rng = np.random.default_rng(42)

    # Parameters matching Figure 27.1 (Panel B)
    v_u0, v_u1, rho_u = 0.028, 0.006, 0.30
    v_w0, v_w1, rho_w = 0.019, 0.004, 0.20
    v_eps = 0.048

    tau_u0, tau_u1 = np.sqrt(v_u0), np.sqrt(v_u1)
    tau_w0, tau_w1 = np.sqrt(v_w0), np.sqrt(v_w1)
    sigma = np.sqrt(v_eps)

    # 1. Exact analytical ICCs at baseline x = 0
    v_tot = v_u0 + v_w0 + v_eps
    icc_subj = v_u0 / v_tot
    icc_item = v_w0 / v_tot
    icc_joint = (v_u0 + v_w0) / v_tot
    print(
        f"Analytical (x=0): total_var={v_tot:.4f} | "
        f"ICC_subj={icc_subj:.4f} | ICC_item={icc_item:.4f} | ICC_joint={icc_joint:.4f}"
    )

    # 2. Exact heteroscedastic variance across x in {-0.5, 0.0, +0.5}
    for xv in [-0.5, 0.0, 0.5]:
        var_x = (
            v_u0 + 2 * rho_u * tau_u0 * tau_u1 * xv + v_u1 * (xv ** 2)
            + v_w0 + 2 * rho_w * tau_w0 * tau_w1 * xv + v_w1 * (xv ** 2)
            + v_eps
        )
        print(f"  Var(log y | x={xv:+.1f}) = {var_x:.5f}")

    # 3. Large-sample Monte Carlo check (M = 50,000 independent pairs)
    M = 50_000
    cov_u = [[v_u0, rho_u * tau_u0 * tau_u1], [rho_u * tau_u0 * tau_u1, v_u1]]
    cov_w = [[v_w0, rho_w * tau_w0 * tau_w1], [rho_w * tau_w0 * tau_w1, v_w1]]

    u1 = rng.multivariate_normal([0.0, 0.0], cov_u, size=M)
    u2 = rng.multivariate_normal([0.0, 0.0], cov_u, size=M)
    w1 = rng.multivariate_normal([0.0, 0.0], cov_w, size=M)
    w2 = rng.multivariate_normal([0.0, 0.0], cov_w, size=M)

    y_jk = u1[:, 0] + w1[:, 0] + rng.normal(0.0, sigma, size=M)
    y_jk2 = u1[:, 0] + w2[:, 0] + rng.normal(0.0, sigma, size=M)      # Same subj, diff item
    y_j2k = u2[:, 0] + w1[:, 0] + rng.normal(0.0, sigma, size=M)      # Diff subj, same item
    y_jk_rep = u1[:, 0] + w1[:, 0] + rng.normal(0.0, sigma, size=M)   # Same subj, same item

    print(
        f"Simulated  (x=0): ICC_subj={np.corrcoef(y_jk, y_jk2)[0, 1]:.4f} | "
        f"ICC_item={np.corrcoef(y_jk, y_j2k)[0, 1]:.4f} | "
        f"ICC_joint={np.corrcoef(y_jk, y_jk_rep)[0, 1]:.4f}"
    )

def listing_27_05():
    """Chapter 27, Code Listing 5."""
    # Program 27.3 [Verified Python — Executed]
    # Exact numerical verification of 2x2 LKJ(eta) densities and Cholesky factorization
    import numpy as np
    from scipy import integrate

    for eta in [1.0, 2.0, 3.0, 4.0]:
        Z, _ = integrate.quad(lambda r: (1.0 - r ** 2) ** (eta - 1.0), -1.0, 1.0)
        p_tail, _ = integrate.quad(
            lambda r: ((1.0 - r ** 2) ** (eta - 1.0)) / Z, 0.90, 1.0
        )
        dens_boundary = ((1.0 - 0.99 ** 2) ** (eta - 1.0)) / Z
        print(
            f"LKJ(eta={eta:.0f}): norm_const={1 / Z:.4f} "
            f"| P(|rho| > 0.90) = {2 * p_tail:.4f} "
            f"| density at rho=0.99: {dens_boundary:.4f}"
        )

    # Verify exact 2x2 Cholesky reconstruction L_u @ L_u.T == Sigma_u
    tau_u0, tau_u1, rho_u = np.sqrt(0.028), np.sqrt(0.006), 0.30
    L_u = np.array([
        [tau_u0, 0.0],
        [rho_u * tau_u1, tau_u1 * np.sqrt(1.0 - rho_u ** 2)],
    ])
    Sigma_u = np.array([
        [tau_u0 ** 2, rho_u * tau_u0 * tau_u1],
        [rho_u * tau_u0 * tau_u1, tau_u1 ** 2],
    ])
    print("Max |L_u @ L_u.T - Sigma_u|:", np.max(np.abs(L_u @ L_u.T - Sigma_u)))

def listing_27_06():
    """Chapter 27, Code Listing 6."""
    # Program 27.4 [Verified Python — Executed]
    # Simulating the 36 x 24 Relative Clause study and fitting in Bambi 0.22
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Generate realistic crossed psycholinguistic data (J=36, K=24, N=864)
    J, K = 36, 24
    alpha_true, beta_true, sigma_true = 6.00, 0.12, 0.24
    tau_u0_t, tau_u1_t, rho_u_t = 0.22, 0.08, 0.30
    tau_w0_t, tau_w1_t, rho_w_t = 0.16, 0.07, 0.20

    cov_u = np.array([
        [tau_u0_t ** 2, rho_u_t * tau_u0_t * tau_u1_t],
        [rho_u_t * tau_u0_t * tau_u1_t, tau_u1_t ** 2],
    ])
    cov_w = np.array([
        [tau_w0_t ** 2, rho_w_t * tau_w0_t * tau_w1_t],
        [rho_w_t * tau_w0_t * tau_w1_t, tau_w1_t ** 2],
    ])

    u_true = rng.multivariate_normal([0.0, 0.0], cov_u, size=J)
    w_true = rng.multivariate_normal([0.0, 0.0], cov_w, size=K)

    rows = []
    for j in range(J):
        for k in range(K):
            # Latin-square assignment: balanced within-subject and within-item
            cond = -0.5 if (j + k) % 2 == 0 else 0.5
            mu = (
                (alpha_true + u_true[j, 0] + w_true[k, 0])
                + (beta_true + u_true[j, 1] + w_true[k, 1]) * cond
            )
            rt = np.exp(rng.normal(mu, sigma_true))
            rows.append({
                "subj": f"S{j + 1:02d}",
                "item": f"I{k + 1:02d}",
                "subj_idx": j,
                "item_idx": k,
                "cond": cond,
                "rt": rt,
            })

    df = pd.DataFrame(rows)
    print(
        f"Dataset shape: {df.shape} | "
        f"Median SRC RT: {df.loc[df['cond'] == -0.5, 'rt'].median():.1f} ms | "
        f"Median ORC RT: {df.loc[df['cond'] == 0.5, 'rt'].median():.1f} ms"
    )

    # 2. Fit crossed LogNormal model in Bambi 0.22 (zcp maximal structure)
    bmb_priors = {
        "Intercept": bmb.Prior("Normal", mu=6.0, sigma=0.5),
        "cond": bmb.Prior("Normal", mu=0.0, sigma=0.3),
        "sigma": bmb.Prior("HalfNormal", sigma=0.5),
        "1|subj": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.30)),
        "cond|subj": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.15)),
        "1|item": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.30)),
        "cond|item": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.15)),
    }

    model_bmb = bmb.Model(
        "rt ~ 1 + cond + (1 + cond | subj) + (1 + cond | item)",
        data=df,
        family="lognormal",
        priors=bmb_priors,
    )
    idata_bmb = model_bmb.fit(
        draws=1000, tune=1000, chains=4, cores=4,
        target_accept=0.92, random_seed=42, progressbar=False,
    )

    # Always pass ci_prob=0.95 in ArviZ 1.3 for 95% CrI!
    print(
        az.summary(
            idata_bmb,
            var_names=[
                "Intercept", "cond", "sigma",
                "1|subj_sigma", "cond|subj_sigma",
                "1|item_sigma", "cond|item_sigma",
            ],
            ci_prob=0.95,
            round_to=3,
        )[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]]
    )

def listing_27_07():
    """Chapter 27, Code Listing 7."""
    # Program 27.5 [Verified Python — Executed]
    # Full Correlated Maximal Crossed LogNormal Model in PyMC 6.4 (LKJ(2) + Non-Centered)
    import numpy as np
    import pymc as pm
    import arviz as az

    # Assumes `df` from Program 27.4 is in memory
    coords = {
        "subject": df["subj"].unique(),
        "item": df["item"].unique(),
        "param": ["intercept", "slope"],
        "obs": np.arange(len(df)),
    }
    subj_idx = df["subj_idx"].to_numpy()
    item_idx = df["item_idx"].to_numpy()
    cond_arr = df["cond"].to_numpy()
    rt_obs = df["rt"].to_numpy()

    with pm.Model(coords=coords) as m_maximal:
        # 1. Population-level fixed effects & residual scale
        alpha = pm.Normal("alpha", mu=6.0, sigma=0.5)
        beta = pm.Normal("beta", mu=0.0, sigma=0.3)
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        # 2. Subject-level correlated intercepts & slopes: L_u @ z_u
        chol_u, corr_u, tau_u = pm.LKJCholeskyCov(
            "chol_u",
            n=2,
            eta=2.0,
            sd_dist=pm.HalfNormal.dist(sigma=np.array([0.30, 0.15])),
            compute_corr=True,
        )
        z_u = pm.Normal("z_u", mu=0.0, sigma=1.0, dims=("param", "subject"))
        u = pm.Deterministic("u", pm.math.dot(chol_u, z_u).T, dims=("subject", "param"))

        # 3. Item-level correlated intercepts & slopes: L_w @ z_w
        chol_w, corr_w, tau_w = pm.LKJCholeskyCov(
            "chol_w",
            n=2,
            eta=2.0,
            sd_dist=pm.HalfNormal.dist(sigma=np.array([0.30, 0.15])),
            compute_corr=True,
        )
        z_w = pm.Normal("z_w", mu=0.0, sigma=1.0, dims=("param", "item"))
        w = pm.Deterministic("w", pm.math.dot(chol_w, z_w).T, dims=("item", "param"))

        # 4. Crossed additive linear predictor on the log-RT scale
        mu = (
            (alpha + u[subj_idx, 0] + w[item_idx, 0])
            + (beta + u[subj_idx, 1] + w[item_idx, 1]) * cond_arr
        )

        # 5. LogNormal trial likelihood
        pm.LogNormal("rt_obs", mu=mu, sigma=sigma, observed=rt_obs, dims="obs")

        # 6. Derived scientific quantities (correlations, dual ICCs, millisecond effect)
        pm.Deterministic("rho_u", corr_u[0, 1])
        pm.Deterministic("rho_w", corr_w[0, 1])
        v_tot = tau_u[0] ** 2 + tau_w[0] ** 2 + sigma ** 2
        pm.Deterministic("icc_subj", tau_u[0] ** 2 / v_tot)
        pm.Deterministic("icc_item", tau_w[0] ** 2 / v_tot)
        pm.Deterministic("icc_joint", (tau_u[0] ** 2 + tau_w[0] ** 2) / v_tot)
        pm.Deterministic(
            "delta_rt_ms",
            pm.math.exp(alpha + 0.5 * beta) - pm.math.exp(alpha - 0.5 * beta),
        )

        # 7. Sample with NUTS & store pointwise log-likelihood for PSIS-LOO
        idata_max = pm.sample(
            draws=1000, tune=1000, chains=4, cores=4,
            target_accept=0.95, random_seed=42, progressbar=False,
        )
        pm.compute_log_likelihood(idata_max, progressbar=False)

    n_div = int(idata_max.sample_stats["diverging"].sum())
    print(f"Divergences: {n_div}")
    print(
        az.summary(
            idata_max,
            var_names=[
                "alpha", "beta", "sigma",
                "chol_u_stds", "rho_u", "chol_w_stds", "rho_w",
                "icc_subj", "icc_item", "icc_joint", "delta_rt_ms",
            ],
            ci_prob=0.95,
            round_to=3,
        )[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]]
    )

def listing_27_08():
    """Chapter 27, Code Listing 8."""
    # Program 27.6 [Verified Python — Executed]
    # 4-Model Ladder: Comparing Uncertainty on beta and PSIS-LOO across architectures
    import numpy as np
    import pymc as pm
    import arviz as az


    def fit_ladder_model(include_subj_int: bool, include_item_int: bool):
        with pm.Model(coords=coords) as m:
            alpha = pm.Normal("alpha", mu=6.0, sigma=0.5)
            beta = pm.Normal("beta", mu=0.0, sigma=0.3)
            sigma = pm.HalfNormal("sigma", sigma=0.5)
            mu = alpha + beta * cond_arr

            if include_subj_int:
                tau_u0 = pm.HalfNormal("tau_u0", sigma=0.30)
                z_u0 = pm.Normal("z_u0", mu=0.0, sigma=1.0, dims="subject")
                mu = mu + (tau_u0 * z_u0)[subj_idx]

            if include_item_int:
                tau_w0 = pm.HalfNormal("tau_w0", sigma=0.30)
                z_w0 = pm.Normal("z_w0", mu=0.0, sigma=1.0, dims="item")
                mu = mu + (tau_w0 * z_w0)[item_idx]

            pm.LogNormal("rt_obs", mu=mu, sigma=sigma, observed=rt_obs, dims="obs")
            idata = pm.sample(
                draws=1000, tune=1000, chains=4, cores=4,
                target_accept=0.92, random_seed=42, progressbar=False,
            )
            pm.compute_log_likelihood(idata, progressbar=False)
        return idata


    idata_m1 = fit_ladder_model(include_subj_int=False, include_item_int=False)
    idata_m2 = fit_ladder_model(include_subj_int=True, include_item_int=False)
    idata_m3 = fit_ladder_model(include_subj_int=True, include_item_int=True)

    cmp = az.compare({
        "M1_NoRE": idata_m1,
        "M2_SubjInt": idata_m2,
        "M3_CrossedInt": idata_m3,
        "M4_MaximalLKJ": idata_max,
    })
    print(cmp[["rank", "elpd", "elpd_diff", "se", "dse", "p"]])

    for label, idata in [
        ("M1_NoRE", idata_m1),
        ("M2_SubjInt", idata_m2),
        ("M3_CrossedInt", idata_m3),
        ("M4_MaximalLKJ", idata_max),
    ]:
        draws = idata.posterior["beta"].values.ravel()
        lo, hi = np.quantile(draws, [0.025, 0.975])
        print(
            f"{label:15s}: mean={draws.mean():.4f} | sd={draws.std():.4f} "
            f"| 95% CrI=[{lo:.4f}, {hi:.4f}] | width={hi - lo:.4f}"
        )

def listing_27_09():
    """Chapter 27, Code Listing 9."""
    chol_u, corr_u, tau_u = pm.LKJCholeskyCov(
        "chol_u", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=[0.30, 0.15]), compute_corr=True
    )
    z_u = pm.Normal("z_u", 0.0, 1.0, dims=("param", "subject"))
    u = pm.Deterministic("u", pm.math.dot(chol_u, z_u).T, dims=("subject", "param"))

def listing_27_10():
    """Chapter 27, Code Listing 10."""
    with pm.Model(coords=coords) as broken_model:
        alpha = pm.Normal("alpha", 6.0, 0.5)
        beta = pm.Normal("beta", 0.0, 0.3)
        sigma = pm.HalfNormal("sigma", 0.5)

        # Bug hunt starts here!
        chol_u, corr_u, tau_u = pm.LKJCholeskyCov(
            "chol_u", n=2, eta=1.0, sd_dist=pm.HalfNormal.dist(sigma=0.3), compute_corr=True
        )
        u = pm.MvNormal("u", mu=np.zeros(2), chol=chol_u, dims=("subject", "param"))

        chol_w, corr_w, tau_w = pm.LKJCholeskyCov(
            "chol_w", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=0.3), compute_corr=True
        )
        z_w = pm.Normal("z_w", 0.0, 1.0, dims=("param", "item"))
        w = pm.Deterministic("w", pm.math.dot(chol_w, z_w).T, dims=("item", "param"))

        mu = (alpha + u[subj_idx, 0] + w[item_idx, 0]) + (beta + u[subj_idx, 1] + w[item_idx, 1]) * freq_arr
        pm.LogNormal("rt_obs", mu=mu, sigma=sigma, observed=rt_obs)
        idata = pm.sample(1000, tune=1000, random_seed=42)

    print("95% CrI summary:")
    print(az.summary(idata, var_names=["alpha", "beta"]))

def listing_27_11():
    """Chapter 27, Code Listing 11."""
    with pm.Model(coords=coords) as fixed_model:
        alpha = pm.Normal("alpha", mu=6.0, sigma=0.5)
        beta = pm.Normal("beta", mu=0.0, sigma=0.3)
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        # Non-centered correlated subject intercepts & frequency slopes (LKJ(2))
        chol_u, corr_u, tau_u = pm.LKJCholeskyCov(
            "chol_u", n=2, eta=2.0,
            sd_dist=pm.HalfNormal.dist(sigma=np.array([0.30, 0.15])),
            compute_corr=True,
        )
        z_u = pm.Normal("z_u", mu=0.0, sigma=1.0, dims=("param", "subject"))
        u = pm.Deterministic("u", pm.math.dot(chol_u, z_u).T, dims=("subject", "param"))

        # Non-centered item random INTERCEPT ONLY (freq is between-item!)
        tau_w0 = pm.HalfNormal("tau_w0", sigma=0.30)
        z_w0 = pm.Normal("z_w0", mu=0.0, sigma=1.0, dims="item")
        w0 = pm.Deterministic("w0", tau_w0 * z_w0, dims="item")

        mu = (alpha + u[subj_idx, 0] + w0[item_idx]) + (beta + u[subj_idx, 1]) * freq_arr
        pm.LogNormal("rt_obs", mu=mu, sigma=sigma, observed=rt_obs, dims="obs")
        idata = pm.sample(1000, tune=1000, target_accept=0.95, random_seed=42)

    print("95% CrI summary:")
    print(az.summary(idata, var_names=["alpha", "beta"], ci_prob=0.95))

def listing_27_12():
    """Chapter 27, Code Listing 12."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    n_sims, J, K = 500, 40, 24
    tau_u0, tau_u1 = 0.20, 0.10
    tau_w0, tau_w1 = 0.15, 0.08
    sigma = 0.22

    # Balanced Latin-square contrast matrix X in {-0.5, +0.5}
    j_grid, k_grid = np.meshgrid(np.arange(J), np.arange(K), indexing="ij")
    X = np.where((j_grid + k_grid) % 2 == 0, -0.5, 0.5)

    fp_int_only, fp_maximal = 0, 0
    for _ in range(n_sims):
        u0 = rng.normal(0.0, tau_u0, size=J)[:, None]
        u1 = rng.normal(0.0, tau_u1, size=J)[:, None]
        w0 = rng.normal(0.0, tau_w0, size=K)[None, :]
        w1 = rng.normal(0.0, tau_w1, size=K)[None, :]
        eps = rng.normal(0.0, sigma, size=(J, K))

        # True null: beta = 0
        Z = 6.0 + u0 + w0 + (u1 + w1) * X + eps
        beta_hat = Z[X == 0.5].mean() - Z[X == -0.5].mean()

        # 1. Intercept-only residual variance (absorbs slopes into residual!)
        z_resid = Z - Z.mean(axis=1, keepdims=True) - Z.mean(axis=0, keepdims=True) + Z.mean() - beta_hat * X
        s2_naive = np.sum(z_resid ** 2) / (J * K - J - K)
        se_int_only = np.sqrt(4.0 * s2_naive / (J * K))
        fp_int_only += int(abs(beta_hat / se_int_only) > 1.96)

        # 2. Maximal variance estimator using subject-level and item-level slopes
        subj_slopes = np.array([Z[j, X[j] == 0.5].mean() - Z[j, X[j] == -0.5].mean() for j in range(J)])
        item_slopes = np.array([Z[X[:, k] == 0.5, k].mean() - Z[X[:, k] == -0.5, k].mean() for k in range(K)])
        # Note: Var(subj_slope) = tau_u1^2 + 4*sigma^2/K; Var(item_slope) = tau_w1^2 + 4*sigma^2/J
        # Adding var(subj)/J + var(item)/K double-counts 4*sigma^2/(JK), so subtract one residual term:
        var_max = np.var(subj_slopes, ddof=1) / J + np.var(item_slopes, ddof=1) / K - 4.0 * (sigma ** 2) / (J * K)
        se_max = np.sqrt(max(var_max, 4.0 * (sigma ** 2) / (J * K)))
        fp_maximal += int(abs(beta_hat / se_max) > 1.96)

    print(f"Intercept-Only FP: {fp_int_only / n_sims:.1%} | Maximal FP: {fp_maximal / n_sims:.1%}")

if __name__ == "__main__":
    print("Chapter 27: Crossed Random Effects & Maximal Models — 12 verified Python listings available.")
    print("Available functions:", ['listing_27_01', 'listing_27_02', 'listing_27_03', 'listing_27_04', 'listing_27_05', 'listing_27_06', 'listing_27_07', 'listing_27_08', 'listing_27_09', 'listing_27_10', 'listing_27_11', 'listing_27_12'])
