"""Chapter 26: Longitudinal Learning Curves & Gaussian Processes

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_26_01():
    """Chapter 26, Code Listing 1."""
    # Script 26.1 [Verified Python — Executed]:
    # Demonstrating Effective Sample Size Collapse & Credible Interval Undercoverage
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    def simulate_ar1(T: int, phi: float, sigma_stat: float, rng: np.random.Generator) -> np.ndarray:
        """Simulate a stationary zero-mean AR(1) residual sequence of length T."""
        sigma_u = sigma_stat * np.sqrt(1.0 - phi**2)
        eps = np.empty(T)
        eps[0] = rng.normal(0.0, sigma_stat)
        for t in range(1, T):
            eps[t] = phi * eps[t - 1] + rng.normal(0.0, sigma_u)
        return eps

    def empirical_acf_lag1(x: np.ndarray) -> float:
        xc = x - np.mean(x)
        return float(np.sum(xc[1:] * xc[:-1]) / np.sum(xc**2))

    T = 200
    x_block = np.concatenate([np.zeros(T // 2), np.ones(T // 2)])  # Blocked A/B design
    sigma_stat = 50.0
    n_sims = 500

    for phi in [0.0, 0.40, 0.70]:
        naive_covers = 0
        r1_vals = []
        beta_hats = []
        naive_ses = []
        for _ in range(n_sims):
            y = 400.0 + 0.0 * x_block + simulate_ar1(T, phi, sigma_stat, rng)
            # Closed-form flat-prior Bayesian Normal posterior (= OLS for uninformative prior)
            y0, y1 = y[: T // 2], y[T // 2 :]
            beta_hat = np.mean(y1) - np.mean(y0)
            resid = np.concatenate([y0 - np.mean(y0), y1 - np.mean(y1)])
            s2 = np.sum(resid**2) / (T - 2)
            se_naive = np.sqrt(s2 * (2.0 / (T // 2)))
            lo, hi = beta_hat - 1.96 * se_naive, beta_hat + 1.96 * se_naive
            if lo <= 0.0 <= hi:
                naive_covers += 1
            r1_vals.append(empirical_acf_lag1(resid))
            beta_hats.append(beta_hat)
            naive_ses.append(se_naive)

        n_eff = T * (1.0 - phi) / (1.0 + phi)
        emp_sd = np.std(beta_hats, ddof=1)
        mean_se = np.mean(naive_ses)
        cov_pct = 100.0 * naive_covers / n_sims
        print(
            f"phi={phi:.2f} | N_eff={n_eff:5.1f} | mean r1={np.mean(r1_vals):+.2f} | "
            f"True SD(beta_hat)={emp_sd:5.1f} ms vs Naive SE={mean_se:4.1f} ms | "
            f"95% CrI Coverage={cov_pct:5.1f}%"
        )

def listing_26_02():
    """Chapter 26, Code Listing 2."""
    # Script 26.2 [Verified Python — Executed]:
    # Hierarchical AR(1) Residual Model vs. Naive i.i.d. Regression in PyMC 6.4
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 30 students x 28 days of EMA daily negative affect & academic stress
    J, T = 30, 28
    alpha_true = 4.2        # Population baseline negative affect (0-10 scale)
    beta_true = 0.45        # True contemporaneous stress reactivity
    phi_true = 0.65         # True daily mood inertia (AR-1 carryover)
    sigma_u_true = 0.60     # Fresh daily shock SD
    tau_0_true = 0.85       # Between-student baseline SD
    sigma_stat_true = sigma_u_true / np.sqrt(1.0 - phi_true**2)

    u0_true = rng.normal(0.0, tau_0_true, size=J)
    stress = np.zeros((J, T))
    mood = np.zeros((J, T))

    for j in range(J):
        # Academic stress also has multi-day autocorrelation (exam/deadline periods)
        s_raw = np.zeros(T)
        s_raw[0] = rng.normal(0.0, 1.0)
        for t in range(1, T):
            s_raw[t] = 0.60 * s_raw[t - 1] + rng.normal(0.0, np.sqrt(1.0 - 0.60**2))
        stress[j] = s_raw

        mu_j = alpha_true + u0_true[j] + beta_true * stress[j]
        eps = np.zeros(T)
        eps[0] = rng.normal(0.0, sigma_stat_true)
        for t in range(1, T):
            eps[t] = phi_true * eps[t - 1] + rng.normal(0.0, sigma_u_true)
        mood[j] = mu_j + eps

    # 2. Fit Model A: Naive Hierarchical i.i.d. Regression (ignores temporal carryover)
    with pm.Model() as m_iid:
        alpha = pm.Normal("alpha", mu=5.0, sigma=2.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0)
        tau_0 = pm.HalfNormal("tau_0", sigma=1.5)
        z_u0 = pm.Normal("z_u0", mu=0.0, sigma=1.0, shape=J)
        u0 = pm.Deterministic("u0", z_u0 * tau_0)
        sigma = pm.HalfNormal("sigma", sigma=1.5)

        mu = alpha + u0[:, None] + beta * stress
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=mood)

        idata_iid = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.90,
            random_seed=42, progressbar=False,
        )

    # 3. Fit Model B: Hierarchical AR(1) Residual Regression (exact chain-rule likelihood)
    with pm.Model() as m_ar1:
        alpha = pm.Normal("alpha", mu=5.0, sigma=2.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0)
        tau_0 = pm.HalfNormal("tau_0", sigma=1.5)
        z_u0 = pm.Normal("z_u0", mu=0.0, sigma=1.0, shape=J)
        u0 = pm.Deterministic("u0", z_u0 * tau_0)

        # Weakly informative prior keeping phi strictly inside stationary (-1, 1)
        phi = pm.TruncatedNormal("phi", mu=0.3, sigma=0.4, lower=-0.99, upper=0.99)
        sigma_u = pm.HalfNormal("sigma_u", sigma=1.5)
        sigma_stat = pm.Deterministic("sigma_stat", sigma_u / pm.math.sqrt(1.0 - phi**2))

        mu = alpha + u0[:, None] + beta * stress  # shape (J, T)

        # Exact stationary marginal likelihood for Day 1 (t = 0)
        pm.Normal("y_day1", mu=mu[:, 0], sigma=sigma_stat, observed=mood[:, 0])

        # Exact conditional AR(1) likelihood for Days 2..T (t = 1..T-1)
        mu_cond = mu[:, 1:] + phi * (mood[:, :-1] - mu[:, :-1])
        pm.Normal("y_days_2_T", mu=mu_cond, sigma=sigma_u, observed=mood[:, 1:])

        idata_ar1 = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.90,
            random_seed=42, progressbar=False,
        )

    print("=== Naive Hierarchical i.i.d. Model ===")
    print(az.summary(idata_iid, var_names=["alpha", "beta", "tau_0", "sigma"], ci_prob=0.95))

    print("\n=== Hierarchical AR(1) Residual Model ===")
    print(az.summary(idata_ar1, var_names=["alpha", "beta", "tau_0", "phi", "sigma_u", "sigma_stat"], ci_prob=0.95))

def listing_26_03():
    """Chapter 26, Code Listing 3."""
    # Script 26.3 [Verified Python — Executed]:
    # Hierarchical Nonlinear Learning Curves (Power Law vs. Exponential) in PyMC 6.4
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 20 participants x 50 trials (True DGP = Individual Exponential Decay)
    J, T = 20, 50
    trials = np.arange(1, T + 1, dtype=float)

    a_j_true = rng.lognormal(np.log(310.0), 0.12, size=J)  # Asymptote (ms)
    b_j_true = rng.lognormal(np.log(280.0), 0.20, size=J)  # Initial reducible RT (ms)
    c_j_true = rng.lognormal(np.log(0.12), 0.55, size=J)   # Heterogeneous learning rates!
    sigma_log_true = 0.09                                   # Log-scale trial noise (~9% CV)

    mu_true = a_j_true[:, None] + b_j_true[:, None] * np.exp(-c_j_true[:, None] * (trials[None, :] - 1.0))
    rt_obs = rng.lognormal(mean=np.log(mu_true), sigma=sigma_log_true)

    def fit_hierarchical_learning_curve(rt_matrix: np.ndarray, trials_vec: np.ndarray, curve: str):
        n_subj = rt_matrix.shape[0]
        with pm.Model() as model:
            # Population log-scale medians for strictly positive (a, b, c)
            log_a_pop = pm.Normal("log_a_pop", mu=np.log(300.0), sigma=0.4)
            log_b_pop = pm.Normal("log_b_pop", mu=np.log(250.0), sigma=0.5)
            log_c_pop = pm.Normal("log_c_pop", mu=np.log(0.20), sigma=0.8)

            # Between-participant SDs (non-centered parameterization for clean NUTS geometry)
            tau_a = pm.HalfNormal("tau_a", sigma=0.3)
            tau_b = pm.HalfNormal("tau_b", sigma=0.4)
            tau_c = pm.HalfNormal("tau_c", sigma=0.7)

            z_a = pm.Normal("z_a", 0.0, 1.0, shape=n_subj)
            z_b = pm.Normal("z_b", 0.0, 1.0, shape=n_subj)
            z_c = pm.Normal("z_c", 0.0, 1.0, shape=n_subj)

            a_j = pm.Deterministic("a_j", pm.math.exp(log_a_pop + z_a * tau_a))
            b_j = pm.Deterministic("b_j", pm.math.exp(log_b_pop + z_b * tau_b))
            c_j = pm.Deterministic("c_j", pm.math.exp(log_c_pop + z_c * tau_c))

            # Back-transformed population medians for transparent reporting
            a_pop = pm.Deterministic("a_pop", pm.math.exp(log_a_pop))
            b_pop = pm.Deterministic("b_pop", pm.math.exp(log_b_pop))
            c_pop = pm.Deterministic("c_pop", pm.math.exp(log_c_pop))

            if curve == "exponential":
                mu_rt = a_j[:, None] + b_j[:, None] * pm.math.exp(-c_j[:, None] * (trials_vec[None, :] - 1.0))
            elif curve == "power":
                mu_rt = a_j[:, None] + b_j[:, None] * (trials_vec[None, :] ** (-c_j[:, None]))
            else:
                raise ValueError("curve must be 'exponential' or 'power'")

            sigma_log = pm.HalfNormal("sigma_log", sigma=0.25)
            pm.LogNormal("rt_obs", mu=pm.math.log(mu_rt), sigma=sigma_log, observed=rt_matrix)

            idata = pm.sample(
                draws=1000, tune=1000, chains=4, target_accept=0.92,
                random_seed=42, idata_kwargs={"log_likelihood": True},
                progressbar=False,
            )
        return idata

    idata_exp = fit_hierarchical_learning_curve(rt_obs, trials, curve="exponential")
    idata_pow = fit_hierarchical_learning_curve(rt_obs, trials, curve="power")

    print("=== Hierarchical Exponential Model (Population Medians) ===")
    print(az.summary(idata_exp, var_names=["a_pop", "b_pop", "c_pop", "tau_c", "sigma_log"], ci_prob=0.95))

    print("\n=== Hierarchical Power Law Model (Population Medians) ===")
    print(az.summary(idata_pow, var_names=["a_pop", "b_pop", "c_pop", "tau_c", "sigma_log"], ci_prob=0.95))

    comp = az.compare({"Exponential": idata_exp, "PowerLaw": idata_pow})
    print("\n=== Model Comparison (Note: Within-Subject Pointwise LOO) ===")
    print(comp[["rank", "elpd_loo", "elpd_diff", "dse", "weight"]])

def listing_26_04():
    """Chapter 26, Code Listing 4."""
    # Script 26.4 [Verified Python — Executed]:
    # From-Scratch Exact Gaussian Process Prior Draws & Posterior Regression via Cholesky
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve

    rng = np.random.default_rng(42)

    def rbf_kernel(t1: np.ndarray, t2: np.ndarray, eta: float, ell: float) -> np.ndarray:
        """Exponentiated Quadratic (RBF) covariance matrix between 1D arrays t1 and t2."""
        sq_dist = (t1[:, None] - t2[None, :]) ** 2
        return (eta**2) * np.exp(-0.5 * sq_dist / (ell**2))

    # 1. Draw 3 random smooth functions from the GP prior on t in [0, 10]
    t_grid = np.linspace(0.0, 10.0, 101)
    eta, ell, sigma = 1.0, 2.0, 0.25
    K_grid = rbf_kernel(t_grid, t_grid, eta=eta, ell=ell)
    L_prior = np.linalg.cholesky(K_grid + 1e-6 * np.eye(len(t_grid)))
    prior_draws = L_prior @ rng.normal(0.0, 1.0, size=(len(t_grid), 3))

    # 2. Exact GP Posterior given 6 observed session blocks (matching Figure 26.1B!)
    t_obs = np.array([1.0, 2.5, 4.2, 6.0, 7.8, 9.2])
    y_obs = np.array([0.73, 0.77, 0.04, -0.98, -0.49, 0.74])

    K_oo = rbf_kernel(t_obs, t_obs, eta=eta, ell=ell)
    K_os = rbf_kernel(t_obs, t_grid, eta=eta, ell=ell)
    K_ss = rbf_kernel(t_grid, t_grid, eta=eta, ell=ell)

    # Stable Cholesky solve for C = K_oo + sigma^2 * I
    C = K_oo + (sigma**2 + 1e-6) * np.eye(len(t_obs))
    c_factor = cho_factor(C, lower=True)
    alpha_vec = cho_solve(c_factor, y_obs)

    f_post_mean = K_os.T @ alpha_vec
    v_mat = cho_solve(c_factor, K_os)
    f_post_cov = K_ss - K_os.T @ v_mat
    f_post_sd = np.sqrt(np.maximum(np.diag(f_post_cov), 1e-12))

    # Inspect posterior uncertainty pinching at observations vs. flaring at boundaries
    for t_check in [0.0, 1.0, 3.3, 6.0, 10.0]:
        idx = int(np.argmin(np.abs(t_grid - t_check)))
        lo = f_post_mean[idx] - 1.96 * f_post_sd[idx]
        hi = f_post_mean[idx] + 1.96 * f_post_sd[idx]
        print(f"t={t_grid[idx]:4.1f} | post mean={f_post_mean[idx]:+.3f} | post SD={f_post_sd[idx]:.3f} | 95% CrI=[{lo:+.3f}, {hi:+.3f}]")

def listing_26_05():
    """Chapter 26, Code Listing 5."""
    # Script 26.5 [Verified Python — Executed]:
    # Exact Marginal GP vs. Hilbert-Space GP (HSGP) on 120-Trial Vigilance Drift in PyMC 6.4
    import time
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 120-trial sustained-attention PVT reaction times (standardized log-RT drift)
    n_trials = 120
    t_raw = np.linspace(0.0, 60.0, n_trials)           # Session time in minutes (0 to 60 min)
    t_centered = t_raw - np.mean(t_raw)                # Center to [-30, +30] for HSGP!
    X_col = t_centered[:, None]                        # PyMC GP expects 2D shape (n, 1)

    # True non-monotonic vigilance drift: warm-up -> mid-task lapse -> break dip -> late fatigue
    f_true = (
        0.45 * np.exp(-t_raw / 7.0)                    # Initial warm-up slowing
        + 0.70 * np.exp(-0.5 * ((t_raw - 26.0) / 7.5) ** 2)   # Mid-session mind-wandering hump
        - 0.40 * np.exp(-0.5 * ((t_raw - 42.0) / 5.0) ** 2)   # Post-break alertness rebound
        + 0.55 * (1.0 / (1.0 + np.exp(-(t_raw - 50.0) / 4.0)))  # End-of-session fatigue
    )
    f_true = f_true - np.mean(f_true)                  # Zero-centered latent trajectory
    sigma_true = 0.28
    y_obs = f_true + rng.normal(0.0, sigma_true, size=n_trials)

    # 2. Model 1: Exact Marginal GP (Matérn 5/2, O(n^3))
    t0 = time.perf_counter()
    with pm.Model() as m_exact_gp:
        # Boundary-avoiding InverseGamma prior on lengthscale ell (d_min = 0.5 min, span = 60 min)
        ell = pm.InverseGamma("ell", alpha=4.0, beta=30.0)
        eta = pm.HalfNormal("eta", sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        cov = (eta**2) * pm.gp.cov.Matern52(1, ls=ell)
        gp = pm.gp.Marginal(cov_func=cov)
        gp.marginal_likelihood("y_obs", X=X_col, y=y_obs, sigma=sigma)

        idata_exact = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.90,
            random_seed=42, progressbar=False,
        )
    t_exact = time.perf_counter() - t0

    # 3. Model 2: Hilbert-Space GP Approximation (HSGP, Matérn 5/2, O(n*M))
    # H = 30 min, c = 1.5 -> L = 45 min; m = [35] covers ell_min down to ~3.5 min accurately
    t0 = time.perf_counter()
    with pm.Model() as m_hsgp:
        ell = pm.InverseGamma("ell", alpha=4.0, beta=30.0)
        eta = pm.HalfNormal("eta", sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=0.5)

        cov = (eta**2) * pm.gp.cov.Matern52(1, ls=ell)
        gp_hs = pm.gp.HSGP(m=[35], c=1.5, cov_func=cov)
        f = gp_hs.prior("f", X=X_col)

        pm.Normal("y_obs", mu=f, sigma=sigma, observed=y_obs)

        idata_hsgp = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.90,
            random_seed=42, progressbar=False,
        )
    t_hsgp = time.perf_counter() - t0

    print(f"=== Exact Marginal GP (wall time: {t_exact:.1f}s) ===")
    print(az.summary(idata_exact, var_names=["ell", "eta", "sigma"], ci_prob=0.95))

    print(f"\n=== HSGP Approximation m=[35], c=1.5 (wall time: {t_hsgp:.1f}s) ===")
    print(az.summary(idata_hsgp, var_names=["ell", "eta", "sigma"], ci_prob=0.95))

    f_post_mean = idata_hsgp.posterior["f"].mean(dim=("chain", "draw")).to_numpy()
    rmse_latent = float(np.sqrt(np.mean((f_post_mean - f_true) ** 2)))
    print(f"\nHSGP Posterior Mean RMSE against True Latent Drift f_true: {rmse_latent:.3f} (vs noise SD {sigma_true:.2f})")

def listing_26_06():
    """Chapter 26, Code Listing 6."""
    # Script 26.6 [Verified Python — Executed]:
    # Strict 1-Step Forward-Chaining Cross-Validation (LFO-CV) in Python / PyMC 6.4
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve
    from scipy.special import logsumexp
    from scipy.stats import norm
    import pymc as pm

    rng = np.random.default_rng(42)

    # 1. Simulate a 50-day clinical anxiety trajectory with stress effect + smooth nonlinear drift + AR(1)
    T = 50
    days = np.arange(1, T + 1, dtype=float)
    stress = rng.normal(0.0, 1.0, size=T)

    # True DGP: smooth recovery curve + AR(1) emotional inertia (phi = 0.65)
    drift_true = 1.2 * np.exp(-days / 15.0) + 0.5 * np.sin(2.0 * np.pi * days / 35.0)
    eps = np.zeros(T)
    phi_true, sigma_u_true = 0.65, 0.45
    eps[0] = rng.normal(0.0, sigma_u_true / np.sqrt(1.0 - phi_true**2))
    for t in range(1, T):
        eps[t] = phi_true * eps[t - 1] + rng.normal(0.0, sigma_u_true)

    y = 4.0 + 0.50 * stress + drift_true + eps

    def matern52_cov(t1: np.ndarray, t2: np.ndarray, eta: float, ell: float) -> np.ndarray:
        d = np.abs(t1[:, None] - t2[None, :])
        s5 = np.sqrt(5.0) * d / ell
        return (eta**2) * (1.0 + s5 + (5.0 / 3.0) * (d / ell) ** 2) * np.exp(-s5)

    # Evaluate strict 1-step-ahead forecasting at cutoffs t_cut (predicting index t_cut from 0..t_cut-1)
    cutoffs = list(range(25, T, 3))  # 9 expanding windows (use step=1 for full exact LFO)
    lfo_scores = {"Linear_IID": [], "AR1_Resid": [], "GP_Mat52": []}

    for t_cut in cutoffs:
        d_tr, x_tr, y_tr = days[:t_cut], stress[:t_cut], y[:t_cut]
        d_te, x_te, y_te = days[t_cut], stress[t_cut], y[t_cut]
        d_mean = np.mean(d_tr)
        d_tr_c = (d_tr - d_mean) / 10.0
        d_te_c = (d_te - d_mean) / 10.0

        # --- Model 1: Linear i.i.d. ---
        with pm.Model():
            a = pm.Normal("a", 4.5, 2.0)
            b_x = pm.Normal("b_x", 0.0, 1.0)
            b_t = pm.Normal("b_t", 0.0, 1.0)
            sig = pm.HalfNormal("sig", 1.5)
            pm.Normal("y", mu=a + b_x * x_tr + b_t * d_tr_c, sigma=sig, observed=y_tr)
            id1 = pm.sample(500, tune=500, chains=2, random_seed=42, progressbar=False)
        p1 = id1.posterior
        mu1 = (p1["a"] + p1["b_x"] * x_te + p1["b_t"] * d_te_c).to_numpy().ravel()
        s1 = p1["sig"].to_numpy().ravel()
        lp1 = norm.logpdf(y_te, loc=mu1, scale=s1)
        lfo_scores["Linear_IID"].append(float(logsumexp(lp1) - np.log(len(lp1))))

        # --- Model 2: Linear + AR(1) Residual ---
        with pm.Model():
            a = pm.Normal("a", 4.5, 2.0)
            b_x = pm.Normal("b_x", 0.0, 1.0)
            b_t = pm.Normal("b_t", 0.0, 1.0)
            phi = pm.TruncatedNormal("phi", 0.3, 0.4, lower=-0.99, upper=0.99)
            su = pm.HalfNormal("su", 1.5)
            mu = a + b_x * x_tr + b_t * d_tr_c
            pm.Normal("y0", mu=mu[0], sigma=su / pm.math.sqrt(1.0 - phi**2), observed=y_tr[0])
            pm.Normal("y_rest", mu=mu[1:] + phi * (y_tr[:-1] - mu[:-1]), sigma=su, observed=y_tr[1:])
            id2 = pm.sample(500, tune=500, chains=2, random_seed=42, progressbar=False)
        p2 = id2.posterior
        a2, bx2, bt2 = p2["a"].to_numpy().ravel(), p2["b_x"].to_numpy().ravel(), p2["b_t"].to_numpy().ravel()
        phi2, su2 = p2["phi"].to_numpy().ravel(), p2["su"].to_numpy().ravel()
        mu_prev = a2 + bx2 * x_tr[-1] + bt2 * d_tr_c[-1]
        mu_next = a2 + bx2 * x_te + bt2 * d_te_c + phi2 * (y_tr[-1] - mu_prev)
        lp2 = norm.logpdf(y_te, loc=mu_next, scale=su2)
        lfo_scores["AR1_Resid"].append(float(logsumexp(lp2) - np.log(len(lp2))))

        # --- Model 3: Stress + Exact Matérn 5/2 GP ---
        with pm.Model():
            a = pm.Normal("a", 4.5, 2.0)
            b_x = pm.Normal("b_x", 0.0, 1.0)
            ell = pm.InverseGamma("ell", alpha=3.5, beta=25.0)
            eta = pm.HalfNormal("eta", 1.5)
            sig = pm.HalfNormal("sig", 1.0)
            cov = (eta**2) * pm.gp.cov.Matern52(1, ls=ell)
            gp = pm.gp.Marginal(cov_func=cov)
            gp.marginal_likelihood("y", X=d_tr[:, None], y=y_tr - (a + b_x * x_tr), sigma=sig)
            id3 = pm.sample(500, tune=500, chains=2, random_seed=42, progressbar=False)
        p3 = id3.posterior
        a3, bx3 = p3["a"].to_numpy().ravel(), p3["b_x"].to_numpy().ravel()
        ell3, eta3, sig3 = p3["ell"].to_numpy().ravel(), p3["eta"].to_numpy().ravel(), p3["sig"].to_numpy().ravel()
        lp3 = np.empty(len(a3))
        for s in range(len(a3)):
            r_tr = y_tr - (a3[s] + bx3[s] * x_tr)
            K_oo = matern52_cov(d_tr, d_tr, eta3[s], ell3[s]) + (sig3[s]**2 + 1e-6) * np.eye(t_cut)
            K_os = matern52_cov(d_tr, np.array([d_te]), eta3[s], ell3[s])
            cf = cho_factor(K_oo, lower=True)
            m_f = float((K_os.T @ cho_solve(cf, r_tr)).item())
            v_y = float((eta3[s]**2 - (K_os.T @ cho_solve(cf, K_os)).item()) + sig3[s]**2)
            lp3[s] = norm.logpdf(y_te, loc=a3[s] + bx3[s] * x_te + m_f, scale=np.sqrt(max(v_y, 1e-8)))
        lfo_scores["GP_Mat52"].append(float(logsumexp(lp3) - np.log(len(lp3))))

    # Aggregate total forward-chaining ELPD and paired differences
    print("=== Strict 1-Step Forward-Chaining LFO-CV Results (9 Forecast Horizons) ===")
    totals = {k: sum(v) for k, v in lfo_scores.items()}
    best_name = max(totals, key=totals.get)
    best_vec = np.array(lfo_scores[best_name])
    for name in sorted(totals, key=totals.get, reverse=True):
        vec = np.array(lfo_scores[name])
        diff = vec - best_vec
        se_diff = float(np.sqrt(len(diff) * np.var(diff, ddof=1))) if name != best_name else 0.0
        print(f"{name:12s} | elpd_LFO = {totals[name]:7.2f} | delta_elpd = {np.sum(diff):+6.2f} (SE = {se_diff:4.2f})")

def listing_26_07():
    """Chapter 26, Code Listing 7."""
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    t = np.arange(1, 101, dtype=float)
    y = np.sin(t / 15.0) + rng.normal(0.0, 0.3, size=100)

    with pm.Model() as m_fixed:
        ell = pm.InverseGamma("ell", alpha=4.0, beta=45.0)          # Fix 1: boundary-avoiding prior
        eta = pm.HalfNormal("eta", sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        cov = (eta**2) * pm.gp.cov.Matern52(1, ls=ell)
        gp = pm.gp.Marginal(cov_func=cov)
        gp.marginal_likelihood("y_obs", X=t[:, None], y=y, sigma=sigma)  # Fixes 2 & 3
        idata = pm.sample(500, tune=500, chains=2, random_seed=42)

    print("95% Credible Intervals:")
    print(az.summary(idata, var_names=["ell", "eta", "sigma"], ci_prob=0.95))  # Fix 4

if __name__ == "__main__":
    print("Chapter 26: Longitudinal Learning Curves & Gaussian Processes — 7 verified Python listings available.")
    print("Available functions:", ['listing_26_01', 'listing_26_02', 'listing_26_03', 'listing_26_04', 'listing_26_05', 'listing_26_06', 'listing_26_07'])
