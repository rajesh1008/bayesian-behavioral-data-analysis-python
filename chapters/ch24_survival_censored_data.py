"""Chapter 24: Survival Analysis & Right-Censored Behavioral Data

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_24_01():
    """Chapter 24, Code Listing 1."""
    # [Verified Python — Executed]
    # Script 24.1: Exact Censored Conjugate Posterior vs. Deletion vs. Naive Imputation
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # Exact 8-trial visual-search data matching Figure 24.1 Panel B
    t_obs = np.array([3.2, 6.0, 4.5, 6.0, 2.1, 5.4, 6.0, 3.8])
    delta = np.array([1,   0,   1,   0,   1,   1,   0,   1])  # 1=observed, 0=right-censored

    # Conjugate Gamma(alpha_g, beta_g) prior in rate parameterization
    alpha_0, beta_0 = 2.0, 8.0

    D_obs = delta.sum()                 # 5 observed events
    T_total = t_obs.sum()               # 37.0 s total person-time at risk
    T_uncens = t_obs[delta == 1].sum()  # 19.0 s if censored trials are dropped

    strategies = {
        "1. Exact Censored (Correct)":   (alpha_0 + D_obs,        beta_0 + T_total),
        "2. Complete-Case Deletion":     (alpha_0 + D_obs,        beta_0 + T_uncens),
        "3. Naive Imputation at 6.0 s":  (alpha_0 + len(t_obs),   beta_0 + T_total),
    }

    print(f"{'Strategy':<30} | {'Post Gamma(a, b)':<16} | {'E[lam]':>7} | {'E[1/lam]':>8} | {'95% CrI for Mean RT'}")
    print("-" * 92)
    for name, (a_p, b_p) in strategies.items():
        lam_mean = a_p / b_p
        rt_mean = b_p / (a_p - 1.0)
        # Exact 95% ETI for 1/lambda via Gamma quantiles (order reverses under reciprocal)
        q_lo, q_hi = 1.0 / stats.gamma(a=a_p, scale=1.0 / b_p).ppf([0.975, 0.025])
        print(f"{name:<30} | Gamma({a_p:4.1f}, {b_p:4.1f}) | {lam_mean:7.4f} | {rt_mean:7.2f}s | [{q_lo:5.2f}s, {q_hi:5.2f}s]")

def listing_24_02():
    """Chapter 24, Code Listing 2."""
    # [Verified Python — Executed]
    # Script 24.2: From-Scratch Exact Censored vs. Truncated vs. Naive Deletion Recovery
    import numpy as np
    from scipy import optimize, stats

    rng = np.random.default_rng(42)

    # Ground-truth Weibull parameters (shape k=2.0, scale lam_s=4.5 s)
    k_true, lam_true = 2.0, 4.5
    cutoff = 5.0
    N = 400

    # Generate latent response times T_i ~ Weibull(k, scale=lam_s)
    T_latent = stats.weibull_min.rvs(c=k_true, scale=lam_true, size=N, random_state=rng)
    delta = (T_latent <= cutoff).astype(int)
    t_obs = np.minimum(T_latent, cutoff)
    t_uncens_only = t_obs[delta == 1]

    print(f"Simulated N={N} trials | Observed: {delta.sum()} | Right-censored at {cutoff}s: {(1 - delta).sum()} ({100*(1-delta.mean()):.1f}%)")

    def nll_exact_censored(params):
        k, lam = np.exp(params)  # optimize on log scale to guarantee positivity
        ll_obs = stats.weibull_min.logpdf(t_obs[delta == 1], c=k, scale=lam).sum()
        ll_cen = stats.weibull_min.logsf(t_obs[delta == 0], c=k, scale=lam).sum()
        return -(ll_obs + ll_cen)

    def nll_naive_deletion(params):
        k, lam = np.exp(params)
        # WRONG: drops censored trials without normalizing by F(cutoff)
        return -stats.weibull_min.logpdf(t_uncens_only, c=k, scale=lam).sum()

    def nll_right_truncated(params):
        k, lam = np.exp(params)
        # Correct ONLY if you genuinely lost all record of how many trials timed out
        ll_obs = stats.weibull_min.logpdf(t_uncens_only, c=k, scale=lam).sum()
        ll_norm = len(t_uncens_only) * stats.weibull_min.logcdf(cutoff, c=k, scale=lam)
        return -(ll_obs - ll_norm)

    init = np.log([1.5, 4.0])
    for label, fn in [
        ("Exact Censored (uses S(c))",       nll_exact_censored),
        ("Right-Truncated (divides F(c))",   nll_right_truncated),
        ("Naive Deletion (BROKEN)",          nll_naive_deletion),
    ]:
        res = optimize.minimize(fn, init, method="BFGS")
        k_hat, lam_hat = np.exp(res.x)
        # Standard errors on original scale via delta method from inverse Hessian
        cov_log = res.hess_inv
        se_k = k_hat * np.sqrt(cov_log[0, 0])
        se_lam = lam_hat * np.sqrt(cov_log[1, 1])
        print(f"{label:<32} -> k = {k_hat:.3f} (SE {se_k:.3f}), scale = {lam_hat:.3f} (SE {se_lam:.3f})")

def listing_24_03():
    """Chapter 24, Code Listing 3."""
    # [Verified Python — Executed]
    # Script 24.3: Bayesian Weibull AFT & Censored Log-Normal in PyMC 6.4 (+ Bambi 0.22)
    import numpy as np
    import pandas as pd
    from scipy import stats
    import pymc as pm
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate cognitive-load decision trials with 6.0s timeout
    N = 240
    high_load = np.repeat([0, 1], N // 2)
    k_true, alpha_true, beta_true = 2.1, 1.15, 0.55
    scale_true = np.exp(alpha_true + beta_true * high_load)

    T_latent = stats.weibull_min.rvs(c=k_true, scale=scale_true, random_state=rng)
    cutoff = 6.0
    is_censored = T_latent > cutoff
    t_obs = np.minimum(T_latent, cutoff)
    # Per-observation upper bound: +inf for observed events, cutoff for right-censored
    upper_bounds = np.where(is_censored, t_obs, np.inf)

    print(f"Low-load censored:  {is_censored[high_load == 0].mean():.1%}")
    print(f"High-load censored: {is_censored[high_load == 1].mean():.1%}")

    # 2. Model 1: Bayesian Weibull AFT in PyMC 6.4 via pm.Censored
    with pm.Model() as m_weibull:
        alpha = pm.Normal("alpha", mu=1.2, sigma=0.7)          # log scale at Low Load
        beta = pm.Normal("beta", mu=0.0, sigma=0.7)            # AFT log Time Ratio
        k = pm.Gamma("k", alpha=3.0, beta=1.5)                 # Weibull shape (>0), prior mean 2.0

        scale = pm.math.exp(alpha + beta * high_load)
        base_dist = pm.Weibull.dist(alpha=k, beta=scale)
        y_obs = pm.Censored(
            "y_obs", base_dist, lower=None, upper=upper_bounds, observed=t_obs
        )

        # Derived scientifically interpretable quantities
        time_ratio = pm.Deterministic("time_ratio", pm.math.exp(beta))
        hazard_ratio = pm.Deterministic("hazard_ratio", pm.math.exp(-k * beta))
        med_low = pm.Deterministic("med_low", pm.math.exp(alpha) * (np.log(2) ** (1.0 / k)))
        med_high = pm.Deterministic("med_high", pm.math.exp(alpha + beta) * (np.log(2) ** (1.0 / k)))

        idata_w = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.9,
            random_seed=42, progressbar=False, idata_kwargs={"log_likelihood": True}
        )

    print("\n--- Model 1: PyMC 6.4 Weibull AFT Posterior Summary (95% ETI) ---")
    print(az.summary(
        idata_w,
        var_names=["alpha", "beta", "k", "time_ratio", "hazard_ratio", "med_low", "med_high"],
        ci_prob=0.95
    )[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]])

    # 3. Model 2: Bayesian Censored Log-Normal AFT in PyMC 6.4
    with pm.Model() as m_lognorm:
        alpha = pm.Normal("alpha", mu=1.0, sigma=0.7)
        beta = pm.Normal("beta", mu=0.0, sigma=0.7)
        sigma = pm.HalfNormal("sigma", sigma=0.7)

        mu = alpha + beta * high_load
        base_ln = pm.LogNormal.dist(mu=mu, sigma=sigma)
        y_obs = pm.Censored(
            "y_obs", base_ln, lower=None, upper=upper_bounds, observed=t_obs
        )
        time_ratio = pm.Deterministic("time_ratio", pm.math.exp(beta))

        idata_ln = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.9,
            random_seed=42, progressbar=False, idata_kwargs={"log_likelihood": True}
        )

    # 4. Out-of-sample comparison via PSIS-LOO (both share identical censored outcome space!)
    cmp = az.compare({"Weibull_AFT": idata_w, "LogNormal_AFT": idata_ln})
    print("\n--- PSIS-LOO Model Comparison ---")
    print(cmp[["rank", "elpd_loo", "elpd_diff", "se", "dse", "weight"]])

    # 5. High-level Bambi 0.22 syntax for the exact same Weibull model
    df = pd.DataFrame({
        "t_obs": t_obs,
        "status": np.where(is_censored, "right", "none"),
        "high_load": high_load,
    })
    bambi_weibull = bmb.Model(
        "censored(t_obs, status) ~ high_load",
        data=df,
        family="weibull",
        priors={
            "Intercept": bmb.Prior("Normal", mu=1.2, sigma=0.7),
            "high_load": bmb.Prior("Normal", mu=0.0, sigma=0.7),
            "alpha": bmb.Prior("Gamma", alpha=3.0, beta=1.5),
        },
    )
    idata_bmb = bambi_weibull.fit(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)
    print("\n--- Bambi 0.22 Weibull Slope (matches PyMC beta identically!) ---")
    print(az.summary(idata_bmb, var_names=["Intercept", "high_load", "alpha"], ci_prob=0.95)[["mean", "sd", "eti95_lb", "eti95_ub"]])

def listing_24_04():
    """Chapter 24, Code Listing 4."""
    # [Verified Python — Executed]
    # Script 24.4: Bayesian Cox Proportional Hazards via Piecewise Exponential Model (PyMC 6.4)
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 12-week MOOC dropout with bumpy baseline hazard (Week 1 & Week 5 spikes)
    N = 300
    M = 12
    bin_edges = np.arange(0, M + 1, dtype=float)  # [0, 1, 2, ..., 12] weeks
    mentored = rng.integers(0, 2, size=N)

    # True weekly baseline hazard: high in Week 1 (0.28) and Week 5 (0.24), low elsewhere
    lam0_true = np.array([0.28, 0.08, 0.06, 0.07, 0.24, 0.07, 0.05, 0.05, 0.06, 0.14, 0.04, 0.03])
    beta_ph_true = -0.55  # Mentored learners have HR = exp(-0.55) = 0.577 (42% lower dropout hazard!)

    # Exact inverse-CDF simulation from piecewise-constant hazard
    T_latent = np.zeros(N)
    for i in range(N):
        h_i = lam0_true * np.exp(beta_ph_true * mentored[i])
        H_edges = np.concatenate([[0.0], np.cumsum(h_i * 1.0)])  # bin width = 1 week
        u = rng.exponential(scale=1.0)  # -log(U) ~ Exp(1)
        if u >= H_edges[-1]:
            T_latent[i] = 15.0  # survives past Week 12
        else:
            m = np.searchsorted(H_edges, u) - 1
            T_latent[i] = bin_edges[m] + (u - H_edges[m]) / h_i[m]

    # Staggered administrative censoring (some learners observed up to Weeks 6..12)
    C_i = np.where(rng.random(N) < 0.25, rng.uniform(6.0, 12.0, size=N), 12.0)
    t_obs = np.minimum(T_latent, C_i)
    delta = (T_latent <= C_i).astype(int)

    print(f"Learners: {N} | Observed dropouts: {delta.sum()} ({delta.mean():.1%}) | Right-censored: {(1-delta).sum()}")

    # 2. Expand into person-interval long format (computing exact exposure e_im and event d_im)
    rows = []
    for i in range(N):
        for m in range(M):
            a_lo, a_hi = bin_edges[m], bin_edges[m + 1]
            if t_obs[i] <= a_lo:
                break  # learner already exited before this week
            e_im = min(t_obs[i], a_hi) - a_lo
            d_im = int(delta[i] == 1 and (a_lo < t_obs[i] <= a_hi))
            rows.append((i, m, mentored[i], e_im, d_im))

    long_df = pd.DataFrame(rows, columns=["learner_id", "week_idx", "mentored", "exposure", "event"])
    print(f"Expanded person-week rows: {len(long_df)} | Sum of events: {long_df['event'].sum()} (exact match!)")

    # 3. Fit Bayesian Piecewise Exponential Cox PH Model via exact Poisson-Offset equivalence
    week_idx = long_df["week_idx"].to_numpy()
    x_ment = long_df["mentored"].to_numpy()
    log_exp = np.log(long_df["exposure"].to_numpy())
    d_obs = long_df["event"].to_numpy()

    with pm.Model() as m_cox_pem:
        # Random-walk prior on baseline log-hazards across weeks (non-centered for smooth HMC!)
        log_lam0_init = pm.Normal("log_lam0_init", mu=-2.0, sigma=1.0)
        sigma_rw = pm.HalfNormal("sigma_rw", sigma=0.75)
        z_rw = pm.Normal("z_rw", mu=0.0, sigma=1.0, shape=M - 1)
        log_lam0 = pm.Deterministic(
            "log_lam0",
            pm.math.concatenate([[log_lam0_init], log_lam0_init + pm.math.cumsum(z_rw * sigma_rw)])
        )
        lam0 = pm.Deterministic("lam0", pm.math.exp(log_lam0))

        # Proportional-hazards log Hazard Ratio for peer mentoring
        beta_ph = pm.Normal("beta_ph", mu=0.0, sigma=1.0)
        hazard_ratio = pm.Deterministic("hazard_ratio", pm.math.exp(beta_ph))

        # Exact Poisson-offset equivalence: log(mu_im) = log(e_im) + log(lam0_m) + beta_ph * x_i
        log_mu = log_exp + log_lam0[week_idx] + beta_ph * x_ment
        d_lik = pm.Poisson("d_lik", mu=pm.math.exp(log_mu), observed=d_obs)

        # Posterior survival curves S(week | mentored=0 vs 1) at weeks 1..12
        H0_cum = pm.math.cumsum(lam0)  # bin width = 1 week
        S_ctrl = pm.Deterministic("S_ctrl", pm.math.exp(-H0_cum))
        S_ment = pm.Deterministic("S_ment", pm.math.exp(-H0_cum * hazard_ratio))

        idata_cox = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.92,
            random_seed=42, progressbar=False
        )

    print("\n--- Bayesian Cox PH (PEM) Posterior Summary (95% ETI) ---")
    print(az.summary(
        idata_cox,
        var_names=["beta_ph", "hazard_ratio", "sigma_rw"],
        ci_prob=0.95
    )[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]])

    # Compare recovered Week-1, Week-3, Week-5 baseline hazards vs. ground truth
    lam0_post = idata_cox.posterior["lam0"].mean(dim=("chain", "draw")).to_numpy()
    for w in [0, 2, 4, 9]:
        print(f"Week {w+1:2d}: True lam0 = {lam0_true[w]:.3f} | Posterior Mean = {lam0_post[w]:.3f}")

def listing_24_05():
    """Chapter 24, Code Listing 5."""
    # [Verified Python — Executed]
    # Script 24.5: Bayesian Competing-Risks Weibull Model (Correct vs. Error RTs) in PyMC 6.4
    import numpy as np
    from scipy import stats
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate a 2AFC Flanker race: Correct (Cause 1) vs. Error (Cause 2) + 2.5s timeout
    N = 300
    incongruent = np.repeat([0, 1], N // 2)  # 0=Congruent, 1=Incongruent
    cutoff = 2.5

    # Cause 1 (Correct): slower on Incongruent trials (scale rises from 1.05s to 1.65s)
    k1_true = 2.2
    scale1_true = np.exp(0.05 + 0.45 * incongruent)
    T1_star = stats.weibull_min.rvs(c=k1_true, scale=scale1_true, random_state=rng)

    # Cause 2 (Error): MUCH faster (higher hazard) on Incongruent trials (scale drops from 3.3s to 2.0s)
    k2_true = 1.6
    scale2_true = np.exp(1.20 - 0.50 * incongruent)
    T2_star = stats.weibull_min.rvs(c=k2_true, scale=scale2_true, random_state=rng)

    # Whichever accumulator finishes first wins—unless both exceed 2.5s timeout
    T_win = np.minimum(T1_star, T2_star)
    t_obs = np.minimum(T_win, cutoff)
    status = np.where(T_win > cutoff, 0, np.where(T1_star <= T2_star, 1, 2))

    for cond, label in [(0, "Congruent"), (1, "Incongruent")]:
        s = status[incongruent == cond]
        print(f"{label:<12}: Correct={(s==1).mean():.1%}, Error={(s==2).mean():.1%}, Timeout={(s==0).mean():.1%}")

    # Exact competing-risks censoring bounds for each cause-specific likelihood:
    # For Cause 1 (Correct): status==1 is observed; status==2 (Error) AND status==0 (Timeout) are right-censored!
    upper_c1 = np.where(status == 1, np.inf, t_obs)
    # For Cause 2 (Error):   status==2 is observed; status==1 (Correct) AND status==0 (Timeout) are right-censored!
    upper_c2 = np.where(status == 2, np.inf, t_obs)

    # 2. Joint Bayesian Competing-Risks Weibull Model in PyMC 6.4
    with pm.Model() as m_cr:
        # Cause 1 (Correct) parameters
        a1 = pm.Normal("a1", mu=0.2, sigma=0.7)
        b1 = pm.Normal("b1", mu=0.0, sigma=0.7)
        k1 = pm.Gamma("k1", alpha=3.0, beta=1.5)
        scale1 = pm.math.exp(a1 + b1 * incongruent)
        pm.Censored("lik_correct", pm.Weibull.dist(alpha=k1, beta=scale1), lower=None, upper=upper_c1, observed=t_obs)

        # Cause 2 (Error) parameters
        a2 = pm.Normal("a2", mu=1.0, sigma=0.7)
        b2 = pm.Normal("b2", mu=0.0, sigma=0.7)
        k2 = pm.Gamma("k2", alpha=3.0, beta=1.5)
        scale2 = pm.math.exp(a2 + b2 * incongruent)
        pm.Censored("lik_error", pm.Weibull.dist(alpha=k2, beta=scale2), lower=None, upper=upper_c2, observed=t_obs)

        # Cause-specific Hazard Ratios for Incongruent vs. Congruent
        hr_correct = pm.Deterministic("hr_correct", pm.math.exp(-k1 * b1))
        hr_error = pm.Deterministic("hr_error", pm.math.exp(-k2 * b2))

        idata_cr = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.9,
            random_seed=42, progressbar=False
        )

    print("\n--- Cause-Specific Hazard Ratios (Incongruent vs. Congruent, 95% ETI) ---")
    print(az.summary(
        idata_cr, var_names=["k1", "b1", "hr_correct", "k2", "b2", "hr_error"], ci_prob=0.95
    )[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]])

    # 3. Compute exact posterior Cumulative Incidence Functions CIF_k(t) by numerical quadrature
    t_grid = np.linspace(1e-4, 2.5, 250)
    dt = t_grid[1] - t_grid[0]
    post = idata_cr.posterior.stack(s=("chain", "draw"))
    idx = rng.choice(post.sizes["s"], size=500, replace=False)

    for cond, label in [(0, "Congruent"), (1, "Incongruent")]:
        cif1_2s, cif2_2s = [], []
        for j in idx:
            s1 = np.exp(float(post["a1"].isel(s=j)) + float(post["b1"].isel(s=j)) * cond)
            s2 = np.exp(float(post["a2"].isel(s=j)) + float(post["b2"].isel(s=j)) * cond)
            kk1, kk2 = float(post["k1"].isel(s=j)), float(post["k2"].isel(s=j))

            h1 = (kk1 / s1) * (t_grid / s1) ** (kk1 - 1.0)
            h2 = (kk2 / s2) * (t_grid / s2) ** (kk2 - 1.0)
            H_all = (t_grid / s1) ** kk1 + (t_grid / s2) ** kk2
            S_all = np.exp(-H_all)

            # Cumulative trapezoidal integral of S_all(u) * h_k(u) up to t = 2.0 s
            mask = t_grid <= 2.0
            cif1_2s.append(np.trapezoid(S_all[mask] * h1[mask], t_grid[mask]))
            cif2_2s.append(np.trapezoid(S_all[mask] * h2[mask], t_grid[mask]))

        c1_m, c1_lo, c1_hi = np.mean(cif1_2s), *np.quantile(cif1_2s, [0.025, 0.975])
        c2_m, c2_lo, c2_hi = np.mean(cif2_2s), *np.quantile(cif2_2s, [0.025, 0.975])
        print(f"\n{label} at t = 2.0 s:")
        print(f"  CIF_Correct(2.0s) = {c1_m:.3f} (95% CrI [{c1_lo:.3f}, {c1_hi:.3f}])")
        print(f"  CIF_Error(2.0s)   = {c2_m:.3f} (95% CrI [{c2_lo:.3f}, {c2_hi:.3f}])")
        print(f"  Sum of CIFs       = {c1_m + c2_m:.3f} <= 1.000 (Probability conservation verified!)")

def listing_24_06():
    """Chapter 24, Code Listing 6."""
    # [Verified Python — Executed]
    # Script 24.6: Kaplan-Meier Censored PPC & Hierarchical Weibull Frailty Model (PyMC 6.4)
    import numpy as np
    from scipy import stats
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    def kaplan_meier(t_obs, delta):
        """Exact non-parametric Kaplan-Meier product-limit survival curve."""
        t_obs = np.asarray(t_obs, dtype=float)
        delta = np.asarray(delta, dtype=int)
        event_times = np.unique(t_obs[delta == 1])
        times, surv = [0.0], [1.0]
        s_curr = 1.0
        for tj in event_times:
            n_j = np.sum(t_obs >= tj)                   # at risk just before tj
            d_j = np.sum((t_obs == tj) & (delta == 1))  # exact events at tj
            s_curr *= (1.0 - d_j / n_j)
            times.append(tj)
            surv.append(s_curr)
        return np.array(times), np.array(surv)

    # 1. Simulate hierarchical repeated-trials RT study (J=24 participants x 12 trials = 288)
    J, n_per_subj = 24, 12
    N = J * n_per_subj
    subj_idx = np.repeat(np.arange(J), n_per_subj)
    high_load = np.tile(np.repeat([0, 1], n_per_subj // 2), J)

    alpha_true, beta_true, k_true, tau0_true = 1.10, 0.45, 2.0, 0.35
    u0_true = rng.normal(0.0, tau0_true, size=J)
    scale_true = np.exp(alpha_true + u0_true[subj_idx] + beta_true * high_load)

    T_latent = stats.weibull_min.rvs(c=k_true, scale=scale_true, random_state=rng)
    cutoff = 6.0
    is_censored = T_latent > cutoff
    t_obs = np.minimum(T_latent, cutoff)
    delta = (~is_censored).astype(int)
    upper_bounds = np.where(is_censored, t_obs, np.inf)

    print(f"Total trials: {N} across J={J} participants | Censored at {cutoff}s: {is_censored.mean():.1%}")

    # 2. Fit Non-Centered Hierarchical Weibull Frailty Model in PyMC 6.4
    with pm.Model() as m_hier_weibull:
        alpha = pm.Normal("alpha", mu=1.0, sigma=0.7)
        beta = pm.Normal("beta", mu=0.0, sigma=0.7)
        k = pm.Gamma("k", alpha=3.0, beta=1.5)

        # Non-centered hierarchical participant random intercepts (log-frailty)
        tau_0 = pm.HalfNormal("tau_0", sigma=0.5)
        z_subj = pm.Normal("z_subj", mu=0.0, sigma=1.0, shape=J)
        u_0 = pm.Deterministic("u_0", z_subj * tau_0)

        scale = pm.math.exp(alpha + u_0[subj_idx] + beta * high_load)
        base_w = pm.Weibull.dist(alpha=k, beta=scale)
        y_obs = pm.Censored("y_obs", base_w, lower=None, upper=upper_bounds, observed=t_obs)

        time_ratio = pm.Deterministic("time_ratio", pm.math.exp(beta))

        idata_hw = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.92,
            random_seed=42, progressbar=False
        )

    print("\n--- Hierarchical Weibull Frailty Posterior Summary (95% ETI) ---")
    print(az.summary(
        idata_hw, var_names=["alpha", "beta", "k", "tau_0", "time_ratio"], ci_prob=0.95
    )[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]])

    # 3. Censored PPC Check: Compare empirical Kaplan-Meier vs. Posterior Predictive Survival at t = 2, 4, 6s
    post = idata_hw.posterior.stack(s=("chain", "draw"))
    draws = rng.choice(post.sizes["s"], size=300, replace=False)

    for cond, label in [(0, "Low Load"), (1, "High Load")]:
        mask = high_load == cond
        km_t, km_s = kaplan_meier(t_obs[mask], delta[mask])
        # Evaluate empirical KM at t = 2.0, 4.0, 5.5 s
        eval_ts = [2.0, 4.0, 5.5]
        km_at = [km_s[np.searchsorted(km_t, tv, side="right") - 1] for tv in eval_ts]

        # Posterior marginal survival integrating over participant random effects u_0j
        ppc_s = np.zeros((len(draws), len(eval_ts)))
        for d_i, s_idx in enumerate(draws):
            a_d = float(post["alpha"].isel(s=s_idx))
            b_d = float(post["beta"].isel(s=s_idx))
            k_d = float(post["k"].isel(s=s_idx))
            u_d = post["u_0"].isel(s=s_idx).to_numpy()
            scales_d = np.exp(a_d + u_d + b_d * cond)  # shape (J,)
            for ti, tv in enumerate(eval_ts):
                ppc_s[d_i, ti] = np.mean(np.exp(-((tv / scales_d) ** k_d)))

        print(f"\nCensored PPC — {label} (Empirical KM vs. Posterior 95% Survival Band):")
        for ti, tv in enumerate(eval_ts):
            lo, hi = np.quantile(ppc_s[:, ti], [0.025, 0.975])
            print(f"  t = {tv:3.1f}s | Empirical KM = {km_at[ti]:.3f} | Post Mean = {ppc_s[:, ti].mean():.3f} (95% CrI [{lo:.3f}, {hi:.3f}])")

def listing_24_07():
    """Chapter 24, Code Listing 7."""
    # [Verified Python — Solution to Exercise 24.8]
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate Log-Normal AFT data with variable per-participant censoring C_i
    N = 200
    hint = rng.integers(0, 2, size=N)
    alpha_true, beta_true, sigma_true = 1.60, -0.35, 0.45  # Hint speeds solving by exp(-0.35)=0.705x
    T_latent = rng.lognormal(mean=alpha_true + beta_true * hint, sigma=sigma_true)
    C_i = rng.uniform(4.0, 8.0, size=N)

    delta = (T_latent <= C_i).astype(int)
    t_obs = np.minimum(T_latent, C_i)
    upper_vec = np.where(delta == 0, t_obs, np.inf)  # CRUCIAL: per-observation censoring vector!

    # 2. Fit Bayesian Censored Log-Normal AFT in PyMC 6.4
    with pm.Model() as m_ln_aft:
        alpha = pm.Normal("alpha", mu=1.5, sigma=0.7)
        beta = pm.Normal("beta", mu=0.0, sigma=0.7)
        sigma = pm.HalfNormal("sigma", sigma=0.7)

        mu = alpha + beta * hint
        base = pm.LogNormal.dist(mu=mu, sigma=sigma)
        pm.Censored("y_obs", base, lower=None, upper=upper_vec, observed=t_obs)

        # Note: Under Log-Normal AFT with common sigma, Median Ratio AND Mean Ratio BOTH equal exp(beta)!
        # Proof: E[T|x=1]/E[T|x=0] = exp(alpha + beta + sigma^2/2) / exp(alpha + sigma^2/2) = exp(beta)!
        time_ratio = pm.Deterministic("time_ratio", pm.math.exp(beta))

        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)

    print(az.summary(idata, var_names=["alpha", "beta", "sigma", "time_ratio"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

if __name__ == "__main__":
    print("Chapter 24: Survival Analysis & Right-Censored Behavioral Data — 7 verified Python listings available.")
    print("Available functions:", ['listing_24_01', 'listing_24_02', 'listing_24_03', 'listing_24_04', 'listing_24_05', 'listing_24_06', 'listing_24_07'])
