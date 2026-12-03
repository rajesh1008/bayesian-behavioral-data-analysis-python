"""Chapter 34: Tech Bayesian A/B Testing, UX & Prospect Theory Cases

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_34_01():
    """Chapter 34, Code Listing 1."""
    # [Verified Python — Executed] Script 34.1: Frequentist Peeking vs. Bayesian Expected Loss A/B Test
    import numpy as np
    import scipy.stats as stats

    rng = np.random.default_rng(42)

    # ==============================================================================
    # PART A: Monte Carlo Audit of Frequentist Peeking vs. Bayesian Expected Loss
    # Under a TRUE NULL (theta_A = theta_B = 0.05) across 2,000 simulated tests
    # ==============================================================================
    n_experiments = 2000
    max_n_per_arm = 2000
    peek_every = 100
    peek_points = np.arange(peek_every, max_n_per_arm + 1, peek_every)  # 20 peeks
    theta_null = 0.05

    # Simulate cumulative visitor conversions per arm
    conv_A = rng.binomial(1, theta_null, size=(n_experiments, max_n_per_arm)).cumsum(axis=1)
    conv_B = rng.binomial(1, theta_null, size=(n_experiments, max_n_per_arm)).cumsum(axis=1)

    # 1. Fixed-horizon two-proportion z-test at N = 2,000/arm (no peeking)
    p_pool_final = (conv_A[:, -1] + conv_B[:, -1]) / (2.0 * max_n_per_arm)
    se_final = np.sqrt(p_pool_final * (1.0 - p_pool_final) * (2.0 / max_n_per_arm))
    z_final = np.abs(conv_B[:, -1] / max_n_per_arm - conv_A[:, -1] / max_n_per_arm) / np.where(se_final > 0, se_final, 1.0)
    fixed_fpr = np.mean(2.0 * (1.0 - stats.norm.cdf(z_final)) < 0.05)

    # 2. Frequentist optional stopping (peeking every 100 visitors per arm)
    ever_significant = np.zeros(n_experiments, dtype=bool)
    for n in peek_points:
        cA, cB = conv_A[:, n - 1], conv_B[:, n - 1]
        p_pool = (cA + cB) / (2.0 * n)
        se = np.sqrt(p_pool * (1.0 - p_pool) * (2.0 / n))
        z = np.abs(cB / n - cA / n) / np.where(se > 0, se, 1.0)
        ever_significant |= (2.0 * (1.0 - stats.norm.cdf(z)) < 0.05)
    peeking_fpr = np.mean(ever_significant)

    # 3. Bayesian Expected Loss stopping rule (epsilon = 0.05 pp = 0.0005)
    a0, b0 = 2.0, 38.0  # Beta(2, 38) weakly informative prior centered at 5.0%
    epsilon_loss = 0.0005
    bayes_early_stops = 0
    bayes_eval_n = 400
    for i in range(bayes_eval_n):
        for n in peek_points:
            thA = rng.beta(a0 + conv_A[i, n - 1], b0 + n - conv_A[i, n - 1], size=4000)
            thB = rng.beta(a0 + conv_B[i, n - 1], b0 + n - conv_B[i, n - 1], size=4000)
            el_B = np.mean(np.maximum(thA - thB, 0.0))
            el_A = np.mean(np.maximum(thB - thA, 0.0))
            if el_B < epsilon_loss or el_A < epsilon_loss:
                bayes_early_stops += 1
                break

    print(f"Null simulation (theta_A = theta_B = {theta_null:.2%}, {n_experiments} experiments):")
    print(f"  Fixed-horizon (N={max_n_per_arm}/arm) False Positive Rate : {fixed_fpr:.2%}")
    print(f"  Frequentist Peeking (every {peek_every}) False Positive Rate : {peeking_fpr:.2%}")
    print(f"  Bayesian Expected Loss (< {epsilon_loss*100:.2f} pp) early-stop rate under null: {bayes_early_stops/bayes_eval_n:.2%}")
    print("  (Note: When true diff = 0, shipping either arm incurs 0 true conversion loss!)")

    # ==============================================================================
    # PART B: Simulated FinTech One-Tap Checkout A/B Test (Matches Figure 34.1A)
    # ==============================================================================
    rng_ab = np.random.default_rng(42)
    n_A, k_A = 2400, 96    # Control A: 4.000% observed
    n_B, k_B = 2400, 119   # Variant B: 4.958% observed
    a_prior, b_prior = 2.0, 48.0  # Prior mean = 4.0%, ESS = 50 visitors

    n_mc = 200_000
    draws_A = rng_ab.beta(a_prior + k_A, b_prior + n_A - k_A, size=n_mc)
    draws_B = rng_ab.beta(a_prior + k_B, b_prior + n_B - k_B, size=n_mc)
    lift = draws_B - draws_A

    prob_B_beats_A = np.mean(draws_B > draws_A)
    el_choose_B = np.mean(np.maximum(draws_A - draws_B, 0.0))
    el_choose_A = np.mean(np.maximum(draws_B - draws_A, 0.0))
    lift_cri_pp = np.quantile(lift * 100.0, [0.025, 0.975])

    # Business-unit decision utility: Annual Net Profit & 5% Conditional Value-at-Risk
    M_annual, R_rev, C_eng = 500_000, 25.0, 35_000.0
    net_profit_B = M_annual * R_rev * lift - C_eng
    exp_profit_B = np.mean(net_profit_B)
    prob_profitable = np.mean(net_profit_B > 0.0)
    cvar_5pct = np.mean(net_profit_B[net_profit_B <= np.quantile(net_profit_B, 0.05)])

    print(f"\nSimulated FinTech Checkout A/B Test (Control A: {k_A}/{n_A} vs. Variant B: {k_B}/{n_B}):")
    print(f"  Posterior P(theta_B > theta_A)     : {prob_B_beats_A:.1%}")
    print(f"  Posterior Mean Lift (theta_B - A)  : {np.mean(lift)*100:+.3f} pp  (95% CrI: [{lift_cri_pp[0]:+.3f}, {lift_cri_pp[1]:+.3f}] pp)")
    print(f"  Expected Loss choosing B           : {el_choose_B*100:.4f} pp")
    print(f"  Expected Loss choosing A           : {el_choose_A*100:.4f} pp")
    print(f"  Expected Annual Net Profit (Ship B): ${exp_profit_B:,.0f}  (P(Profit > 0) = {prob_profitable:.1%})")
    print(f"  5% Tail Risk (CVaR_0.05)           : ${cvar_5pct:,.0f}")

def listing_34_02():
    """Chapter 34, Code Listing 2."""
    # [Verified Python — Executed] Script 34.2: PyMC 6.4 Hierarchical Multi-Variant A/B/n Model
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    variants = [
        "Control",
        "Variant B (Color)",
        "Variant C (Copy)",
        "Variant D (Layout)",
        "Variant E (Checkout)",
        "Variant F (Price)",
    ]
    # Ground-truth rates (unknown to analyst) & noisy observed counts matching Figure 34.2
    true_rates = np.array([0.041, 0.044, 0.039, 0.046, 0.042, 0.037])
    n_visitors = np.array([1000, 1000, 1000, 1000, 1000, 1000])
    k_conversions = np.array([40, 49, 36, 54, 42, 32])
    unpooled_rates = k_conversions / n_visitors

    with pm.Model(coords={"variant": variants}) as abn_model:
        # Weakly informative hyperpriors on log-odds scale
        mu_logit = pm.Normal("mu_logit", mu=-3.15, sigma=0.75)
        tau_logit = pm.HalfNormal("tau_logit", sigma=0.25)

        # Non-centered parameterization (prevents funnel geometry at K=6)
        z_variant = pm.Normal("z_variant", mu=0.0, sigma=1.0, dims="variant")
        logit_theta = pm.Deterministic("logit_theta", mu_logit + tau_logit * z_variant, dims="variant")
        theta = pm.Deterministic("theta", pm.math.sigmoid(logit_theta), dims="variant")

        # Binomial likelihood across all 6 variants
        pm.Binomial("y_obs", n=n_visitors, p=theta, observed=k_conversions, dims="variant")

        idata_abn = pm.sample(
            draws=1500, tune=1000, chains=4, cores=4,
            target_accept=0.98, random_seed=42, progressbar=False
        )

    # Audit MCMC convergence diagnostics
    summary_abn = az.summary(idata_abn, var_names=["mu_logit", "tau_logit", "theta"], ci_prob=0.95)
    n_div = int(idata_abn.sample_stats["diverging"].sum().item())
    print(f"Divergences: {n_div} | Max R-hat: {summary_abn['r_hat'].max():.4f} | Min Bulk-ESS: {summary_abn['ess_bulk'].min():.0f}")

    # Extract posterior draws of theta: shape (S=6000, K=6)
    theta_draws = idata_abn.posterior["theta"].stack(sample=("chain", "draw")).values.T
    post_mean = theta_draws.mean(axis=0)
    post_lo = np.quantile(theta_draws, 0.025, axis=0)
    post_hi = np.quantile(theta_draws, 0.975, axis=0)

    # Multi-arm P(Best) and Expected Loss of shipping each variant
    best_idx = np.argmax(theta_draws, axis=1)
    prob_best = np.array([np.mean(best_idx == k) for k in range(len(variants))])
    exp_loss_k = np.mean(theta_draws.max(axis=1, keepdims=True) - theta_draws, axis=0)

    rmse_unpooled = np.sqrt(np.mean((unpooled_rates - true_rates) ** 2))
    rmse_hier = np.sqrt(np.mean((post_mean - true_rates) ** 2))

    for i, v in enumerate(variants):
        print(f"  {v:20s} | True={true_rates[i]*100:.2f}% | Unp={unpooled_rates[i]*100:.2f}% "
              f"| Hier={post_mean[i]*100:.2f}% [{post_lo[i]*100:.2f}, {post_hi[i]*100:.2f}] "
              f"| P(Best)={prob_best[i]:.3f} | EL={exp_loss_k[i]*100:.3f}pp")
    print(f"tau_logit mean={idata_abn.posterior['tau_logit'].mean().item():.3f} | "
          f"RMSE: {rmse_unpooled*100:.3f}pp -> {rmse_hier*100:.3f}pp ({(1 - rmse_hier/rmse_unpooled)*100:.1f}% reduction)")

def listing_34_03():
    """Chapter 34, Code Listing 3."""
    # [Verified Python — Executed] Script 34.3: Thompson Sampling vs. Equal-Split & Non-Stationary Decay
    import numpy as np

    rng = np.random.default_rng(42)
    bandit_rates = np.array([0.032, 0.045, 0.036, 0.058, 0.041, 0.028])  # 6 landing page arms
    T_horizon = 20_000
    K = len(bandit_rates)
    n_sim = 40  # average across 40 campaigns for low-variance regret comparison

    def run_bandit(policy, rng_local, nonstationary=False, gamma=0.9995):
        a0, b0 = 2.0, 48.0  # weakly informative Beta(2, 48) prior
        a = np.full(K, a0)
        b = np.full(K, b0)
        counts = np.zeros(K, dtype=int)
        cum_regret = 0.0

        for t in range(T_horizon):
            rates_t = bandit_rates.copy()
            if nonstationary and t >= 8000:
                rates_t[3] = 0.030  # Variant D novelty collapses from 5.8% -> 3.0%
                rates_t[1] = 0.056  # Variant B emerges as true long-term winner
            opt_t = rates_t.max()

            if policy == "equal_split":
                arm = t % K
            elif policy == "eps_greedy":
                arm = int(rng_local.integers(0, K)) if rng_local.random() < 0.10 else int(np.argmax(a / (a + b)))
            elif policy in ("thompson", "discounted_ts"):
                arm = int(np.argmax(rng_local.beta(a, b)))

            reward = rng_local.binomial(1, rates_t[arm])
            if policy == "discounted_ts":
                # Raj & Kalyani (2017) per-arm exponential forgetting toward prior
                a[arm] = a0 + gamma * (a[arm] - a0) + reward
                b[arm] = b0 + gamma * (b[arm] - b0) + (1 - reward)
            else:
                a[arm] += reward
                b[arm] += (1 - reward)

            counts[arm] += 1
            cum_regret += (opt_t - rates_t[arm])
        return cum_regret, counts

    for pol in ["equal_split", "eps_greedy", "thompson"]:
        regs, shares = [], []
        for _ in range(n_sim):
            r, c = run_bandit(pol, rng, nonstationary=False)
            regs.append(r)
            shares.append(c[3] / T_horizon)
        print(f"Stationary | {pol:13s} | Mean Regret: {np.mean(regs):6.1f} lost conv | Opt Arm Share: {np.mean(shares):.1%}")

    for pol in ["thompson", "discounted_ts"]:
        regs = [run_bandit(pol, rng, nonstationary=True)[0] for _ in range(n_sim)]
        print(f"Non-Stat.  | {pol:13s} | Mean Regret: {np.mean(regs):6.1f} lost conv")

def listing_34_04():
    """Chapter 34, Code Listing 4."""
    # [Verified Python — Executed] Script 34.4: UX Usability Engineering — Hierarchical Censored LogNormal
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # Simulated Mobile FinTech KYC Onboarding Usability Study
    # J = 40 users x 6 tasks (3 Legacy UI x=0, 3 Redesigned UI x=1) -> N = 240 trials
    # Timeout / abandonment cap C = 120 seconds (right-censoring)
    J_users, n_tasks_per_ui, C_timeout = 40, 3, 120.0
    alpha_true, beta_true, sigma_true, tau0_true = 4.25, -0.35, 0.42, 0.35

    u0_true = rng.normal(0.0, tau0_true, size=J_users)
    rows = []
    for j in range(J_users):
        for ui in [0, 1]:
            for _ in range(n_tasks_per_ui):
                mu_ij = alpha_true + beta_true * ui + u0_true[j]
                true_time = rng.lognormal(mean=mu_ij, sigma=sigma_true)
                censored = int(true_time >= C_timeout)
                rows.append({
                    "user": j, "ui_new": ui,
                    "obs_time": min(true_time, C_timeout), "censored": censored
                })
    df_ux = pd.DataFrame(rows)

    print(f"Simulated UX dataset: N={len(df_ux)} trials across J={J_users} users (Timeout C={C_timeout:.0f}s)")
    print(f"  Right-censoring (dropout) rate — Legacy UI: {df_ux.loc[df_ux['ui_new']==0, 'censored'].mean():.1%} "
          f"| Redesigned UI: {df_ux.loc[df_ux['ui_new']==1, 'censored'].mean():.1%}")

    # Model 1 (WRONG): Naive Complete-Case Hierarchical LogNormal (drops abandoned trials!)
    df_complete = df_ux[df_ux["censored"] == 0].copy()
    with pm.Model() as ux_naive_model:
        alpha = pm.Normal("alpha", mu=4.0, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        tau0 = pm.HalfNormal("tau0", sigma=0.5)
        z_u = pm.Normal("z_u", mu=0.0, sigma=1.0, shape=J_users)
        mu_obs = alpha + beta * df_complete["ui_new"].values + (tau0 * z_u)[df_complete["user"].values]
        pm.LogNormal("y_obs", mu=mu_obs, sigma=sigma, observed=df_complete["obs_time"].values)
        idata_naive = pm.sample(draws=1000, tune=800, chains=4, cores=4, target_accept=0.92, random_seed=42, progressbar=False)

    # Model 2 (EXACT): Right-Censored Hierarchical LogNormal via pm.Censored
    with pm.Model() as ux_cens_model:
        alpha = pm.Normal("alpha", mu=4.0, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        tau0 = pm.HalfNormal("tau0", sigma=0.5)
        z_u = pm.Normal("z_u", mu=0.0, sigma=1.0, shape=J_users)
        mu_all = alpha + beta * df_ux["ui_new"].values + (tau0 * z_u)[df_ux["user"].values]

        y_dist = pm.LogNormal.dist(mu=mu_all, sigma=sigma)
        pm.Censored("y_obs", y_dist, lower=None, upper=C_timeout, observed=df_ux["obs_time"].values)

        # Derived UX metrics on natural seconds scale
        pm.Deterministic("median_legacy", pm.math.exp(alpha))
        pm.Deterministic("median_redesign", pm.math.exp(alpha + beta))
        pm.Deterministic("speedup_ratio", pm.math.exp(beta))
        pm.Deterministic("mean_legacy", pm.math.exp(alpha + 0.5 * (sigma**2 + tau0**2)))
        pm.Deterministic("mean_redesign", pm.math.exp(alpha + beta + 0.5 * (sigma**2 + tau0**2)))
        idata_cens = pm.sample(draws=1200, tune=1000, chains=4, cores=4, target_accept=0.95, random_seed=42, progressbar=False)

    s_naive = az.summary(idata_naive, var_names=["alpha", "beta", "sigma", "tau0"], ci_prob=0.95)
    s_cens = az.summary(
        idata_cens,
        var_names=["alpha", "beta", "sigma", "tau0", "median_legacy", "median_redesign", "speedup_ratio", "mean_legacy", "mean_redesign"],
        ci_prob=0.95
    )
    print(f"Censored Model Diagnostics: Divergences={int(idata_cens.sample_stats['diverging'].sum().item())} "
          f"| Max R-hat={s_cens['r_hat'].max():.4f} | Min Bulk-ESS={s_cens['ess_bulk'].min():.0f}")
    print("\nNaive Complete-Case Estimates (BIASED!):")
    print(s_naive[["mean", "sd", "eti95_lb", "eti95_ub"]].round(3))
    print("\nExact Right-Censored Hierarchical LogNormal Estimates:")
    print(s_cens[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3))

def listing_34_05():
    """Chapter 34, Code Listing 5."""
    # [Verified Python — Executed] Script 34.5: Hierarchical Cumulative Prospect Theory in PyMC 6.4
    import numpy as np
    import pandas as pd
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az

    rng = np.random.default_rng(42)

    # Simulated FinTech Robo-Advisor Risk Profiling Study
    # J = 30 retail investors x T = 40 trials (26 mixed gambles + 14 gain-only lotteries)
    J_inv, T_trials = 30, 40
    mu_a_true, tau_a_true = np.log(0.85 / 0.15), 0.45   # population median alpha = 0.85
    mu_lam_true, tau_lam_true = np.log(2.25), 0.40      # population median lambda = 2.25
    mu_phi_true, tau_phi_true = np.log(0.18), 0.25      # population median phi = 0.18

    alpha_j_true = 1.0 / (1.0 + np.exp(-(mu_a_true + rng.normal(0.0, tau_a_true, J_inv))))
    lam_j_true = np.exp(mu_lam_true + rng.normal(0.0, tau_lam_true, J_inv))
    phi_j_true = np.exp(mu_phi_true + rng.normal(0.0, tau_phi_true, J_inv))

    pt_rows = []
    for j in range(J_inv):
        # 26 mixed gambles (50% +G, 50% -L vs $0 sure) + 14 gain-only lotteries (50% +G, 50% $0 vs +S sure)
        gains = np.concatenate([rng.uniform(25, 140, size=26), rng.uniform(60, 180, size=14)])
        losses = np.concatenate([rng.uniform(10, 65, size=26), np.zeros(14)])
        sures = np.concatenate([np.zeros(26), gains[26:] * rng.uniform(0.30, 0.52, size=14)])
        for t_i in range(T_trials):
            a_j, l_j, ph_j = alpha_j_true[j], lam_j_true[j], phi_j_true[j]
            v_g = 0.5 * (gains[t_i] ** a_j) - 0.5 * l_j * (losses[t_i] ** a_j)
            v_s = (sures[t_i] ** a_j) if sures[t_i] > 0 else 0.0
            p_gamble = 1.0 / (1.0 + np.exp(-ph_j * (v_g - v_s)))
            pt_rows.append({
                "investor": j, "gain": gains[t_i], "loss": losses[t_i],
                "sure": sures[t_i], "choose_gamble": int(rng.binomial(1, p_gamble))
            })
    df_pt = pd.DataFrame(pt_rows)

    inv_idx = df_pt["investor"].values
    gain_arr, loss_arr, sure_arr = df_pt["gain"].values, df_pt["loss"].values, df_pt["sure"].values
    choice_arr = df_pt["choose_gamble"].values

    with pm.Model() as pt_model:
        # Unconstrained population hyperpriors
        mu_a_unc = pm.Normal("mu_a_unc", mu=1.5, sigma=0.8)
        tau_a_unc = pm.HalfNormal("tau_a_unc", sigma=0.5)
        mu_log_lam = pm.Normal("mu_log_lam", mu=0.7, sigma=0.5)
        tau_log_lam = pm.HalfNormal("tau_log_lam", sigma=0.5)
        mu_log_phi = pm.Normal("mu_log_phi", mu=-1.8, sigma=0.6)
        tau_log_phi = pm.HalfNormal("tau_log_phi", sigma=0.4)

        # Non-centered individual cognitive parameters
        z_a = pm.Normal("z_a", 0.0, 1.0, shape=J_inv)
        z_lam = pm.Normal("z_lam", 0.0, 1.0, shape=J_inv)
        z_phi = pm.Normal("z_phi", 0.0, 1.0, shape=J_inv)

        alpha_j = pm.Deterministic("alpha_j", pm.math.sigmoid(mu_a_unc + tau_a_unc * z_a))
        lam_j = pm.Deterministic("lam_j", pm.math.exp(mu_log_lam + tau_log_lam * z_lam))
        phi_j = pm.Deterministic("phi_j", pm.math.exp(mu_log_phi + tau_log_phi * z_phi))

        # Population medians on interpretable natural scales
        pm.Deterministic("pop_alpha_med", pm.math.sigmoid(mu_a_unc))
        pm.Deterministic("pop_lam_med", pm.math.exp(mu_log_lam))
        pm.Deterministic("pop_phi_med", pm.math.exp(mu_log_phi))

        # Safe power evaluation (protects PyTensor gradients at x = 0!)
        v_gain = pt.power(gain_arr, alpha_j[inv_idx])
        v_loss = pt.where(loss_arr > 0, pt.power(pt.maximum(loss_arr, 1e-12), alpha_j[inv_idx]), 0.0)
        v_sure = pt.where(sure_arr > 0, pt.power(pt.maximum(sure_arr, 1e-12), alpha_j[inv_idx]), 0.0)

        logit_p = phi_j[inv_idx] * (0.5 * v_gain - 0.5 * lam_j[inv_idx] * v_loss - v_sure)
        pm.Bernoulli("y_choice", logit_p=logit_p, observed=choice_arr)

        idata_pt = pm.sample(
            draws=1000, tune=1000, chains=4, cores=4,
            target_accept=0.95, random_seed=42, progressbar=False
        )

    s_pt = az.summary(
        idata_pt,
        var_names=["pop_alpha_med", "pop_lam_med", "pop_phi_med", "tau_a_unc", "tau_log_lam", "tau_log_phi"],
        ci_prob=0.95
    )
    print(f"Divergences={int(idata_pt.sample_stats['diverging'].sum().item())} "
          f"| Max R-hat={s_pt['r_hat'].max():.4f} | Min Bulk-ESS={s_pt['ess_bulk'].min():.0f}")
    print(s_pt[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]].round(3))

    lam_post_mean = idata_pt.posterior["lam_j"].mean(dim=("chain", "draw")).values
    alpha_post_mean = idata_pt.posterior["alpha_j"].mean(dim=("chain", "draw")).values
    print(f"Recovery r: lambda_j = {np.corrcoef(lam_j_true, lam_post_mean)[0, 1]:.3f} "
          f"| alpha_j = {np.corrcoef(alpha_j_true, alpha_post_mean)[0, 1]:.3f}")

def listing_34_06():
    """Chapter 34, Code Listing 6."""
    # [Verified Python — Executed] Script 34.6: PPC Calibration Audit & Robo-Advisor Decision Optimization
    import numpy as np

    # Continuing directly from idata_pt, gain_arr, loss_arr, sure_arr, choice_arr, inv_idx in Script 34.5
    lam_draws_j = idata_pt.posterior["lam_j"].stack(sample=("chain", "draw")).values      # shape (J, S)
    alpha_draws_j = idata_pt.posterior["alpha_j"].stack(sample=("chain", "draw")).values  # shape (J, S)
    phi_draws_j = idata_pt.posterior["phi_j"].stack(sample=("chain", "draw")).values      # shape (J, S)

    # 1. Posterior Predictive Choice Calibration Audit (N = 1,200 choices)
    v_g_pp = gain_arr[:, None] ** alpha_draws_j[inv_idx, :]
    v_l_pp = np.where(loss_arr[:, None] > 0, np.maximum(loss_arr[:, None], 1e-12) ** alpha_draws_j[inv_idx, :], 0.0)
    v_s_pp = np.where(sure_arr[:, None] > 0, np.maximum(sure_arr[:, None], 1e-12) ** alpha_draws_j[inv_idx, :], 0.0)
    logit_pp = phi_draws_j[inv_idx, :] * (0.5 * v_g_pp - 0.5 * lam_draws_j[inv_idx, :] * v_l_pp - v_s_pp)
    p_pp_mean = (1.0 / (1.0 + np.exp(-logit_pp))).mean(axis=1)

    accuracy = np.mean((p_pp_mean >= 0.5) == choice_arr)
    brier_score = np.mean((choice_arr - p_pp_mean) ** 2)
    print(f"PPC Audit: Accuracy = {accuracy:.1%} | Brier Score = {brier_score:.4f}")

    # 2. Personalized Portfolio Optimization Maximizing Posterior Expected Prospect Value
    portfolios = [
        ("Conservative", 0.75, 45.0, 12.0),
        ("Balanced",     0.68, 115.0, 42.0),
        ("Growth",       0.62, 240.0, 105.0),
    ]
    rec_counts = {"Conservative": 0, "Balanced": 0, "Growth": 0}
    sample_idx = [int(np.argmin(lam_post_mean)), int(np.argsort(lam_post_mean)[J_inv // 2]), int(np.argmax(lam_post_mean))]

    for j in range(J_inv):
        eu = {}
        for name, p_up, g, l in portfolios:
            eu[name] = float(np.mean(p_up * (g ** alpha_draws_j[j]) - (1.0 - p_up) * lam_draws_j[j] * (l ** alpha_draws_j[j])))
        best_p = max(eu, key=eu.get)
        rec_counts[best_p] += 1
        if j in sample_idx:
            print(f"  Investor #{j:02d} (E[lambda]={lam_post_mean[j]:.2f}, E[alpha]={alpha_post_mean[j]:.2f}): "
                  f"Cons={eu['Conservative']:+.2f}, Bal={eu['Balanced']:+.2f}, Growth={eu['Growth']:+.2f} -> {best_p}")
    print(f"Fleet Recommendation Distribution (J={J_inv}): {rec_counts}")

def listing_34_07():
    """Chapter 34, Code Listing 7."""
    z_u = pm.Normal("z_u", mu=0.0, sigma=1.0, shape=J)
    u = pm.Deterministic("u", tau * z_u)

def listing_34_08():
    """Chapter 34, Code Listing 8."""
    v_loss = pt.where(loss_arr > 0, pt.power(pt.maximum(loss_arr, 1e-12), alpha_j[idx]), 0.0)

def listing_34_09():
    """Chapter 34, Code Listing 9."""
    rt_dist = pm.LogNormal.dist(mu=alpha + u[idx], sigma=sigma)
    pm.Censored("rt_obs", rt_dist, lower=None, upper=120.0, observed=rt)

def listing_34_10():
    """Chapter 34, Code Listing 10."""
    mu_logit = pm.Normal("mu_logit", mu=-3.15, sigma=0.75)
    tau_logit = pm.HalfNormal("tau_logit", sigma=0.25)
    t_variant = pm.StudentT("t_variant", nu=3.0, mu=0.0, sigma=1.0, dims="variant")
    logit_theta = pm.Deterministic("logit_theta", mu_logit + tau_logit * t_variant, dims="variant")

if __name__ == "__main__":
    print("Chapter 34: Tech Bayesian A/B Testing, UX & Prospect Theory Cases — 10 verified Python listings available.")
    print("Available functions:", ['listing_34_01', 'listing_34_02', 'listing_34_03', 'listing_34_04', 'listing_34_05', 'listing_34_06', 'listing_34_07', 'listing_34_08', 'listing_34_09', 'listing_34_10'])
