"""Chapter 36: 50 Grand Synthesis Thought Experiments Verification

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_36_01():
    """Chapter 36, Code Listing 1."""
    import numpy as np
    from scipy import special

    rng = np.random.default_rng(42)

    print("--- TE-G05: Flat Normal(0, sigma_prior) Pushed Through Inverse-Logit ---")
    for sd in [1.0, 1.5, 5.0, 100.0]:
        alpha_draws = rng.normal(0.0, sd, size=200_000)
        theta_draws = special.expit(alpha_draws)
        extreme_frac = np.mean((theta_draws < 0.01) | (theta_draws > 0.99))
        middle_frac = np.mean((theta_draws >= 0.20) & (theta_draws <= 0.80))
        print(
            f"Normal(0, {sd:5.1f}) -> "
            f"P(theta<0.01 or >0.99)={extreme_frac:.4f}, "
            f"P(0.20<=theta<=0.80)={middle_frac:.4f}"
        )

    print("\n--- TE-G06: Hierarchical Shrinkage Limits (Complete vs Partial vs No Pooling) ---")
    sigma, n_j, ybar_j, mu_pop = 100.0, 10, 620.0, 500.0
    for tau in [0.0, 10.0, np.sqrt(1000.0), 100.0, 1e6]:
        w_j = (tau**2) / (tau**2 + (sigma**2) / n_j) if tau > 0 else 0.0
        theta_hat = w_j * ybar_j + (1.0 - w_j) * mu_pop
        print(f"tau={tau:10.2f} -> weight w_j={w_j:.4f}, posterior mean={theta_hat:.2f} ms")

def listing_36_02():
    """Chapter 36, Code Listing 2."""
    import numpy as np
    from scipy import stats, special

    rng = np.random.default_rng(42)

    # --- TE-G12: Liddell-Kruschke Ordinal Metric Fallacy Reversal ---
    cutpoints = np.array([-2.0, -1.5, -1.0, -0.5, 0.5, 2.5])  # 7 Likert categories
    def ordinal_metric_mean(mu, sd, cuts):
        cdfs = stats.norm.cdf((cuts - mu) / sd)
        probs = np.diff(np.concatenate(([0.0], cdfs, [1.0])))
        return np.sum(probs * np.arange(1, len(cuts) + 2))

    mA = ordinal_metric_mean(mu=0.00, sd=0.6, cuts=cutpoints)
    mB = ordinal_metric_mean(mu=0.25, sd=1.8, cuts=cutpoints)
    print(f"TE-G12 | Latent mu_A=0.00 < mu_B=0.25, yet metric Likert means: A={mA:.3f} vs B={mB:.3f}")

    # --- TE-G13: Single 12,000 ms Lapse Under Normal vs Student-t (nu=3) ---
    rts_clean = np.array([480, 505, 495, 510, 490, 502, 488, 515, 497, 508, 492, 503, 511, 489, 500], float)
    rts_lapse = np.append(rts_clean, 12000.0)
    mu_grid = np.linspace(450, 1400, 10001)

    def grid_posterior_1d(y, df=None, scale=20.0):
        log_p = stats.norm.logpdf(mu_grid, loc=500.0, scale=200.0)
        if df is None:
            log_l = np.sum(stats.norm.logpdf(y[:, None], loc=mu_grid[None, :], scale=scale), axis=0)
        else:
            log_l = np.sum(stats.t.logpdf(y[:, None], df=df, loc=mu_grid[None, :], scale=scale), axis=0)
        lp = log_p + log_l
        w = np.exp(lp - special.logsumexp(lp))
        mean = np.sum(w * mu_grid)
        cdf = np.cumsum(w)
        return mean, mu_grid[np.searchsorted(cdf, 0.025)], mu_grid[np.searchsorted(cdf, 0.975)]

    for label, data, df in [
        ("Normal (clean)", rts_clean, None),
        ("Normal (+12000ms lapse)", rts_lapse, None),
        ("Student-t nu=3 (clean)", rts_clean, 3),
        ("Student-t nu=3 (+12000ms lapse)", rts_lapse, 3),
    ]:
        m, lo, hi = grid_posterior_1d(data, df=df)
        print(f"TE-G13 | {label:31s}: mean={m:7.2f} ms, 95% CrI=[{lo:6.2f}, {hi:6.2f}]")

    # --- TE-G16: Measurement-Error Attenuation Bias ---
    N = 20_000
    x_true = rng.normal(0.0, 1.0, N)
    y = 1.0 + 2.0 * x_true + rng.normal(0.0, 1.0, N)
    x_obs = x_true + rng.normal(0.0, np.sqrt(2.0 / 3.0), N)  # reliability r_xx = 0.60
    beta_naive = np.cov(x_obs, y, ddof=1)[0, 1] / np.var(x_obs, ddof=1)
    r_xx_emp = np.var(x_true, ddof=1) / np.var(x_obs, ddof=1)
    print(f"TE-G16 | True beta=2.000, r_xx={r_xx_emp:.3f} -> naive slope={beta_naive:.3f} (theory=1.200)")

def listing_36_03():
    """Chapter 36, Code Listing 3."""
    import numpy as np
    from scipy import special

    rng = np.random.default_rng(42)

    print("--- TE-G19: Typical Set Shell Radius in D Dimensions for Normal(0, I_D) ---")
    for D in [1, 2, 10, 100, 1000]:
        z = rng.normal(0.0, 1.0, size=(20_000, D))
        radii = np.linalg.norm(z, axis=1)
        q05, q50, q95 = np.quantile(radii, [0.05, 0.50, 0.95])
        print(f"D={D:4d} | sqrt(D)={np.sqrt(D):6.2f} | 5-50-95% radius=[{q05:6.2f}, {q50:6.2f}, {q95:6.2f}]")

    print("\n--- TE-G21: Jensen's Inequality (Plug-In Mean vs True Expectation) ---")
    mu_ln, sd_ln = 6.0, 0.6
    print(f"LogNormal(6.0, 0.6): exp(mu)={np.exp(mu_ln):.2f} ms vs E[Y]={np.exp(mu_ln + 0.5*sd_ln**2):.2f} ms")
    eta_draws = rng.normal(1.5, 2.0, size=200_000)
    print(f"Logistic(eta~N(1.5,2)): expit(E[eta])={special.expit(1.5):.4f} vs E[expit(eta)]={np.mean(special.expit(eta_draws)):.4f}")

    print("\n--- TE-G26: Mean-Field VI Marginal SD Collapse (rho = 0.90) ---")
    rho, true_sd = 0.90, 1.0
    mfvi_sd = true_sd * np.sqrt(1.0 - rho**2)
    print(f"True marginal SD={true_sd:.3f} -> Optimal MF-VI SD={mfvi_sd:.4f} ({100*(1 - mfvi_sd/true_sd):.1f}% underestimated!)")

def listing_36_04():
    """Chapter 36, Code Listing 4."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # --- TE-G27: Higher Predictive LPD Yet Inverted Causal Slope via Collider ---
    N = 5_000
    X = rng.normal(0.0, 1.0, N)
    U = rng.normal(0.0, 1.0, N)
    Y = 0.5 * X + 1.5 * U + rng.normal(0.0, 1.0, N)        # True causal beta_X = +0.50
    S = 1.2 * X + 1.2 * Y + rng.normal(0.0, 0.5, N)        # Post-treatment collider

    X1 = np.column_stack([np.ones(N), X])
    b1 = np.linalg.lstsq(X1, Y, rcond=None)[0]
    r1 = Y - X1 @ b1
    lpd1 = np.sum(stats.norm.logpdf(r1, 0.0, np.std(r1)))

    X2 = np.column_stack([np.ones(N), X, S])
    b2 = np.linalg.lstsq(X2, Y, rcond=None)[0]
    r2 = Y - X2 @ b2
    lpd2 = np.sum(stats.norm.logpdf(r2, 0.0, np.std(r2)))
    print(f"TE-G27 | Y~X        : beta_X={b1[1]:+.3f}, lpd={lpd1:8.1f} (Causally RIGHT)")
    print(f"TE-G27 | Y~X+Collider: beta_X={b2[1]:+.3f}, lpd={lpd2:8.1f} (+{lpd2-lpd1:.0f} lpd, SIGN FLIPPED!)")

    # --- TE-G29: Berkson's Collider Trap ---
    N_b = 100_000
    talent = rng.normal(0.0, 1.0, N_b)
    effort = rng.normal(0.0, 1.0, N_b)
    admitted = (talent + effort) > 2.0
    print(
        f"TE-G29 | Overall r={np.corrcoef(talent, effort)[0,1]:+.4f} -> "
        f"Admitted-only r={np.corrcoef(talent[admitted], effort[admitted])[0,1]:+.4f}"
    )

    # --- TE-G30: M-Bias (Pre-Treatment Collider) ---
    N_m = 50_000
    U1, U2 = rng.normal(0.0, 1.0, N_m), rng.normal(0.0, 1.0, N_m)
    Z = 1.5 * U1 + 1.5 * U2 + rng.normal(0.0, 0.5, N_m)    # Pre-treatment collider
    X_m = 1.5 * U1 + rng.normal(0.0, 0.8, N_m)
    Y_m = 0.0 * X_m + 1.5 * U2 + rng.normal(0.0, 0.8, N_m) # True causal beta_X = 0.00
    b_unadj = np.linalg.lstsq(np.column_stack([np.ones(N_m), X_m]), Y_m, rcond=None)[0][1]
    b_adjZ = np.linalg.lstsq(np.column_stack([np.ones(N_m), X_m, Z]), Y_m, rcond=None)[0][1]
    print(f"TE-G30 | True beta=0.00 | Unadjusted={b_unadj:+.4f} | Controlling for Z={b_adjZ:+.4f}")

def listing_36_05():
    """Chapter 36, Code Listing 5."""
    import numpy as np
    from scipy import stats, special

    # --- TE-G35: Jeffreys-Lindley Paradox (fixed z = 3.29 -> two-sided p = 0.001) ---
    z = 3.290527
    p_val = 2.0 * stats.norm.sf(z)
    print(f"TE-G35 | Fixed z={z:.2f} (two-sided p={p_val:.4f}), sigma=1.0:")
    for tau_prior in [1.0, 10.0]:
        for n in [10, 100, 10_000, 1_000_000]:
            r = n * (tau_prior**2)
            bf01 = np.sqrt(1.0 + r) * np.exp(-0.5 * (z**2) * r / (1.0 + r))
            print(f"  tau_prior={tau_prior:4.1f}, n={n:9d} -> BF_01={bf01:8.3f} (BF_10={1/bf01:.4f})")

    # --- TE-G39: Prior-Data Conflict (y_bar = 10.0, SE = 1.0 vs prior centered at 0) ---
    theta_grid = np.linspace(-5.0, 15.0, 20_001)
    log_lik = stats.norm.logpdf(10.0, loc=theta_grid, scale=1.0)
    for label, log_prior in [
        ("Normal(0, 1) prior", stats.norm.logpdf(theta_grid, 0.0, 1.0)),
        ("Cauchy(0, 1) prior", stats.cauchy.logpdf(theta_grid, 0.0, 1.0)),
    ]:
        lp = log_lik + log_prior
        w = np.exp(lp - special.logsumexp(lp))
        mean = np.sum(w * theta_grid)
        sd = np.sqrt(np.sum(w * (theta_grid - mean)**2))
        print(f"TE-G39 | {label:20s}: posterior mean={mean:.3f}, posterior SD={sd:.3f}")

    # --- TE-G41: Base-Rate Fallacy & TE-G42 Optimal Threshold ---
    prev, sens, spec = 0.01, 0.95, 0.95
    ppv = (sens * prev) / (sens * prev + (1.0 - spec) * (1.0 - prev))
    p_star = 1.0 / (1.0 + 10.0)
    print(f"TE-G41/42 | P(Disease | +)={ppv:.4f} ({ppv*100:.1f}%) > optimal action threshold p*={p_star:.4f} (9.1%)")

def listing_36_06():
    """Chapter 36, Code Listing 6."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # --- TE-G43: Stein's Paradox & Hierarchical Shrinkage (J = 10 dimensions) ---
    J = 10
    true_theta = rng.normal(0.0, 1.0, size=(5_000, J))
    obs_y = true_theta + rng.normal(0.0, 1.0, size=(5_000, J))
    mse_mle = np.mean(np.sum((obs_y - true_theta)**2, axis=1))
    js_weight = np.maximum(0.0, 1.0 - (J - 2.0) / np.sum(obs_y**2, axis=1, keepdims=True))
    mse_js = np.mean(np.sum((js_weight * obs_y - true_theta)**2, axis=1))
    mse_bayes = np.mean(np.sum((0.5 * obs_y - true_theta)**2, axis=1))
    print(f"TE-G43 | J=10 Total Risk: MLE={mse_mle:.3f}, James-Stein={mse_js:.3f}, Exact Bayes={mse_bayes:.3f}")

    # --- TE-G47: Signal Detection Theory (All 3 Observers = Exact 80.0% Accuracy!) ---
    for name, H, FA in [
        ("Balanced Observer", 0.80, 0.20),
        ("Liberal Guesser  ", 0.95, 0.35),
        ("Ultra-Liberal    ", 0.99, 0.39),
    ]:
        acc = 0.5 * H + 0.5 * (1.0 - FA)
        d_prime = stats.norm.ppf(H) - stats.norm.ppf(FA)
        crit_c = -0.5 * (stats.norm.ppf(H) + stats.norm.ppf(FA))
        print(f"TE-G47 | {name}: Acc={acc:.1%}, d'={d_prime:.3f}, criterion c={crit_c:+.3f}")

    # --- TE-G49: Averaging Pure Exponential Individuals -> Exact Power Law ---
    alpha_g, beta_g = 2.0, 5.0  # Gamma(shape=alpha_g, rate=beta_g) -> scale=1/beta_g
    lambdas = rng.gamma(shape=alpha_g, scale=1.0 / beta_g, size=100_000)
    for t in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
        mc_avg = np.mean(np.exp(-lambdas * t))
        exact_pl = (1.0 + t / beta_g)**(-alpha_g)
        naive_exp = np.exp(-np.mean(lambdas) * t)
        print(f"TE-G49 | t={t:4.1f}: Avg of Exps={mc_avg:.4f} | Exact Power Law={exact_pl:.4f} | Exp(mean)={naive_exp:.4f}")

def listing_36_07():
    """Chapter 36, Code Listing 7."""
    import numpy as np

    rng = np.random.default_rng(42)
    alpha_g, beta_g = 3.0, 4.0          # Gamma(shape=3, rate=4) -> NumPy scale = 1 / 4 = 0.25
    lambdas = rng.gamma(shape=alpha_g, scale=1.0 / beta_g, size=50_000)

    t = 8.0
    mc_group_avg = np.mean(np.exp(-lambdas * t))
    exact_power_law = (1.0 + t / beta_g) ** (-alpha_g)
    naive_exp_mean = np.exp(-np.mean(lambdas) * t)

    print(f"MC Group Avg (t=8): {mc_group_avg:.5f}")
    print(f"Exact Power Law   : {exact_power_law:.5f}")
    print(f"Naive Exp(mean)   : {naive_exp_mean:.5f}")
    assert abs(mc_group_avg - exact_power_law) < 0.001

if __name__ == "__main__":
    print("Chapter 36: 50 Grand Synthesis Thought Experiments Verification — 7 verified Python listings available.")
    print("Available functions:", ['listing_36_01', 'listing_36_02', 'listing_36_03', 'listing_36_04', 'listing_36_05', 'listing_36_06', 'listing_36_07'])
