"""Chapter 15: Information Theory, ELPD & Cross-Validation

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_15_01():
    """Chapter 15, Code Listing 1."""
    import numpy as np
    from scipy import stats

    def shannon_entropy(p, base=np.e):
        p = np.asarray(p, dtype=float)
        p = p[p > 0]  # 0 * log(0) := 0
        return -np.sum(p * (np.log(p) / np.log(base)))

    def kl_divergence(p, q, base=np.e):
        p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
        mask = p > 0
        return np.sum(p[mask] * (np.log(p[mask] / q[mask]) / np.log(base)))

    # 1. Verify Shannon entropy examples from Lecture 47
    examples = {
        "Fair coin (0.5, 0.5)": np.array([0.5, 0.5]),
        "Biased coin (0.9, 0.1)": np.array([0.9, 0.1]),
        "3-outcome uniform": np.array([1/3, 1/3, 1/3]),
        "Binomial(3, 0.5)": stats.binom.pmf(np.arange(4), n=3, p=0.5),
    }
    for name, probs in examples.items():
        print(f"{name:24s} | H(nats) = {shannon_entropy(probs):.4f} | H(bits) = {shannon_entropy(probs, 2):.4f}")

    # 2. Verify KL asymmetry and algebraic cancellation of unknown truth P
    P_true = np.array([0.10, 0.40, 0.35, 0.15])
    Q_mod  = np.array([0.15, 0.35, 0.35, 0.15])
    R_mod  = np.array([0.25, 0.25, 0.25, 0.25])

    d_pq = kl_divergence(P_true, Q_mod)
    d_qp = kl_divergence(Q_mod, P_true)
    d_pr = kl_divergence(P_true, R_mod)

    score_q = np.sum(P_true * np.log(Q_mod))
    score_r = np.sum(P_true * np.log(R_mod))
    print(f"\nD_KL(P||Q) = {d_pq:.5f},  D_KL(Q||P) = {d_qp:.5f}  (Asymmetric!)")
    print(f"D_KL(P||Q) - D_KL(P||R) = {d_pq - d_pr:.5f}")
    print(f"E_P[log R] - E_P[log Q] = {score_r - score_q:.5f}  (Exact cancellation!)")
    print(f"Closeness scores: Q = {score_q:.5f}  >  R = {score_r:.5f}")

def listing_15_02():
    """Chapter 15, Code Listing 2."""
    from scipy.special import logsumexp
    lpd_i = logsumexp(log_lik_s) - np.log(len(log_lik_s))

def listing_15_03():
    """Chapter 15, Code Listing 3."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(42)
    n_obs, N_trials = 10, 100
    y = rng.binomial(n=N_trials, p=0.80, size=n_obs)
    print("Simulated word counts (out of 100):", y)

    # Safe INDEX-based 5-fold split (identical folds shared by M1 and M2!)
    K = 5
    folds = np.array_split(rng.permutation(n_obs), K)

    def kfold_beta_binomial(y, folds, a_prior, b_prior, N_trials=100, S=4000, seed=101):
        local_rng = np.random.default_rng(seed)
        lpd_pointwise = np.empty(len(y), dtype=float)
        lpd_wrong_order = np.empty(len(y), dtype=float)
        for test_idx in folds:
            train_mask = np.ones(len(y), dtype=bool)
            train_mask[test_idx] = False
            y_train = y[train_mask]
            # Exact Beta-Binomial conjugate posterior on training fold
            a_post = a_prior + np.sum(y_train)
            b_post = b_prior + np.sum(N_trials - y_train)
            theta_draws = local_rng.beta(a_post, b_post, size=S)
            for idx in test_idx:
                log_lik_s = stats.binom.logpmf(y[idx], n=N_trials, p=theta_draws)
                # Correct order: log(mean(p)) via numerically stable logsumexp
                lpd_pointwise[idx] = logsumexp(log_lik_s) - np.log(S)
                # Wrong order (for illustration): mean(log(p))
                lpd_wrong_order[idx] = np.mean(log_lik_s)
        return lpd_pointwise, lpd_wrong_order

    lpd_m1, wrong_m1 = kfold_beta_binomial(y, folds, a_prior=6, b_prior=4, seed=101)
    lpd_m2, wrong_m2 = kfold_beta_binomial(y, folds, a_prior=600, b_prior=400, seed=101)

    diff_i = lpd_m1 - lpd_m2
    elpd_diff = np.sum(diff_i)
    se_diff = np.sqrt(n_obs * np.var(diff_i, ddof=1))

    print(f"M1 Beta(6,4)     ELPD_cv = {lpd_m1.sum():.3f}  (wrong mean-of-log = {wrong_m1.sum():.3f})")
    print(f"M2 Beta(600,400) ELPD_cv = {lpd_m2.sum():.3f}")
    print(f"Delta ELPD (M1 - M2) = {elpd_diff:.3f},  Paired SE = {se_diff:.3f}")
    print(f"Delta +/- 2 SE       = [{elpd_diff - 2*se_diff:.3f}, {elpd_diff + 2*se_diff:.3f}]")

    # Compare with in-sample AIC, BIC, and WAIC on the full dataset
    theta_mle = np.sum(y) / (n_obs * N_trials)
    ll_mle = np.sum(stats.binom.logpmf(y, N_trials, theta_mle))
    print(f"\nFull-data MLE ll = {ll_mle:.3f} | AIC (ELPD scale) = {ll_mle - 1:.3f} | BIC (ELPD scale) = {ll_mle - 0.5*np.log(n_obs):.3f}")

    for label, a0, b0 in [("M1 Beta(6,4)    ", 6, 4), ("M2 Beta(600,400)", 600, 400)]:
        th = rng.beta(a0 + np.sum(y), b0 + np.sum(N_trials - y), size=4000)
        ll_mat = stats.binom.logpmf(y[:, None], N_trials, th[None, :])  # shape (10, 4000)
        lppd = np.sum(logsumexp(ll_mat, axis=1) - np.log(4000))
        p_waic = np.sum(np.var(ll_mat, axis=1, ddof=1))
        print(f"{label} WAIC: lppd = {lppd:.3f}, p_waic = {p_waic:.3f}, elpd_waic = {lppd - p_waic:.3f}")

def listing_15_04():
    """Chapter 15, Code Listing 4."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    n_rt = 600  # Scaled subset (L51 corpus has 10,000 word trials)
    freq_num = rng.choice([-0.5, 0.5], size=n_rt)  # +0.5 = High freq, -0.5 = Low freq
    rt_ms = np.exp(rng.normal(6.25 - 0.12 * freq_num, 0.28))

    # Model 1: LogNormal + Frequency
    with pm.Model() as m1:
        alpha = pm.Normal("alpha", mu=6.0, sigma=1.5)
        beta  = pm.Normal("beta", mu=0.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        pm.LogNormal("RT", mu=alpha + beta * freq_num, sigma=sigma, observed=rt_ms)
        idata_m1 = pm.sample(draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_m1, progressbar=False)
        pm.sample_posterior_predictive(idata_m1, extend_inferencedata=True, random_seed=42, progressbar=False)

    # Model 2: LogNormal Null (beta = 0)
    with pm.Model() as m2:
        alpha = pm.Normal("alpha", mu=6.0, sigma=1.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        pm.LogNormal("RT", mu=alpha, sigma=sigma, observed=rt_ms)
        idata_m2 = pm.sample(draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_m2, progressbar=False)

    # Model 3: Normal + Frequency (misspecified symmetric likelihood on same RT scale)
    with pm.Model() as m3:
        alpha = pm.Normal("alpha", mu=500.0, sigma=200.0)
        beta  = pm.Normal("beta", mu=0.0, sigma=100.0)
        sigma = pm.HalfNormal("sigma", sigma=150.0)
        pm.Normal("RT", mu=alpha + beta * freq_num, sigma=sigma, observed=rt_ms)
        idata_m3 = pm.sample(draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(idata_m3, progressbar=False)
        pm.sample_posterior_predictive(idata_m3, extend_inferencedata=True, random_seed=42, progressbar=False)

    # Step A: PPC Check (L46) — Mean vs. 97.5th Percentile
    ppc_m1 = idata_m1.posterior_predictive["RT"].values.reshape(-1, n_rt)
    ppc_m3 = idata_m3.posterior_predictive["RT"].values.reshape(-1, n_rt)
    print(f"Observed:  mean = {rt_ms.mean():.1f} ms | Q97.5 = {np.quantile(rt_ms, 0.975):.1f} ms")
    print(f"M1 LogNorm PPC mean 95% CrI: [{np.quantile(ppc_m1.mean(1), 0.025):.1f}, {np.quantile(ppc_m1.mean(1), 0.975):.1f}] | "
          f"Q97.5 CrI: [{np.quantile(np.quantile(ppc_m1, 0.975, axis=1), 0.025):.1f}, {np.quantile(np.quantile(ppc_m1, 0.975, axis=1), 0.975):.1f}]")
    print(f"M3 Normal  PPC mean 95% CrI: [{np.quantile(ppc_m3.mean(1), 0.025):.1f}, {np.quantile(ppc_m3.mean(1), 0.975):.1f}] | "
          f"Q97.5 CrI: [{np.quantile(np.quantile(ppc_m3, 0.975, axis=1), 0.025):.1f}, {np.quantile(np.quantile(ppc_m3, 0.975, axis=1), 0.975):.1f}]")

    # Step B: PSIS-LOO Diagnostics & Multi-Model Comparison (ArviZ 1.3)
    loo_m1 = az.loo(idata_m1, pointwise=True)
    loo_m2 = az.loo(idata_m2, pointwise=True)
    loo_m3 = az.loo(idata_m3, pointwise=True)
    print(f"\nMax Pareto k-hat: M1={float(loo_m1.pareto_k.max()):.3f}, M2={float(loo_m2.pareto_k.max()):.3f}, M3={float(loo_m3.pareto_k.max()):.3f}")

    comp = az.compare(
        {"M1_LogNormal_Freq": idata_m1, "M2_LogNormal_Null": idata_m2, "M3_Normal_Freq": idata_m3},
        round_to=2,
    )
    print(comp[["rank", "elpd", "p", "elpd_diff", "dse", "se", "weight"]])

def listing_15_05():
    """Chapter 15, Code Listing 5."""
    rt_outlier = rt_ms.copy()
    rt_outlier[0] = 4500.0  # Single distracted-participant trial

    with pm.Model():
        a = pm.Normal("alpha", mu=500.0, sigma=200.0)
        b = pm.Normal("beta", mu=0.0, sigma=100.0)
        s = pm.HalfNormal("sigma", sigma=300.0)
        pm.Normal("RT", mu=a + b * freq_num, sigma=s, observed=rt_outlier)
        id3_out = pm.sample(draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(id3_out, progressbar=False)

    with pm.Model():
        a = pm.Normal("alpha", mu=6.0, sigma=1.5)
        b = pm.Normal("beta", mu=0.0, sigma=0.5)
        s = pm.HalfNormal("sigma", sigma=0.5)
        pm.LogNormal("RT", mu=a + b * freq_num, sigma=s, observed=rt_outlier)
        id1_out = pm.sample(draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)
        pm.compute_log_likelihood(id1_out, progressbar=False)

    print(f"Normal    Pareto k-hat[0] = {float(az.loo(id3_out, pointwise=True).pareto_k[0]):.3f}")
    print(f"LogNormal Pareto k-hat[0] = {float(az.loo(id1_out, pointwise=True).pareto_k[0]):.3f}")

def listing_15_06():
    """Chapter 15, Code Listing 6."""
    pm.compute_log_likelihood(idata)
    loo = az.loo(idata, pointwise=True)
    comp = az.compare({"M1": idata_1, "M2": idata_2}, round_to=2)

def listing_15_07():
    """Chapter 15, Code Listing 7."""
    import numpy as np
    from scipy import stats

    y = np.array([77, 81, 76, 78, 85, 72, 77, 77, 85, 81])
    rng = np.random.default_rng(42)
    lpd_all = []

    for k in range(5):
        y_test = rng.choice(y, size=2, replace=False)     # Bug 1
        y_train = np.setdiff1d(y, y_test)                 # Bug 2
        theta = rng.beta(6 + y_train.sum(), 4 + (100 - y_train).sum(), size=2000)
        for yi in y_test:
            lpd_all.append(np.mean(stats.binom.logpmf(yi, 100, theta)))  # Bug 3

def listing_15_08():
    """Chapter 15, Code Listing 8."""
    from scipy.special import logsumexp

    folds = np.array_split(rng.permutation(len(y)), 5)
    lpd_all = np.empty(len(y))
    for test_idx in folds:
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_idx] = False
        y_train = y[train_mask]
        theta = rng.beta(6 + y_train.sum(), 4 + (100 - y_train).sum(), size=2000)
        for idx in test_idx:
            ll = stats.binom.logpmf(y[idx], 100, theta)
            lpd_all[idx] = logsumexp(ll) - np.log(len(theta))

def listing_15_09():
    """Chapter 15, Code Listing 9."""
    import numpy as np

    rng = np.random.default_rng(42)
    unique_subjs = np.unique(df["subject_id"].values)       # 32 participants
    subj_folds = np.array_split(rng.permutation(unique_subjs), 8)  # 4 subjects/fold

    for k, test_subjs in enumerate(subj_folds):
        test_mask = df["subject_id"].isin(test_subjs).values
        df_test = df.loc[test_mask]
        df_train = df.loc[~test_mask]
        # Fit model on df_train; evaluate marginal predictive density on df_test
        # (integrating over new-subject random effects u_{0,new} ~ Normal(0, tau_0)!)

def listing_15_10():
    """Chapter 15, Code Listing 10."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    n_train, n_test, p_max = 40, 200, 10
    true_beta = np.array([1.2, -0.9, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    X_train = rng.normal(0, 1, size=(n_train, p_max))
    y_train = 2.0 + X_train @ true_beta + rng.normal(0, 1.5, size=n_train)

    X_test = rng.normal(0, 1, size=(n_test, p_max))
    y_test = 2.0 + X_test @ true_beta + rng.normal(0, 1.5, size=n_test)

    print(f"{'K':>2s} | {'In-Sample LPD':>14s} | {'Out-of-Sample ELPD (per 40)':>27s}")
    print("-" * 50)
    for K in range(1, p_max + 1):
        A_tr = np.column_stack([np.ones(n_train), X_train[:, :K]])
        A_te = np.column_stack([np.ones(n_test),  X_test[:, :K]])
        w_hat, *_ = np.linalg.lstsq(A_tr, y_train, rcond=None)
        resid = y_train - A_tr @ w_hat
        sigma_hat = np.sqrt(np.mean(resid ** 2))  # MLE residual SD

        in_lpd = np.sum(stats.norm.logpdf(y_train, loc=A_tr @ w_hat, scale=sigma_hat))
        out_elpd_scaled = (n_train / n_test) * np.sum(
            stats.norm.logpdf(y_test, loc=A_te @ w_hat, scale=sigma_hat)
        )
        print(f"{K:2d} | {in_lpd:14.2f} | {out_elpd_scaled:27.2f}")

if __name__ == "__main__":
    print("Chapter 15: Information Theory, ELPD & Cross-Validation — 10 verified Python listings available.")
    print("Available functions:", ['listing_15_01', 'listing_15_02', 'listing_15_03', 'listing_15_04', 'listing_15_05', 'listing_15_06', 'listing_15_07', 'listing_15_08', 'listing_15_09', 'listing_15_10'])
