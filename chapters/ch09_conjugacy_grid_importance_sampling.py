"""Chapter 09: Analytical Conjugacy, Grid Approximation & Importance Sampling

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_09_01():
    """Chapter 09, Code Listing 1."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(42)

    # Word recognition data (L27): 5 blocks x 50 trials, Beta(90, 10) prior
    obs_counts = np.array([45, 40, 39, 47, 48])
    total_successes, total_trials = obs_counts.sum(), 50 * len(obs_counts)  # 219, 250
    a_prior, b_prior = 90, 10

    # 1. Exact analytical posterior: Beta(309, 41)
    exact = stats.beta(a_prior + total_successes, b_prior + total_trials - total_successes)
    exact_cri = exact.ppf([0.025, 0.975])
    print(f"Analytical Beta(309, 41): mean={exact.mean():.4f}, sd={exact.std():.4f}, 95% CrI=[{exact_cri[0]:.4f}, {exact_cri[1]:.4f}]")

    # 2. Log-space Grid Approximation at G = 1,000; 10,000; 100,000
    for G in [1_000, 10_000, 100_000]:
        theta_grid = np.linspace(1e-6, 1 - 1e-6, G)
        log_unnorm = stats.binom.logpmf(total_successes, total_trials, theta_grid) + stats.beta.logpdf(theta_grid, a_prior, b_prior)
        weights = np.exp(log_unnorm - logsumexp(log_unnorm))
        draws = rng.choice(theta_grid, size=4_000, replace=True, p=weights)
        pts_in_cri = np.sum((theta_grid >= exact_cri[0]) & (theta_grid <= exact_cri[1]))
        cri_g = np.quantile(draws, [0.025, 0.975])
        print(f"Grid G={G:>7,}: mean={draws.mean():.4f}, sd={draws.std(ddof=1):.4f}, 95% CrI=[{cri_g[0]:.4f}, {cri_g[1]:.4f}], pts_in_95CrI={pts_in_cri:>5}, unique={len(np.unique(draws)):>4}")

def listing_09_02():
    """Chapter 09, Code Listing 2."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    # PART A: 1D Word Recognition — Comparing Proposals & Uncorrected Bias (L29)
    rng = np.random.default_rng(42)
    total_successes, total_trials, a_prior, b_prior, S = 219, 250, 90, 10, 10_000

    def run_is(proposal, label, rng):
        tp = np.clip(proposal.rvs(size=S, random_state=rng), 1e-12, 1 - 1e-12)
        log_w = stats.binom.logpmf(total_successes, total_trials, tp) + stats.beta.logpdf(tp, a_prior, b_prior) - proposal.logpdf(tp)
        w = np.exp(log_w - logsumexp(log_w))
        ess = 1.0 / np.sum(w ** 2)
        mean_is = np.sum(w * tp)
        sd_is = np.sqrt(np.sum(w * (tp - mean_is) ** 2))
        cri = np.quantile(rng.choice(tp, size=4_000, replace=True, p=w), [0.025, 0.975])
        print(f"{label:<19} | mean={mean_is:.4f} | sd={sd_is:.4f} | 95% CrI=[{cri[0]:.4f}, {cri[1]:.4f}] | ESS={ess:6.1f} ({100*ess/S:4.1f}%) | max_w={w.max():.4f}")

    run_is(stats.uniform(0, 1), "Uniform(0, 1)", rng)
    run_is(stats.beta(9, 1), "Beta(9, 1) [L29]", rng)
    run_is(stats.beta(20, 20), "Beta(20, 20) [Bad]", rng)

    # Forgetting /q(theta) shifts target to Beta(309+9-1, 41+1-1) = Beta(317, 41)
    tp_b = stats.beta(9, 1).rvs(size=S, random_state=np.random.default_rng(42))
    lw_b = stats.binom.logpmf(total_successes, total_trials, tp_b) + stats.beta.logpdf(tp_b, a_prior, b_prior)
    w_b = np.exp(lw_b - logsumexp(lw_b))
    print(f"Biased (no /q)     | mean={np.sum(w_b * tp_b):.4f} vs exact Beta(317, 41) mean={317/358:.4f}")

    # PART B: 2D Non-Conjugate RT Model — y_i ~ Normal(mu, sigma), mu ~ N(300,100), sigma ~ HalfNormal(50)
    rng2 = np.random.default_rng(42)
    rt_obs = rng2.normal(loc=265.0, scale=38.0, size=40)
    S_2d = 50_000
    q_mu, q_sig = stats.t(df=4, loc=270.0, scale=40.0), stats.gamma(a=4.0, scale=15.0)
    mu_p, sig_p = q_mu.rvs(S_2d, random_state=rng2), q_sig.rvs(S_2d, random_state=rng2)

    log_lik = stats.norm.logpdf(rt_obs[None, :], loc=mu_p[:, None], scale=sig_p[:, None]).sum(axis=1)
    log_prior = stats.norm.logpdf(mu_p, 300.0, 100.0) + stats.halfnorm.logpdf(sig_p, scale=50.0)
    log_q = q_mu.logpdf(mu_p) + q_sig.logpdf(sig_p)
    w_2d = np.exp((log_lik + log_prior - log_q) - logsumexp(log_lik + log_prior - log_q))

    idx = rng2.choice(S_2d, size=4_000, replace=True, p=w_2d)
    print(f"\n2D IS (S={S_2d:,}): ESS={1/np.sum(w_2d**2):.1f} ({100/(S_2d*np.sum(w_2d**2)):.1f}%), max_w={w_2d.max():.4f}")
    print(f"  mu    : mean={mu_p[idx].mean():.2f}, sd={mu_p[idx].std(ddof=1):.2f}, 95% CrI={np.quantile(mu_p[idx], [0.025, 0.975]).round(2)}")
    print(f"  sigma : mean={sig_p[idx].mean():.2f}, sd={sig_p[idx].std(ddof=1):.2f}, 95% CrI={np.quantile(sig_p[idx], [0.025, 0.975]).round(2)}")

def listing_09_03():
    """Chapter 09, Code Listing 3."""
    rng = np.random.default_rng(123)
    theta_p = stats.beta(20, 20).rvs(size=10_000, random_state=rng)
    w = stats.binom.pmf(82, 100, theta_p) * stats.beta.pdf(theta_p, 2, 2)
    w = w / w.sum()
    print(np.sum(w * theta_p))

def listing_09_04():
    """Chapter 09, Code Listing 4."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(123)
    q = stats.beta(5, 2)
    tp = q.rvs(size=10_000, random_state=rng)
    log_w = stats.binom.logpmf(82, 100, tp) + stats.beta.logpdf(tp, 2, 2) - q.logpdf(tp)
    w = np.exp(log_w - logsumexp(log_w))
    print(f"mean={np.sum(w * tp):.4f}, ESS={1/np.sum(w**2):.1f}")
    # Verified output: mean=0.8080, ESS=3223.8 (Exact Beta(84, 20) mean = 0.8077)

def listing_09_05():
    """Chapter 09, Code Listing 5."""
    import numpy as np
    import pandas as pd
    from scipy import stats

    rng = np.random.default_rng(42)

    # 1. Beta-Binomial: Go/No-Go inhibitory control (2 sequential sessions)
    a0, b0 = 6.0, 4.0           # Prior: Beta(6, 4) -> 10 ghost trials, mean = 0.60
    k1, n1 = 18, 25             # Session 1
    k2, n2 = 21, 25             # Session 2
    a_batch, b_batch = a0 + (k1 + k2), b0 + ((n1 - k1) + (n2 - k2))
    a_seq, b_seq = (a0 + k1) + k2, (b0 + (n1 - k1)) + (n2 - k2)
    bb_exact_mean = a_batch / (a_batch + b_batch)
    bb_exact_sd = np.sqrt(
        (a_batch * b_batch) / ((a_batch + b_batch) ** 2 * (a_batch + b_batch + 1))
    )
    bb_mc = rng.beta(a_batch, b_batch, size=50_000)

    # 2. Gamma-Poisson (RATE parameterization): Daily mind-wandering counts
    alpha0, beta0 = 4.0, 2.0    # Prior: 4 ghost events across 2 ghost days
    y_counts = np.array([3, 5, 2, 4, 6, 3, 4, 5])  # n = 8 days, sum = 32
    alpha_post = alpha0 + y_counts.sum()
    beta_post = beta0 + len(y_counts)
    gp_exact_mean = alpha_post / beta_post
    gp_exact_sd = np.sqrt(alpha_post) / beta_post
    # CRITICAL: SciPy uses scale = 1 / rate!
    gp_mc = stats.gamma.rvs(a=alpha_post, scale=1.0 / beta_post, size=50_000, random_state=rng)

    # 3. Normal-Normal (Known sigma_0 = 45 ms): Stroop RT (ms)
    mu0, tau0, sigma0 = 520.0, 60.0, 45.0
    y_rt = np.array([485, 512, 498, 530, 476, 505, 492, 518, 488, 506], dtype=float)
    n_rt, y_bar = len(y_rt), y_rt.mean()
    prec0, prec_data = 1.0 / (tau0 ** 2), n_rt / (sigma0 ** 2)
    prec_post = prec0 + prec_data
    mu_post = (prec0 * mu0 + prec_data * y_bar) / prec_post
    tau_post = np.sqrt(1.0 / prec_post)
    nn_mc = rng.normal(mu_post, tau_post, size=50_000)

    # 4. Dirichlet-Multinomial: 4-choice cognitive strategy counts
    alpha_dir0 = np.array([2.0, 2.0, 2.0, 2.0])   # 8 ghost trials
    c_obs = np.array([22, 11, 5, 2])              # N = 40 real trials
    alpha_dir_post = alpha_dir0 + c_obs
    dir_means = alpha_dir_post / alpha_dir_post.sum()
    dir_sd1 = np.sqrt(dir_means[0] * (1.0 - dir_means[0]) / (alpha_dir_post.sum() + 1.0))
    dir_mc = rng.dirichlet(alpha_dir_post, size=50_000)

    summary_df = pd.DataFrame([
        {"Family": "Beta-Binomial", "Prior_Params": "Beta(6, 4)", "Data_Summary": "k=39, N=50",
         "Posterior_Params": f"Beta({a_batch:.0f}, {b_batch:.0f})",
         "Exact_Mean": round(bb_exact_mean, 4), "MC_Mean": round(bb_mc.mean(), 4),
         "Exact_SD": round(bb_exact_sd, 4), "MC_SD": round(bb_mc.std(ddof=1), 4)},
        {"Family": "Gamma-Poisson", "Prior_Params": "Gamma(4, 2)", "Data_Summary": "sum=32, n=8",
         "Posterior_Params": f"Gamma({alpha_post:.0f}, {beta_post:.0f})",
         "Exact_Mean": round(gp_exact_mean, 4), "MC_Mean": round(gp_mc.mean(), 4),
         "Exact_SD": round(gp_exact_sd, 4), "MC_SD": round(gp_mc.std(ddof=1), 4)},
        {"Family": "Normal-Normal", "Prior_Params": "N(520, 60)", "Data_Summary": f"ybar={y_bar:.1f}, n=10",
         "Posterior_Params": f"N({mu_post:.2f}, {tau_post:.2f})",
         "Exact_Mean": round(mu_post, 4), "MC_Mean": round(nn_mc.mean(), 4),
         "Exact_SD": round(tau_post, 4), "MC_SD": round(nn_mc.std(ddof=1), 4)},
        {"Family": "Dirichlet-Multinomial (theta_1)", "Prior_Params": "Dir(2,2,2,2)",
         "Data_Summary": "c=(22,11,5,2)", "Posterior_Params": "Dir(24,13,7,4)",
         "Exact_Mean": round(dir_means[0], 4), "MC_Mean": round(dir_mc[:, 0].mean(), 4),
         "Exact_SD": round(dir_sd1, 4), "MC_SD": round(dir_mc[:, 0].std(ddof=1), 4)},
    ])
    print(summary_df.to_string(index=False))
    print(f"Batch == Sequential Beta-Binomial? {(a_batch == a_seq) and (b_batch == b_seq)}")
    print(f"Dirichlet posterior means: {np.round(dir_means, 4)}")
    print(f"Normal-Normal prior weight = {prec0/prec_post:.4f}, data weight = {prec_data/prec_post:.4f}")

def listing_09_06():
    """Chapter 09, Code Listing 6."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    from scipy.special import logsumexp, gamma as gamma_fn

    # PART A: 1D Peak Straddling (sharp posterior: Normal(0.5037, 0.004) on [0, 1])
    mu_true, sd_true = 0.5037, 0.004
    rows_1d = []
    for G in [20, 50, 100, 250, 1000, 5000]:
        grid = np.linspace(0.0, 1.0, G)
        step = grid[1] - grid[0]
        log_p = stats.norm.logpdf(grid, loc=mu_true, scale=sd_true)
        w = np.exp(log_p - logsumexp(log_p))
        est_mean = np.sum(w * grid)
        est_sd = np.sqrt(np.sum(w * (grid - est_mean) ** 2))
        rows_1d.append({
            "G": G, "Step_Size": round(step, 5), "Pts_per_SD": round(sd_true / step, 2),
            "Grid_Mean": round(est_mean, 5), "Mean_Err": round(abs(est_mean - mu_true), 5),
            "Grid_SD": round(est_sd, 5), "SD_Ratio": round(est_sd / sd_true, 3),
        })
    print("--- PART A: 1D Peak Straddling (True mu=0.50370, True SD=0.00400) ---")
    print(pd.DataFrame(rows_1d).to_string(index=False))

    # PART B: 2D Diagonal Ridge Aliasing (G=30 per axis -> 900 cells on [-4, 4]^2)
    G_2d = 30
    g1 = np.linspace(-4.0, 4.0, G_2d)
    X, Y = np.meshgrid(g1, g1, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    diff = pts[:, 0] - pts[:, 1]

    for label, mean_vec in [("Centered Ridge (0, 0)", [0.0, 0.0]),
                            ("Half-Step Shifted Ridge (0.138, 0)", [0.138, 0.0])]:
        rows_2d = []
        for rho in [0.00, 0.80, 0.95, 0.99, 0.998]:
            cov = np.array([[1.0, rho], [rho, 1.0]])
            log_p = stats.multivariate_normal.logpdf(pts, mean=mean_vec, cov=cov)
            w = np.exp(log_p - logsumexp(log_p))
            n_99 = int(np.searchsorted(np.cumsum(np.sort(w)[::-1]), 0.99) + 1)
            est_mean_diff = np.sum(w * diff)
            est_var_diff = np.sum(w * (diff - est_mean_diff) ** 2)
            true_var_diff = 2.0 * (1.0 - rho)
            rows_2d.append({
                "rho": rho, "Cells_99pct": n_99, "Pct_Useful": round(100.0 * n_99 / len(w), 2),
                "True_Var_Diff": round(true_var_diff, 4), "Grid_Var_Diff": round(est_var_diff, 4),
                "Var_Ratio": round(est_var_diff / true_var_diff, 3),
            })
        print(f"\n--- PART B: 2D {label} (30x30 = 900 Grid, step=0.276) ---")
        print(pd.DataFrame(rows_2d).to_string(index=False))

    # PART C: Hypercube Corner Emptiness & G^K Memory Explosion (G=20)
    rows_kd = []
    for K in [1, 2, 3, 5, 8, 10, 15]:
        vol_ratio = (np.pi ** (K / 2.0)) / (gamma_fn(K / 2.0 + 1.0) * (2.0 ** K))
        total_pts = 20 ** K
        ram_gb = (total_pts * 8) / (1024 ** 3)
        rows_kd.append({
            "Dims_K": K, "Sphere_in_Cube_Pct": f"{100.0 * vol_ratio:.6f}%",
            "Grid_Pts_G20": f"{total_pts:.2e}", "Float64_RAM_GB": f"{ram_gb:.2e}",
        })
    print("\n--- PART C: Inscribed Hypersphere Volume & Memory Explosion (G=20) ---")
    print(pd.DataFrame(rows_kd).to_string(index=False))

def listing_09_07():
    """Chapter 09, Code Listing 7."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    from scipy.special import logsumexp

    # PART A: High-Dimensional ESS Collapse (Target N(0,1)^K vs Proposal N(0, 1.5)^K)
    rng = np.random.default_rng(42)
    c, S = 1.50, 20_000
    rows_dim = []
    for K in [1, 2, 5, 10, 20, 30, 40]:
        theta = rng.normal(0.0, c, size=(S, K))
        log_w = (
            stats.norm.logpdf(theta, 0.0, 1.0).sum(axis=1)
            - stats.norm.logpdf(theta, 0.0, c).sum(axis=1)
        )
        w_norm = np.exp(log_w - logsumexp(log_w))
        ess = 1.0 / np.sum(w_norm ** 2)
        eff_theory = (np.sqrt(2.0 * c ** 2 - 1.0) / (c ** 2)) ** K
        rows_dim.append({
            "K": K, "Theory_Eff_Pct": round(100.0 * eff_theory, 2),
            "Emp_ESS": round(ess, 1), "Emp_Eff_Pct": round(100.0 * ess / S, 2),
            "Max_Wt_Pct": round(100.0 * w_norm.max(), 2),
        })
    print("--- PART A: High-D ESS Collapse (Target N(0,1)^K, Proposal N(0, 1.5)^K, S=20,000) ---")
    print(pd.DataFrame(rows_dim).to_string(index=False))

    # PART B: Heavy-Tail Trap — Target Student-t(df=3, loc=0, scale=1), True Var = 3.000
    checkpoints = [1000, 5000, 10000, 15000, 20000]
    print("\n--- PART B: Running Diagnostics for Student-t(3, 0, 1) Target (True Var = 3.000) ---")

    for label, sampler, log_q_fn in [
        ("Normal(0, 0.70) [LIGHT-TAIL TRAP]",
         lambda r: r.normal(0.0, 0.70, size=S),
         lambda x: stats.norm.logpdf(x, 0.0, 0.70)),
        ("Student-t(3, 0, 1.5) [SAFE HEAVY]",
         lambda r: stats.t.rvs(df=3, loc=0.0, scale=1.5, size=S, random_state=r),
         lambda x: stats.t.logpdf(x, df=3, loc=0.0, scale=1.5)),
    ]:
        rng_sub = np.random.default_rng(42)
        th = sampler(rng_sub)
        lw = stats.t.logpdf(th, df=3, loc=0.0, scale=1.0) - log_q_fn(th)
        print(f"\n  Proposal: {label}")
        for m in checkpoints:
            wm = np.exp(lw[:m] - logsumexp(lw[:m]))
            est_m = np.sum(wm * th[:m])
            est_v = np.sum(wm * (th[:m] - est_m) ** 2)
            ess_m = 1.0 / np.sum(wm ** 2)
            print(f"    S={m:5d} | Mean={est_m:+.4f} | Var={est_v:.3f} | ESS={ess_m:7.1f} | Max_w={100*wm.max():5.2f}%")

def listing_09_08():
    """Chapter 09, Code Listing 8."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    y = rng.normal(320.0, 35.0, size=100)
    S = 30_000

    mu_s = rng.normal(320.0, 20.0, size=S)
    sig_s = stats.gamma.rvs(a=10.0, scale=0.4, size=S, random_state=rng)   # <-- LINE A

    lik = np.prod(stats.norm.pdf(y[:, None], mu_s[None, :], sig_s[None, :]), axis=0)  # <-- LINE B
    prior = stats.norm.pdf(mu_s, 300.0, 50.0) * stats.halfnorm.pdf(sig_s, scale=40.0)
    w_raw = lik * prior                                                   # <-- LINE C
    w = w_raw / np.sum(w_raw)

    print("mu_hat =", np.sum(w * mu_s), "sig_hat =", np.sum(w * sig_s))

def listing_09_09():
    """Chapter 09, Code Listing 9."""
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(42)
    y = rng.normal(320.0, 35.0, size=100)
    S = 30_000

    # Proposal centered near sample mean/SD with safe spread (Gamma rate=0.4 -> scale=1/0.4=2.5)
    mu_s = rng.normal(320.0, 20.0, size=S)
    sig_s = stats.gamma.rvs(a=10.0, scale=1.0 / 0.4, size=S, random_state=rng)  # Fixed Line A

    # Log-space evaluation prevents float64 underflow (Fixed Line B)
    log_lik = stats.norm.logpdf(y[:, None], loc=mu_s[None, :], scale=sig_s[None, :]).sum(axis=0)
    log_prior = (
        stats.norm.logpdf(mu_s, loc=300.0, scale=50.0)
        + stats.halfnorm.logpdf(sig_s, scale=40.0)
    )
    log_q = (
        stats.norm.logpdf(mu_s, loc=320.0, scale=20.0)
        + stats.gamma.logpdf(sig_s, a=10.0, scale=1.0 / 0.4)
    )

    # Log-importance weights with -log_q bias correction (Fixed Line C)
    log_w = log_lik + log_prior - log_q
    w = np.exp(log_w - logsumexp(log_w))

    ess = 1.0 / np.sum(w ** 2)
    mu_hat = np.sum(w * mu_s)
    sig_hat = np.sum(w * sig_s)
    print(f"mu_hat = {mu_hat:.2f} ms | sig_hat = {sig_hat:.2f} ms | ESS = {ess:.1f} ({100*ess/S:.1f}%)")

if __name__ == "__main__":
    print("Chapter 09: Analytical Conjugacy, Grid Approximation & Importance Sampling — 9 verified Python listings available.")
    print("Available functions:", ['listing_09_01', 'listing_09_02', 'listing_09_03', 'listing_09_04', 'listing_09_05', 'listing_09_06', 'listing_09_07', 'listing_09_08', 'listing_09_09'])
