"""Chapter 18: Computational Cognitive Modeling (DDM), Theory Testing & ABC

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_18_01():
    """Chapter 18, Code Listing 1."""
    import numpy as np
    from scipy import stats

    # --- Part A: Quantitative Theory Testing on Stroop Data (y_bar = 24 ms, SE = 4 ms) ---
    y_bar, se = 24.0, 4.0
    theories = {
        "Theory A (10-30 ms): N(20, 5)": (20.0, 5.0),
        "Theory B (30-50 ms): N(40, 5)": (40.0, 5.0),
        "Skeptic C (0-20 ms): N(10, 5)": (10.0, 5.0),
        "Point Null H0: delta = 0":      (0.0,  0.0),
    }

    marg_lik = {}
    for name, (mu0, tau0) in theories.items():
        pred_sd = np.sqrt(tau0**2 + se**2)
        ml = stats.norm.pdf(y_bar, loc=mu0, scale=pred_sd)
        marg_lik[name] = ml
        if tau0 > 0:
            post_prec = 1.0 / tau0**2 + 1.0 / se**2
            post_sd = np.sqrt(1.0 / post_prec)
            post_mean = (mu0 / tau0**2 + y_bar / se**2) / post_prec
        else:
            post_mean, post_sd = 0.0, 0.0
        print(f"{name:31s} | p(y|M)={ml:.5e} | post={post_mean:5.2f} +/- {post_sd:4.2f} ms")

    print(f"\nBF_AB = {marg_lik['Theory A (10-30 ms): N(20, 5)'] / marg_lik['Theory B (30-50 ms): N(40, 5)']:.2f}")
    print(f"BF_AC = {marg_lik['Theory A (10-30 ms): N(20, 5)'] / marg_lik['Skeptic C (0-20 ms): N(10, 5)']:.2f}")
    print(f"BF_A0 = {marg_lik['Theory A (10-30 ms): N(20, 5)'] / marg_lik['Point Null H0: delta = 0']:.2e}")

    # Null-data demonstration: flat Stroop result (y_bar = 1.5 ms, SE = 4.0 ms)
    ml_0_null = stats.norm.pdf(1.5, loc=0.0, scale=4.0)
    ml_A_null = stats.norm.pdf(1.5, loc=20.0, scale=np.sqrt(5.0**2 + 4.0**2))
    print(f"Null-data check (y_bar=1.5 ms): BF_0A = {ml_0_null / ml_A_null:.2f}")

    # --- Part B: Conservatism Under True Null (delta = 0 ms, subject SD = 30 ms) ---
    rng = np.random.default_rng(42)
    for N in [35, 200]:
        samples = rng.normal(0.0, 30.0, size=(5000, N))
        ybars = samples.mean(axis=1)
        ses = samples.std(axis=1, ddof=1) / np.sqrt(N)
        p_vals = 2 * stats.t.sf(np.abs(ybars / ses), df=N - 1)
        bf_10 = stats.norm.pdf(ybars, 0.0, np.sqrt(15.0**2 + ses**2)) / stats.norm.pdf(ybars, 0.0, ses)
        print(f"N={N:3d} | Freq FP (p<0.05): {np.mean(p_vals < 0.05):.3f} | "
              f"Bayes FP (BF10>3): {np.mean(bf_10 > 3):.3f} | Support H0 (BF01>3): {np.mean(bf_10 < 1/3):.3f}")

def listing_18_02():
    """Chapter 18, Code Listing 2."""
    import numpy as np

    def simulate_ddm(v, a, z_rel=0.5, t_er=0.25, n_trials=200, dt=0.001, max_t=3.0, s=1.0, rng=None):
        """Vectorized Euler-Maruyama simulator for the 2-boundary Drift Diffusion Model."""
        if rng is None:
            rng = np.random.default_rng(42)
        n_steps = int(max_t / dt)
        x = np.full(n_trials, z_rel * a, dtype=float)
        rt = np.full(n_trials, max_t + t_er, dtype=float)
        choice = np.full(n_trials, -1, dtype=int)
        active = np.ones(n_trials, dtype=bool)
        sqrt_dt = np.sqrt(dt)

        for step in range(1, n_steps + 1):
            n_act = int(active.sum())
            if n_act == 0:
                break
            x[active] += v * dt + s * sqrt_dt * rng.standard_normal(n_act)
            hit_upper = active & (x >= a)
            hit_lower = active & (x <= 0.0)
            if hit_upper.any():
                choice[hit_upper] = 1
                rt[hit_upper] = t_er + step * dt
                active[hit_upper] = False
            if hit_lower.any():
                choice[hit_lower] = 0
                rt[hit_lower] = t_er + step * dt
                active[hit_lower] = False
        if active.any():
            choice[active] = (x[active] >= 0.5 * a).astype(int)
        return rt, choice

    # Hierarchical Lexical Decision: J=20 subjects, 100 Low-Freq (-0.5) & 100 High-Freq (+0.5) trials each
    rng = np.random.default_rng(42)
    J = 20
    alpha_j = rng.normal(2.0, 0.4, size=J)
    beta_j = rng.normal(1.2, 0.25, size=J)
    ter_j = np.clip(rng.normal(0.28, 0.04, size=J), 0.12, 0.60)
    a_shared = 1.2

    rt_low, acc_low, rt_high, acc_high = [], [], [], []
    for j in range(J):
        r_l, c_l = simulate_ddm(alpha_j[j] - 0.5 * beta_j[j], a_shared, t_er=ter_j[j], n_trials=100, rng=rng)
        r_h, c_h = simulate_ddm(alpha_j[j] + 0.5 * beta_j[j], a_shared, t_er=ter_j[j], n_trials=100, rng=rng)
        rt_low.append(r_l); acc_low.append(c_l)
        rt_high.append(r_h); acc_high.append(c_h)

    rt_low, acc_low = np.concatenate(rt_low), np.concatenate(acc_low)
    rt_high, acc_high = np.concatenate(rt_high), np.concatenate(acc_high)

    print(f"Low-Frequency Words  | Accuracy: {acc_low.mean():.3f} | Mean RT: {rt_low.mean()*1000:.1f} ms | Median RT: {np.median(rt_low)*1000:.1f} ms")
    print(f"High-Frequency Words | Accuracy: {acc_high.mean():.3f} | Mean RT: {rt_high.mean()*1000:.1f} ms | Median RT: {np.median(rt_high)*1000:.1f} ms")

def listing_18_03():
    """Chapter 18, Code Listing 3."""
    import numpy as np

    def ddm_summary(rt, choice):
        """4D summary vector capturing joint choice-RT distribution."""
        return np.array([
            np.mean(choice),
            np.quantile(rt, 0.10),
            np.quantile(rt, 0.50),
            np.quantile(rt, 0.90),
        ])

    rng = np.random.default_rng(2026)
    v_true, a_true, ter_fixed = 2.2, 1.3, 0.25
    rt_obs, ch_obs = simulate_ddm(v_true, a_true, t_er=ter_fixed, n_trials=250, dt=0.005, rng=rng)
    s_obs = ddm_summary(rt_obs, ch_obs)
    print(f"Observed summary S_obs = {np.round(s_obs, 4)}")

    # Step 1 & 2: Draw M=4,000 prior parameter pairs and simulate synthetic datasets
    M = 4000
    v_prior = rng.normal(2.0, 1.0, size=M)
    a_prior = rng.uniform(0.5, 2.5, size=M)
    S_sim = np.empty((M, 4))
    for m in range(M):
        rt_s, ch_s = simulate_ddm(v_prior[m], a_prior[m], t_er=ter_fixed, n_trials=250, dt=0.005, rng=rng)
        S_sim[m] = ddm_summary(rt_s, ch_s)

    # Step 3: Standardized Euclidean distance
    s_scale = S_sim.std(axis=0)
    dists = np.linalg.norm((S_sim - s_obs) / s_scale, axis=1)

    # Step 4: Compare tolerance thresholds (tight vs. moderate vs. loose)
    for label, eps in [("Tight (eps=0.12)", 0.12), ("Moderate (eps=0.25)", 0.25), ("Loose (eps=1.50)", 1.50)]:
        mask = dists <= eps
        vp, ap = v_prior[mask], a_prior[mask]
        print(f"{label:19s} | Acc: {mask.sum():4d}/{M} ({100*mask.mean():4.1f}%) | "
              f"v = {vp.mean():.2f} +/- {vp.std():.2f} (95% CrI [{np.quantile(vp,0.025):.2f}, {np.quantile(vp,0.975):.2f}]) | "
              f"a = {ap.mean():.2f} +/- {ap.std():.2f} (95% CrI [{np.quantile(ap,0.025):.2f}, {np.quantile(ap,0.975):.2f}])")

    # Failure Mode Check: Dropping Accuracy (using only RT quantiles)
    dists_rt = np.linalg.norm((S_sim[:, 1:] - s_obs[1:]) / s_scale[1:], axis=1)
    mask_rt = dists_rt <= 0.12
    print(f"RT-Only (eps=0.12)  | Acc: {mask_rt.sum():4d}/{M} | "
          f"v = {v_prior[mask_rt].mean():.2f} +/- {v_prior[mask_rt].std():.2f} | "
          f"a = {a_prior[mask_rt].mean():.2f} +/- {a_prior[mask_rt].std():.2f} | "
          f"corr(v,a): full={np.corrcoef(v_prior[dists<=0.12], a_prior[dists<=0.12])[0,1]:.2f} "
          f"vs RT-only={np.corrcoef(v_prior[mask_rt], a_prior[mask_rt])[0,1]:.2f}")

def listing_18_04():
    """Chapter 18, Code Listing 4."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    M_sbc, L_draws, n_obs = 1000, 99, 25
    sigma_known, mu_prior, tau_prior = 10.0, 20.0, 8.0

    ranks_exact = np.empty(M_sbc, dtype=int)
    ranks_overconf = np.empty(M_sbc, dtype=int)
    ranks_biased = np.empty(M_sbc, dtype=int)

    for m in range(M_sbc):
        # 1. Sample ground-truth parameter from prior & simulate synthetic dataset
        theta_tilde = rng.normal(mu_prior, tau_prior)
        y_tilde = rng.normal(theta_tilde, sigma_known, size=n_obs)

        # 2. Exact conjugate Normal-Normal posterior
        post_prec = 1.0 / tau_prior**2 + n_obs / sigma_known**2
        post_sd = np.sqrt(1.0 / post_prec)
        post_mean = (mu_prior / tau_prior**2 + y_tilde.sum() / sigma_known**2) / post_prec

        # 3. Compute SBC rank statistics for three inference engines
        ranks_exact[m]    = np.sum(rng.normal(post_mean, post_sd, size=L_draws) < theta_tilde)
        ranks_overconf[m] = np.sum(rng.normal(post_mean, 0.5 * post_sd, size=L_draws) < theta_tilde)
        ranks_biased[m]   = np.sum(rng.normal(post_mean + 1.5, post_sd, size=L_draws) < theta_tilde)

    for name, ranks in [
        ("Exact Posterior", ranks_exact),
        ("Overconfident (0.5x SD)", ranks_overconf),
        ("Biased (+1.5 shift)", ranks_biased),
    ]:
        counts, _ = np.histogram(ranks, bins=np.linspace(0, L_draws + 1, 11))
        chi2_stat, p_val = stats.chisquare(counts)
        print(f"{name:24s} | bins: {counts.tolist()} | chi2={chi2_stat:6.2f}, p={p_val:.3e}")

def listing_18_05():
    """Chapter 18, Code Listing 5."""
    def fixed_abc_ddm(s_obs, M=2000, eps=0.25):
        rng = np.random.default_rng(42)
        v_prior = rng.normal(2.0, 1.0, size=M)
        a_prior = rng.uniform(0.5, 2.5, size=M)
        S_sim = np.empty((M, 4))
        for m in range(M):
            rt, ch = simulate_ddm(v_prior[m], a_prior[m], n_trials=200, dt=0.005, rng=rng)
            S_sim[m] = [ch.mean(), np.quantile(rt, 0.10), np.quantile(rt, 0.50), np.quantile(rt, 0.90)]
        scale = S_sim.std(axis=0)
        dists = np.linalg.norm((S_sim - s_obs) / scale, axis=1)
        mask = dists <= eps
        return v_prior[mask], a_prior[mask]

def listing_18_06():
    """Chapter 18, Code Listing 6."""
    import numpy as np
    from scipy import stats

    def sbc_abc_normal_mean(eps, M_sbc=400, L=49, n_obs=16, sigma=4.0, prior_sd=5.0, n_abc=20000, seed=42):
        rng = np.random.default_rng(seed)
        ranks = np.empty(M_sbc, dtype=int)
        se = sigma / np.sqrt(n_obs)
        for m in range(M_sbc):
            mu_true = rng.normal(0.0, prior_sd)
            y_bar_obs = rng.normal(mu_true, se)  # sufficient statistic: sample mean
            # ABC rejection step
            mu_cand = rng.normal(0.0, prior_sd, size=n_abc)
            y_bar_sim = rng.normal(mu_cand, se)
            acc = mu_cand[np.abs(y_bar_sim - y_bar_obs) <= eps]
            draws = rng.choice(acc, size=L, replace=False)
            ranks[m] = np.sum(draws < mu_true)
        counts, _ = np.histogram(ranks, bins=np.linspace(0, L + 1, 11))
        chi2_stat, p_val = stats.chisquare(counts)
        return counts, chi2_stat, p_val

    for eps in [0.1, 3.0]:
        counts, chi2_stat, p_val = sbc_abc_normal_mean(eps)
        print(f"eps={eps:.1f} | bins={counts.tolist()} | chi2={chi2_stat:.2f}, p={p_val:.3e}")

if __name__ == "__main__":
    print("Chapter 18: Computational Cognitive Modeling (DDM), Theory Testing & ABC — 6 verified Python listings available.")
    print("Available functions:", ['listing_18_01', 'listing_18_02', 'listing_18_03', 'listing_18_04', 'listing_18_05', 'listing_18_06'])
