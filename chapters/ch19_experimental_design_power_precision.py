"""Chapter 19: Bayesian Experimental Design, Power & ROPE+HDI

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_19_01():
    """Chapter 19, Code Listing 1."""
    # Program 19.1: Exact HDI Computation + Kruschke's HDI+ROPE Decision Engine
    # Verified on Python 3.12 | numpy 2.5.5 | arviz 1.3.0
    import numpy as np
    import arviz as az

    def compute_hdi_from_draws(draws: np.ndarray, prob: float = 0.95) -> tuple[float, float]:
        """Compute the shortest (1 - alpha) Highest Density Interval from 1D MCMC draws."""
        sorted_draws = np.sort(np.asarray(draws, dtype=float))
        n_draws = sorted_draws.size
        n_included = int(np.floor(prob * n_draws))
        n_intervals = n_draws - n_included
        # Vectorized widths of all contiguous blocks containing n_included draws
        widths = sorted_draws[n_included:] - sorted_draws[:n_intervals]
        min_idx = int(np.argmin(widths))
        return float(sorted_draws[min_idx]), float(sorted_draws[min_idx + n_included])

    def hdi_rope_decision(
        draws: np.ndarray,
        rope: tuple[float, float],
        prob: float = 0.95,
    ) -> dict[str, object]:
        """Apply Kruschke's HDI + ROPE three-way decision rule."""
        hdi_low, hdi_high = compute_hdi_from_draws(draws, prob=prob)
        rope_low, rope_high = rope
        pct_in_rope = float(np.mean((draws >= rope_low) & (draws <= rope_high)) * 100.0)

        if hdi_low > rope_high or hdi_high < rope_low:
            decision = "REJECT practical null (HDI completely outside ROPE)"
        elif hdi_low >= rope_low and hdi_high <= rope_high:
            decision = "ACCEPT practical null (HDI completely inside ROPE)"
        else:
            decision = "UNDECIDED / INCONCLUSIVE (HDI overlaps ROPE boundary)"

        return {
            "mean": float(np.mean(draws)),
            "hdi_low": hdi_low,
            "hdi_high": hdi_high,
            "hdi_width": hdi_high - hdi_low,
            "pct_in_rope": pct_in_rope,
            "decision": decision,
        }

    rng = np.random.default_rng(42)
    rope_ms = (-10.0, 10.0)

    # Reproduce the three exact posterior shapes illustrated in Figure 19.1, Panel A
    scenarios = {
        "Study A (Decisive Effect)": rng.normal(loc=38.0, scale=9.0, size=20_000),
        "Study B (Practical Null)":  rng.normal(loc=2.0,  scale=3.5, size=20_000),
        "Study C (Inconclusive)":    rng.normal(loc=14.0, scale=15.0, size=20_000),
    }

    for name, draws in scenarios.items():
        res = hdi_rope_decision(draws, rope=rope_ms, prob=0.95)
        az_bounds = az.hdi(draws, prob=0.95)  # ArviZ 1.3 uses prob= (not hdi_prob=)
        print(
            f"{name:26s} | Mean={res['mean']:5.2f} ms | "
            f"95% HDI=[{res['hdi_low']:6.2f}, {res['hdi_high']:6.2f}] "
            f"(ArviZ: [{az_bounds[0]:6.2f}, {az_bounds[1]:6.2f}]) | "
            f"Width={res['hdi_width']:5.2f} | %ROPE={res['pct_in_rope']:5.1f}% -> {res['decision']}"
        )

def listing_19_02():
    """Chapter 19, Code Listing 2."""
    # Program 19.2: Kruschke's BEST (Bayesian Estimation Supersedes the t-Test) in PyMC 6.4
    # Verified on Python 3.12 | pymc 6.4.0 | arviz 1.3.0
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # Bilingual vs. Monolingual Stroop interference cost (ms), each with 1 lapse outlier
    n_bi, n_mono = 42, 40
    y_bi   = np.concatenate([rng.normal(72.0, 22.0, size=n_bi - 1),   [215.0]])
    y_mono = np.concatenate([rng.normal(96.0, 24.0, size=n_mono - 1), [240.0]])
    y_all  = np.concatenate([y_bi, y_mono])
    mu_pool, sd_pool = float(np.mean(y_all)), float(np.std(y_all, ddof=1))

    with pm.Model() as best_model:
        # Weakly informative data-scaled priors (Kruschke, 2013)
        mu_bi      = pm.Normal("mu_bi", mu=mu_pool, sigma=2.0 * sd_pool)
        mu_mono    = pm.Normal("mu_mono", mu=mu_pool, sigma=2.0 * sd_pool)
        sigma_bi   = pm.HalfNormal("sigma_bi", sigma=2.0 * sd_pool)
        sigma_mono = pm.HalfNormal("sigma_mono", sigma=2.0 * sd_pool)

        # Shifted exponential prior on degrees of freedom nu > 1 (mean = 30)
        nu_minus_one = pm.Exponential("nu_minus_one", lam=1.0 / 29.0)
        nu = pm.Deterministic("nu", nu_minus_one + 1.0)

        # Heavy-tailed Student-t likelihoods immunize means against lapse outliers
        pm.StudentT("obs_bi",   nu=nu, mu=mu_bi,   sigma=sigma_bi,   observed=y_bi)
        pm.StudentT("obs_mono", nu=nu, mu=mu_mono, sigma=sigma_mono, observed=y_mono)

        # Derived behavioral effect sizes (raw ms and standardized Cohen's d)
        diff_means = pm.Deterministic("diff_means", mu_mono - mu_bi)
        cohens_d = pm.Deterministic(
            "cohens_d",
            (mu_mono - mu_bi) / pm.math.sqrt(0.5 * (sigma_mono**2 + sigma_bi**2)),
        )

        idata_best = pm.sample(
            draws=1500, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False
        )

    summary_best = az.summary(
        idata_best,
        var_names=["mu_bi", "mu_mono", "diff_means", "cohens_d", "nu"],
        ci_prob=0.95,
        ci_kind="hdi",
    )
    print(summary_best)

    diff_draws = idata_best.posterior["diff_means"].values.ravel()
    d_draws    = idata_best.posterior["cohens_d"].values.ravel()
    print("diff_means 95% HDI:", az.hdi(diff_draws, prob=0.95),
          "| % in [-10, +10] ms ROPE:", f"{np.mean(np.abs(diff_draws) <= 10.0)*100:.2f}%")
    print("cohens_d   95% HDI:", az.hdi(d_draws, prob=0.95),
          "| % in [-0.1, +0.1]  ROPE:", f"{np.mean(np.abs(d_draws) <= 0.1)*100:.2f}%")

def listing_19_03():
    """Chapter 19, Code Listing 3."""
    # Program 19.3: Vectorized Monte Carlo Bayesian Assurance & Precision Curves (Unknown Sigma)
    # Verified on Python 3.12 | numpy 2.5.5 | scipy 1.18.1 | pandas 3.1+
    import numpy as np
    import scipy.stats as stats
    import pandas as pd

    def mc_unknown_sigma_assurance(
        N_grid: list[int],
        n_sims: int = 3000,
        mu_design: float = 30.0,
        sd_design: float = 10.0,
        sigma_design_mean: float = 40.0,
        sigma_design_sd: float = 5.0,
        mu_analysis: float = 0.0,
        sd_analysis: float = 30.0,
        rope: tuple[float, float] = (-10.0, 10.0),
        target_width: float = 15.0,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Estimate Bayesian ROPE-exclusion and HDI-precision assurance via Monte Carlo."""
        rng = np.random.default_rng(seed)
        rows = []

        for N in N_grid:
            # Outer loop (Design Prior): draw true parameters for n_sims hypothetical worlds
            theta_true = rng.normal(mu_design, sd_design, size=n_sims)
            sigma_true = np.clip(
                rng.normal(sigma_design_mean, sigma_design_sd, size=n_sims), 15.0, None
            )

            # Simulate sufficient statistics directly: y_bar and sample SD s_hat
            y_bar = rng.normal(theta_true, sigma_true / np.sqrt(N))
            chi2_draws = rng.chisquare(df=N - 1, size=n_sims)
            s_hat = sigma_true * np.sqrt(chi2_draws / (N - 1))

            # Inner loop (Skeptical Analysis Prior): conjugate-t posterior approximation
            se_hat = s_hat / np.sqrt(N)
            tau_a = 1.0 / (sd_analysis**2)
            tau_d = 1.0 / (se_hat**2)
            post_sd = 1.0 / np.sqrt(tau_a + tau_d)
            post_mean = (tau_a * mu_analysis + tau_d * y_bar) / (tau_a + tau_d)

            # 95% HDI bounds using Student-t critical value (df = N - 1)
            t_crit = stats.t.ppf(0.975, df=N - 1)
            hdi_low = post_mean - t_crit * post_sd
            hdi_high = post_mean + t_crit * post_sd
            hdi_width = hdi_high - hdi_low

            p_excl = float(np.mean((hdi_low > rope[1]) | (hdi_high < rope[0])) * 100.0)
            p_prec = float(np.mean(hdi_width <= target_width) * 100.0)
            p_both = float(
                np.mean(((hdi_low > rope[1]) | (hdi_high < rope[0])) & (hdi_width <= target_width))
                * 100.0
            )

            rows.append(
                {
                    "N": N,
                    "Assurance_ROPE_Excl_%": round(p_excl, 1),
                    "Assurance_Width<=15_%": round(p_prec, 1),
                    "Assurance_Both_%": round(p_both, 1),
                    "Median_HDI_Width_ms": round(float(np.median(hdi_width)), 2),
                }
            )
        return pd.DataFrame(rows)

    df_assurance = mc_unknown_sigma_assurance([20, 40, 60, 80, 120, 160, 200])
    print(df_assurance.to_string(index=False))

def listing_19_04():
    """Chapter 19, Code Listing 4."""
    # Program 19.4: Hierarchical Study Design (J Subjects vs K Trials) + Bambi 0.22 Fit
    # Verified on Python 3.12 | numpy 2.5.5 | scipy 1.18.1 | bambi 0.22.0 | arviz 1.3.0
    import numpy as np
    import scipy.stats as stats
    import pandas as pd
    import bambi as bmb
    import arviz as az

    def simulate_hierarchical_precision(
        J: int,
        K: int,
        beta_true: float = 30.0,
        tau1: float = 25.0,
        sigma_resid: float = 80.0,
        n_sims: int = 1000,
        target_width: float = 18.0,
        seed: int = 42,
    ) -> dict[str, float]:
        """Evaluate hierarchical precision assurance for J subjects x K trials per condition."""
        rng = np.random.default_rng(seed)
        # Exact SD of participant-level observed difference d_j: sqrt(tau1^2 + 2*sigma^2/K)
        total_sd_dj = np.sqrt(tau1**2 + 2.0 * (sigma_resid**2) / K)

        # Simulate J participant difference scores across n_sims independent studies
        d_mat = rng.normal(loc=beta_true, scale=total_sd_dj, size=(n_sims, J))
        d_bar = d_mat.mean(axis=1)
        se_d = d_mat.std(axis=1, ddof=1) / np.sqrt(J)

        # Skeptical analysis prior on population slope: Normal(0, 40) ms
        tau_a = 1.0 / (40.0**2)
        tau_data = 1.0 / (se_d**2)
        post_sd = 1.0 / np.sqrt(tau_a + tau_data)
        post_mean = (tau_data * d_bar) / (tau_a + tau_data)

        t_crit = stats.t.ppf(0.975, df=J - 1)
        widths = 2.0 * t_crit * post_sd
        hdi_low = post_mean - t_crit * post_sd

        return {
            "J": J,
            "K": K,
            "Total_Trials": 2 * J * K,
            "Theoretical_SE": round(total_sd_dj / np.sqrt(J), 2),
            "Median_HDI_Width": round(float(np.median(widths)), 2),
            "P_Width<=18_%": round(float(np.mean(widths <= target_width) * 100.0), 1),
            "P_Excl_ROPE10_%": round(float(np.mean(hdi_low > 10.0) * 100.0), 1),
        }

    configs = [(30, 80), (60, 40), (120, 20), (30, 160)]
    df_hier = pd.DataFrame([simulate_hierarchical_precision(J, K) for J, K in configs])
    print(df_hier.to_string(index=False))

    # Full Bambi 0.22 / PyMC 6.4 hierarchical check on one simulated (J=60, K=40) dataset
    rng = np.random.default_rng(42)
    J_demo, K_demo = 60, 40
    subj_ids = np.repeat(np.arange(J_demo), 2 * K_demo)
    cond = np.tile(np.repeat([0, 1], K_demo), J_demo)
    u0 = rng.normal(0.0, 60.0, size=J_demo)
    u1 = rng.normal(0.0, 25.0, size=J_demo)
    rt = (
        450.0 + u0[subj_ids] + (30.0 + u1[subj_ids]) * cond
        + rng.normal(0.0, 80.0, size=len(subj_ids))
    )
    df_demo = pd.DataFrame({"subj": pd.Categorical(subj_ids), "cond": cond, "rt": rt})

    bmb_model = bmb.Model(
        "rt ~ 1 + cond + (1 + cond | subj)",
        data=df_demo,
        priors={
            "Intercept": bmb.Prior("Normal", mu=450, sigma=100),
            "cond": bmb.Prior("Normal", mu=0, sigma=40),
            "sigma": bmb.Prior("HalfNormal", sigma=100),
        },
    )
    idata_bmb = bmb_model.fit(
        draws=1000, tune=1000, chains=4, cores=4, target_accept=0.92,
        random_seed=42, progressbar=False,
    )
    print(
        az.summary(
            idata_bmb,
            var_names=["Intercept", "cond", "sigma", "cond|subj_sigma"],
            ci_prob=0.95,
            ci_kind="hdi",
        )
    )
    cond_draws = idata_bmb.posterior["cond"].values.ravel()
    hdi_cond = az.hdi(cond_draws, prob=0.95)
    print(
        f"Bambi (J=60, K=40) -> cond mean={cond_draws.mean():.2f} ms, "
        f"95% HDI=[{hdi_cond[0]:.2f}, {hdi_cond[1]:.2f}], width={hdi_cond[1]-hdi_cond[0]:.2f} ms"
    )

def listing_19_05():
    """Chapter 19, Code Listing 5."""
    # Program 19.5: Frequentist Peeking vs. Bounded Sequential Bayes Factor Design (SBFD)
    # Verified on Python 3.12 | numpy 2.5.5 | scipy 1.18.1
    import numpy as np
    import scipy.stats as stats

    def bf10_normal_known_sd(
        y_sum: np.ndarray, n: int, sigma: float = 1.0, r: float = 0.707
    ) -> np.ndarray:
        """Exact closed-form Bayes factor BF10 for H0: mu=0 vs H1: mu ~ Normal(0, r*sigma)."""
        y_bar = y_sum / n
        nr2 = n * (r**2)
        z2 = n * (y_bar**2) / (sigma**2)
        log_bf10 = -0.5 * np.log(1.0 + nr2) + 0.5 * z2 * (nr2 / (1.0 + nr2))
        return np.exp(log_bf10)

    def run_sbfd_vs_freq_peeking(
        true_d: float,
        n_studies: int = 4000,
        n_min: int = 20,
        n_max: int = 200,
        step: int = 5,
        bf_upper: float = 6.0,
        bf_lower: float = 1.0 / 6.0,
        alpha: float = 0.05,
        r_prior: float = 0.707,
        seed: int = 42,
    ) -> dict[str, float]:
        """Compare frequentist optional stopping vs bounded SBFD on identical data streams."""
        rng = np.random.default_rng(seed)
        data = rng.normal(loc=true_d, scale=1.0, size=(n_studies, n_max))
        cum_sum = np.cumsum(data, axis=1)

        check_ns = np.arange(n_min, n_max + 1, step)
        freq_stopped = np.zeros(n_studies, dtype=bool)
        freq_stop_n = np.full(n_studies, n_max, dtype=int)

        sbfd_decision = np.zeros(n_studies, dtype=int)  # +1 = H1, -1 = H0, 0 = inconclusive
        sbfd_stop_n = np.full(n_studies, n_max, dtype=int)
        sbfd_est_at_stop = np.zeros(n_studies, dtype=float)

        for n in check_ns:
            y_sum_n = cum_sum[:, n - 1]
            y_bar_n = y_sum_n / n

            # 1. Naive frequentist peeking (two-sided z-test)
            z_stat = np.abs(y_bar_n) * np.sqrt(n)
            p_val = 2.0 * (1.0 - stats.norm.cdf(z_stat))
            newly_freq = (~freq_stopped) & (p_val < alpha)
            freq_stopped[newly_freq] = True
            freq_stop_n[newly_freq] = n

            # 2. Bounded SBFD checking
            active = sbfd_decision == 0
            bf_n = bf10_normal_known_sd(y_sum_n, n, sigma=1.0, r=r_prior)
            hit_h1 = active & (bf_n >= bf_upper)
            hit_h0 = active & (bf_n <= bf_lower)
            sbfd_decision[hit_h1] = 1
            sbfd_stop_n[hit_h1] = n
            sbfd_est_at_stop[hit_h1] = y_bar_n[hit_h1]
            sbfd_decision[hit_h0] = -1
            sbfd_stop_n[hit_h0] = n
            sbfd_est_at_stop[hit_h0] = y_bar_n[hit_h0]

        still_open = sbfd_decision == 0
        sbfd_est_at_stop[still_open] = cum_sum[still_open, n_max - 1] / n_max

        return {
            "true_d": true_d,
            "Freq_Peek_Sig_%": round(float(np.mean(freq_stopped) * 100.0), 2),
            "Freq_Mean_N": round(float(np.mean(freq_stop_n)), 1),
            "SBFD_H1_%": round(float(np.mean(sbfd_decision == 1) * 100.0), 2),
            "SBFD_H0_%": round(float(np.mean(sbfd_decision == -1) * 100.0), 2),
            "SBFD_Inconc_%": round(float(np.mean(sbfd_decision == 0) * 100.0), 2),
            "SBFD_Mean_N": round(float(np.mean(sbfd_stop_n)), 1),
            "SBFD_Median_N": round(float(np.median(sbfd_stop_n)), 1),
            "MeanEst_Given_H1": round(
                float(np.mean(sbfd_est_at_stop[sbfd_decision == 1])), 3
            ),
        }

    for d_true in [0.0, 0.25, 0.40, 0.60]:
        print(run_sbfd_vs_freq_peeking(d_true))

    print("\nBoundary-Bias Check at d=0.40 (n_min=10 vs n_min=30):")
    print("n_min=10:", run_sbfd_vs_freq_peeking(0.40, n_min=10, bf_upper=6.0))
    print("n_min=30:", run_sbfd_vs_freq_peeking(0.40, n_min=30, bf_upper=6.0))

def listing_19_06():
    """Chapter 19, Code Listing 6."""
    # Program 19.6: Preregistration Hybrid Design Report (Bounded SBFD + Precision Floor)
    # Verified on Python 3.12 | numpy 2.5.5 | pandas 3.1+
    import numpy as np
    import pandas as pd

    def bf10_normal_known_sd(
        y_sum: np.ndarray, n: int, sigma: float = 1.0, r: float = 0.707
    ) -> np.ndarray:
        """Exact closed-form BF10 for H0: mu=0 vs H1: mu ~ Normal(0, r*sigma)."""
        y_bar = y_sum / n
        nr2 = n * (r**2)
        z2 = n * (y_bar**2) / (sigma**2)
        return np.exp(-0.5 * np.log(1.0 + nr2) + 0.5 * z2 * (nr2 / (1.0 + nr2)))

    def preregistration_design_report(
        mu_design: float = 0.40,
        sd_design: float = 0.12,
        r_analysis: float = 0.707,
        n_min: int = 30,
        n_max: int = 180,
        step: int = 10,
        bf_upper: float = 10.0,
        bf_lower: float = 1.0 / 6.0,
        max_hdi_width: float = 0.45,
        n_studies: int = 3000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Compute full operating characteristics for a preregistered hybrid Bayesian design."""
        rng = np.random.default_rng(seed)
        rows = []

        scenarios = [
            ("Point Null (d = 0)", np.zeros(n_studies)),
            (
                f"Design Prior N({mu_design}, {sd_design})",
                rng.normal(mu_design, sd_design, size=n_studies),
            ),
        ]

        for scenario, draw_d in scenarios:
            data = rng.normal(loc=draw_d[:, None], scale=1.0, size=(n_studies, n_max))
            cum_sum = np.cumsum(data, axis=1)
            decision = np.zeros(n_studies, dtype=int)  # +1=H1, -1=H0, 0=hit n_max
            stop_n = np.full(n_studies, n_max, dtype=int)
            final_width = np.zeros(n_studies, dtype=float)

            for n in range(n_min, n_max + 1, step):
                active = decision == 0
                if not np.any(active):
                    break
                bf_n = bf10_normal_known_sd(cum_sum[:, n - 1], n, sigma=1.0, r=r_analysis)
                # Posterior SD under skeptical analysis prior Normal(0, r_analysis)
                post_sd = 1.0 / np.sqrt(1.0 / (r_analysis**2) + n)
                width_n = 2.0 * 1.959964 * post_sd
                prec_ok = width_n <= max_hdi_width

                # Stop for H1 ONLY when BOTH BF >= bf_upper AND precision floor is met!
                hit_h1 = active & (bf_n >= bf_upper) & prec_ok
                hit_h0 = active & (bf_n <= bf_lower)
                decision[hit_h1] = 1
                stop_n[hit_h1] = n
                final_width[hit_h1] = width_n
                decision[hit_h0] = -1
                stop_n[hit_h0] = n
                final_width[hit_h0] = width_n

            still_open = decision == 0
            post_sd_max = 1.0 / np.sqrt(1.0 / (r_analysis**2) + n_max)
            final_width[still_open] = 2.0 * 1.959964 * post_sd_max

            rows.append(
                {
                    "Scenario": scenario,
                    "P(Stop H1)_%": round(float(np.mean(decision == 1) * 100.0), 2),
                    "P(Stop H0)_%": round(float(np.mean(decision == -1) * 100.0), 2),
                    "P(Hit n_max)_%": round(float(np.mean(decision == 0) * 100.0), 2),
                    "Mean_N": round(float(np.mean(stop_n)), 1),
                    "P50_N": int(np.median(stop_n)),
                    "P90_N": int(np.percentile(stop_n, 90)),
                    "P(Width<=0.45)_%": round(
                        float(np.mean(final_width <= max_hdi_width) * 100.0), 1
                    ),
                }
            )
        return pd.DataFrame(rows)

    print(preregistration_design_report().to_string(index=False))

def listing_19_07():
    """Chapter 19, Code Listing 7."""
    import numpy as np
    import arviz as az

    rng = np.random.default_rng(42)
    N, sigma = 64, 50.0
    rope = (-10.0, 10.0)
    hits = 0

    for s in range(1000):
        # BUG HUNTING ZONE:
        theta_true = 25.0                                  # Line A
        y = rng.normal(theta_true, sigma, size=N)
        # Posterior update
        mu_prior, sd_prior = 25.0, 10.0                    # Line B
        tau_p = 1.0 / sd_prior**2
        tau_d = N / sigma**2
        post_sd = np.sqrt(1.0 / (tau_p + tau_d))
        post_mean = (tau_p * mu_prior + tau_d * y.mean()) / (tau_p + tau_d)
        draws = rng.normal(post_mean, post_sd, size=4000)
        hdi = az.hdi(draws, hdi_prob=0.95)                 # Line C
        if hdi[0] > rope[1] or hdi[1] < rope[0]:
            hits += 1

    print("Assurance:", hits / 1000)

def listing_19_08():
    """Chapter 19, Code Listing 8."""
    import numpy as np
    import arviz as az

    rng = np.random.default_rng(42)
    N, sigma = 64, 50.0
    rope = (-10.0, 10.0)
    mu_analysis, sd_analysis = 0.0, 30.0
    tau_a = 1.0 / sd_analysis**2
    tau_d = N / sigma**2
    post_sd = np.sqrt(1.0 / (tau_a + tau_d))

    hits = 0
    for s in range(1000):
        theta_true = rng.normal(25.0, 10.0)          # Fix 1: draw from Design Prior
        y = rng.normal(theta_true, sigma, size=N)
        post_mean = (tau_a * mu_analysis + tau_d * y.mean()) / (tau_a + tau_d)  # Fix 2: Analysis Prior
        draws = rng.normal(post_mean, post_sd, size=4000)
        hdi = az.hdi(draws, prob=0.95)               # Fix 3: ArviZ 1.3 prob= keyword
        if hdi[0] > rope[1] or hdi[1] < rope[0]:
            hits += 1

    print(f"Corrected Bayesian Assurance: {hits / 1000 * 100:.1f}%")

def listing_19_09():
    """Chapter 19, Code Listing 9."""
    import numpy as np
    import scipy.stats as stats

    def eval_cost_precision(J: int, K: int, tau1: float = 20.0, sigma: float = 75.0,
                            target_w: float = 18.0, n_sims: int = 2000, seed: int = 42):
        rng = np.random.default_rng(seed)
        sd_dj = np.sqrt(tau1**2 + 2.0 * sigma**2 / K)
        d_mat = rng.normal(0.0, sd_dj, size=(n_sims, J))
        se_hat = d_mat.std(axis=1, ddof=1) / np.sqrt(J)
        # Weakly informative analysis prior Normal(0, 40)
        post_sd = 1.0 / np.sqrt(1.0 / 40.0**2 + 1.0 / se_hat**2)
        widths = 2.0 * stats.t.ppf(0.975, df=J - 1) * post_sd
        cost = J * (15.0 + 0.10 * K)
        return {
            "J": J, "K": K, "Cost_USD": cost,
            "Median_Width": round(float(np.median(widths)), 2),
            "Assurance_W<=18_%": round(float(np.mean(widths <= target_w) * 100.0), 1),
        }

    for J, K in [(25, 100), (50, 50), (100, 25)]:
        print(eval_cost_precision(J, K))

if __name__ == "__main__":
    print("Chapter 19: Bayesian Experimental Design, Power & ROPE+HDI — 9 verified Python listings available.")
    print("Available functions:", ['listing_19_01', 'listing_19_02', 'listing_19_03', 'listing_19_04', 'listing_19_05', 'listing_19_06', 'listing_19_07', 'listing_19_08', 'listing_19_09'])
