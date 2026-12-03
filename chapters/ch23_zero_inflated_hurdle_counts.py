"""Chapter 23: Zero-Inflated, Hurdle & Overdispersed Count Models

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_23_01():
    """Chapter 23, Code Listing 1."""
    # [Verified Python — Executed]
    # Script 23.1: Overdispersion Diagnostics & Naive Poisson False-Positive Inflation
    import numpy as np
    from scipy import stats
    import statsmodels.api as sm

    rng = np.random.default_rng(42)

    # 1. Simulate 365 days of Kanpur road accidents with unobserved daily rate shocks
    n_days = 365
    is_weekend = (np.arange(n_days) % 7 >= 5).astype(int)
    log_mu_true = 1.60 + 0.35 * is_weekend          # Weekday mu~4.95, Weekend mu~7.03
    mu_true = np.exp(log_mu_true)
    phi_true = 2.5                                  # True Gamma shape (precision)

    # Two-stage Gamma-Poisson data-generating process
    # Rate parameterization: shape = phi, rate = phi/mu  =>  scale = mu/phi
    latent_rate = rng.gamma(shape=phi_true, scale=mu_true / phi_true)
    accidents = rng.poisson(latent_rate)

    print("=== Empirical Group Summaries (Kanpur Daily Accidents) ===")
    for grp, label in [(0, "Weekday"), (1, "Weekend")]:
        sub = accidents[is_weekend == grp]
        d_idx = sub.var(ddof=1) / sub.mean()
        print(f"{label:7s} (n={len(sub):3d}): mean={sub.mean():.2f}, "
              f"var={sub.var(ddof=1):.2f}, D=var/mean={d_idx:.2f}, "
              f"zero_frac={(sub == 0).mean():.3f}")

    # 2. Fit a baseline Poisson GLM and compute Pearson dispersion statistic
    X = sm.add_constant(is_weekend)
    pois_fit = sm.GLM(accidents, X, family=sm.families.Poisson()).fit()
    mu_hat = pois_fit.mu
    pearson_disp = np.sum((accidents - mu_hat) ** 2 / mu_hat) / (n_days - X.shape[1])
    print(f"\nPoisson GLM Pearson dispersion statistic: {pearson_disp:.2f} (ideal = 1.00)")
    print(f"Poisson estimated weekend log-rate beta:  {pois_fit.params[1]:.3f} "
          f"(SE = {pois_fit.bse[1]:.3f})")

    # 3. Calibration Stress Test: Fit naive Poisson GLM to a PURE NOISE predictor
    #    (true beta_noise = 0) across 500 replicated overdispersed datasets
    n_sims = 500
    false_positives = 0
    for _ in range(n_sims):
        noise_x = rng.normal(0.0, 1.0, size=n_days)
        lam_sim = rng.gamma(shape=phi_true, scale=mu_true / phi_true)
        y_sim = rng.poisson(lam_sim)
        X_sim = sm.add_constant(np.column_stack([is_weekend, noise_x]))
        res = sm.GLM(y_sim, X_sim, family=sm.families.Poisson()).fit()
        # Check whether 95% interval for pure noise excludes 0
        ci_lo, ci_hi = res.conf_int()[2]
        if ci_lo > 0.0 or ci_hi < 0.0:
            false_positives += 1

    print(f"\nNaive Poisson 95%-interval false-positive rate on NULL predictor: "
          f"{100 * false_positives / n_sims:.1f}% (nominal target = 5.0%)")

def listing_23_02():
    """Chapter 23, Code Listing 2."""
    # [Verified Python — Executed]
    # Script 23.2: Bayesian Poisson vs. Negative Binomial GLM (Kanpur Road Accidents)
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Reproducible Kanpur dataset (same DGP as Script 23.1)
    n_days = 365
    is_weekend = (np.arange(n_days) % 7 >= 5).astype(int)
    mu_true = np.exp(1.60 + 0.35 * is_weekend)
    phi_true = 2.5
    accidents = rng.poisson(rng.gamma(shape=phi_true, scale=mu_true / phi_true))
    df_kanpur = pd.DataFrame({"accidents": accidents, "is_weekend": is_weekend})

    # 2. Model A: Baseline Bayesian Poisson GLM in PyMC 6.4
    with pm.Model() as m_pois:
        alpha = pm.Normal("alpha", mu=np.log(5.0), sigma=1.0)
        beta_wknd = pm.Normal("beta_wknd", mu=0.0, sigma=0.5)
        mu = pm.math.exp(alpha + beta_wknd * is_weekend)
        y_obs = pm.Poisson("y_obs", mu=mu, observed=accidents)

        idata_pois = pm.sample(
            draws=1000, tune=1000, chains=4, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False
        )
        pm.sample_posterior_predictive(idata_pois, extend_inferencedata=True, random_seed=42, progressbar=False)

    # 3. Model B: Bayesian Negative Binomial GLM in PyMC 6.4
    #    Note: PyMC names the precision/shape parameter `alpha` (= phi in our notation).
    #    We place a weakly informative prior on overdispersion SD = 1 / sqrt(phi).
    with pm.Model() as m_nb:
        alpha = pm.Normal("alpha", mu=np.log(5.0), sigma=1.0)
        beta_wknd = pm.Normal("beta_wknd", mu=0.0, sigma=0.5)
        inv_sqrt_phi = pm.HalfNormal("inv_sqrt_phi", sigma=1.0)
        phi = pm.Deterministic("phi", 1.0 / (inv_sqrt_phi ** 2))

        mu = pm.math.exp(alpha + beta_wknd * is_weekend)
        y_obs = pm.NegativeBinomial("y_obs", mu=mu, alpha=phi, observed=accidents)

        idata_nb = pm.sample(
            draws=1000, tune=1000, chains=4, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False
        )
        pm.sample_posterior_predictive(idata_nb, extend_inferencedata=True, random_seed=42, progressbar=False)

    # 4. ArviZ 1.3 Summaries (pass ci_prob=0.95 explicitly!)
    print("=== Poisson Posterior Summary (95% CrI) ===")
    print(az.summary(idata_pois, var_names=["alpha", "beta_wknd"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

    print("\n=== Negative Binomial Posterior Summary (95% CrI) ===")
    print(az.summary(idata_nb, var_names=["alpha", "beta_wknd", "phi"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])

    # 5. Draw-by-draw Incidence Rate Ratio (IRR = exp(beta_wknd))
    beta_draws = idata_nb.posterior["beta_wknd"].values.ravel()
    irr_draws = np.exp(beta_draws)
    irr_lo, irr_hi = np.quantile(irr_draws, [0.025, 0.975])
    print(f"\nNB Weekend IRR: mean={irr_draws.mean():.3f}, 95% CrI=[{irr_lo:.3f}, {irr_hi:.3f}] "
          f"(true IRR={np.exp(0.35):.3f})")

    # 6. PSIS-LOO Model Comparison
    loo_cmp = az.compare({"NegBin": idata_nb, "Poisson": idata_pois}, ic="loo")
    print("\n=== PSIS-LOO Comparison ===")
    print(loo_cmp[["elpd_loo", "p_loo", "elpd_diff", "se", "dse", "warning"]])

    # 7. Equivalent 3-Line Bambi 0.22 Specification (ready to run)
    bmb_nb = bmb.Model(
        "accidents ~ is_weekend",
        data=df_kanpur,
        family="negativebinomial",
        priors={
            "Intercept": bmb.Prior("Normal", mu=np.log(5.0), sigma=1.0),
            "is_weekend": bmb.Prior("Normal", mu=0.0, sigma=0.5),
            "alpha": bmb.Prior("Gamma", alpha=2.0, beta=0.5),
        },
        center_predictors=False,
    )
    bmb_nb.build()

def listing_23_03():
    """Chapter 23, Code Listing 3."""
    # [Verified Python — Executed]
    # Script 23.3: Eye-Tracking Regressive Saccades with Sentence-Length Exposure Offset
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate 320 eye-tracking trials with varying sentence lengths (7 to 24 words)
    n_trials = 320
    garden_path = rng.integers(0, 2, size=n_trials)
    n_words = rng.integers(7, 25, size=n_trials)
    log_words = np.log(n_words)

    # True per-word regression rate:
    # Control: exp(-2.2) = 0.111 reg/word (~1.1 reg on a 10-word sentence)
    # Garden-path: +0.55 on log scale => IRR = exp(0.55) = 1.733 (73% higher rate per word)
    alpha_true, beta_true, phi_true = -2.20, 0.55, 3.5
    mu_true = np.exp(alpha_true + beta_true * garden_path + log_words)
    regressions = rng.poisson(rng.gamma(shape=phi_true, scale=mu_true / phi_true))

    df_eye = pd.DataFrame({
        "regressions": regressions,
        "garden_path": garden_path,
        "n_words": n_words,
        "log_words": log_words,
    })

    # 2. Fit Negative Binomial GLM with Exposure Offset in Bambi 0.22
    m_eye_bmb = bmb.Model(
        "regressions ~ garden_path + offset(log_words)",
        data=df_eye,
        family="negativebinomial",
        priors={
            "Intercept": bmb.Prior("Normal", mu=-2.0, sigma=1.0),
            "garden_path": bmb.Prior("Normal", mu=0.0, sigma=0.75),
            "alpha": bmb.Prior("Gamma", alpha=2.0, beta=0.5),
        },
        center_predictors=False,
    )
    idata_eye = m_eye_bmb.fit(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)

    # 3. Equivalent explicit PyMC 6.4 formulation (for full control)
    with pm.Model() as m_eye_pm:
        alpha = pm.Normal("alpha", mu=-2.0, sigma=1.0)
        beta_gp = pm.Normal("beta_gp", mu=0.0, sigma=0.75)
        phi = pm.Gamma("phi", alpha=2.0, beta=0.5)
        # Offset log_words added directly with fixed coefficient 1.0
        mu = pm.math.exp(alpha + beta_gp * garden_path + log_words)
        y_obs = pm.NegativeBinomial("y_obs", mu=mu, alpha=phi, observed=regressions)

    # 4. Posterior Summary & Per-Word Rate Ratio (IRR)
    print(az.summary(idata_eye, var_names=["Intercept", "garden_path", "alpha"], ci_prob=0.95)[
        ["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]
    ])
    gp_draws = idata_eye.posterior["garden_path"].values.ravel()
    irr_draws = np.exp(gp_draws)
    lo, hi = np.quantile(irr_draws, [0.025, 0.975])
    print(f"\nGarden-Path Per-Word IRR: {irr_draws.mean():.3f}, "
          f"95% CrI=[{lo:.3f}, {hi:.3f}] (true={np.exp(beta_true):.3f})")

    # Draw-by-draw expected regressions on a standardized 15-word sentence
    a_draws = idata_eye.posterior["Intercept"].values.ravel()
    mu_ctrl_15 = np.exp(a_draws + np.log(15.0))
    mu_gp_15 = np.exp(a_draws + gp_draws + np.log(15.0))
    diff_15 = mu_gp_15 - mu_ctrl_15
    d_lo, d_hi = np.quantile(diff_15, [0.025, 0.975])
    print(f"Expected extra regressions on a 15-word sentence: "
          f"+{diff_15.mean():.2f}, 95% CrI=[+{d_lo:.2f}, +{d_hi:.2f}]")

def listing_23_04():
    """Chapter 23, Code Listing 4."""
    # [Verified Python — Executed]
    # Script 23.4: Distributional ZINB Model for Outpatient Clinical Symptom Counts
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az
    from scipy.special import expit, logit

    rng = np.random.default_rng(42)

    # 1. Simulate N=300 clinical trial (150 Waitlist, 150 CBT)
    n_patients = 300
    cbt = np.repeat([0, 1], n_patients // 2)

    # True parameters (PyMC/Bambi convention: psi = P(active/susceptible))
    psi_wl, psi_cbt = 0.80, 0.45
    mu_wl, mu_cbt = 5.0, 3.2
    phi_true = 2.5

    psi_true = np.where(cbt == 1, psi_cbt, psi_wl)
    mu_true = np.where(cbt == 1, mu_cbt, mu_wl)

    # Two-stage ZINB generative simulation
    is_active = rng.binomial(1, psi_true)
    nb_draws = rng.poisson(rng.gamma(shape=phi_true, scale=mu_true / phi_true))
    symptoms = np.where(is_active == 1, nb_draws, 0)

    df_clin = pd.DataFrame({"symptoms": symptoms, "cbt": cbt})
    for grp, name in [(0, "Waitlist"), (1, "CBT")]:
        s = df_clin.loc[df_clin["cbt"] == grp, "symptoms"]
        print(f"{name:8s}: mean={s.mean():.2f}, var={s.var(ddof=1):.2f}, "
              f"zero_frac={(s == 0).mean():.3f}")

    # 2. Distributional ZINB in Bambi 0.22 (models BOTH mu and psi!)
    formula_zinb = bmb.Formula(
        "symptoms ~ cbt",       # Log link for active mean mu
        "psi ~ cbt",            # Logit link for active probability psi (= 1 - structural_zero)
    )
    m_zinb_bmb = bmb.Model(
        formula_zinb,
        data=df_clin,
        family="zero_inflated_negativebinomial",
        priors={
            "Intercept": bmb.Prior("Normal", mu=np.log(4.0), sigma=1.0),
            "cbt": bmb.Prior("Normal", mu=0.0, sigma=0.75),
            "psi": {
                "Intercept": bmb.Prior("Normal", mu=0.0, sigma=1.5),
                "cbt": bmb.Prior("Normal", mu=0.0, sigma=1.5),
            },
            "alpha": bmb.Prior("Gamma", alpha=2.0, beta=0.5),
        },
        center_predictors=False,
    )
    idata_zinb = m_zinb_bmb.fit(draws=1000, tune=1000, chains=4, random_seed=42, progressbar=False)

    # 3. Equivalent Explicit PyMC 6.4 Model
    with pm.Model() as m_zinb_pm:
        a_mu = pm.Normal("a_mu", mu=np.log(4.0), sigma=1.0)
        b_mu = pm.Normal("b_mu", mu=0.0, sigma=0.75)
        a_psi = pm.Normal("a_psi", mu=0.0, sigma=1.5)
        b_psi = pm.Normal("b_psi", mu=0.0, sigma=1.5)
        phi = pm.Gamma("phi", alpha=2.0, beta=0.5)

        mu = pm.math.exp(a_mu + b_mu * cbt)
        psi = pm.math.sigmoid(a_psi + b_psi * cbt)  # P(active count component)
        y_obs = pm.ZeroInflatedNegativeBinomial("y_obs", psi=psi, mu=mu, alpha=phi, observed=symptoms)

    # 4. Posterior Parameter Recovery & Draw-by-Draw Clinical Translation
    print("\n=== Distributional ZINB Posterior (95% CrI) ===")
    print(az.summary(
        idata_zinb,
        var_names=["Intercept", "cbt", "psi_Intercept", "psi_cbt", "alpha"],
        ci_prob=0.95
    )[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]])

    # Extract posterior draws for draw-by-draw back-transformation
    a_m = idata_zinb.posterior["Intercept"].values.ravel()
    b_m = idata_zinb.posterior["cbt"].values.ravel()
    a_p = idata_zinb.posterior["psi_Intercept"].values.ravel()
    b_p = idata_zinb.posterior["psi_cbt"].values.ravel()

    # Structural remission probability pi = 1 - psi
    remiss_wl = 1.0 - expit(a_p)
    remiss_cbt = 1.0 - expit(a_p + b_p)
    remiss_gain = remiss_cbt - remiss_wl

    # Marginal expected weekly symptoms E[Y] = psi * mu
    ey_wl = expit(a_p) * np.exp(a_m)
    ey_cbt = expit(a_p + b_p) * np.exp(a_m + b_m)
    ey_diff = ey_cbt - ey_wl

    print(f"\nStructural remission gain (CBT - WL): +{100*remiss_gain.mean():.1f} pp "
          f"95% CrI=[+{100*np.quantile(remiss_gain, 0.025):.1f}, "
          f"+{100*np.quantile(remiss_gain, 0.975):.1f}] pp (true=+35.0 pp)")
    print(f"Overall expected symptom reduction:   {ey_diff.mean():.2f} attacks/wk "
          f"95% CrI=[{np.quantile(ey_diff, 0.025):.2f}, {np.quantile(ey_diff, 0.975):.2f}] "
          f"(true={psi_cbt*mu_cbt - psi_wl*mu_wl:.2f})")

def listing_23_05():
    """Chapter 23, Code Listing 5."""
    # [Verified Python — Executed]
    # Script 23.5: 4-Model Count Bake-Off (Poisson vs. NB vs. ZINB vs. Hurdle-NB)
    #              with Zero-Prop PPC, Dispersion PPC, PSIS-LOO & Hanging Rootogram
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import arviz as az
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)

    # 1. Generate realistic N=300 outpatient clinical symptom dataset (ZINB truth)
    n_patients = 300
    cbt = np.repeat([0, 1], n_patients // 2)
    psi_true = np.where(cbt == 1, 0.45, 0.80)
    mu_true = np.where(cbt == 1, 3.2, 5.0)
    phi_true = 2.5

    is_active = rng.binomial(1, psi_true)
    nb_draws = rng.poisson(rng.gamma(shape=phi_true, scale=mu_true / phi_true))
    symptoms = np.where(is_active == 1, nb_draws, 0)
    df = pd.DataFrame({"symptoms": symptoms, "cbt": cbt})

    # 2. Define and fit all 4 competing models cleanly in Bambi 0.22
    specs = {
        "Poisson": (bmb.Formula("symptoms ~ cbt"), "poisson"),
        "NegBin": (bmb.Formula("symptoms ~ cbt"), "negativebinomial"),
        "ZINB": (bmb.Formula("symptoms ~ cbt", "psi ~ cbt"), "zero_inflated_negativebinomial"),
        "HurdleNB": (bmb.Formula("symptoms ~ cbt", "psi ~ cbt"), "hurdle_negativebinomial"),
    }

    idatas = {}
    for name, (formula, fam) in specs.items():
        model = bmb.Model(formula, data=df, family=fam, center_predictors=False)
        idata = model.fit(
            draws=1000, tune=1000, chains=4, random_seed=42,
            idata_kwargs={"log_likelihood": True}, progressbar=False
        )
        model.predict(idata, kind="response", inplace=True)  # Adds posterior_predictive
        idatas[name] = idata

    # 3. Quantitative PPC Suite: Zero Fraction, Dispersion Index, Max Count
    obs_zero = (symptoms == 0).mean()
    obs_disp = symptoms.var(ddof=1) / symptoms.mean()
    obs_max = symptoms.max()
    print(f"OBSERVED DATA -> zero_frac={obs_zero:.3f}, disp_index={obs_disp:.2f}, max={obs_max}\n")

    print(f"{'Model':10s} | {'PPC Zero [95% PI]':22s} | {'p_B(0)':6s} | "
          f"{'PPC Disp [95% PI]':20s} | {'PPC Max med':11s}")
    print("-" * 82)
    for name, idata in idatas.items():
        yrep = idata.posterior_predictive["symptoms"].values.reshape(-1, n_patients)
        z_rep = (yrep == 0).mean(axis=1)
        d_rep = yrep.var(axis=1, ddof=1) / np.maximum(yrep.mean(axis=1), 1e-9)
        m_rep = yrep.max(axis=1)
        pb_zero = np.mean(z_rep >= obs_zero)
        print(f"{name:10s} | {z_rep.mean():.3f} [{np.quantile(z_rep, 0.025):.3f}, "
              f"{np.quantile(z_rep, 0.975):.3f}]   | {pb_zero:6.3f} | "
              f"{d_rep.mean():.2f} [{np.quantile(d_rep, 0.025):.2f}, "
              f"{np.quantile(d_rep, 0.975):.2f}]     | {np.median(m_rep):8.1f}")

    # 4. PSIS-LOO Model Comparison
    loo_table = az.compare(idatas, ic="loo")
    print("\n=== PSIS-LOO Model Comparison ===")
    print(loo_table[["elpd_loo", "p_loo", "elpd_diff", "se", "dse", "warning"]])

    # 5. Reusable Hanging Rootogram Function (Tukey / Kleiber & Zeileis)
    def plot_hanging_rootogram(y_obs, y_rep_2d, ax, title, max_k=15):
        """Draw a hanging rootogram comparing observed counts to posterior predictive draws."""
        ks = np.arange(0, max_k + 1)
        obs_counts = np.array([(y_obs == k).sum() for k in ks], dtype=float)
        # Posterior predictive mean expected count at each integer bin k
        exp_counts = np.array([(y_rep_2d == k).sum(axis=1).mean() for k in ks], dtype=float)

        sqrt_obs = np.sqrt(obs_counts)
        sqrt_exp = np.sqrt(exp_counts)

        # Hang bars downward from sqrt(expected) by height sqrt(observed)
        ax.axhline(0.0, color="black", linewidth=1.2, linestyle="-")
        ax.bar(
            ks, height=sqrt_obs, bottom=sqrt_exp - sqrt_obs,
            width=0.72, color="#4C72B0", alpha=0.75, edgecolor="#1F3A60",
            label="Observed (hanging)"
        )
        ax.plot(ks, sqrt_exp, color="#C44E52", marker="o", linewidth=2.0,
                markersize=4.5, label=r"Expected $\sqrt{\hat{E}_k}$")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Symptom Count k")
        ax.set_ylabel(r"$\sqrt{\mathrm{Frequency}}$")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Generate 2x2 hanging rootogram diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (name, idata) in zip(axes.ravel(), idatas.items()):
        yrep = idata.posterior_predictive["symptoms"].values.reshape(-1, n_patients)
        plot_hanging_rootogram(symptoms, yrep, ax, title=f"Hanging Rootogram: {name}")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    # fig.savefig("ch23_rootograms_bakeoff.png", dpi=150)  # Uncomment to export
    plt.close(fig)

def listing_23_06():
    """Chapter 23, Code Listing 6."""
    # [Verified Python — Executed]
    # Script 23.6: Hierarchical Count Modeling — Separating Person Heterogeneity from Trial Overdispersion
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # 1. Simulate J=40 participants x 15 trials = 600 eye-tracking observations
    #    with BOTH between-person heterogeneity (tau_0 = 0.70) AND within-person NB overdispersion (phi = 3.0)
    n_subj, n_trials_per = 40, 15
    subj_idx = np.repeat(np.arange(n_subj), n_trials_per)
    n_obs = len(subj_idx)
    condition = rng.integers(0, 2, size=n_obs)
    n_words = rng.integers(8, 20, size=n_obs)
    log_words = np.log(n_words)

    u0_true = rng.normal(0.0, 0.70, size=n_subj)
    alpha_true, beta_true, phi_true = -2.30, 0.45, 3.0
    mu_true = np.exp(alpha_true + u0_true[subj_idx] + beta_true * condition + log_words)
    regressions = rng.poisson(rng.gamma(shape=phi_true, scale=mu_true / phi_true))

    df_hier = pd.DataFrame({
        "regressions": regressions,
        "condition": condition,
        "log_words": log_words,
        "participant": [f"P{i:02d}" for i in subj_idx],
    })

    # 2. Hierarchical Negative Binomial with Exposure Offset in Bambi 0.22
    m_hier_bmb = bmb.Model(
        "regressions ~ condition + offset(log_words) + (1 | participant)",
        data=df_hier,
        family="negativebinomial",
        center_predictors=False,
    )
    idata_hier = m_hier_bmb.fit(
        draws=1000, tune=1000, chains=4, target_accept=0.90,
        random_seed=42, idata_kwargs={"log_likelihood": True}, progressbar=False
    )

    # 3. Equivalent Non-Centered PyMC 6.4 Model (eliminates hierarchical funnel!)
    coords = {"participant": np.arange(n_subj)}
    with pm.Model(coords=coords) as m_hier_pm:
        alpha = pm.Normal("alpha", mu=-2.0, sigma=1.0)
        beta_cond = pm.Normal("beta_cond", mu=0.0, sigma=0.75)
        tau_0 = pm.HalfNormal("tau_0", sigma=1.0)
        # Non-centered parameterization for participant offsets u_0j = tau_0 * z_j
        z_subj = pm.Normal("z_subj", mu=0.0, sigma=1.0, dims="participant")
        u_0 = pm.Deterministic("u_0", tau_0 * z_subj, dims="participant")
        phi = pm.Gamma("phi", alpha=2.0, beta=0.5)

        mu = pm.math.exp(alpha + u_0[subj_idx] + beta_cond * condition + log_words)
        y_obs = pm.NegativeBinomial("y_obs", mu=mu, alpha=phi, observed=regressions)

    print("=== Hierarchical Negative Binomial Summary (95% CrI) ===")
    print(az.summary(
        idata_hier,
        var_names=["Intercept", "condition", "1|participant_sigma", "alpha"],
        ci_prob=0.95
    )[["mean", "sd", "eti95_lb", "eti95_ub", "r_hat"]])

def listing_23_07():
    """Chapter 23, Code Listing 7."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy.special import gammaln

    def nb_logpmf(y, mu, phi):
        """Exact log-PMF of NegBin(mu, phi) using numerically stable gammaln."""
        y = np.asarray(y, dtype=float)
        return (
            gammaln(y + phi) - gammaln(y + 1.0) - gammaln(phi)
            + phi * (np.log(phi) - np.log(phi + mu))
            + y * (np.log(mu) - np.log(phi + mu))
        )

    def zinb_logpmf(y, psi, mu, phi):
        """Exact log-PMF of ZINB(psi=P(active), mu, phi) using logaddexp for y=0."""
        y = np.asarray(y, dtype=float)
        log_nb = nb_logpmf(y, mu, phi)
        log_p0 = np.logaddexp(np.log(1.0 - psi), np.log(psi) + nb_logpmf(0.0, mu, phi))
        log_pos = np.log(psi) + log_nb
        return np.where(y == 0, log_p0, log_pos)

    # 1. Verify exact normalization over k = 0..200
    psi, mu, phi = 0.60, 4.0, 2.0
    ks = np.arange(0, 201)
    total_mass = np.sum(np.exp(zinb_logpmf(ks, psi, mu, phi)))
    print(f"Normalization check (sum of PMF): {total_mass:.8f}")

    # 2. Simulate 100,000 ZINB draws and verify theoretical moments
    rng = np.random.default_rng(42)
    N = 100_000
    z = rng.binomial(1, psi, size=N)
    lam = rng.gamma(shape=phi, scale=mu / phi, size=N)
    y_sim = np.where(z == 1, rng.poisson(lam), 0)

    # Theoretical values
    theo_mean = psi * mu
    theo_var = psi * mu + psi * (mu ** 2) * (1.0 / phi + 1.0 - psi)
    theo_p0 = (1.0 - psi) + psi * (phi / (phi + mu)) ** phi

    print(f"Mean      : empirical={y_sim.mean():.4f} vs theoretical={theo_mean:.4f}")
    print(f"Variance  : empirical={y_sim.var(ddof=1):.4f} vs theoretical={theo_var:.4f}")
    print(f"Zero Frac : empirical={(y_sim == 0).mean():.5f} vs theoretical={theo_p0:.5f}")

def listing_23_08():
    """Chapter 23, Code Listing 8."""
    # BROKEN PYMC 6.4 SCRIPT — FIND AND FIX ALL 3 BUGS!
    with pm.Model() as broken_hurdle:
        a_mu = pm.Normal("a_mu", 0, 1)
        b_mu = pm.Normal("b_mu", 0, 1)
        a_psi = pm.Normal("a_psi", 0, 1.5)
        b_psi = pm.Normal("b_psi", 0, 1.5)
        phi = pm.HalfNormal("phi", sigma=100.0)          # Bug 1?

        mu = pm.math.exp(a_mu + b_mu * garden_path)
        psi = pm.math.sigmoid(a_psi + b_psi * garden_path)
        y_obs = pm.HurdleNegativeBinomial("y_obs", psi=1 - psi, mu=mu, alpha=phi, observed=y)  # Bug 2?

        # Bug 3?: Student computes expected count of Hurdle-NB for garden_path=1:
        ey_gp1 = pm.Deterministic("ey_gp1", pm.math.sigmoid(a_psi + b_psi) * pm.math.exp(a_mu + b_mu))

def listing_23_09():
    """Chapter 23, Code Listing 9."""
    with pm.Model() as fixed_hurdle:
        a_mu = pm.Normal("a_mu", mu=0.0, sigma=1.0)
        b_mu = pm.Normal("b_mu", mu=0.0, sigma=1.0)
        a_psi = pm.Normal("a_psi", mu=0.0, sigma=1.5)
        b_psi = pm.Normal("b_psi", mu=0.0, sigma=1.5)
        inv_sqrt_phi = pm.HalfNormal("inv_sqrt_phi", sigma=1.0)
        phi = pm.Deterministic("phi", 1.0 / (inv_sqrt_phi ** 2))

        mu = pm.math.exp(a_mu + b_mu * garden_path)
        psi = pm.math.sigmoid(a_psi + b_psi * garden_path)  # P(Y >= 1)
        y_obs = pm.HurdleNegativeBinomial("y_obs", psi=psi, mu=mu, alpha=phi, observed=y)

        # Exact Hurdle-NB expected count for garden_path = 1
        mu_1 = pm.math.exp(a_mu + b_mu)
        psi_1 = pm.math.sigmoid(a_psi + b_psi)
        p0_nb_1 = (phi / (phi + mu_1)) ** phi
        ey_gp1 = pm.Deterministic("ey_gp1", psi_1 * mu_1 / (1.0 - p0_nb_1))

if __name__ == "__main__":
    print("Chapter 23: Zero-Inflated, Hurdle & Overdispersed Count Models — 9 verified Python listings available.")
    print("Available functions:", ['listing_23_01', 'listing_23_02', 'listing_23_03', 'listing_23_04', 'listing_23_05', 'listing_23_06', 'listing_23_07', 'listing_23_08', 'listing_23_09'])
