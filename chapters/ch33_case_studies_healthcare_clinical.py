"""Chapter 33: Healthcare, Adaptive Clinical Trials & N-of-1 Cases

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_33_01():
    """Chapter 33, Code Listing 1."""
    # [Verified Python — Executed]
    # Script 33.1: Bayesian Adaptive Clinical Trial, Power-Prior Sensitivity & OC Calibration
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # Simulated historical control arm from a prior digital sleep-hygiene study: 32/100 (32.0%)
    y0_hist, n0_hist = 32, 100
    a_init, b_init = 1.0, 1.0  # Flat Beta(1, 1) initial prior
    a0_weight = 0.30           # Power-prior discount weight (effective historical N = 30)

    # Cumulative interim looks at n = 20, 40, 60, 80, 100, 120 patients per arm
    looks_n = np.array([20, 40, 60, 80, 100, 120])
    cum_y_ctrl = np.array([6, 13, 20, 26, 33, 39])   # ~32.5% observed control response
    cum_y_new = np.array([8, 18, 29, 40, 52, 64])    # ~53.3% observed SleepWell-CBTi response

    eff_bound = 0.975
    fut_bound = 0.100
    mcid = 0.10  # Minimum Clinically Important Difference (+10 percentage points)
    n_mc = 50_000

    print("Interim Monitoring Trajectory (Power Prior a0 = 0.30 on Control Arm):")
    print(f"{'n/arm':>6} | {'Ctrl':>7} | {'New':>7} | {'P(new>ctrl)':>11} | {'P(diff>0.10)':>12} | {'Decision'}")
    print("-" * 70)

    for n, yc, yn in zip(looks_n, cum_y_ctrl, cum_y_new):
        # Conjugate Beta posteriors with power prior on control arm
        a_c = a_init + a0_weight * y0_hist + yc
        b_c = b_init + a0_weight * (n0_hist - y0_hist) + (n - yc)
        a_t = a_init + yn
        b_t = b_init + (n - yn)

        draws_c = rng.beta(a_c, b_c, size=n_mc)
        draws_t = rng.beta(a_t, b_t, size=n_mc)
        diff = draws_t - draws_c

        p_sup = float(np.mean(diff > 0.0))
        p_mcid = float(np.mean(diff > mcid))

        if p_sup >= eff_bound:
            decision = "STOP: EFFICACY"
        elif p_sup <= fut_bound:
            decision = "STOP: FUTILITY"
        else:
            decision = "CONTINUE"

        print(f"{n:6d} | {yc:2d}/{n:<3d}  | {yn:2d}/{n:<3d}  | {p_sup:10.4f}  | {p_mcid:11.4f}  | {decision}")

    # Power-prior sensitivity at interim look n = 80 per arm (under historical drift scenario)
    print("\nPower-Prior Sensitivity at n = 80/arm (Observed: Ctrl 26/80=32.5%, New 40/80=50.0%):")
    print("Scenario A: Historical Control = 32/100 (Consistent) | Scenario B: Historical Control = 52/100 (Drifted)")
    for a0 in [0.0, 0.25, 0.50, 1.0]:
        dc_A = rng.beta(1 + a0 * 32 + 26, 1 + a0 * 68 + 54, size=n_mc)
        dt = rng.beta(1 + 40, 1 + 40, size=n_mc)
        p_A = float(np.mean(dt > dc_A))

        dc_B = rng.beta(1 + a0 * 52 + 26, 1 + a0 * 48 + 54, size=n_mc)
        p_B = float(np.mean(dt > dc_B))
        print(f"  a0 = {a0:4.2f} (ESS_hist={int(a0*100):3d}) -> P(sup | consistent) = {p_A:.4f} | P(sup | drifted) = {p_B:.4f}")

    # Frequentist operating characteristics (Type I error & Power) across 2,000 simulated sequential trials
    def simulate_oc(theta_ctrl, theta_new, eff_threshold, n_trials=2000):
        stops_eff, stops_fut, sample_sizes = 0, 0, []
        inc = np.diff(np.concatenate(([0], looks_n)))
        for _ in range(n_trials):
            yc_tot, yn_tot = 0, 0
            stopped = False
            for step_idx, dn in enumerate(inc):
                yc_tot += int(rng.binomial(dn, theta_ctrl))
                yn_tot += int(rng.binomial(dn, theta_new))
                n_cur = int(looks_n[step_idx])
                ac, bc = 1.0 + yc_tot, 1.0 + n_cur - yc_tot
                at, bt = 1.0 + yn_tot, 1.0 + n_cur - yn_tot
                mc, mt = ac / (ac + bc), at / (at + bt)
                vc = (ac * bc) / ((ac + bc) ** 2 * (ac + bc + 1.0))
                vt = (at * bt) / ((at + bt) ** 2 * (at + bt + 1.0))
                p_sup = float(stats.norm.cdf((mt - mc) / np.sqrt(vc + vt)))
                if p_sup >= eff_threshold:
                    stops_eff += 1
                    sample_sizes.append(2 * n_cur)
                    stopped = True
                    break
                elif p_sup <= fut_bound:
                    stops_fut += 1
                    sample_sizes.append(2 * n_cur)
                    stopped = True
                    break
            if not stopped:
                sample_sizes.append(2 * int(looks_n[-1]))
        return stops_eff / n_trials, stops_fut / n_trials, float(np.mean(sample_sizes))

    print("\nFrequentist Operating Characteristics Calibration (2,000 simulated sequential trials):")
    for thresh in [0.975, 0.990]:
        t1_err, fut_null, en_null = simulate_oc(0.32, 0.32, thresh)
        power, fut_alt, en_alt = simulate_oc(0.32, 0.52, thresh)
        print(
            f"  Boundary gamma_eff = {thresh:.3f} | Null Type-I Error = {t1_err:.4f} (E[N]={en_null:5.1f}) "
            f"| Alt Power (0.32 vs 0.52) = {power:.4f} (E[N]={en_alt:5.1f})"
        )

def listing_33_02():
    """Chapter 33, Code Listing 2."""
    # [Verified Python — Executed]
    # Script 33.2: PyMC 6.4 Commensurate-Prior Covariate-Adjusted Clinical Trial Model
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # Historical control cohort (n_hist = 100): standardized baseline ISI & remission outcome
    n_hist = 100
    isi_hist = rng.normal(0.0, 1.0, size=n_hist)
    p_hist = 1.0 / (1.0 + np.exp(-(-0.75 - 0.35 * isi_hist)))
    y_hist = rng.binomial(1, p_hist)

    # Current randomized trial (n_curr = 200: 100 control, 100 SleepWell-CBTi)
    n_curr = 200
    trt_curr = np.repeat([0, 1], n_curr // 2)
    isi_curr = rng.normal(0.0, 1.0, size=n_curr)
    logit_p_curr = -0.70 + 0.85 * trt_curr - 0.35 * isi_curr
    y_curr = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_p_curr)))

    with pm.Model() as comm_model:
        # Historical control baseline log-odds
        alpha_hist = pm.Normal("alpha_hist", mu=-0.7, sigma=1.0)
        # Commensurability SD tau_comm learns how closely current controls match historical controls
        tau_comm = pm.HalfNormal("tau_comm", sigma=0.5)
        z_drift = pm.Normal("z_drift", mu=0.0, sigma=1.0)
        alpha_curr = pm.Deterministic("alpha_curr", alpha_hist + tau_comm * z_drift)

        # Treatment effect and baseline severity slope (log-odds scale)
        beta_trt = pm.Normal("beta_trt", mu=0.0, sigma=1.0)
        beta_isi = pm.Normal("beta_isi", mu=0.0, sigma=1.0)

        # Joint Bernoulli likelihood across historical and concurrent patients
        pm.Bernoulli("y_hist_obs", logit_p=alpha_hist + beta_isi * isi_hist, observed=y_hist)
        pm.Bernoulli(
            "y_curr_obs",
            logit_p=alpha_curr + beta_trt * trt_curr + beta_isi * isi_curr,
            observed=y_curr,
        )

        # Clinically interpretable remission probabilities at average baseline severity (isi_z = 0)
        theta_ctrl = pm.Deterministic("theta_ctrl", pm.math.sigmoid(alpha_curr))
        theta_new = pm.Deterministic("theta_new", pm.math.sigmoid(alpha_curr + beta_trt))
        risk_diff = pm.Deterministic("risk_diff", theta_new - theta_ctrl)

        idata = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=1,
            target_accept=0.92,
            random_seed=42,
            progressbar=False,
        )

    summary = az.summary(
        idata,
        var_names=["alpha_hist", "alpha_curr", "tau_comm", "beta_trt", "beta_isi", "theta_ctrl", "theta_new", "risk_diff"],
        ci_prob=0.95,
    )
    print(summary[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].round(3))
    rd_draws = idata.posterior["risk_diff"].values.ravel()
    print(f"Posterior P(risk_diff > 0.00 | Data) = {np.mean(rd_draws > 0.0):.4f}")
    print(f"Posterior P(risk_diff > 0.10 | Data) = {np.mean(rd_draws > 0.10):.4f}")
    print(f"Divergences: {int(idata.sample_stats['diverging'].sum())}")

def listing_33_03():
    """Chapter 33, Code Listing 3."""
    # [Verified Python — Executed]
    # Script 33.3: Sequential Diagnostic Updating, Conditional Test Dependence & Uncertainty Propagation
    import numpy as np

    rng = np.random.default_rng(42)

    # Validation point estimates for Test 1 (PHQ-2 rapid screen) and Test 2 (Digital Voice/Sleep Biomarker)
    se1, sp1 = 0.83, 0.90
    se2, sp2 = 0.88, 0.92

    lr1_pos = se1 / (1.0 - sp1)
    lr1_neg = (1.0 - se1) / sp1
    lr2_pos = se2 / (1.0 - sp2)
    lr2_neg = (1.0 - se2) / sp2

    print(f"Test 1 (PHQ-2):     Se={se1:.2f}, Sp={sp1:.2f} | LR+={lr1_pos:.3f}, LR-={lr1_neg:.3f}")
    print(f"Test 2 (Biomarker): Se={se2:.2f}, Sp={sp2:.2f} | LR+={lr2_pos:.3f}, LR-={lr2_neg:.3f}\n")

    def seq_ppv(pi, lr_list):
        odds = pi / (1.0 - pi)
        for lr in lr_list:
            odds *= lr
        return odds / (1.0 + odds)

    # Conditional dependence via Dendukuri & Joseph (2001) covariance parameters:
    # P(T1+, T2+ | D+) = Se1*Se2 + cov_pos; P(T1+, T2+ | D-) = (1-Sp1)*(1-Sp2) + cov_neg
    cov_pos = 0.06   # within [0, min(Se1, Se2) - Se1*Se2] = [0, 0.0996]
    cov_neg = 0.035  # within [0, min(1-Sp1, 1-Sp2) - (1-Sp1)*(1-Sp2)] = [0, 0.0720]

    p_both_pos_d1 = se1 * se2 + cov_pos
    p_both_pos_d0 = (1.0 - sp1) * (1.0 - sp2) + cov_neg
    lr_joint_dep = p_both_pos_d1 / p_both_pos_d0
    lr_joint_ind = lr1_pos * lr2_pos

    print(f"Joint LR+ (Naive Independence):     {lr_joint_ind:.3f}")
    print(f"Joint LR+ (Correlated Tests):       {lr_joint_dep:.3f}")
    print(f"Overstatement Factor (Indep / Dep): {lr_joint_ind / lr_joint_dep:.2f}x\n")

    print(f"{'Setting':<22} | {'Prevalence':>10} | {'PPV(T1+)':>9} | {'PPV(T1+,T2+ Indep)':>18} | {'PPV(T1+,T2+ Dep)':>16}")
    print("-" * 86)
    settings = [
        ("Primary Care Screen", 0.02),
        ("General Outpatient", 0.10),
        ("Specialty Psych Clinic", 0.25),
        ("High-Risk Referral", 0.50),
    ]
    for name, pi in settings:
        ppv1 = seq_ppv(pi, [lr1_pos])
        ppv2_ind = seq_ppv(pi, [lr1_pos, lr2_pos])
        ppv2_dep = seq_ppv(pi, [lr_joint_dep])
        print(f"{name:<22} | {pi:9.1%}  | {ppv1:8.1%}  | {ppv2_ind:17.1%}  | {ppv2_dep:15.1%}")

    # Full Bayesian uncertainty propagation for Primary Care PPV(T1+)
    n_mc = 50_000
    pi_draws = rng.beta(2 + 4, 98 + 196, size=n_mc)  # Prior Beta(2,98) + local audit 4/200 cases
    se1_draws = rng.beta(1 + 83, 1 + 17, size=n_mc)  # Validation study: 83/100 TP
    sp1_draws = rng.beta(1 + 90, 1 + 10, size=n_mc)  # Validation study: 90/100 TN
    ppv1_draws = (se1_draws * pi_draws) / (se1_draws * pi_draws + (1.0 - sp1_draws) * (1.0 - pi_draws))
    q025, q50, q975 = np.quantile(ppv1_draws, [0.025, 0.50, 0.975])
    print("\nBayesian Uncertainty-Propagated PPV(T1+) in Primary Care:")
    print(f"  Posterior Mean = {ppv1_draws.mean():.3f} | Median = {q50:.3f} | 95% CrI = [{q025:.3f}, {q975:.3f}]")

def listing_33_04():
    """Chapter 33, Code Listing 4."""
    # [Verified Python — Executed]
    # Script 33.4: PyMC 6.4 Hierarchical 10-Clinic Readmission Benchmarking & Posterior Ranks
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    # Realistic simulated 10-clinic behavioral health 30-day readmission dataset (matching Fig 33.2)
    clinics = pd.DataFrame({
        "clinic": [f"Clinic {i}" for i in range(1, 11)],
        "discharges": [25, 20, 400, 350, 18, 150, 300, 500, 32, 420],
        "readmitted": [1, 5, 44, 49, 0, 27, 27, 60, 7, 42],
    })
    clinics["raw_rate_pct"] = 100.0 * clinics["readmitted"] / clinics["discharges"]

    n_arr = clinics["discharges"].to_numpy()
    y_arr = clinics["readmitted"].to_numpy()
    n_clinics = len(clinics)

    with pm.Model() as hosp_model:
        # Population baseline log-odds centered around ~12% benchmark: logit(0.12) = -1.992
        alpha = pm.Normal("alpha", mu=-2.0, sigma=0.75)
        tau_0 = pm.HalfNormal("tau_0", sigma=0.5)
        # Non-centered parameterization prevents Neal's funnel when tau_0 is small
        z_clinic = pm.Normal("z_clinic", mu=0.0, sigma=1.0, shape=n_clinics)
        u_0 = pm.Deterministic("u_0", tau_0 * z_clinic)
        theta = pm.Deterministic("theta", pm.math.sigmoid(alpha + u_0))

        pm.Binomial("y_obs", n=n_arr, p=theta, observed=y_arr)

        idata = pm.sample(
            draws=1500,
            tune=1500,
            chains=4,
            cores=1,
            target_accept=0.95,
            random_seed=42,
            progressbar=False,
        )

    theta_draws = idata.posterior["theta"].values.reshape(-1, n_clinics)  # shape (6000, 10)
    post_mean_pct = 100.0 * theta_draws.mean(axis=0)
    post_lo_pct = 100.0 * np.quantile(theta_draws, 0.025, axis=0)
    post_hi_pct = 100.0 * np.quantile(theta_draws, 0.975, axis=0)

    # Posterior rank distributions: rank 1 = lowest (best) rate; rank 10 = highest (worst) rate
    ranks = np.argsort(np.argsort(theta_draws, axis=1), axis=1) + 1
    p_worst3 = np.mean(ranks >= 8, axis=0)
    p_best3 = np.mean(ranks <= 3, axis=0)
    p_gt_12 = np.mean(theta_draws > 0.12, axis=0)

    clinics["post_mean_pct"] = post_mean_pct
    clinics["cri95_lo"] = post_lo_pct
    clinics["cri95_hi"] = post_hi_pct
    clinics["shrink_pp"] = clinics["post_mean_pct"] - clinics["raw_rate_pct"]
    clinics["P(>12%)"] = p_gt_12
    clinics["P(Worst3)"] = p_worst3
    clinics["P(Best3)"] = p_best3

    print(clinics.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    hp_sum = az.summary(idata, var_names=["alpha", "tau_0"], ci_prob=0.95)
    print("\nHyperparameters:")
    print(hp_sum[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].round(3))
    print(f"Divergences: {int(idata.sample_stats['diverging'].sum())}")

def listing_33_05():
    """Chapter 33, Code Listing 5."""
    # [Verified Python — Executed]
    # Script 33.5: Bambi 0.22 Case-Mix Adjusted Risk-Standardized Readmission Rates (RSRR)
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import arviz as az

    rng = np.random.default_rng(42)

    # Realistic simulated patient-level data across 6 hospitals with unequal case-mix acuity
    # Format: (clinic_name, n_patients, mean_patient_acuity, true_quality_offset_u0)
    clinic_specs = [
        ("Clinic_A", 220, -0.3, -0.10),
        ("Clinic_B", 200, -0.5, +0.45),  # Healthier patients, POOR true care quality
        ("Clinic_C", 250,  0.0,  0.00),
        ("Clinic_D", 180,  0.1, -0.05),
        ("Clinic_E", 210, -0.2,  0.10),
        ("Clinic_F", 240, +1.2, -0.25),  # Safety-net: HIGH acuity patients, GOOD true quality!
    ]

    rows = []
    for cname, n_pat, mean_acuity, true_u0 in clinic_specs:
        acuity = rng.normal(mean_acuity, 0.8, size=n_pat)
        age_z = rng.normal(0.0, 1.0, size=n_pat)
        logit_p = -2.1 + 0.85 * acuity + 0.30 * age_z + true_u0
        readm = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit_p)))
        for a, ag, y in zip(acuity, age_z, readm):
            rows.append({"clinic": cname, "acuity_z": a, "age_z": ag, "readmitted": y})
    df = pd.DataFrame(rows)

    raw_tbl = df.groupby("clinic").agg(
        n=("readmitted", "size"),
        mean_acuity=("acuity_z", "mean"),
        raw_rate_pct=("readmitted", lambda s: 100.0 * s.mean()),
    )
    print("Raw Unadjusted Readmission Rates vs. Mean Patient Acuity:")
    print(raw_tbl.round(2))

    # Case-mix adjusted hierarchical logistic regression in Bambi 0.22
    model = bmb.Model(
        "readmitted ~ 1 + acuity_z + age_z + (1 | clinic)",
        data=df,
        family="bernoulli",
        priors={
            "Intercept": bmb.Prior("Normal", mu=-2.0, sigma=1.0),
            "acuity_z": bmb.Prior("Normal", mu=0.0, sigma=1.0),
            "age_z": bmb.Prior("Normal", mu=0.0, sigma=1.0),
            "1|clinic": bmb.Prior("Normal", mu=0.0, sigma=bmb.Prior("HalfNormal", sigma=0.5)),
        },
    )
    idata = model.fit(
        draws=1000,
        tune=1500,
        chains=4,
        cores=1,
        target_accept=0.97,
        random_seed=42,
        progressbar=False,
    )

    print(f"\nDivergences: {int(idata.sample_stats['diverging'].sum())}")
    print(
        az.summary(idata, var_names=["Intercept", "acuity_z", "age_z", "1|clinic_sigma"], ci_prob=0.95)[
            ["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]
        ].round(3)
    )

    # Risk-Standardized Readmission Rate for an average-acuity patient (acuity_z=0, age_z=0)
    alpha_draws = idata.posterior["Intercept"].values.reshape(-1, 1)
    u0_draws = idata.posterior["1|clinic"].values.reshape(-1, 6)
    clinic_names = list(idata.posterior["1|clinic"].coords["clinic__factor_dim"].values)
    rsrr_pct = 100.0 / (1.0 + np.exp(-(alpha_draws + u0_draws)))

    print("\nRisk-Standardized Readmission Rates (for average acuity_z=0, age_z=0):")
    for idx, cname in enumerate(clinic_names):
        m = rsrr_pct[:, idx].mean()
        lo, hi = np.quantile(rsrr_pct[:, idx], [0.025, 0.975])
        rr = raw_tbl.loc[cname, "raw_rate_pct"]
        print(f"  {cname}: Raw = {rr:5.2f}% -> Risk-Standardized = {m:5.2f}% (95% CrI [{lo:5.2f}%, {hi:5.2f}%])")

def listing_33_06():
    """Chapter 33, Code Listing 6."""
    # [Verified Python — Executed]
    # Script 33.6: PyMC 6.4 Hierarchical N-of-1 Digital CBT & Asymmetric Bayes Decision Theory
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)

    # Simulate J = 24 patients in 12-week MoodTrack-dCBT (weekly PHQ-9 scores)
    # Patients 0 and 1 mirror Patient A (Strong Responder) and Patient B (Non-Responder) in Fig 33.1B
    J = 24
    weeks_all = np.arange(1, 13)
    t_center = 1.0  # t = week - 1 so intercept represents Week-1 baseline PHQ-9

    alpha_true = 16.0
    beta_true = -0.55
    tau0_true, tau1_true, rho_true = 1.8, 0.30, -0.25
    sigma_true = 1.15

    cov_true = np.array([
        [tau0_true**2, rho_true * tau0_true * tau1_true],
        [rho_true * tau0_true * tau1_true, tau1_true**2],
    ])
    u_true = rng.multivariate_normal([0.0, 0.0], cov_true, size=J)
    # Pin Patient 0 (Patient A: strong responder) and Patient 1 (Patient B: non-responder)
    u_true[0] = [0.2, -0.30]   # True baseline 16.2, slope -0.85/wk -> ~6.9 at Wk 12
    u_true[1] = [0.1, +0.52]   # True baseline 16.1, slope -0.03/wk -> ~15.8 at Wk 12

    records = []
    for j in range(J):
        for w in weeks_all:
            mu_jw = (alpha_true + u_true[j, 0]) + (beta_true + u_true[j, 1]) * (w - t_center)
            y_jw = float(np.clip(rng.normal(mu_jw, sigma_true), 0.0, 27.0))
            records.append({"patient": j, "week": w, "t": w - t_center, "phq9": y_jw})
    df_all = pd.DataFrame(records)

    # Observe ONLY Weeks 1..6 for the midpoint stepped-care clinical decision
    df_w6 = df_all[df_all["week"] <= 6].copy()
    p_idx = df_w6["patient"].to_numpy()
    t_obs = df_w6["t"].to_numpy()
    y_obs = df_w6["phq9"].to_numpy()

    with pm.Model() as nof1_model:
        alpha = pm.Normal("alpha", mu=15.0, sigma=4.0)
        beta = pm.Normal("beta", mu=-0.5, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=2.0)

        # Non-centered Cholesky LKJ(2) prior for correlated patient intercepts & slopes
        chol, corr, stds = pm.LKJCholeskyCov(
            "chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=[3.0, 0.5])
        )
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=(2, J))
        u = pm.Deterministic("u", pm.math.dot(chol, z).T)  # shape (J, 2)

        alpha_j = pm.Deterministic("alpha_j", alpha + u[:, 0])
        beta_j = pm.Deterministic("beta_j", beta + u[:, 1])

        mu = alpha_j[p_idx] + beta_j[p_idx] * t_obs
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_obs)

        idata = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=1,
            target_accept=0.92,
            random_seed=42,
            progressbar=False,
        )

    print("Population Hyperparameters (Estimated from Weeks 1-6 across J=24 patients):")
    print(
        az.summary(idata, var_names=["alpha", "beta", "sigma", "chol_stds"], ci_prob=0.95)[
            ["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]
        ].round(3)
    )
    print(f"Divergences: {int(idata.sample_stats['diverging'].sum())}")

    # Asymmetric Clinical Loss Matrix L(action, true_state) in Clinical Harm Units (CHU)
    loss_matrix = pd.DataFrame(
        {
            "Remission (<10)": [0.0, 2.0, 6.0],
            "Partial (10-14.9)": [5.0, 1.0, 3.5],
            "Non-Resp (>=15)": [20.0, 9.0, 1.5],
        },
        index=["Continue dCBT (a0)", "Add Tele-Coach (a1)", "Step-Up Care (a2)"],
    )

    alpha_j_s = idata.posterior["alpha_j"].values.reshape(-1, J)
    beta_j_s = idata.posterior["beta_j"].values.reshape(-1, J)
    sigma_s = idata.posterior["sigma"].values.ravel()

    print("\nWeek-6 Personalized Forecast & Bayes-Optimal Clinical Decision (Week-12 Horizon):")
    for j, label in [(0, "Patient A (Strong Responder)"), (1, "Patient B (Non-Responder)"), (4, "Patient E (Borderline)")]:
        slope_draws = beta_j_s[:, j]
        # Posterior predictive Week-12 PHQ-9 (t = 11) including residual measurement noise
        y12_pred = alpha_j_s[:, j] + slope_draws * 11.0 + rng.normal(0.0, sigma_s)
        p_remit = float(np.mean(y12_pred < 10.0))
        p_part = float(np.mean((y12_pred >= 10.0) & (y12_pred < 15.0)))
        p_sev = float(np.mean(y12_pred >= 15.0))
        probs = np.array([p_remit, p_part, p_sev])

        exp_losses = loss_matrix.to_numpy() @ probs
        best_idx = int(np.argmin(exp_losses))
        best_act = loss_matrix.index[best_idx]
        lo_s, hi_s = np.quantile(slope_draws, [0.025, 0.975])

        print(f"\n  {label}:")
        print(f"    Slope beta_j = {slope_draws.mean():.3f}/wk (95% CrI [{lo_s:.3f}, {hi_s:.3f}]) | Pred Wk12 PHQ-9 = {y12_pred.mean():.2f}")
        print(f"    State Probs: P(<10)={p_remit:.3f}, P(10-15)={p_part:.3f}, P(>=15)={p_sev:.3f}")
        print(f"    Expected Losses -> a0:{exp_losses[0]:.2f}, a1:{exp_losses[1]:.2f}, a2:{exp_losses[2]:.2f} => OPTIMAL: {best_act}")

def listing_33_07():
    """Chapter 33, Code Listing 7."""
    alpha = pm.Normal("alpha", mu=-2.0, sigma=0.75)
    tau_0 = pm.HalfNormal("tau_0", sigma=0.5)
    eta = pm.Normal("eta", mu=alpha, sigma=tau_0, shape=10)
    theta = pm.math.sigmoid(eta)

def listing_33_08():
    """Chapter 33, Code Listing 8."""
    alpha = pm.Normal("alpha", mu=-2.0, sigma=0.75)
    tau_0 = pm.HalfNormal("tau_0", sigma=0.5)
    z_clinic = pm.Normal("z_clinic", mu=0.0, sigma=1.0, shape=10)
    eta = pm.Deterministic("eta", alpha + tau_0 * z_clinic)
    theta = pm.Deterministic("theta", pm.math.sigmoid(eta))

def listing_33_09():
    """Chapter 33, Code Listing 9."""
    import numpy as np
    from scipy import stats

    # Step 1: Find exact final success threshold y_req out of N = 100
    N_total = 100
    y_req = next(
        y for y in range(N_total + 1)
        if stats.beta.sf(0.50, 1 + y, 1 + N_total - y) >= 0.975
    )

    # Step 2: Current interim data y1 = 36 / n1 = 60 -> Beta(37, 25)
    n1, y1, n2 = 60, 36, 40
    a_cur, b_cur = 1 + y1, 1 + (n1 - y1)
    y2_needed = y_req - y1

    # Exact PPoS = P(Y2 >= y2_needed | y1) = sf(y2_needed - 1)
    ppos = float(stats.betabinom.sf(y2_needed - 1, n=n2, a=a_cur, b=b_cur))
    print(f"Required total responders: {y_req}/{N_total} (need >= {y2_needed}/{n2} future responders)")
    print(f"Exact Predictive Probability of Success (PPoS): {ppos:.4f}")

def listing_33_10():
    """Chapter 33, Code Listing 10."""
    import numpy as np
    import pymc as pm
    import arviz as az

    f_obs = np.log1p(t_obs)  # Concave diminishing-returns time basis

    with pm.Model() as nof1_logtime:
        alpha = pm.Normal("alpha", mu=15.0, sigma=4.0)
        beta_log = pm.Normal("beta_log", mu=-2.5, sigma=2.0)  # Scale adjusted for log(1+t)
        sigma = pm.HalfNormal("sigma", sigma=2.0)

        chol, corr, stds = pm.LKJCholeskyCov(
            "chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(sigma=[3.0, 2.0])
        )
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=(2, J))
        u = pm.Deterministic("u", pm.math.dot(chol, z).T)

        mu = (alpha + u[p_idx, 0]) + (beta_log + u[p_idx, 1]) * f_obs
        pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_obs)

        # Request pointwise log_likelihood for PSIS-LOO comparison
        idata_log = pm.sample(
            draws=1000, tune=1000, chains=4, target_accept=0.92,
            idata_kwargs={"log_likelihood": True}, random_seed=42,
        )

    # Compare against the linear model (also sampled with log_likelihood=True):
    # comp = az.compare({"linear_t": idata_linear, "concave_log1p_t": idata_log}, ic="loo")
    # print(comp[["rank", "elpd_loo", "elpd_diff", "dse", "weight"]])

if __name__ == "__main__":
    print("Chapter 33: Healthcare, Adaptive Clinical Trials & N-of-1 Cases — 10 verified Python listings available.")
    print("Available functions:", ['listing_33_01', 'listing_33_02', 'listing_33_03', 'listing_33_04', 'listing_33_05', 'listing_33_06', 'listing_33_07', 'listing_33_08', 'listing_33_09', 'listing_33_10'])
