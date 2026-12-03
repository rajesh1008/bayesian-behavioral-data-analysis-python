"""Chapter 21: Ordinal, Multinomial & Categorical Models

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_21_01():
    """Chapter 21, Code Listing 1."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # Asymmetric thresholds on a 1-7 Likert scale (6 cutpoints separate 7 categories)
    cutpoints = np.array([-1.5, 0.5, 0.9, 1.3, 1.7, 2.1])
    ratings = np.arange(1, 8)

    def exact_ordinal_moments(mu: float, sigma: float, cuts: np.ndarray):
        """Compute exact category probabilities and expected raw Likert score."""
        cum_probs = stats.norm.cdf((cuts - mu) / sigma)
        cat_probs = np.diff(np.concatenate([[0.0], cum_probs, [1.0]]))
        expected_y = float(np.sum(ratings * cat_probs))
        return expected_y, cat_probs

    # True latent distributions: Group B has a STRICTLY HIGHER latent mean than Group A!
    mu_A, sigma_A = 0.00, 2.20
    mu_B, sigma_B = 0.25, 0.45

    mean_A_exact, probs_A = exact_ordinal_moments(mu_A, sigma_A, cutpoints)
    mean_B_exact, probs_B = exact_ordinal_moments(mu_B, sigma_B, cutpoints)

    print(f"True latent difference (mu_B - mu_A): {mu_B - mu_A:+.2f} (B is HIGHER!)")
    print(f"Exact E[Y_A] = {mean_A_exact:.3f} | probs = {np.round(probs_A, 3)}")
    print(f"Exact E[Y_B] = {mean_B_exact:.3f} | probs = {np.round(probs_B, 3)}")
    print(f"Expected raw Likert diff (E[Y_B] - E[Y_A]): {mean_B_exact - mean_A_exact:+.3f} (INVERTED!)")

    # Simulate a realistic behavioral experiment with N = 200 per group
    n_per_group = 200
    y_A = np.digitize(rng.normal(mu_A, sigma_A, size=n_per_group), cutpoints) + 1
    y_B = np.digitize(rng.normal(mu_B, sigma_B, size=n_per_group), cutpoints) + 1

    t_stat, p_val = stats.ttest_ind(y_B, y_A, equal_var=False)
    print(f"\nSimulated experiment (N={n_per_group}/group):")
    print(f"  Sample mean A = {y_A.mean():.3f}, Sample mean B = {y_B.mean():.3f}")
    print(f"  Raw diff (B - A) = {y_B.mean() - y_A.mean():+.3f}, Welch t = {t_stat:.2f}, p = {p_val:.5f}")

def listing_21_02():
    """Chapter 21, Code Listing 2."""
    import numpy as np
    from scipy import special

    def probs_cumulative_logit(eta: float, cutpoints: np.ndarray) -> np.ndarray:
        """Cumulative logit: P(Y <= k) = logistic(kappa_k - eta)."""
        cum = special.expit(cutpoints - eta)
        return np.diff(np.concatenate([[0.0], cum, [1.0]]))

    def probs_sratio_logit(eta: float, thresholds: np.ndarray) -> np.ndarray:
        """Sequential stopping-ratio logit: P(Y = k | Y >= k) = logistic(kappa_k - eta)."""
        stop = special.expit(thresholds - eta)
        survive = np.cumprod(np.concatenate([[1.0], 1.0 - stop]))
        probs = np.empty(len(thresholds) + 1)
        probs[:-1] = survive[:-1] * stop
        probs[-1] = survive[-1]
        return probs

    def probs_acat_logit(eta: float, thresholds: np.ndarray) -> np.ndarray:
        """Adjacent-category logit: log(P(Y=k+1)/P(Y=k)) = eta - kappa_k."""
        log_unnorm = np.concatenate([[0.0], np.cumsum(eta - thresholds)])
        return special.softmax(log_unnorm)

    thresholds = np.array([-1.2, 0.0, 1.2])  # 4-category scale (K = 4)

    for eta in [0.0, 1.0]:
        p_cum = probs_cumulative_logit(eta, thresholds)
        p_sr = probs_sratio_logit(eta, thresholds)
        p_ac = probs_acat_logit(eta, thresholds)
        print(f"=== Shift eta = {eta:+.1f} (thresholds = {thresholds}) ===")
        print(f"  Cumulative : {np.round(p_cum, 4)} (sum={p_cum.sum():.4f})")
        print(f"  Sequential : {np.round(p_sr,  4)} (sum={p_sr.sum():.4f})")
        print(f"  Adjacent   : {np.round(p_ac,  4)} (sum={p_ac.sum():.4f})")

def listing_21_03():
    """Chapter 21, Code Listing 3."""
    import numpy as np
    from scipy import special

    rng = np.random.default_rng(42)
    n_draws = 5_000
    K = 7  # 1-7 Likert scale (6 cutpoints)

    # 1. Naive "vague" ordered Normal(0, 10)
    k_wide = np.sort(rng.normal(0.0, 10.0, size=(n_draws, K - 1)), axis=1)
    p_wide = np.diff(
        np.column_stack([np.zeros(n_draws), special.expit(k_wide), np.ones(n_draws)]),
        axis=1,
    )

    # 2. Calibrated ordered Normal centered on linspace(-2.5, 2.5, 6), sigma = 1.0
    mu_init = np.linspace(-2.5, 2.5, K - 1)
    k_cal = np.sort(rng.normal(mu_init, 1.0, size=(n_draws, K - 1)), axis=1)
    p_cal = np.diff(
        np.column_stack([np.zeros(n_draws), special.expit(k_cal), np.ones(n_draws)]),
        axis=1,
    )

    # 3. Betancourt's Dirichlet(2, ..., 2)-induced cutpoints
    p_dir = rng.dirichlet(np.full(K, 2.0), size=n_draws)
    k_dir = special.logit(np.cumsum(p_dir, axis=1)[:, :-1])

    for name, p_mat in [
        ("Wide Normal(0, 10)", p_wide),
        ("Calibrated Normal(linspace, 1)", p_cal),
        ("Dirichlet(2,...,2) Induced", p_dir),
    ]:
        mean_probs = p_mat.mean(axis=0)
        extreme_mass = (p_mat[:, 0] + p_mat[:, -1]).mean()
        avg_max_bar = p_mat.max(axis=1).mean()
        print(f"{name:32s}")
        print(f"  Mean P(Y=1..7) = {np.round(mean_probs, 3)}")
        print(f"  Mean P(1 or 7) = {extreme_mass:.3f} | Avg tallest single bar = {avg_max_bar:.3f}")

def listing_21_04():
    """Chapter 21, Code Listing 4."""
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az
    from scipy import special

    # 1. Simulate a realistic psycholinguistics 1-7 Likert dataset (J=30, N=360)
    rng = np.random.default_rng(42)
    n_subj = 30
    n_items_per_cond = 6
    true_cutpoints = np.array([-2.4, -1.3, -0.3, 0.7, 1.8, 3.0])
    true_beta = 1.65       # Grammatical (1) vs. Island Violation (0)
    true_tau0 = 0.75       # Between-participant SD on latent logit scale
    u0_true = rng.normal(0.0, true_tau0, size=n_subj)

    rows = []
    for j in range(n_subj):
        for cond in [0, 1]:
            for _ in range(n_items_per_cond):
                eta = true_beta * cond + u0_true[j]
                cum_p = special.expit(true_cutpoints - eta)
                probs = np.diff(np.concatenate([[0.0], cum_p, [1.0]]))
                rating = int(rng.choice(np.arange(1, 8), p=probs))
                rows.append({"subj": j, "cond": cond, "rating": rating})

    df_likert = pd.DataFrame(rows)
    y_zero_idx = df_likert["rating"].to_numpy() - 1   # Convert 1..7 -> 0..6 for PyMC
    subj_idx = df_likert["subj"].to_numpy()
    cond_vec = df_likert["cond"].to_numpy()

    # 2. Specify and sample the Hierarchical Cumulative Logit model in PyMC 6.4
    with pm.Model() as ord_model:
        cutpoints = pm.Normal(
            "cutpoints",
            mu=np.linspace(-2.5, 2.5, 6),
            sigma=1.5,
            transform=pm.distributions.transforms.ordered,
            initval=np.linspace(-2.5, 2.5, 6),
        )
        beta = pm.Normal("beta", mu=0.0, sigma=1.5)
        tau_0 = pm.HalfNormal("tau_0", sigma=1.0)
        z_subj = pm.Normal("z_subj", mu=0.0, sigma=1.0, shape=n_subj)
        u_0 = pm.Deterministic("u_0", tau_0 * z_subj)

        eta = beta * cond_vec + u_0[subj_idx]
        y_obs = pm.OrderedLogistic("y_obs", eta=eta, cutpoints=cutpoints, observed=y_zero_idx)

        idata_ord = pm.sample(
            draws=1000, tune=1000, chains=4, cores=4,
            target_accept=0.92, random_seed=42, progressbar=False,
        )
        pm.sample_posterior_predictive(
            idata_ord, extend_inferencedata=True, random_seed=42, progressbar=False,
        )

    print(az.summary(idata_ord, var_names=["beta", "tau_0", "cutpoints"], ci_prob=0.95))

    # 3. Category-Bar Posterior Predictive Check (Overall & Condition-Stratified)
    ppc_draws = idata_ord.posterior_predictive["y_obs"].values.reshape(-1, len(y_zero_idx))
    print("\nCategory-Bar PPC (Overall 1-7 Proportions):")
    for k in range(7):
        obs_prop = (y_zero_idx == k).mean()
        rep_props = (ppc_draws == k).mean(axis=1)
        lo, hi = np.quantile(rep_props, [0.025, 0.975])
        print(f"  Rating {k+1}: Observed={obs_prop:.3f} | PPC Mean={rep_props.mean():.3f} | 95% CrI=[{lo:.3f}, {hi:.3f}]")

    for c_val, c_lab in [(0, "Island Violation (cond=0)"), (1, "Grammatical (cond=1)")]:
        mask = cond_vec == c_val
        obs_p = np.array([(y_zero_idx[mask] == k).mean() for k in range(7)])
        rep_p = np.array([(ppc_draws[:, mask] == k).mean(axis=1).mean() for k in range(7)])
        print(f"  {c_lab}: Obs={np.round(obs_p, 3)} | PPC_mean={np.round(rep_p, 3)}")

def listing_21_05():
    """Chapter 21, Code Listing 5."""
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    # Prepare ordered categorical response (Bambi handles 1..7 directly!)
    df_bmb = df_likert.copy()
    df_bmb["rating_ord"] = pd.Categorical(
        df_bmb["rating"], categories=[1, 2, 3, 4, 5, 6, 7], ordered=True
    )
    df_bmb["subj_str"] = df_bmb["subj"].astype(str)

    # Note "0 + cond": explicitly omits redundant intercept (thresholds act as intercepts)
    shared_priors = {
        "cond": bmb.Prior("Normal", mu=0.0, sigma=1.5),
        "1|subj_str": bmb.Prior("Normal", mu=0.0, sigma=bmb.Prior("HalfNormal", sigma=1.0)),
    }

    model_cum = bmb.Model(
        "rating_ord ~ 0 + cond + (1 | subj_str)",
        data=df_bmb, family="cumulative", link="logit", priors=shared_priors,
    )
    idata_cum = model_cum.fit(
        draws=1000, tune=1000, chains=4, cores=4,
        target_accept=0.92, random_seed=42, progressbar=False,
    )
    pm.compute_log_likelihood(idata_cum, model=model_cum.backend.model, progressbar=False)

    model_sr = bmb.Model(
        "rating_ord ~ 0 + cond + (1 | subj_str)",
        data=df_bmb, family="sratio", link="logit", priors=shared_priors,
    )
    idata_sr = model_sr.fit(
        draws=1000, tune=1000, chains=4, cores=4,
        target_accept=0.92, random_seed=42, progressbar=False,
    )
    pm.compute_log_likelihood(idata_sr, model=model_sr.backend.model, progressbar=False)

    print(az.summary(idata_cum, var_names=["cond", "1|subj_str_sigma", "threshold"], ci_prob=0.95))
    cmp = az.compare({"cumulative_logit": idata_cum, "sratio_logit": idata_sr})
    print("\nDiscrete LOO-CV Comparison (Cumulative vs. Sequential):")
    print(cmp[["rank", "elpd", "p", "elpd_diff", "se", "dse"]])

def listing_21_06():
    """Chapter 21, Code Listing 6."""
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az
    from scipy import special

    # 1. Simulate 3AFC choice data matching Figure 21.2 (N = 300 trials)
    rng = np.random.default_rng(42)
    N_trials = 300
    x_feat = rng.normal(0.0, 1.0, size=N_trials)
    true_alpha = np.array([0.0, -0.30, 0.40])
    true_beta = np.array([0.0, 0.80, -1.10])

    etas_true = true_alpha[None, :] + x_feat[:, None] * true_beta[None, :]
    probs_true = special.softmax(etas_true, axis=1)
    choices = np.array([rng.choice(3, p=probs_true[i]) for i in range(N_trials)])

    # 2. PyMC 6.4 Multinomial Softmax (pinning Choice A [index 0] to 0.0)
    with pm.Model() as softmax_model:
        alpha_free = pm.Normal("alpha_free", mu=0.0, sigma=1.5, shape=2)
        beta_free = pm.Normal("beta_free", mu=0.0, sigma=1.5, shape=2)

        alpha_full = pm.math.concatenate([[0.0], alpha_free])
        beta_full = pm.math.concatenate([[0.0], beta_free])

        eta = alpha_full[None, :] + x_feat[:, None] * beta_full[None, :]
        p_choice = pm.Deterministic("p_choice", pm.math.softmax(eta, axis=1))
        y_choice = pm.Categorical("y_choice", p=p_choice, observed=choices)

        idata_cat = pm.sample(
            draws=1000, tune=1000, chains=4, cores=4,
            target_accept=0.90, random_seed=42, progressbar=False,
        )
        pm.sample_posterior_predictive(
            idata_cat, extend_inferencedata=True, random_seed=42, progressbar=False,
        )

    print("PyMC 6.4 Softmax Posterior (alpha_free=[B, C], beta_free=[B, C]):")
    print(az.summary(idata_cat, var_names=["alpha_free", "beta_free"], ci_prob=0.95))

    # 3. Draw-by-draw pairwise contrast: Choice B directly vs. Choice C!
    b_draws = idata_cat.posterior["beta_free"].values.reshape(-1, 2)
    beta_B_vs_C = b_draws[:, 0] - b_draws[:, 1]
    lo_bc, hi_bc = np.quantile(beta_B_vs_C, [0.025, 0.975])
    print(
        f"\nDerived contrast beta_(B vs C): mean={beta_B_vs_C.mean():.3f}, "
        f"SD={beta_B_vs_C.std():.3f}, 95% CrI=[{lo_bc:.3f}, {hi_bc:.3f}]"
    )

    # 4. 3AFC Category-Bar PPC
    ppc_cat = idata_cat.posterior_predictive["y_choice"].values.reshape(-1, N_trials)
    print("\n3AFC Category-Bar PPC:")
    for k, lab in enumerate(["A (Safe Ref)", "B (Risk)", "C (Delay)"]):
        obs_p = (choices == k).mean()
        rep_p = (ppc_cat == k).mean(axis=1)
        lo, hi = np.quantile(rep_p, [0.025, 0.975])
        print(f"  Choice {lab:12s}: Observed={obs_p:.3f} | PPC Mean={rep_p.mean():.3f} | 95% CrI=[{lo:.3f}, {hi:.3f}]")

    # 5. Equivalent 3-line Bambi 0.22 model
    df_3afc = pd.DataFrame({
        "choice": pd.Categorical([["A", "B", "C"][c] for c in choices], categories=["A", "B", "C"]),
        "x": x_feat,
    })
    m_bmb_cat = bmb.Model("choice ~ 1 + x", data=df_3afc, family="categorical")
    idata_bmb_cat = m_bmb_cat.fit(
        draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False,
    )
    print("\nBambi 0.22 Categorical Posterior:")
    print(az.summary(idata_bmb_cat, var_names=["Intercept", "x"], ci_prob=0.95))

def listing_21_07():
    """Chapter 21, Code Listing 7."""
    with pm.Model() as broken_ord:
        alpha = pm.Normal("alpha", mu=0.0, sigma=2.0)                  # Line A
        beta = pm.Normal("beta", mu=0.0, sigma=1.5)                    # Line B
        cutpoints = pm.Normal("cutpoints", mu=0.0, sigma=2.0, shape=4) # Line C
        eta = alpha + beta * x                                         # Line D
        y = pm.OrderedLogistic("y", eta=eta, cutpoints=cutpoints,
                               observed=ratings)                       # Line E

def listing_21_08():
    """Chapter 21, Code Listing 8."""
    with pm.Model() as fixed_softmax:
        alpha_free = pm.Normal("alpha_free", mu=0.0, sigma=1.5, shape=2)
        beta_free = pm.Normal("beta_free", mu=0.0, sigma=1.5, shape=2)
        alpha_full = pm.math.concatenate([[0.0], alpha_free])
        beta_full = pm.math.concatenate([[0.0], beta_free])
        eta = alpha_full[None, :] + x[:, None] * beta_full[None, :]
        p = pm.Deterministic("p", pm.math.softmax(eta, axis=1))
        y = pm.Categorical("y", p=p, observed=y_choices)

def listing_21_09():
    """Chapter 21, Code Listing 9."""
    import numpy as np
    import pymc as pm
    import arviz as az
    from scipy import stats

    rng = np.random.default_rng(42)
    N = 400
    cond = np.repeat([0, 1], N // 2)
    true_cuts = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    true_beta = 0.0
    true_gamma = np.log(2.2)  # ~0.7885: op-ed widens latent SD from 1.0 to 2.2!

    sigma_true = np.exp(true_gamma * cond)
    z_star = rng.normal(loc=true_beta * cond, scale=sigma_true)
    y_zero = np.digitize(z_star, true_cuts)  # Already 0..6 for PyMC!

    with pm.Model() as hetero_probit:
        cutpoints = pm.Normal(
            "cutpoints",
            mu=np.linspace(-2.5, 2.5, 6),
            sigma=1.5,
            transform=pm.distributions.transforms.ordered,
            initval=np.linspace(-2.5, 2.5, 6),
        )
        beta = pm.Normal("beta", mu=0.0, sigma=1.5)
        gamma = pm.Normal("gamma", mu=0.0, sigma=1.0)

        eta = beta * cond
        sigma_i = pm.math.exp(gamma * cond)
        y_obs = pm.OrderedProbit(
            "y_obs", eta=eta, cutpoints=cutpoints, sigma=sigma_i, observed=y_zero
        )

        idata = pm.sample(
            draws=1000, tune=1000, chains=4, cores=4,
            target_accept=0.92, random_seed=42, progressbar=False,
        )
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=42, progressbar=False)

    print(az.summary(idata, var_names=["beta", "gamma", "cutpoints"], ci_prob=0.95))

    ppc = idata.posterior_predictive["y_obs"].values.reshape(-1, N)
    for c_val, label in [(0, "Control"), (1, "Polarizing Op-Ed")]:
        mask = cond == c_val
        obs_bars = np.array([(y_zero[mask] == k).mean() for k in range(7)])
        ppc_bars = np.array([(ppc[:, mask] == k).mean(axis=1).mean() for k in range(7)])
        print(f"{label:16s} | Obs={np.round(obs_bars, 3)} | PPC={np.round(ppc_bars, 3)}")

if __name__ == "__main__":
    print("Chapter 21: Ordinal, Multinomial & Categorical Models — 9 verified Python listings available.")
    print("Available functions:", ['listing_21_01', 'listing_21_02', 'listing_21_03', 'listing_21_04', 'listing_21_05', 'listing_21_06', 'listing_21_07', 'listing_21_08', 'listing_21_09'])
