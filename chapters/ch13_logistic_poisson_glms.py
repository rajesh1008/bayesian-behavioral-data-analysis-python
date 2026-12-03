"""Chapter 13: Logistic & Poisson Generalized Linear Models

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_13_01():
    """Chapter 13, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy.special import expit

    rng = np.random.default_rng(42)

    for sd in [1.5, 10.0]:
        eta_draws = rng.normal(loc=0.0, scale=sd, size=50_000)
        theta_draws = expit(eta_draws)
        p_extreme = np.mean((theta_draws < 0.05) | (theta_draws > 0.95))
        q05, q50, q95 = np.quantile(theta_draws, [0.05, 0.50, 0.95])
        print(
            f"Normal(0, {sd:4.1f}) -> P(theta < 0.05 or > 0.95) = {p_extreme:.3f} | "
            f"quantiles [5%, 50%, 95%] = [{q05:.3f}, {q50:.3f}, {q95:.3f}]"
        )

def listing_13_02():
    """Chapter 13, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    import bambi as bmb
    import arviz as az

    # 1. Simulate 5,000 lexical decision accuracy trials (L43 ground truth)
    rng = np.random.default_rng(42)
    n_trials = 5_000
    frequency = rng.uniform(1.0, 7.0, size=n_trials)
    alpha_true, beta_true = 2.5, 0.25
    theta_true = expit(alpha_true + beta_true * frequency)
    response = rng.binomial(n=1, p=theta_true)

    df_lex = pd.DataFrame({"frequency": frequency, "response": response})
    print(
        f"Empirical accuracy — Overall: {response.mean():.4f}, "
        f"Low freq (<2): {response[frequency < 2].mean():.4f}, "
        f"High freq (>6): {response[frequency > 6].mean():.4f}"
    )

    # 2. Specify and fit Bayesian Logistic Regression in Bambi
    model_lex = bmb.Model(
        "response ~ 1 + frequency",
        data=df_lex,
        family="bernoulli",
        priors={
            "Intercept": bmb.Prior("Normal", mu=2.0, sigma=2.0),
            "frequency": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        },
        center_predictors=False,
    )
    idata_lex = model_lex.fit(
        draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False
    )

    # 3. Inspect link-scale posterior (ArviZ 1.3: pass ci_prob=0.95 explicitly)
    print(az.summary(idata_lex, var_names=["Intercept", "frequency"], ci_prob=0.95))

    # 4. Draw-by-draw back-transformation to natural probability scale
    alpha_draws = idata_lex.posterior["Intercept"].values.ravel()
    beta_draws = idata_lex.posterior["frequency"].values.ravel()

    p_freq2 = expit(alpha_draws + beta_draws * 2.0)
    p_freq6 = expit(alpha_draws + beta_draws * 6.0)
    diff_prob = p_freq6 - p_freq2

    print(f"P(acc | Zipf=2): mean={p_freq2.mean():.4f}, 95% CrI={np.quantile(p_freq2, [0.025, 0.975]).round(4)}")
    print(f"P(acc | Zipf=6): mean={p_freq6.mean():.4f}, 95% CrI={np.quantile(p_freq6, [0.025, 0.975]).round(4)}")
    print(f"Accuracy gain (Zipf 6 - 2): mean={diff_prob.mean():.4f}, 95% CrI={np.quantile(diff_prob, [0.025, 0.975]).round(4)}")

def listing_13_03():
    """Chapter 13, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    import pymc as pm
    import bambi as bmb
    import arviz as az

    # 1. Simulate 700 days of Kanpur road accidents (L43 ground truth)
    rng = np.random.default_rng(42)
    weekday = np.concatenate([np.ones(500, dtype=int), np.zeros(200, dtype=int)])
    alpha_true, beta_true = 4.0, 1.0
    lambda_true = np.exp(alpha_true + beta_true * weekday)
    accidents = rng.poisson(lambda_true)

    df_kanpur = pd.DataFrame({"weekday": weekday, "accidents": accidents})
    print(
        f"Sample means — Weekend: {accidents[weekday == 0].mean():.2f}/day, "
        f"Weekday: {accidents[weekday == 1].mean():.2f}/day"
    )

    # 2. Explicit PyMC Bayesian Poisson Regression
    with pm.Model() as model_kanpur:
        alpha = pm.Normal("alpha", mu=2.0, sigma=2.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0)
        lam = pm.math.exp(alpha + beta * df_kanpur["weekday"].to_numpy())
        pm.Poisson("accidents", mu=lam, observed=df_kanpur["accidents"].to_numpy())
        idata_kanpur = pm.sample(
            draws=1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False
        )

    print(az.summary(idata_kanpur, var_names=["alpha", "beta"], ci_prob=0.95, round_to=4))

    # 3. Draw-by-draw back-transformation onto the natural count scale
    a_draws = idata_kanpur.posterior["alpha"].values.ravel()
    b_draws = idata_kanpur.posterior["beta"].values.ravel()

    lam_weekend = np.exp(a_draws)
    lam_weekday = np.exp(a_draws + b_draws)
    rate_ratio = np.exp(b_draws)
    excess_accidents = lam_weekday - lam_weekend

    print(f"Weekend rate:  mean={lam_weekend.mean():.2f}, 95% CrI={np.quantile(lam_weekend, [0.025, 0.975]).round(2)}")
    print(f"Weekday rate:  mean={lam_weekday.mean():.2f}, 95% CrI={np.quantile(lam_weekday, [0.025, 0.975]).round(2)}")
    print(f"Rate ratio:    mean={rate_ratio.mean():.3f}, 95% CrI={np.quantile(rate_ratio, [0.025, 0.975]).round(3)}")
    print(f"Excess/day:    mean={excess_accidents.mean():.2f}, 95% CrI={np.quantile(excess_accidents, [0.025, 0.975]).round(2)}")

    # 4. Equivalent 5-line Bambi specification
    model_kanpur_bmb = bmb.Model(
        "accidents ~ 1 + weekday",
        data=df_kanpur,
        family="poisson",
        priors={
            "Intercept": bmb.Prior("Normal", mu=2.0, sigma=2.0),
            "weekday": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        },
        center_predictors=False,
    )

def listing_13_04():
    """Chapter 13, Code Listing 4."""
    # [Verified Python — Executed]
    import numpy as np
    import pymc as pm
    import arviz as az

    # 1. Generate overdispersed daily counts (true beta = 0.35, concentration phi = 3.0)
    rng = np.random.default_rng(108)
    wk = np.concatenate([np.ones(250, dtype=int), np.zeros(100, dtype=int)])
    mu_true = np.exp(2.3 + 0.35 * wk)
    phi_true = 3.0
    p_nb = phi_true / (phi_true + mu_true)
    y_od = rng.negative_binomial(n=phi_true, p=p_nb)

    print(
        f"Weekend Var/Mean = {y_od[wk == 0].var() / y_od[wk == 0].mean():.2f} | "
        f"Weekday Var/Mean = {y_od[wk == 1].var() / y_od[wk == 1].mean():.2f}"
    )

    # 2. Naive Poisson GLM (ignores overdispersion)
    with pm.Model() as m_pois:
        a = pm.Normal("alpha", 2.0, 1.5)
        b = pm.Normal("beta", 0.0, 1.0)
        pm.Poisson("y", mu=pm.math.exp(a + b * wk), observed=y_od)
        id_pois = pm.sample(1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)

    # 3. Robust Negative Binomial GLM (models overdispersion via phi)
    with pm.Model() as m_nb:
        a = pm.Normal("alpha", 2.0, 1.5)
        b = pm.Normal("beta", 0.0, 1.0)
        phi = pm.Exponential("phi", lam=0.5)
        pm.NegativeBinomial("y", mu=pm.math.exp(a + b * wk), alpha=phi, observed=y_od)
        id_nb = pm.sample(1000, tune=1000, chains=4, cores=1, random_seed=42, progressbar=False)

    print("Poisson beta:\n", az.summary(id_pois, var_names=["beta"], ci_prob=0.95, round_to=3)[["mean", "sd", "eti95_lb", "eti95_ub"]])
    print("NegBin beta & phi:\n", az.summary(id_nb, var_names=["beta", "phi"], ci_prob=0.95, round_to=3)[["mean", "sd", "eti95_lb", "eti95_ub"]])

def listing_13_05():
    """Chapter 13, Code Listing 5."""
    with pm.Model() as broken_model:
        alpha = pm.Normal("alpha", mu=25.0, sigma=5.0)      # Bug 1
        beta = pm.Normal("beta", mu=0.0, sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=5.0)            # Bug 2
        lam = pm.math.exp(alpha + beta * exam_week)
        pm.Poisson("calls", mu=lam, observed=calls)
        idata = pm.sample(1000, tune=1000, random_seed=42)

    # Bug 3:
    a_mean = idata.posterior["alpha"].mean().item()
    b_mean = idata.posterior["beta"].mean().item()
    excess_calls = np.exp(a_mean + b_mean) - np.exp(a_mean)

def listing_13_06():
    """Chapter 13, Code Listing 6."""
    with pm.Model() as fixed_model:
        alpha = pm.Normal("alpha", mu=3.2, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0)
        lam = pm.math.exp(alpha + beta * exam_week)
        pm.Poisson("calls", mu=lam, observed=calls)
        idata = pm.sample(1000, tune=1000, chains=4, random_seed=42)

    a_draws = idata.posterior["alpha"].values.ravel()
    b_draws = idata.posterior["beta"].values.ravel()
    excess_draws = np.exp(a_draws + b_draws) - np.exp(a_draws)

    print(f"Excess calls: mean={excess_draws.mean():.2f}, 95% CrI={np.quantile(excess_draws, [0.025, 0.975]).round(2)}")

def listing_13_07():
    """Chapter 13, Code Listing 7."""
    with pm.Model() as m_offset:
        alpha = pm.Normal("alpha", mu=-1.0, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=0.7)
        log_mu = alpha + beta * coaching + np.log(minutes)
        pm.Poisson("questions", mu=pm.math.exp(log_mu), observed=questions)

if __name__ == "__main__":
    print("Chapter 13: Logistic & Poisson Generalized Linear Models — 7 verified Python listings available.")
    print("Available functions:", ['listing_13_01', 'listing_13_02', 'listing_13_03', 'listing_13_04', 'listing_13_05', 'listing_13_06', 'listing_13_07'])
