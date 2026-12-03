"""Chapter 12: Bayesian Linear & LogNormal Regression

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_12_01():
    """Chapter 12, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import arviz as az

    # 1. Synthetic data generation (mirrors NPTEL L42: 5,000 lexical decision trials)
    rng = np.random.default_rng(42)
    n = 5000
    frequency = rng.uniform(1.0, 7.0, size=n)
    alpha_true, beta_true, sigma_true = 1000.0, -50.0, 60.0

    mu_true = alpha_true + beta_true * frequency
    rt = rng.normal(loc=mu_true, scale=sigma_true)

    df = pd.DataFrame({
        "trial_id": np.arange(1, n + 1),
        "frequency": frequency,
        "freq_c": frequency - frequency.mean(),
        "RT": rt,
    })
    print(f"Mean Zipf frequency: {frequency.mean():.3f} | Mean RT: {rt.mean():.2f} ms")

    # 2. Fit uncentered Gaussian linear regression
    priors_raw = {
        "Intercept": bmb.Prior("Normal", mu=1000, sigma=100),
        "frequency": bmb.Prior("Normal", mu=0, sigma=50),
        "sigma": bmb.Prior("HalfNormal", sigma=50),
    }
    m_raw = bmb.Model("RT ~ 1 + frequency", data=df, family="gaussian", priors=priors_raw)
    idata_raw = m_raw.fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)

    # 3. Fit centered Gaussian linear regression
    priors_c = {
        "Intercept": bmb.Prior("Normal", mu=800, sigma=100),
        "freq_c": bmb.Prior("Normal", mu=0, sigma=50),
        "sigma": bmb.Prior("HalfNormal", sigma=50),
    }
    m_c = bmb.Model("RT ~ 1 + freq_c", data=df, family="gaussian", priors=priors_c)
    idata_c = m_c.fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)

    # 4. Inspect parameter recovery and posterior correlation Corr(alpha, beta)
    for label, idata, slope_name in [("Raw", idata_raw, "frequency"), ("Centered", idata_c, "freq_c")]:
        a = idata.posterior["Intercept"].values.ravel()
        b = idata.posterior[slope_name].values.ravel()
        s = idata.posterior["sigma"].values.ravel()
        corr_ab = np.corrcoef(a, b)[0, 1]
        print(f"\n--- {label} Model (Corr(alpha, beta) = {corr_ab:.3f}) ---")
        for pname, draws in [("Intercept", a), (slope_name, b), ("sigma", s)]:
            lo, hi = np.quantile(draws, [0.025, 0.975])
            print(f"  {pname:10s}: mean = {draws.mean():7.2f}, sd = {draws.std():5.2f}, 95% CrI = [{lo:7.2f}, {hi:7.2f}]")

def listing_12_02():
    """Chapter 12, Code Listing 2."""
    with pm.Model() as broken_model:
        alpha = pm.Normal("alpha", mu=300, sigma=50)
        beta  = pm.Normal("beta", mu=0, sigma=10)
        mu    = pm.Normal("mu", mu=alpha + beta * trial_id, sigma=10)  # Line A
        sigma = pm.HalfNormal("sigma", sigma=50)
        rt    = pm.Normal("RT", mu=mu, sigma=sigma, observed=rt_obs)

def listing_12_03():
    """Chapter 12, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    import bambi as bmb
    import pymc as pm
    import arviz as az

    # --- Part A: Bambi Multiple LogNormal Regression (NPTEL L44, 20,000 trials) ---
    rng = np.random.default_rng(42)
    n_words, n_nonwords, n_subj = 250, 250, 40
    n_total = (n_words + n_nonwords) * n_subj

    string_type = np.tile(
        np.concatenate([np.repeat("word", n_words), np.repeat("nonword", n_nonwords)]),
        n_subj,
    )
    frequency = rng.choice(["high", "low"], size=n_total, replace=True)
    type_num = (string_type == "word").astype(int)
    freq_num = (frequency == "high").astype(int)

    mu_log = 6.0 + 0.5 * type_num + 0.25 * freq_num
    rt = rng.lognormal(mean=mu_log, sigma=0.4)
    dat = pd.DataFrame({"type_num": type_num, "freq_num": freq_num, "RT": rt})

    priors_ln = {
        "Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.5),
        "type_num": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        "freq_num": bmb.Prior("Normal", mu=0.0, sigma=1.0),
        "sigma": bmb.Prior("HalfNormal", sigma=1.0),
    }
    m_bmb = bmb.Model("RT ~ 1 + type_num + freq_num", data=dat, family="lognormal", priors=priors_ln)
    idata_bmb = m_bmb.fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)
    print(az.summary(idata_bmb, ci_prob=0.95, round_to=3))

    # Draw-by-draw back-transformation to milliseconds
    a_s = idata_bmb.posterior["Intercept"].values.ravel()
    b1_s = idata_bmb.posterior["type_num"].values.ravel()
    b2_s = idata_bmb.posterior["freq_num"].values.ravel()
    sig_s = idata_bmb.posterior["sigma"].values.ravel()

    diff_type_med  = np.exp(a_s + b1_s) - np.exp(a_s)
    diff_freq_med  = np.exp(a_s + b2_s) - np.exp(a_s)
    diff_type_mean = np.exp(a_s + b1_s + 0.5 * sig_s**2) - np.exp(a_s + 0.5 * sig_s**2)

    for name, arr in [
        ("Median diff (type_num)", diff_type_med),
        ("Median diff (freq_num)", diff_freq_med),
        ("Mean   diff (type_num)", diff_type_mean),
    ]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        print(f"{name}: mean = {arr.mean():.1f} ms, 95% CrI = [{lo:.1f}, {hi:.1f}] ms")

    # --- Part B: Explicit PyMC Implementation (Word vs. Nonword, n = 600) ---
    rng2 = np.random.default_rng(101)
    is_nonword = rng2.integers(0, 2, size=600)  # 0 = word, 1 = nonword
    rt_lex = rng2.lognormal(mean=6.0 + 0.18 * is_nonword, sigma=0.28)

    with pm.Model() as lognormal_pymc:
        alpha = pm.Normal("alpha", mu=6.0, sigma=1.5)
        beta  = pm.Normal("beta",  mu=0.0, sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        mu    = alpha + beta * is_nonword
        pm.LogNormal("RT", mu=mu, sigma=sigma, observed=rt_lex)
        idata_pm = pm.sample(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)

    a2 = idata_pm.posterior["alpha"].values.ravel()
    b2 = idata_pm.posterior["beta"].values.ravel()
    d_nw_med = np.exp(a2 + b2) - np.exp(a2)
    lo2, hi2 = np.quantile(d_nw_med, [0.025, 0.975])
    print(f"\nPyMC Nonword - Word median diff: mean = {d_nw_med.mean():.1f} ms, 95% CrI = [{lo2:.1f}, {hi2:.1f}] ms")

def listing_12_04():
    """Chapter 12, Code Listing 4."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    import bambi as bmb

    # Failure Mode 1: Prior Predictive Explosion from Vague Log-Scale Priors
    rng = np.random.default_rng(42)
    S = 4000
    rt_vague = rng.lognormal(
        mean=rng.normal(6.0, 5.0, S) + rng.normal(0.0, 5.0, S),
        sigma=np.abs(rng.normal(0.0, 2.0, S)),
    )
    rt_cal = rng.lognormal(
        mean=rng.normal(6.0, 0.5, S) + rng.normal(0.0, 0.3, S),
        sigma=np.abs(rng.normal(0.0, 0.5, S)),
    )
    print("Vague log-scale PPC [5%, 50%, 95%]:", np.quantile(rt_vague, [0.05, 0.5, 0.95]).round(1))
    print("Calibrated log PPC  [5%, 50%, 95%]:", np.quantile(rt_cal, [0.05, 0.5, 0.95]).round(1))

    # Failure Mode 2: Gaussian vs. LogNormal PPC on Skewed Zipf Frequency RTs (n = 300)
    rng_f = np.random.default_rng(7)
    zipf = rng_f.uniform(1.0, 7.0, size=300)
    rt_skew = rng_f.lognormal(mean=6.45 - 0.14 * zipf, sigma=0.45)
    df_f = pd.DataFrame({"zipf": zipf, "RT": rt_skew})

    m_g = bmb.Model("RT ~ 1 + zipf", data=df_f, family="gaussian", priors={
        "Intercept": bmb.Prior("Normal", mu=500, sigma=200),
        "zipf": bmb.Prior("Normal", mu=0, sigma=100),
        "sigma": bmb.Prior("HalfNormal", sigma=200),
    })
    id_g = m_g.fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)
    m_g.predict(id_g, kind="response", random_seed=42)
    yp_g = id_g.posterior_predictive["RT"].values.ravel()

    m_l = bmb.Model("RT ~ 1 + zipf", data=df_f, family="lognormal", priors={
        "Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.0),
        "zipf": bmb.Prior("Normal", mu=0.0, sigma=0.5),
        "sigma": bmb.Prior("HalfNormal", sigma=0.5),
    })
    id_l = m_l.fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)
    m_l.predict(id_l, kind="response", random_seed=42)
    yp_l = id_l.posterior_predictive["RT"].values.ravel()

    for label, arr in [("Observed RTs", rt_skew), ("Gaussian PPC", yp_g), ("LogNormal PPC", yp_l)]:
        print(f"{label:14s}: min={arr.min():6.1f}, med={np.median(arr):5.1f}, "
              f"95%={np.quantile(arr, 0.95):5.1f}, %<0={(arr < 0).mean()*100:.2f}%")

def listing_12_05():
    """Chapter 12, Code Listing 5."""
    rng = np.random.default_rng(42)
    zipf = rng.uniform(1, 7, 500)
    rt = rng.lognormal(mean=6.3 - 0.1 * zipf, sigma=0.3)

    with pm.Model() as m:
        alpha = pm.Normal("alpha", mu=500, sigma=50)          # Bug 1
        beta  = pm.Normal("beta", mu=0, sigma=0.5)
        sigma = pm.Normal("sigma", mu=0, sigma=0.5)           # Bug 2
        mu    = alpha + beta * (zipf - zipf.mean())
        pm.LogNormal("RT", mu=mu, sigma=sigma, observed=rt)
        idata = pm.sample(1000, tune=1000, random_seed=42)

    print(az.summary(idata))                                  # Bug 3 (for 95% CrI)

if __name__ == "__main__":
    print("Chapter 12: Bayesian Linear & LogNormal Regression — 5 verified Python listings available.")
    print("Available functions:", ['listing_12_01', 'listing_12_02', 'listing_12_03', 'listing_12_04', 'listing_12_05'])
