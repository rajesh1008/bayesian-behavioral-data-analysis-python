"""Chapter 14: Multiple Predictors, Interactions & Nested Contrasts

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_14_01():
    """Chapter 14, Code Listing 1."""
    import numpy as np
    import pandas as pd
    import bambi as bmb

    rng = np.random.default_rng(42)

    # 1. Simulate L44 lexical decision dataset: 40 subjects x 500 trials = 20,000 rows
    n_subj, n_words, n_nonwords = 40, 250, 250
    N = n_subj * (n_words + n_nonwords)
    string_type = np.tile(
        np.concatenate([np.repeat("word", n_words), np.repeat("nonword", n_nonwords)]),
        n_subj,
    )
    frequency = rng.choice(["high", "low"], size=N)

    # Explicit numeric treatment coding (0/1) — avoids opaque alphabetical defaults
    type_num = (string_type == "word").astype(int)
    freq_num = (frequency == "high").astype(int)

    # Ground-truth generative process (positive slopes intentionally contradict H1/H2)
    mu_true = 6.0 + 0.50 * type_num + 0.25 * freq_num
    rt_ms = rng.lognormal(mean=mu_true, sigma=0.40)
    df_l44 = pd.DataFrame({"RT": rt_ms, "type_num": type_num, "freq_num": freq_num})

    # 2. Fit Bayesian LogNormal multiple regression in Bambi (PyMC/NUTS backend)
    model_l44 = bmb.Model(
        "RT ~ 1 + type_num + freq_num",
        data=df_l44,
        family="lognormal",
        priors={
            "Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.5),
            "type_num": bmb.Prior("Normal", mu=0.0, sigma=1.0),
            "freq_num": bmb.Prior("Normal", mu=0.0, sigma=1.0),
            "sigma": bmb.Prior("HalfNormal", sigma=1.0),
        },
        center_predictors=False,
    )
    idata_l44 = model_l44.fit(
        draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False
    )

    # 3. Exact 95% credible intervals on the log-RT scale
    post = idata_l44.posterior
    for var in ["Intercept", "type_num", "freq_num", "sigma"]:
        draws = post[var].values.ravel()
        lo, hi = np.quantile(draws, [0.025, 0.975])
        print(f"{var:10s}: mean={draws.mean():.4f}, sd={draws.std(ddof=1):.4f}, 95% CrI=[{lo:.4f}, {hi:.4f}]")

    # 4. Draw-by-draw back-transformation to milliseconds (Median vs. Mean RT!)
    a = post["Intercept"].values.ravel()
    b1 = post["type_num"].values.ravel()
    b2 = post["freq_num"].values.ravel()
    s = post["sigma"].values.ravel()

    # Median RT difference (holding the other predictor at 0): exp(mu_1) - exp(mu_0)
    diff_type_med = np.exp(a + b1) - np.exp(a)
    diff_freq_med = np.exp(a + b2) - np.exp(a)
    # Mean RT difference incorporates the LogNormal variance correction (+ 0.5 * sigma^2)
    diff_type_mean = np.exp(a + b1 + 0.5 * s**2) - np.exp(a + 0.5 * s**2)

    for label, arr in [
        ("Median RT diff (word - nonword | low freq)", diff_type_med),
        ("Mean   RT diff (word - nonword | low freq)", diff_type_mean),
        ("Median RT diff (high - low | nonword)     ", diff_freq_med),
    ]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        print(f"{label}: {arr.mean():.1f} ms, 95% CrI = [{lo:.1f}, {hi:.1f}] ms")

def listing_14_02():
    """Chapter 14, Code Listing 2."""
    import numpy as np

    # Exact 2x2 cell means: [Short-Low, Short-High, Long-Low, Long-High]
    mu = np.array([6.10, 5.90, 6.30, 6.26])

    # Build contrast matrices C for all 4 coding schemes
    C_01   = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], float)
    C_pm1  = np.array([[1,-1,-1, 1], [1, 1,-1,-1], [1,-1, 1,-1], [1, 1, 1, 1]], float)
    C_05   = np.array([[1,-0.5,-0.5, 0.25], [1, 0.5,-0.5,-0.25],
                       [1,-0.5, 0.5,-0.25], [1, 0.5, 0.5, 0.25]], float)
    C_nest = np.array([[1,-0.5,-0.5, 0.0], [1,-0.5, 0.5, 0.0],
                       [1, 0.5, 0.0,-0.5], [1, 0.5, 0.0, 0.5]], float)

    for name, C in [("Treatment (0/1)", C_01), ("Sum (-1/+1)", C_pm1),
                    ("Scaled Sum (-0.5/+0.5)", C_05), ("Nested (Scaled +/-0.5)", C_nest)]:
        beta = np.linalg.solve(C, mu)
        assert np.allclose(C @ beta, mu)  # Exact cell-mean invariance
        print(f"{name:24s}: {np.round(beta, 4)}")

    # Print the Hypothesis Matrix H = C^{-1} for Nested Contrasts
    print("\nHypothesis matrix H = C_nest^{-1} (rows = weights on [SL, SH, LL, LH]):")
    print(np.round(np.linalg.inv(C_nest), 4))

def listing_14_03():
    """Chapter 14, Code Listing 3."""
    import numpy as np
    import pandas as pd
    import bambi as bmb

    def summarize_95(idata, var_names):
        """Return exact mean, SD, and 95% equal-tailed CrI from posterior draws."""
        rows = []
        for v in var_names:
            draws = idata.posterior[v].values.ravel()
            lo, hi = np.quantile(draws, [0.025, 0.975])
            rows.append((v, draws.mean(), draws.std(ddof=1), lo, hi))
        return pd.DataFrame(rows, columns=["param", "mean", "sd", "q2.5", "q97.5"]).set_index("param")

    # 1. Simulate 2x2 lexical decision study (N = 1,600 trials) under H4
    rng = np.random.default_rng(42)
    true_mu = {
        ("short", "high"): 6.00,  # median ~403 ms
        ("short", "low"):  6.20,  # median ~493 ms (frequency effect = -0.20)
        ("long",  "high"): 6.32,  # median ~556 ms
        ("long",  "low"):  6.32,  # median ~556 ms (frequency effect =  0.00)
    }
    rows = []
    for (length, freq), m in true_mu.items():
        for rt in rng.lognormal(mean=m, sigma=0.35, size=400):
            rows.append({"length": length, "freq": freq, "RT": rt})
    df = pd.DataFrame(rows)

    # Explicit scaled sum contrasts (+/-0.5) & nested contrasts (+/-0.5 / 0)
    df["freq_c"]        = np.where(df["freq"] == "high", 0.5, -0.5)
    df["len_c"]         = np.where(df["length"] == "long", 0.5, -0.5)
    df["freq_x_len"]    = df["freq_c"] * df["len_c"]
    df["freq_in_short"] = np.where(df["length"] == "short", df["freq_c"], 0.0)
    df["freq_in_long"]  = np.where(df["length"] == "long",  df["freq_c"], 0.0)

    base_priors = {
        "Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.0),
        "sigma": bmb.Prior("HalfNormal", sigma=0.5),
    }
    slope_prior = bmb.Prior("Normal", mu=0.0, sigma=0.5)

    # 2. Fit M_add (H1 & H2), M_int (H3), and M_nest (H4) on identical N=1,600 data
    id_add = bmb.Model(
        "RT ~ 1 + freq_c + len_c", data=df, family="lognormal",
        priors={**base_priors, "freq_c": slope_prior, "len_c": slope_prior},
        center_predictors=False,
    ).fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)

    id_int = bmb.Model(
        "RT ~ 1 + freq_c + len_c + freq_x_len", data=df, family="lognormal",
        priors={**base_priors, "freq_c": slope_prior, "len_c": slope_prior, "freq_x_len": slope_prior},
        center_predictors=False,
    ).fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)

    id_nest = bmb.Model(
        "RT ~ 1 + len_c + freq_in_short + freq_in_long", data=df, family="lognormal",
        priors={**base_priors, "len_c": slope_prior, "freq_in_short": slope_prior, "freq_in_long": slope_prior},
        center_predictors=False,
    ).fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)

    print("=== M_add (Additive: H1 & H2) ===")
    print(summarize_95(id_add, ["Intercept", "freq_c", "len_c", "sigma"]).round(4))
    print("\n=== M_int (Interaction: H3) ===")
    print(summarize_95(id_int, ["Intercept", "freq_c", "len_c", "freq_x_len", "sigma"]).round(4))
    print("\n=== M_nest (Nested Contrasts: H4) ===")
    print(summarize_95(id_nest, ["Intercept", "len_c", "freq_in_short", "freq_in_long", "sigma"]).round(4))

    # 3. Draw-by-draw back-transformation of nested simple effects to ms (medians)
    p = id_nest.posterior
    a, bl = p["Intercept"].values.ravel(), p["len_c"].values.ravel()
    bs, blg = p["freq_in_short"].values.ravel(), p["freq_in_long"].values.ravel()
    diff_short_ms = np.exp(a - 0.5*bl + 0.5*bs)  - np.exp(a - 0.5*bl - 0.5*bs)
    diff_long_ms  = np.exp(a + 0.5*bl + 0.5*blg) - np.exp(a + 0.5*bl - 0.5*blg)
    print(f"\nShort (High - Low) median RT diff: {diff_short_ms.mean():.1f} ms, 95% CrI = {np.quantile(diff_short_ms, [0.025, 0.975]).round(1)}")
    print(f"Long  (High - Low) median RT diff: {diff_long_ms.mean():.1f} ms, 95% CrI = {np.quantile(diff_long_ms, [0.025, 0.975]).round(1)}")

def listing_14_04():
    """Chapter 14, Code Listing 4."""
    rng3 = np.random.default_rng(42)
    n_cont = 1600
    freq_cat = rng3.choice(["High", "Low"], size=n_cont)
    len_centered = rng3.integers(3, 11, size=n_cont) - 6.5
    freq_low_c = np.where(freq_cat == "Low", 0.5, -0.5)

    # True H4: flat length slope (0.00) for High Freq; +0.05 log-RT/letter for Low Freq
    mu_cont = (6.18 + 0.16 * freq_low_c
               + 0.00 * (freq_cat == "High") * len_centered
               + 0.05 * (freq_cat == "Low") * len_centered)
    df_cont = pd.DataFrame({
        "RT": rng3.lognormal(mean=mu_cont, sigma=0.25),
        "freq_low_c": freq_low_c,
        "len_in_high": np.where(freq_cat == "High", len_centered, 0.0),
        "len_in_low":  np.where(freq_cat == "Low",  len_centered, 0.0),
    })
    id_cont = bmb.Model(
        "RT ~ 1 + freq_low_c + len_in_high + len_in_low", data=df_cont, family="lognormal",
        priors={"Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.0),
                "freq_low_c": bmb.Prior("Normal", mu=0.0, sigma=0.5),
                "len_in_high": bmb.Prior("Normal", mu=0.0, sigma=0.2),
                "len_in_low": bmb.Prior("Normal", mu=0.0, sigma=0.2),
                "sigma": bmb.Prior("HalfNormal", sigma=0.5)},
        center_predictors=False,
    ).fit(draws=1000, tune=1000, chains=4, cores=4, random_seed=42, progressbar=False)
    print(summarize_95(id_cont, ["Intercept", "freq_low_c", "len_in_high", "len_in_low", "sigma"]).round(4))

def listing_14_05():
    """Chapter 14, Code Listing 5."""
    df["len_c"] = np.where(df["length"] == "long", 1, -1)
    df["freq_in_short"] = np.where((df["length"] == "short") & (df["freq"] == "high"), 0.5, -0.5)
    df["freq_in_long"]  = np.where(df["length"] == "long", np.where(df["freq"] == "high", 0.5, -0.5), 0.0)

    model = bmb.Model("RT ~ 1 + len_c + freq_in_short + freq_in_long", data=df, family="gaussian")
    idata = model.fit(draws=1000, random_seed=42)

def listing_14_06():
    """Chapter 14, Code Listing 6."""
    df["len_c"] = np.where(df["length"] == "long", 0.5, -0.5)
    df["freq_c"] = np.where(df["freq"] == "high", 0.5, -0.5)
    df["freq_in_short"] = np.where(df["length"] == "short", df["freq_c"], 0.0)
    df["freq_in_long"]  = np.where(df["length"] == "long",  df["freq_c"], 0.0)

    model = bmb.Model(
        "RT ~ 1 + len_c + freq_in_short + freq_in_long",
        data=df,
        family="lognormal",
        priors={
            "Intercept": bmb.Prior("Normal", mu=6.0, sigma=1.0),
            "len_c": bmb.Prior("Normal", mu=0.0, sigma=0.5),
            "freq_in_short": bmb.Prior("Normal", mu=0.0, sigma=0.5),
            "freq_in_long": bmb.Prior("Normal", mu=0.0, sigma=0.5),
            "sigma": bmb.Prior("HalfNormal", sigma=0.5),
        },
        center_predictors=False,
    )
    idata = model.fit(draws=1000, tune=1000, chains=4, random_seed=42)

def listing_14_07():
    """Chapter 14, Code Listing 7."""
    import numpy as np

    rng = np.random.default_rng(42)
    # Diffuse priors on log-RT scale
    alpha = rng.normal(6.0, 5.0, size=2000)
    b1 = rng.normal(0.0, 5.0, size=2000)
    b2 = rng.normal(0.0, 5.0, size=2000)
    b3 = rng.normal(0.0, 5.0, size=2000)

    # Long (+0.5), Low (-0.5), interaction (-0.25)
    mu_long_low = alpha + b1 * (-0.5) + b2 * (0.5) + b3 * (-0.25)
    median_rt_ms = np.exp(mu_long_low)

    pct_implausible = np.mean((median_rt_ms < 100) | (median_rt_ms > 5000)) * 100
    print(f"5th–95th percentile median RT: [{np.quantile(median_rt_ms, 0.05):.1f}, {np.quantile(median_rt_ms, 0.95):.1f}] ms")
    print(f"Percent outside [100 ms, 5000 ms]: {pct_implausible:.1f}%")

if __name__ == "__main__":
    print("Chapter 14: Multiple Predictors, Interactions & Nested Contrasts — 7 verified Python listings available.")
    print("Available functions:", ['listing_14_01', 'listing_14_02', 'listing_14_03', 'listing_14_04', 'listing_14_05', 'listing_14_06', 'listing_14_07'])
