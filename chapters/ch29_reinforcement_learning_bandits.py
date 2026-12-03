"""Chapter 29: Reinforcement Learning & Computational Psychiatry

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_29_01():
    """Chapter 29, Code Listing 1."""
    # [Verified Python — Executed] Script 29.1: Rescorla-Wagner & Softmax Reversal Bandit Simulator
    import numpy as np
    import pandas as pd
    from scipy.special import expit


    def simulate_rw_bandit(
        alpha: float,
        beta: float,
        p_pre: tuple[float, float] = (0.80, 0.20),
        p_post: tuple[float, float] = (0.20, 0.80),
        n_trials: int = 80,
        reversal_trial: int = 40,
        seed: int = 42,
    ) -> dict[str, np.ndarray]:
        """Simulate a 2-armed probabilistic reversal learning task under RW + Softmax."""
        rng = np.random.default_rng(seed)
        Q = np.array([0.5, 0.5], dtype=float)  # Neutral initial Q-values
        actions = np.zeros(n_trials, dtype=int)
        rewards = np.zeros(n_trials, dtype=float)
        Q_hist = np.zeros((n_trials + 1, 2), dtype=float)
        pA_hist = np.zeros(n_trials, dtype=float)
        delta_hist = np.zeros(n_trials, dtype=float)
        Q_hist[0] = Q

        for t in range(n_trials):
            probs_env = p_pre if t < reversal_trial else p_post
            # Exact 2-arm softmax probability for Option A (index 0)
            p_A = float(expit(beta * (Q[0] - Q[1])))
            pA_hist[t] = p_A
            a = 0 if rng.random() < p_A else 1
            r = float(rng.random() < probs_env[a])

            # Reward prediction error and Rescorla-Wagner update on chosen arm only
            delta = r - Q[a]
            Q[a] = Q[a] + alpha * delta

            actions[t] = a
            rewards[t] = r
            delta_hist[t] = delta
            Q_hist[t + 1] = Q

        return {
            "actions": actions,
            "rewards": rewards,
            "Q_hist": Q_hist,
            "pA_hist": pA_hist,
            "delta_hist": delta_hist,
        }


    # 1. Inspect the first 5 trials matching our hand-calculated walkthrough
    sim_demo = simulate_rw_bandit(alpha=0.3, beta=5.0, seed=42)
    for t in range(5):
        a_lbl = "A" if sim_demo["actions"][t] == 0 else "B"
        print(
            f"t={t+1}: Q_before=({sim_demo['Q_hist'][t,0]:.3f}, {sim_demo['Q_hist'][t,1]:.3f}), "
            f"P(A)={sim_demo['pA_hist'][t]:.3f}, action={a_lbl}, r={int(sim_demo['rewards'][t])}, "
            f"delta={sim_demo['delta_hist'][t]:+.3f}, "
            f"Q_after=({sim_demo['Q_hist'][t+1,0]:.3f}, {sim_demo['Q_hist'][t+1,1]:.3f})"
        )

    # 2. 3x3 Parameter Grid Evaluation (averaged over 200 synthetic agents per cell)
    rows = []
    for alpha in [0.1, 0.3, 0.7]:
        for beta in [1.5, 5.0, 15.0]:
            tot_r, post_acc, wsls_stay, wsls_shift = [], [], [], []
            for s in range(200):
                res = simulate_rw_bandit(alpha, beta, seed=1000 + s)
                act, rew = res["actions"], res["rewards"]
                tot_r.append(rew.mean())
                post_acc.append((act[40:] == 1).mean())
                wins = rew[:-1] == 1
                losses = rew[:-1] == 0
                stay = act[1:] == act[:-1]
                if wins.any():
                    wsls_stay.append(stay[wins].mean())
                if losses.any():
                    wsls_shift.append((~stay[losses]).mean())
            rows.append(
                {
                    "alpha": alpha,
                    "beta": beta,
                    "mean_reward": np.mean(tot_r),
                    "post_rev_opt_choice": np.mean(post_acc),
                    "win_stay": np.mean(wsls_stay),
                    "lose_shift": np.mean(wsls_shift),
                }
            )

    df_grid = pd.DataFrame(rows)
    print("\n" + df_grid.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

def listing_29_02():
    """Chapter 29, Code Listing 2."""
    # [Verified Python — Executed] Script 29.2: Asymmetric RW & PVL-Delta on Simulated IGT
    import numpy as np


    def simulate_igt_pvl_delta(
        alpha_pos: float,
        alpha_neg: float,
        A_shape: float,
        lam_loss: float,
        beta_invtemp: float,
        n_trials: int = 100,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate a 100-trial Iowa Gambling Task under Asymmetric PVL-Delta."""
        rng = np.random.default_rng(seed)
        # Canonical IGT deck structure scaled by 1/100 ($100 -> 1.00)
        # 0=Deck A (bad), 1=Deck B (bad), 2=Deck C (good), 3=Deck D (good)
        gains = np.array([1.00, 1.00, 0.50, 0.50])
        loss_probs = np.array([0.50, 0.10, 0.50, 0.10])
        loss_mags = np.array([2.50, 12.50, 0.50, 2.50])

        Ev = np.zeros(4, dtype=float)
        choices = np.zeros(n_trials, dtype=int)
        net_outcomes = np.zeros(n_trials, dtype=float)

        for t in range(n_trials):
            # Shift-invariant (overflow-safe) 4-arm Softmax
            logits = beta_invtemp * Ev
            logits = logits - np.max(logits)
            probs = np.exp(logits) / np.sum(np.exp(logits))
            a = int(rng.choice(4, p=probs))

            loss = loss_mags[a] if rng.random() < loss_probs[a] else 0.0
            x = gains[a] - loss  # Net monetary outcome in $100 units

            # Prospect Valence utility u(x)
            if x >= 0.0:
                u = x ** A_shape
            else:
                u = -lam_loss * (abs(x) ** A_shape)

            delta = u - Ev[a]
            lr = alpha_pos if delta >= 0.0 else alpha_neg
            Ev[a] = Ev[a] + lr * delta

            choices[t] = a
            net_outcomes[t] = x * 100.0

        return choices, net_outcomes


    profiles = {
        "Healthy Control (balanced)": (0.30, 0.35, 0.60, 2.25, 2.0),
        "Anhedonia / Blunted Gain (a+<<a-)": (0.10, 0.40, 0.55, 2.50, 2.0),
        "Loss-Insensitive / SUD (low lam)": (0.40, 0.15, 0.70, 0.65, 2.0),
        "High Exploration / Impulsive": (0.30, 0.35, 0.60, 2.25, 0.5),
    }

    for name, params in profiles.items():
        adv_rates, net_scores, earnings = [], [], []
        for s in range(300):
            ch, out = simulate_igt_pvl_delta(*params, n_trials=100, seed=2000 + s)
            adv_rates.append(np.isin(ch, [2, 3]).mean())
            net_scores.append(int(np.isin(ch, [2, 3]).sum() - np.isin(ch, [0, 1]).sum()))
            earnings.append(out.sum())
        print(
            f"{name:35s} | P(Adv C/D)={np.mean(adv_rates):.3f} | "
            f"Net Score={np.mean(net_scores):+6.1f} | Mean Earnings=${np.mean(earnings):+7.0f}"
        )

def listing_29_03():
    """Chapter 29, Code Listing 3."""
    # [Verified Python — Executed] Script 29.3: Exact Log-Likelihood & alpha-beta Identifiability Audit
    import numpy as np
    import scipy.optimize as opt
    from scipy.special import expit


    def rw_neg_loglik(params: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> float:
        """Exact numerically stable negative log-likelihood for 2-arm RW + Softmax."""
        alpha, beta = params
        if not (1e-6 < alpha < 1.0 - 1e-6 and 1e-6 < beta < 50.0):
            return 1e12
        Q = np.array([0.5, 0.5], dtype=float)
        nll = 0.0
        for a, r in zip(actions, rewards):
            logit_pA = beta * (Q[0] - Q[1])
            # Exact log-sum-exp stable Bernoulli log-loss
            nll += np.logaddexp(0.0, -logit_pA) if a == 0 else np.logaddexp(0.0, logit_pA)
            Q[a] += alpha * (r - Q[a])
        return float(nll)


    def simulate_schedule(alpha=0.30, beta=4.0, n_trials=120, block_len=120, seed=42):
        rng = np.random.default_rng(seed)
        Q = np.array([0.5, 0.5], dtype=float)
        actions = np.zeros(n_trials, dtype=int)
        rewards = np.zeros(n_trials, dtype=float)
        for t in range(n_trials):
            probs = (0.80, 0.20) if ((t // block_len) % 2 == 0) else (0.20, 0.80)
            pA = float(expit(beta * (Q[0] - Q[1])))
            a = 0 if rng.random() < pA else 1
            r = float(rng.random() < probs[a])
            Q[a] += alpha * (r - Q[a])
            actions[t], rewards[t] = a, r
        return actions, rewards


    def audit_schedule(label: str, block_len: int, seed: int = 42) -> None:
        actions, rewards = simulate_schedule(block_len=block_len, seed=seed)
        res = opt.minimize(
            rw_neg_loglik,
            x0=[0.25, 3.0],
            args=(actions, rewards),
            method="L-BFGS-B",
            bounds=[(1e-4, 0.9999), (0.05, 30.0)],
        )
        a_hat, b_hat = res.x
        # Central finite-difference Hessian of negative log-likelihood at MLE
        eps = np.array([1e-4, 1e-3])
        H = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                ei = np.zeros(2); ei[i] = eps[i]
                ej = np.zeros(2); ej[j] = eps[j]
                H[i, j] = (
                    rw_neg_loglik(res.x + ei + ej, actions, rewards)
                    - rw_neg_loglik(res.x + ei - ej, actions, rewards)
                    - rw_neg_loglik(res.x - ei + ej, actions, rewards)
                    + rw_neg_loglik(res.x - ei - ej, actions, rewards)
                ) / (4.0 * eps[i] * eps[j])
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
        corr_ab = cov[0, 1] / (se[0] * se[1])
        print(
            f"{label:24s} | alpha_hat={a_hat:.3f} (SE={se[0]:.3f}) | "
            f"beta_hat={b_hat:.3f} (SE={se[1]:.3f}) | "
            f"Corr(a,b)={corr_ab:+.3f} | cond(H)={np.linalg.cond(H):.1f}"
        )


    audit_schedule("Stationary (0.80/0.20)", block_len=120, seed=42)
    audit_schedule("Single Reversal (t=60)", block_len=60, seed=42)
    audit_schedule("Multi-Reversal (30-tr)", block_len=30, seed=42)

def listing_29_04():
    """Chapter 29, Code Listing 4."""
    # [Verified Python — Executed] Script 29.4: Simulation-Based Parameter Recovery Audit
    import numpy as np
    import scipy.optimize as opt
    from scipy.special import expit


    def simulate_bandit_schedule(alpha, beta, n_trials=120, block_len=30, seed=42):
        rng = np.random.default_rng(seed)
        Q = np.array([0.5, 0.5], dtype=float)
        actions = np.zeros(n_trials, dtype=int)
        rewards = np.zeros(n_trials, dtype=float)
        for t in range(n_trials):
            probs = (0.80, 0.20) if ((t // block_len) % 2 == 0) else (0.20, 0.80)
            pB = float(expit(beta * (Q[1] - Q[0])))
            a = 1 if rng.random() < pB else 0
            r = float(rng.random() < probs[a])
            Q[a] += alpha * (r - Q[a])
            actions[t], rewards[t] = a, r
        return actions, rewards


    def map_estimate_rw(actions: np.ndarray, rewards: np.ndarray) -> tuple[float, float]:
        """Regularized MAP matching PyMC priors: logit(a)~N(0,1.5), log(b)~N(log 3, 0.75)."""
        def neg_log_post(u: np.ndarray) -> float:
            alpha_logit, log_beta = u
            alpha = float(expit(alpha_logit))
            beta = float(np.exp(np.clip(log_beta, -6.0, 4.0)))
            Q = np.array([0.5, 0.5], dtype=float)
            nll = 0.0
            for a, r in zip(actions, rewards):
                logit_pB = beta * (Q[1] - Q[0])
                nll += np.logaddexp(0.0, -logit_pB) if a == 1 else np.logaddexp(0.0, logit_pB)
                Q[a] += alpha * (r - Q[a])
            nlp = 0.5 * (alpha_logit / 1.5) ** 2 + 0.5 * ((log_beta - np.log(3.0)) / 0.75) ** 2
            return float(nll + nlp)

        res = opt.minimize(neg_log_post, x0=[0.0, np.log(3.0)], method="BFGS")
        return float(expit(res.x[0])), float(np.exp(res.x[1]))


    rng = np.random.default_rng(42)
    n_sim = 50
    true_alphas = rng.uniform(0.08, 0.85, size=n_sim)
    true_betas = rng.uniform(1.0, 8.0, size=n_sim)

    for label, block_len in [("Stationary (no reversal)", 120), ("Reversal (every 30 trials)", 30)]:
        est_a, est_b = np.zeros(n_sim), np.zeros(n_sim)
        for i in range(n_sim):
            act, rew = simulate_bandit_schedule(
                true_alphas[i], true_betas[i], n_trials=120, block_len=block_len, seed=500 + i
            )
            est_a[i], est_b[i] = map_estimate_rw(act, rew)
        r_a = np.corrcoef(true_alphas, est_a)[0, 1]
        r_b = np.corrcoef(true_betas, est_b)[0, 1]
        err_corr = np.corrcoef(true_alphas - est_a, true_betas - est_b)[0, 1]
        rmse_a = np.sqrt(np.mean((est_a - true_alphas) ** 2))
        rmse_b = np.sqrt(np.mean((est_b - true_betas) ** 2))
        print(
            f"{label:28s} | r(alpha)={r_a:.3f} (RMSE={rmse_a:.3f}) | "
            f"r(beta)={r_b:.3f} (RMSE={rmse_b:.3f}) | ErrCorr(a,b)={err_corr:+.3f}"
        )

def listing_29_05():
    """Chapter 29, Code Listing 5."""
    def rw_step(a_t, r_t, Q_prev, alpha_val):
        delta_t = r_t - Q_prev[a_t]
        Q_next = pt.set_subtensor(Q_prev[a_t], Q_prev[a_t] + alpha_val * delta_t)
        return Q_next

def listing_29_06():
    """Chapter 29, Code Listing 6."""
    Q_before = pt.concatenate([Q0[None, :], Q_seq[:-1]], axis=0)

def listing_29_07():
    """Chapter 29, Code Listing 7."""
    # [Verified Python — Executed] Script 29.5: Single-Subject Bayesian RL in PyMC 6.4 (pytensor.scan)
    import numpy as np
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt
    import arviz as az
    from scipy.special import expit


    def simulate_multi_reversal(alpha=0.35, beta=4.5, n_trials=120, block_len=30, seed=42):
        rng = np.random.default_rng(seed)
        Q = np.array([0.5, 0.5], dtype=float)
        actions = np.zeros(n_trials, dtype=int)
        rewards = np.zeros(n_trials, dtype=float)
        for t in range(n_trials):
            probs = (0.80, 0.20) if ((t // block_len) % 2 == 0) else (0.20, 0.80)
            # Action 1 = Option B, Action 0 = Option A
            pB = float(expit(beta * (Q[1] - Q[0])))
            a = 1 if rng.random() < pB else 0
            r = float(rng.random() < probs[a])
            Q[a] += alpha * (r - Q[a])
            actions[t], rewards[t] = a, r
        return actions, rewards


    act_obs, rew_obs = simulate_multi_reversal(alpha=0.35, beta=4.5, n_trials=120, seed=42)

    with pm.Model() as rw_single_model:
        # Unconstrained logit-normal prior for alpha and LogNormal prior for beta
        alpha_logit = pm.Normal("alpha_logit", mu=0.0, sigma=1.5)
        alpha = pm.Deterministic("alpha", pm.math.sigmoid(alpha_logit))
        beta = pm.LogNormal("beta", mu=np.log(3.0), sigma=0.75)

        actions_pt = pt.as_tensor_variable(act_obs, dtype="int64")
        rewards_pt = pt.as_tensor_variable(rew_obs, dtype="float64")
        Q0 = pt.as_tensor_variable(np.array([0.5, 0.5], dtype="float64"))

        def rw_step(a_t, r_t, Q_prev, alpha_val):
            delta_t = r_t - Q_prev[a_t]
            Q_next = pt.set_subtensor(Q_prev[a_t], Q_prev[a_t] + alpha_val * delta_t)
            return Q_next

        Q_seq = pytensor.scan(
            fn=rw_step,
            sequences=[actions_pt, rewards_pt],
            outputs_info=[Q0],
            non_sequences=[alpha],
            return_updates=False,
        )

        # CRITICAL OFF-BY-ONE SHIFT: Choice at trial t uses Q BEFORE seeing r_t!
        Q_before = pt.concatenate([Q0[None, :], Q_seq[:-1]], axis=0)

        # Log-odds of choosing Option B (action == 1)
        logit_pB = beta * (Q_before[:, 1] - Q_before[:, 0])
        obs = pm.Bernoulli("actions_obs", logit_p=logit_pB, observed=act_obs)

        idata_s4 = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            cores=1,
            target_accept=0.90,
            random_seed=42,
            progressbar=False,
        )

    summ = az.summary(idata_s4, var_names=["alpha", "beta"], ci_prob=0.95)
    print(summ[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())
    post_a = idata_s4.posterior["alpha"].values.ravel()
    post_b = idata_s4.posterior["beta"].values.ravel()
    print(f"Posterior Corr(alpha, beta) = {np.corrcoef(post_a, post_b)[0, 1]:+.3f}")

def listing_29_08():
    """Chapter 29, Code Listing 8."""
    logit_pB = beta * (Q_seq[:, 1] - Q_seq[:, 0])  # BUG: forgot off-by-one shift!

def listing_29_09():
    """Chapter 29, Code Listing 9."""
    # [Verified Python — Executed] Script 29.6: Hierarchical Bayesian Computational Psychiatry Model (PyMC 6.4)
    import numpy as np
    from scipy.special import expit
    import pymc as pm
    import pytensor
    import pytensor.tensor as pt
    import arviz as az

    # 1. Generate Realistic Simulated Clinical Dataset (J=24: 12 Control, 12 Clinical MDD; T=60 trials)
    rng = np.random.default_rng(42)
    J_per_group = 12
    J = 2 * J_per_group
    T = 60
    group_idx = np.array([0] * J_per_group + [1] * J_per_group, dtype=int)  # 0=Control, 1=Clinical

    true_mu_ap = np.array([-0.75, -1.82])        # Median alpha_+: 0.321 (Ctrl) vs 0.139 (Clin)
    true_mu_an = np.array([-0.85, -0.66])        # Median alpha_-: 0.299 (Ctrl) vs 0.341 (Clin)
    true_mu_lb = np.array([np.log(4.0), np.log(3.5)])

    alpha_pos_true = expit(true_mu_ap[group_idx] + rng.normal(0, 0.35, size=J))
    alpha_neg_true = expit(true_mu_an[group_idx] + rng.normal(0, 0.35, size=J))
    beta_true = np.exp(true_mu_lb[group_idx] + rng.normal(0, 0.25, size=J))

    actions_mat = np.zeros((T, J), dtype=int)
    rewards_mat = np.zeros((T, J), dtype=float)
    for j in range(J):
        Q = np.array([0.5, 0.5], dtype=float)
        for t in range(T):
            probs = (0.80, 0.20) if t < 30 else (0.20, 0.80)  # Reversal at Trial 30
            pB = float(expit(beta_true[j] * (Q[1] - Q[0])))
            a = 1 if rng.random() < pB else 0
            r = float(rng.random() < probs[a])
            delta = r - Q[a]
            lr = alpha_pos_true[j] if delta >= 0.0 else alpha_neg_true[j]
            Q[a] += lr * delta
            actions_mat[t, j] = a
            rewards_mat[t, j] = r

    print(
        f"Simulated True Cohort Means -> Control alpha_+={alpha_pos_true[:12].mean():.3f}, "
        f"Clinical alpha_+={alpha_pos_true[12:].mean():.3f} | "
        f"Control alpha_-={alpha_neg_true[:12].mean():.3f}, "
        f"Clinical alpha_-={alpha_neg_true[12:].mean():.3f}"
    )


    # 2. Vectorized Non-Centered Hierarchical RL Model in PyMC 6.4
    def fit_hierarchical_rl(asymmetric: bool = True):
        with pm.Model() as model:
            # Level 1 & 2: Separate group means on logit/log scales + non-centered offsets
            mu_ap = pm.Normal("mu_ap", mu=-0.5, sigma=1.2, shape=2)
            tau_ap = pm.HalfNormal("tau_ap", sigma=0.7)
            z_ap = pm.Normal("z_ap", mu=0.0, sigma=1.0, shape=J)
            alpha_pos = pm.Deterministic("alpha_pos", pm.math.sigmoid(mu_ap[group_idx] + tau_ap * z_ap))

            mu_lb = pm.Normal("mu_lb", mu=np.log(3.0), sigma=0.7, shape=2)
            tau_lb = pm.HalfNormal("tau_lb", sigma=0.5)
            z_lb = pm.Normal("z_lb", mu=0.0, sigma=1.0, shape=J)
            beta = pm.Deterministic("beta", pm.math.exp(mu_lb[group_idx] + tau_lb * z_lb))

            actions_pt = pt.as_tensor_variable(actions_mat, dtype="int64")    # (T, J)
            rewards_pt = pt.as_tensor_variable(rewards_mat, dtype="float64")  # (T, J)
            Q0 = pt.full((J, 2), 0.5, dtype="float64")
            subj_idx = pt.arange(J)

            if asymmetric:
                mu_an = pm.Normal("mu_an", mu=-0.5, sigma=1.2, shape=2)
                tau_an = pm.HalfNormal("tau_an", sigma=0.7)
                z_an = pm.Normal("z_an", mu=0.0, sigma=1.0, shape=J)
                alpha_neg = pm.Deterministic("alpha_neg", pm.math.sigmoid(mu_an[group_idx] + tau_an * z_an))

                def step_asym(a_t, r_t, Q_prev, ap, an):
                    q_chosen = Q_prev[subj_idx, a_t]
                    delta = r_t - q_chosen
                    lr = pt.switch(delta >= 0.0, ap, an)
                    return pt.set_subtensor(Q_prev[subj_idx, a_t], q_chosen + lr * delta)

                Q_seq = pytensor.scan(
                    fn=step_asym,
                    sequences=[actions_pt, rewards_pt],
                    outputs_info=[Q0],
                    non_sequences=[alpha_pos, alpha_neg],
                    return_updates=False,
                )
                pm.Deterministic("alpha_neg_ctrl_pop", pm.math.sigmoid(mu_an[0]))
                pm.Deterministic("alpha_neg_clin_pop", pm.math.sigmoid(mu_an[1]))
                pm.Deterministic("diff_alpha_neg", pm.math.sigmoid(mu_an[0]) - pm.math.sigmoid(mu_an[1]))
            else:
                # Separate 1-parameter step avoids PyTensor duplicate non_sequence error
                def step_sym(a_t, r_t, Q_prev, ap):
                    q_chosen = Q_prev[subj_idx, a_t]
                    delta = r_t - q_chosen
                    return pt.set_subtensor(Q_prev[subj_idx, a_t], q_chosen + ap * delta)

                Q_seq = pytensor.scan(
                    fn=step_sym,
                    sequences=[actions_pt, rewards_pt],
                    outputs_info=[Q0],
                    non_sequences=[alpha_pos],
                    return_updates=False,
                )

            # Mandatory off-by-one shift; exclude blind Trial 0 constant (-ln 2) for clean LOO
            Q_before = pt.concatenate([Q0[None, :, :], Q_seq[:-1]], axis=0)
            logit_pB = beta[None, :] * (Q_before[1:, :, 1] - Q_before[1:, :, 0])
            pm.Bernoulli("actions_obs", logit_p=logit_pB, observed=actions_mat[1:, :])

            pm.Deterministic("alpha_pos_ctrl_pop", pm.math.sigmoid(mu_ap[0]))
            pm.Deterministic("alpha_pos_clin_pop", pm.math.sigmoid(mu_ap[1]))
            pm.Deterministic("diff_alpha_pos", pm.math.sigmoid(mu_ap[0]) - pm.math.sigmoid(mu_ap[1]))

            idata = pm.sample(
                draws=500,
                tune=500,
                chains=2,
                cores=1,
                target_accept=0.92,
                random_seed=42,
                progressbar=False,
            )
            pm.compute_log_likelihood(idata, progressbar=False)
            # Aggregate trial log-likelihoods within each participant for subject-level LOO
            idata.log_likelihood["subj_ll"] = idata.log_likelihood["actions_obs"].sum(
                dim="actions_obs_dim_0"
            )
        return idata


    idata_asym = fit_hierarchical_rl(asymmetric=True)
    idata_sym = fit_hierarchical_rl(asymmetric=False)

    vars_show = [
        "alpha_pos_ctrl_pop", "alpha_pos_clin_pop", "diff_alpha_pos",
        "alpha_neg_ctrl_pop", "alpha_neg_clin_pop", "diff_alpha_neg",
    ]
    summ = az.summary(idata_asym, var_names=vars_show, ci_prob=0.95)
    print("\nHierarchical Asymmetric RL Group Posteriors:")
    print(summ[["mean", "sd", "eti95_lb", "eti95_ub", "ess_bulk", "r_hat"]].to_string())

    diff_draws = idata_asym.posterior["diff_alpha_pos"].values.ravel()
    print(f"\nP(Control alpha_+ > Clinical alpha_+ | y) = {(diff_draws > 0).mean():.4f}")
    print(
        f"Divergences -> Asymmetric: {int(idata_asym.sample_stats['diverging'].sum())}, "
        f"Symmetric: {int(idata_sym.sample_stats['diverging'].sum())}"
    )

    comp = az.compare({"Asymmetric_RL": idata_asym, "Symmetric_RL": idata_sym}, var_name="subj_ll")
    print("\nSubject-Level PSIS-LOO Model Comparison:")
    print(comp.to_string())

def listing_29_10():
    """Chapter 29, Code Listing 10."""
    def step_asym(a_t, r_t, Q_prev, ap, an):
        q_chosen = Q_prev[subj_idx, a_t]                      # Shape (J,)
        delta = r_t - q_chosen                                # Shape (J,)
        lr = pt.switch(delta >= 0.0, ap, an)                  # Elementwise gain/loss LR
        Q_next = pt.set_subtensor(Q_prev[subj_idx, a_t], q_chosen + lr * delta)
        return Q_next

def listing_29_11():
    """Chapter 29, Code Listing 11."""
    # is_volatile_pt: shape (T,), 0.0 for t < 60, 1.0 for t >= 60
    is_volatile_pt = pt.as_tensor_variable((np.arange(T) >= 60).astype("float64"))
    subj_idx = pt.arange(J)

    def step_volatility(a_t, r_t, is_vol_t, Q_prev, alpha_stab, alpha_vol):
        q_chosen = Q_prev[subj_idx, a_t]
        delta = r_t - q_chosen
        # Select block-specific learning rate vector of shape (J,)
        lr = pt.switch(is_vol_t > 0.5, alpha_vol, alpha_stab)
        return pt.set_subtensor(Q_prev[subj_idx, a_t], q_chosen + lr * delta)

    Q_seq = pytensor.scan(
        fn=step_volatility,
        sequences=[actions_pt, rewards_pt, is_volatile_pt],
        outputs_info=[Q0],
        non_sequences=[alpha_stab, alpha_vol],
        return_updates=False,
    )
    Q_before = pt.concatenate([Q0[None, :, :], Q_seq[:-1]], axis=0)

if __name__ == "__main__":
    print("Chapter 29: Reinforcement Learning & Computational Psychiatry — 11 verified Python listings available.")
    print("Available functions:", ['listing_29_01', 'listing_29_02', 'listing_29_03', 'listing_29_04', 'listing_29_05', 'listing_29_06', 'listing_29_07', 'listing_29_08', 'listing_29_09', 'listing_29_10', 'listing_29_11'])
