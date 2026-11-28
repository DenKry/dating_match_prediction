"""Extra - is there any signal in the features at all?  Correlation + mutual information.

Mutual information (MI) is always > 0, even for pure noise. So every MI value is compared
with the MI of the same feature against a SHUFFLED target (permutation test, 1000 shuffles).
p-values are corrected for testing many features at once (Benjamini-Hochberg FDR).

Reference rows "ref_*": how picky / popular each person was on their OTHER dates. They are not
known before the date, but show how much of the signal sits in the person, not in the profile.

Run:  python src/signal_check.py
Output: results/dependency_correlation.csv, results/dependency_mi.csv, figures/dep_*.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import false_discovery_control, spearmanr

from data import FIGURES, RESULTS, TARGETS, load_pairs

N_SHUFFLES = 1000


def add_reference(df):
    """Leave-one-out rates: the person's yes-rate and liked-rate on all their OTHER dates."""
    df = df.copy()
    for person, target, name in [("male_user_id", "y_m_likes", "m_yes_rate"), ("female_user_id", "y_w_likes", "f_yes_rate"),
                                 ("male_user_id", "y_w_likes", "m_liked_rate"), ("female_user_id", "y_m_likes", "f_liked_rate")]:
        total, n = df.groupby(person)[target].transform("sum"), df.groupby(person)[target].transform("count")
        df[f"ref_{name}_loo"] = ((total - df[target]) / (n - 1)).where(n > 1)
    return df


def to_bins(x, n_bins=6):
    """Continuous feature -> 6 equal-size bins (features with few values are kept as they are)."""
    if x.nunique() <= n_bins:
        return pd.factorize(x)[0]
    return pd.qcut(x.rank(method="first"), n_bins, labels=False).to_numpy()


def mutual_info(a, b):
    """MI (in nats) between two arrays of integer codes."""
    joint = pd.crosstab(a, b).to_numpy() / len(a)
    expected = joint.sum(1, keepdims=True) @ joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / expected[nz])).sum())


def main():
    df, features = load_pairs()
    df = add_reference(df)
    refs = [c for c in df.columns if c.startswith("ref_")]
    rng = np.random.default_rng(0)

    # 1. correlation matrix of all features and targets
    corr = df[features + TARGETS].corr(method="spearman", min_periods=100)
    fig, ax = plt.subplots(figsize=(22, 20))
    sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, square=True, xticklabels=True, yticklabels=True,
                cbar_kws={"shrink": 0.5, "label": "Spearman rho"}, ax=ax)
    ax.tick_params(labelsize=7)
    ax.set_title("Spearman correlation: all pre-date features + targets")
    plt.tight_layout()
    plt.savefig(FIGURES / "dep_corr_matrix.png", dpi=130)
    plt.close()

    # 2. correlation and MI of every feature with every target
    rows = []
    for target in TARGETS:
        for f in features + refs:
            d = df[[f, target]].dropna()
            if d[f].nunique() < 2:
                continue
            rho, p = spearmanr(d[f], d[target])
            x, y = to_bins(d[f]), d[target].to_numpy()
            mi = mutual_info(x, y)
            null = np.array([mutual_info(x, rng.permutation(y)) for _ in range(N_SHUFFLES)])
            rows.append({"feature": f, "target": target, "rho": rho, "p": p, "n": len(d),
                         "mi": mi, "null_mean": null.mean(), "null_p95": np.quantile(null, 0.95),
                         "mi_excess": mi - null.mean(), "p_perm": (1 + (null >= mi).sum()) / (N_SHUFFLES + 1)})
    res = pd.DataFrame(rows)
    res["q_rho"] = res.groupby("target").p.transform(false_discovery_control)
    res["q_mi"] = res.groupby("target").p_perm.transform(false_discovery_control)
    res[["feature", "target", "rho", "p", "n", "q_rho"]].rename(columns={"q_rho": "q_fdr"}) \
        .to_csv(RESULTS / "dependency_correlation.csv", index=False)
    res.drop(columns=["rho", "p", "q_rho"]).rename(columns={"q_mi": "q_fdr"}) \
        .to_csv(RESULTS / "dependency_mi.csv", index=False)

    # 3. figures: top-20 features per target (blue = significant after FDR, orange = reference)
    for value, q, fname, xlabel in [("rho", "q_rho", "dep_target_corr", "Spearman rho"),
                                    ("mi", "q_mi", "dep_mutual_information", "binned MI (nats)")]:
        fig, axes = plt.subplots(1, 3, figsize=(17, 7))
        for ax, target in zip(axes, TARGETS):
            d = res[res.target == target]
            if value == "rho":                       # rank by |correlation|, without the reference rows
                d = d[~d.feature.str.startswith("ref_")]
                strength = d.rho.abs()
            else:                                    # rank by MI above the shuffled null
                strength = d.mi_excess
            d = d.loc[strength.nlargest(20).index][::-1]
            colors = ["#dd6b20" if f.startswith("ref_") else "#2b6cb0" if qq < 0.05 else "#a0aec0"
                      for f, qq in zip(d.feature, d[q])]
            ax.barh(d.feature, d[value], color=colors)
            if value == "mi":
                ax.scatter(d.null_p95, d.feature, marker="|", s=200, color="k", label="95% of shuffled")
                ax.legend(loc="lower right", fontsize=8)
            ax.set(title=f"{target} (base rate {df[target].mean():.2f})", xlabel=xlabel)
            ax.tick_params(axis="y", labelsize=8)
        fig.suptitle("Top-20 features (blue = significant after FDR, grey = not, orange = person reference)")
        plt.tight_layout()
        plt.savefig(FIGURES / f"{fname}.png", dpi=130)
        plt.close()

    for target in TARGETS:
        d = res[(res.target == target) & ~res.feature.str.startswith("ref_")]
        print(f"{target}: {(d.q_rho < 0.05).sum()}/{len(d)} features correlated, "
              f"{(d.q_mi < 0.05).sum()}/{len(d)} with MI above the shuffled null (FDR 5%), "
              f"max |rho| = {d.rho.abs().max():.3f}")


if __name__ == "__main__":
    main()
