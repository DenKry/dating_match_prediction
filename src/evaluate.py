"""Step 4 - what the data shows and how the models compare (run after train.py).

1. EDA: how looks drive saying "yes"
2. Model comparison with 95% confidence intervals (event bootstrap)
3. Learning curves: does more data help?
4. Which features matter (permutation importance)

Run:  python src/evaluate.py        (~5 min)
Output: results/model_comparison.csv, results/summary.json, figures/*.png
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import models
from data import FIGURES, RESULTS, TARGETS, load_pairs

MODELS = ["Prior", "LogReg-Attract", "LogReg", "kNN", "DecisionTree", "RandomForest",
          "LightGBM", "LightGBM-Directional", "MLP", "MultiTask-NN"]
BLUE, ORANGE, GREY = "#1f6feb", "#e8710a", "#9aa0a6"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close()


def folds(name):
    return pd.read_csv(RESULTS / f"folds_{name}.csv")


def best_params(name):
    """Hyperparameters of the outer fold with the best inner-CV score."""
    f = folds(name)
    return json.loads(f.params[f.inner_cv_auc.idxmax()])


# ============================================================================= 1. EDA
def eda(df):
    out = {"n_dates": len(df), "n_events": df.event_id.nunique(),
           "n_men": df.male_user_id.nunique(), "n_women": df.female_user_id.nunique(),
           "rates": df[TARGETS].mean().round(4).to_dict()}

    # saying yes vs the PARTNER's attractiveness
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, who, partner, y, color in [(axes[0], "men", "w_attract", "y_m_likes", BLUE),
                                       (axes[1], "women", "m_attract", "y_w_likes", ORANGE)]:
        rate = df.groupby(pd.qcut(df[partner], 5), observed=True)[y].mean()
        ax.bar(range(5), rate, color=color)
        for i, v in enumerate(rate):
            ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)
        ax.set_xticks(range(5), [f"Q{i + 1}" for i in range(5)])
        ax.set(ylim=(0, 1), xlabel="partner attractiveness quintile", title=f"{who.title()}: share of 'yes'")
        out[f"like_rate_by_partner_attr_{who}"] = rate.round(3).tolist()
    save("eda_like_vs_partner_attractiveness")

    # saying yes vs one's OWN attractiveness (attractive people are pickier)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, who, own, y, color in [(axes[0], "men", "m_attract", "y_m_likes", BLUE),
                                   (axes[1], "women", "w_attract", "y_w_likes", ORANGE)]:
        rate = df.groupby(pd.qcut(df[own], 5), observed=True)[y].mean()
        ax.plot(range(5), rate.values, "o-", color=color)
        ax.set_xticks(range(5), [f"Q{i + 1}" for i in range(5)])
        ax.set(ylim=(0, 1), xlabel="own attractiveness quintile", title=f"{who.title()}: share of partners liked")
        out[f"selectivity_by_own_attr_{who}"] = rate.round(3).tolist()
    save("eda_selectivity_vs_own_attractiveness")

    # mutual-match rate for every (his tercile, her tercile) combination
    labels = ["low", "mid", "high"]
    grid = df.pivot_table(index=pd.qcut(df.m_attract, 3, labels=labels), columns=pd.qcut(df.w_attract, 3, labels=labels),
                          values="y_mutual", aggfunc="mean", observed=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(grid.values, cmap="Blues", vmin=0, vmax=0.3)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{grid.values[i, j]:.0%}", ha="center", va="center")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set(xlabel="woman attractiveness", ylabel="man attractiveness", title="Mutual-match rate")
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.046)
    save("eda_mutual_rate_attractiveness_grid")
    out["mutual_grid"] = grid.round(3).to_dict()
    return out


# ============================================================================= 2. model comparison
def bootstrap_auc(preds, events, draws):
    """Resample whole events (dates of one event are not independent) and recompute the score.
    As in the fold scores, AUC is computed inside every outer test fold and then averaged."""
    event_ids = np.unique(events)
    test_folds = [(np.searchsorted(event_ids, events[g.row]), g.y.values, g.p.values)
                  for _, g in preds.groupby(["repeat", "fold"])]
    aucs, aps = [], []
    for times_drawn in draws:                    # times_drawn[e] = how often event e is in this resample
        a, b = [], []
        for ev, y, p in test_folds:
            yy, pp = np.repeat(y, times_drawn[ev]), np.repeat(p, times_drawn[ev])
            if 0 < yy.sum() < len(yy):
                a.append(roc_auc_score(yy, pp))
                b.append(average_precision_score(yy, pp))
        aucs.append(np.mean(a))
        aps.append(np.mean(b))
    return np.array(aucs), np.array(aps)


def compare(df):
    n_events = df.event_id.nunique()
    draws = np.random.default_rng(1).multinomial(n_events, np.ones(n_events) / n_events, size=1000)
    rows, boot = [], {}
    for name in MODELS:
        f = folds(name)
        auc, ap = bootstrap_auc(pd.read_csv(RESULTS / f"oof_{name}.csv"), df.event_id.values, draws)
        boot[name] = auc
        rows.append({"model": name,
                     **f[["roc_auc", "avg_precision", "brier", "log_loss", "prec_top10", "lift_top10"]].mean(),
                     "auc_lo": np.percentile(auc, 2.5), "auc_hi": np.percentile(auc, 97.5),
                     "ap_lo": np.percentile(ap, 2.5), "ap_hi": np.percentile(ap, 97.5),
                     "fold_auc_mean": f.roc_auc.mean(), "fold_auc_std": f.roc_auc.std(),
                     "train_auc": f.train_auc.mean(), "inner_cv_auc": f.inner_cv_auc.mean(),
                     "fit_seconds_per_fold": f.seconds.mean()})
    res = pd.DataFrame(rows)
    # paired comparison: in how many of the SAME resamples is the model better than the baseline
    res["p_better_than_logreg"] = [np.mean(boot[m] > boot["LogReg"]) for m in res.model]
    res["p_better_than_attract"] = [np.mean(boot[m] > boot["LogReg-Attract"]) for m in res.model]
    res.to_csv(RESULTS / "model_comparison.csv", index=False)
    pd.concat(folds(m) for m in MODELS).to_csv(RESULTS / "all_folds.csv", index=False)

    # figure: test AUC with CI, and train AUC (the gap = overfitting)
    r = res.set_index("model")
    y = np.arange(len(r))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].errorbar(r.roc_auc, y, xerr=[r.roc_auc - r.auc_lo, r.auc_hi - r.roc_auc], fmt="o", color=BLUE,
                   ecolor=GREY, capsize=3, label="test (nested CV)")
    ax[0].scatter(r.train_auc, y, marker="x", color=ORANGE, label="train")
    ax[0].axvline(0.5, color="k", lw=0.8, ls="--")
    ax[0].set_yticks(y, r.index)
    ax[0].set(xlabel="ROC-AUC (95% event-bootstrap CI)", title="Mutual match: ROC-AUC")
    ax[0].legend(loc="lower right", fontsize=8)
    ax[1].errorbar(r.avg_precision, y, xerr=[r.avg_precision - r.ap_lo, r.ap_hi - r.avg_precision], fmt="o",
                   color=BLUE, ecolor=GREY, capsize=3)
    ax[1].axvline(df.y_mutual.mean(), color="k", lw=0.8, ls="--", label="base rate")
    ax[1].set_yticks(y, [])
    ax[1].set(xlabel="Average precision (PR-AUC)", title="Mutual match: PR-AUC")
    ax[1].legend(fontsize=8)
    save("model_comparison")

    # how predictable is each side on its own ("does he like her?" / "does she like him?")
    directional = {}
    for name in ["LightGBM-Directional", "MultiTask-NN"]:
        o = pd.read_csv(RESULTS / f"oof_{name}.csv").join(df[["y_m_likes", "y_w_likes"]], on="row")
        directional[name] = {
            "auc_man_likes": np.mean([roc_auc_score(g.y_m_likes, g.p_m_likes) for _, g in o.groupby("repeat")]),
            "auc_woman_likes": np.mean([roc_auc_score(g.y_w_likes, g.p_w_likes) for _, g in o.groupby("repeat")])}
    return res, directional


# ============================================================================= 3. learning curves
def learning_curves(df, features):
    """Test AUC when training on 20%..100% of the training events (dotted line = train AUC)."""
    X, Y, events = df[features], df[TARGETS], df.event_id.values
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, Y.y_mutual, events))
    rng = np.random.default_rng(0)
    rows = []
    for name, build in [("LogReg", models.logreg), ("RandomForest", models.random_forest),
                        ("LightGBM", models.lightgbm), ("MLP", models.mlp), ("MultiTask-NN", models.multitask_nn)]:
        for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
            for k, (tr, te) in enumerate(cv):
                train_events = np.unique(events[tr])
                keep = rng.choice(train_events, max(2, round(frac * len(train_events))), replace=False)
                tr = tr[np.isin(events[tr], keep)]
                model = build(best_params(name), k).fit(X.iloc[tr], Y.iloc[tr])
                rows.append({"model": name, "frac": frac, "n_train": len(tr), "fold": k,
                             "train_auc": roc_auc_score(Y.y_mutual.iloc[tr], model.predict_proba(X.iloc[tr])),
                             "test_auc": roc_auc_score(Y.y_mutual.iloc[te], model.predict_proba(X.iloc[te]))})
    lc = pd.DataFrame(rows)
    lc.to_csv(RESULTS / "learning_curves.csv", index=False)
    lc = lc.groupby(["model", "frac"]).agg(n=("n_train", "mean"), train=("train_auc", "mean"),
                                           test=("test_auc", "mean"), se=("test_auc", "sem")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, d in lc.groupby("model"):
        line = ax.errorbar(d.n, d.test, yerr=d.se, fmt="o-", capsize=2, label=f"{name} test")
        ax.plot(d.n, d.train, ":", color=line[0].get_color(), alpha=0.6)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set(xlabel="training dates", ylabel="ROC-AUC (dotted = train)", title="Learning curves")
    ax.legend(fontsize=8)
    save("learning_curves")
    return lc.round(3).to_dict(orient="records")


# ============================================================================= 4. feature importance
def importance(df, features):
    """How much the test AUC drops when one feature is shuffled."""
    X, y, events = df[features], df.y_mutual, df.event_id.values
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=7).split(X, y, events))
    rows = []
    for name, build in [("LightGBM", models.lightgbm), ("LogReg", models.logreg)]:
        for k, (tr, te) in enumerate(cv):
            model = build(best_params(name), k).fit(X.iloc[tr], df[TARGETS].iloc[tr])
            r = permutation_importance(model.est, X.iloc[te], y.iloc[te], scoring="roc_auc",
                                       n_repeats=10, random_state=k, n_jobs=8)
            rows.append(pd.DataFrame({"model": name, "feature": features, "fold": k, "drop": r.importances_mean}))
    imp = pd.concat(rows).groupby(["model", "feature"]).drop.mean().reset_index()
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    top = {}
    for ax, name in zip(axes, ["LightGBM", "LogReg"]):
        d = imp[imp.model == name].nlargest(12, "drop")[::-1]
        ax.barh(d.feature, d["drop"], color=[BLUE if v > 0 else GREY for v in d["drop"]])
        ax.set(xlabel="drop in test ROC-AUC when shuffled", title=f"{name}: permutation importance")
        top[name] = d[::-1].set_index("feature")["drop"].round(4).to_dict()
    save("feature_importance")
    return top


def main():
    df, features = load_pairs()
    FIGURES.mkdir(exist_ok=True)
    summary = {"eda": eda(df)}
    res, summary["directional_auc"] = compare(df)
    print(res[["model", "roc_auc", "auc_lo", "auc_hi", "avg_precision", "lift_top10", "train_auc"]].round(3)
          .to_string(index=False))
    summary["learning_curves"] = learning_curves(df, features)
    summary["importance"] = importance(df, features)
    summary["best_params"] = {m: best_params(m) for m in MODELS if m != "Prior"}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
