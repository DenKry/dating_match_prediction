"""Step 5 - YESCA, the two-stage recommender, and how well each stage works.

Stage 1, cold start: a new user, only photo ratings and the questionnaire are known.
    "Who will YOU like?" -> rank one person's candidates (men and women separately).
Stage 2, warm start: after k likes / dislikes per person we know how picky everyone is
    and who is popular.  P(match) = P(he likes her) * P(she likes him).

Evaluation: 5 folds x 2 repeats split by event, so test events are never seen.
The warm start is simulated inside each event: dates are revealed in random order until every
person has k revealed decisions; the models are scored on the dates not revealed yet.
Hyperparameters are fixed (close to the nested-CV medians), not tuned.

Run:  python src/recommender.py          (~2 min)
Output: results/product_stage1_*.csv, results/product_stage2_*.csv
"""
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from data import RESULTS, load_pairs
from models import scaled
from train import precision_top

warnings.filterwarnings("ignore")

# direction -> (target, who decides, who is judged)
DIRS = {"m": ("y_m_likes", "male_user_id", "female_user_id"),
        "w": ("y_w_likes", "female_user_id", "male_user_id")}
ATTR = ["m_attract", "w_attract", "attract_diff", "m_attract_std", "w_attract_std", "m_n_ratings", "w_n_ratings"]
LGB = dict(n_estimators=200, learning_rate=0.025, num_leaves=7, max_depth=4, min_child_samples=30,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=5.0, verbose=-1, n_jobs=4)
SHRINK = 4.0   # a person with few decisions is pulled towards the average, as if they had 4 average dates

STAGE1 = ["LogReg-Attract (7)", "LogReg-All (84)", "LightGBM (84)", "LightGBM-Ranker (84)"]
STAGE2 = ["Behaviour-LogReg", "Stack-LogReg", "YESCA (LR-7 + behaviour)", "LightGBM+behaviour"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def logreg(C):
    return scaled(LogisticRegression(C=C, max_iter=3000))


# ----------------------------------------------------------------------------- stage 1: cold start
def fit_stage1(name, train, target, chooser, features):
    """Train one stage-1 model; returns a function: rows -> score."""
    if name == "LightGBM-Ranker (84)":            # learning-to-rank: one query = one chooser at one event
        train = train.sort_values(["event_id", chooser])
        query_sizes = train.groupby(["event_id", chooser], sort=False).size().values
        params = {k: v for k, v in LGB.items() if not k.startswith("subsample")}
        ranker = LGBMRanker(objective="lambdarank", **params)
        ranker.fit(train[features], train[target], group=query_sizes)
        return lambda rows: ranker.predict(rows[features])

    if name == "LogReg-Attract (7)":
        cols, model = ATTR, logreg(0.05)
    elif name == "LogReg-All (84)":
        cols, model = features, logreg(0.02)
    else:
        cols, model = features, LGBMClassifier(**LGB)
    model.fit(train[cols], train[target])
    return lambda rows: model.predict_proba(rows[cols])[:, 1]


def within_person(D, target, chooser, score):
    """Ranking quality for one person at a time: mean AUC and precision of their top-3."""
    aucs, top3 = [], []
    for _, g in D.assign(score=score).groupby(["event_id", chooser]):
        if g[target].nunique() == 2:
            aucs.append(roc_auc_score(g[target], g.score))
        if len(g) >= 5:
            top3.append(g.nlargest(3, "score")[target].mean())
    return np.mean(aucs), np.mean(top3)


# ----------------------------------------------------------------------------- stage 2: warm start
def reveal(D, k, rng):
    """Reveal dates in random order (like rounds of the evening) until each person has k decisions."""
    revealed = np.zeros(len(D), bool)
    if k == 0:
        return revealed
    event, men, women = D.event_id.values, D.male_user_id.values, D.female_user_id.values
    count = {}                                     # (event, person) -> decisions revealed so far
    for i in rng.permutation(len(D)):
        man, woman = (event[i], men[i]), (event[i], women[i])
        if count.get(man, 0) < k and count.get(woman, 0) < k:
            revealed[i] = True
            count[man] = count.get(man, 0) + 1
            count[woman] = count.get(woman, 0) + 1
    return revealed


def behaviour(D, revealed, priors):
    """From the revealed dates only: how often each person says yes (pick) and is liked (pop).
    Rates are shrunk towards the average, so 1 'yes' out of 1 date does not mean 100%."""
    seen = D[revealed]
    out = pd.DataFrame(index=D.index)
    for d, (target, chooser, judged) in DIRS.items():
        for role, person in (("pick", chooser), ("pop", judged)):
            stats = seen.groupby(["event_id", person])[target].agg(["sum", "count"])
            key = pd.MultiIndex.from_arrays([D.event_id, D[person]])
            yes = stats["sum"].reindex(key).fillna(0).values
            n = stats["count"].reindex(key).fillna(0).values
            out[f"{d}_{role}"] = (yes + SHRINK * priors[target]) / (n + SHRINK)
            out[f"{d}_{role}_n"] = n
    return out


def cold_scores_oof(D, features):
    """Stage-1 scores for the TRAINING rows, out-of-fold (a model never scores rows it was trained on).
    m, w = LightGBM on 84 features; m7, w7 = LogReg on the 7 photo-rating features."""
    out = pd.DataFrame(index=D.index, columns=["m", "w", "m7", "w7"], dtype=float)
    for tr, te in GroupKFold(5).split(D, groups=D.event_id):
        for d, (target, _, _) in DIRS.items():
            m = LGBMClassifier(**LGB).fit(D.iloc[tr][features], D.iloc[tr][target])
            out.loc[te, d] = m.predict_proba(D.iloc[te][features])[:, 1]
            m = logreg(0.05).fit(D.iloc[tr][ATTR], D.iloc[tr][target])
            out.loc[te, d + "7"] = m.predict_proba(D.iloc[te][ATTR])[:, 1]
    return out


def warm_inputs(kind, D, B, cold, d, features):
    """Inputs of a stage-2 model for direction d (B = behaviour, cold = stage-1 scores)."""
    if kind == "LightGBM+behaviour":
        return pd.concat([D[features], B[[f"{d}_pick", f"{d}_pop", f"{d}_pick_n", f"{d}_pop_n"]]], axis=1)
    first = {"Behaviour-LogReg": [], "Stack-LogReg": [cold[d]], "YESCA (LR-7 + behaviour)": [cold[d + "7"]]}
    return pd.DataFrame(logit(np.column_stack(first[kind] + [B[f"{d}_pick"], B[f"{d}_pop"]])))


def fit_warm(kind, d, Tr, train_reveals, train_B, cold_tr, features):
    """Train on the hidden dates of several simulated evenings of the training events."""
    target = DIRS[d][0]
    X = pd.concat([warm_inputs(kind, Tr, B, cold_tr, d, features)[~r] for r, B in zip(train_reveals, train_B)])
    y = np.concatenate([Tr[target].values[~r] for r in train_reveals])
    model = LGBMClassifier(**LGB) if kind == "LightGBM+behaviour" else LogisticRegression(C=1.0)
    return model.fit(X, y)


# ----------------------------------------------------------------------------- evaluation
def evaluate_fold(df, features, tr, te, repeat, fold, ks, train_seeds=3, test_seeds=5):
    Tr, Te = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    tag = {"repeat": repeat, "fold": fold}
    rows1, rows2 = [], []

    # stage 1: rank each person's candidates
    cold = {}
    for name in STAGE1:
        s = {}
        for d, (target, chooser, _) in DIRS.items():
            s[d] = fit_stage1(name, Tr, target, chooser, features)(Te)
            auc, top3 = within_person(Te, target, chooser, s[d])
            rows1.append({**tag, "model": name, "direction": d, "within_auc": auc, "prec_at3": top3,
                          "global_auc": roc_auc_score(Te[target], s[d])})
        if name != "LightGBM-Ranker (84)":         # ranker scores are not probabilities
            rows1.append({**tag, "model": name, "direction": "mutual",
                          "global_auc": roc_auc_score(Te.y_mutual, s["m"] * s["w"])})
        cold[name] = s
    for d, (target, chooser, _) in DIRS.items():  # reference: random order
        g = Te.groupby(["event_id", chooser])[target]
        rows1.append({**tag, "model": "Random", "direction": d, "within_auc": 0.5,
                      "prec_at3": g.mean()[g.size() >= 5].mean()})
    cold_te = pd.DataFrame({"m": cold["LightGBM (84)"]["m"], "w": cold["LightGBM (84)"]["w"],
                            "m7": cold["LogReg-Attract (7)"]["m"], "w7": cold["LogReg-Attract (7)"]["w"]})

    # stage 2: k decisions per person already seen
    cold_tr = cold_scores_oof(Tr, features)
    priors = {target: Tr[target].mean() for target, _, _ in DIRS.values()}
    for k in ks:
        rng = np.random.default_rng(1000 * repeat + 10 * fold + k)
        train_reveals = [reveal(Tr, k, rng) for _ in range(train_seeds)]
        test_reveals = [reveal(Te, k, rng) for _ in range(test_seeds)]
        train_B = [behaviour(Tr, r, priors) for r in train_reveals]
        models = {(kind, d): fit_warm(kind, d, Tr, train_reveals, train_B, cold_tr, features)
                  for kind in STAGE2 for d in DIRS}

        for revealed in test_reveals:
            B, hidden = behaviour(Te, revealed, priors), ~revealed
            y = Te.y_mutual.values[hidden]
            if y.sum() == 0:
                continue
            preds = {"Profile-only (cold model)": (cold_te.m * cold_te.w).values[hidden]}
            for kind in STAGE2:
                preds[kind] = np.prod([models[kind, d].predict_proba(
                    warm_inputs(kind, Te, B, cold_te, d, features)[hidden])[:, 1] for d in DIRS], axis=0)
            for kind, p in preds.items():
                rows2.append({**tag, "k": k, "model": kind, "n_test": int(hidden.sum()),
                              "mutual_auc": roc_auc_score(y, p) if np.ptp(p) > 0 else 0.5,
                              "prec_top10": precision_top(y, p), "base_rate": y.mean()})
    return rows1, rows2


def main(repeats=2, ks=(0, 1, 2, 3, 4, 5)):
    df, features = load_pairs()
    rows1, rows2 = [], []
    for repeat in range(repeats):
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
        for fold, (tr, te) in enumerate(outer.split(df, df.y_mutual, df.event_id)):
            r1, r2 = evaluate_fold(df, features, tr, te, repeat, fold, ks)
            rows1 += r1
            rows2 += r2
            print(f"repeat {repeat} fold {fold} done", flush=True)

    r1, r2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    r1.to_csv(RESULTS / "product_stage1_folds.csv", index=False)
    r2.to_csv(RESULTS / "product_stage2_folds.csv", index=False)
    s1 = r1.groupby(["direction", "model"])[["within_auc", "prec_at3", "global_auc"]].agg(["mean", "std"])
    per_fold = r2.groupby(["k", "model", "repeat", "fold"])[["mutual_auc", "prec_top10", "base_rate"]].mean()
    s2 = per_fold.groupby(["k", "model"]).agg(["mean", "std"])
    s1.to_csv(RESULTS / "product_stage1_summary.csv")
    s2.to_csv(RESULTS / "product_stage2_summary.csv")

    pd.set_option("display.width", 200)
    print("\n=== STAGE 1, cold start: ranking one person's candidates (mean, sd over folds)")
    print(s1.round(3))
    print("\n=== STAGE 2, warm start: mutual match on the dates not revealed yet, by k decisions per person")
    print(s2.round(3))


if __name__ == "__main__":
    main()
