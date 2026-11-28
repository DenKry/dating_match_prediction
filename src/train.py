"""Step 3 - train and test every model with nested cross-validation.

Outer loop: 5 folds x 2 repeats, split BY EVENT -> every test date comes from an event the model never saw.
Inner loop: Optuna picks the hyperparameters with a 3-fold CV (also by event) on the outer-train part only.
Then the model is refit on the whole outer-train part with the best hyperparameters and scored on the test part.

Run:  python src/train.py            (~25 min on 10 cores; comment out models at the bottom to run fewer)
Output: results/folds_<model>.csv   scores of every outer fold (+ chosen hyperparameters)
        results/oof_<model>.csv     test predictions for every date
"""
import json
import time

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import models
from data import RESULTS, TARGETS, load_pairs

optuna.logging.set_verbosity(optuna.logging.WARNING)
REPEATS, JOBS = 2, 10


# ----------------------------------------------------------------------------- metrics
def precision_top(y, p, frac=0.10):
    """Share of real matches among the top 10% pairs ranked by the model ('if we recommend only 10%')."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, round(frac * len(y)))
    cutoff = np.sort(p)[::-1][k - 1]
    above, tied = p > cutoff, p == cutoff
    # pairs tied at the cut-off are picked at random -> count their expected share of matches
    return float((y[above].sum() + (k - above.sum()) * y[tied].mean()) / k)


def scores(y, p):
    y, p = np.asarray(y), np.clip(p, 1e-6, 1 - 1e-6)
    return {"roc_auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
            "prec_top10": precision_top(y, p), "lift_top10": precision_top(y, p) / y.mean()}


# ----------------------------------------------------------------------------- inner loop: tuning
def tune(build, space, n_trials, X, Y, events, seed):
    """Optuna search on the training part only. Returns (best params, best inner-CV AUC)."""
    if n_trials == 0:
        return {}, np.nan
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, Y.y_mutual, events))

    def objective(trial):
        params = space(trial)
        aucs, epochs = [], []
        for tr, va in inner:
            model = build(params, seed)
            if isinstance(model, models.NeuralNet):   # early stopping on the validation fold
                model.fit(X.iloc[tr], Y.iloc[tr], X.iloc[va], Y.iloc[va])
                epochs.append(model.best_epoch)
            else:
                model.fit(X.iloc[tr], Y.iloc[tr])
            aucs.append(roc_auc_score(Y.y_mutual.iloc[va], model.predict_proba(X.iloc[va])))
        if epochs:                                    # the final refit trains for the median best epoch
            params["epochs"] = int(np.median(epochs))
        trial.set_user_attr("params", params)
        return np.mean(aucs)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_trial.user_attrs["params"], study.best_value


# ----------------------------------------------------------------------------- outer loop
def run_fold(name, build, space, n_trials, df, features, repeat, fold, tr, te):
    start = time.time()
    seed = 1000 * repeat + fold
    X, Y, events = df[features], df[TARGETS], df.event_id.values

    params, inner_auc = tune(build, space, n_trials, X.iloc[tr], Y.iloc[tr], events[tr], seed)
    model = build(params, seed).fit(X.iloc[tr], Y.iloc[tr])
    p_test = model.predict_proba(X.iloc[te])

    preds = pd.DataFrame({"model": name, "repeat": repeat, "fold": fold, "row": te,
                          "y": Y.y_mutual.values[te], "p": p_test})
    if hasattr(model, "predict_directional"):
        preds["p_m_likes"], preds["p_w_likes"] = model.predict_directional(X.iloc[te])
    row = {"model": name, "repeat": repeat, "fold": fold, **scores(Y.y_mutual.values[te], p_test),
           "train_auc": roc_auc_score(Y.y_mutual.iloc[tr], model.predict_proba(X.iloc[tr])),
           "inner_cv_auc": inner_auc, "seconds": time.time() - start, "params": json.dumps(params)}
    return preds, row


def nested_cv(name, build, space=None, n_trials=0):
    """Run all 10 outer folds of one model (in parallel) and save its results."""
    df, features = load_pairs()
    folds = []
    for repeat in range(REPEATS):
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=repeat)
        for fold, (tr, te) in enumerate(outer.split(df, df.y_mutual, df.event_id)):
            folds.append((repeat, fold, tr, te))

    out = Parallel(n_jobs=JOBS)(delayed(run_fold)(name, build, space, n_trials, df, features, *f) for f in folds)
    preds = pd.concat([p for p, _ in out])
    rows = pd.DataFrame([r for _, r in out])
    RESULTS.mkdir(exist_ok=True)
    preds.to_csv(RESULTS / f"oof_{name}.csv", index=False)
    rows.to_csv(RESULTS / f"folds_{name}.csv", index=False)
    print(f"{name:22s} test AUC {rows.roc_auc.mean():.3f} ± {rows.roc_auc.std():.3f}   "
          f"train AUC {rows.train_auc.mean():.3f}   inner-CV AUC {rows.inner_cv_auc.mean():.3f}", flush=True)


if __name__ == "__main__":
    #         name                    model                          search space                         trials
    nested_cv("Prior",                models.prior)
    nested_cv("LogReg-Attract",       models.logreg_attract,         models.logreg_attract_space,         15)
    nested_cv("LogReg",               models.logreg,                 models.logreg_space,                 40)
    nested_cv("kNN",                  models.knn,                    models.knn_space,                    40)
    nested_cv("DecisionTree",         models.decision_tree,          models.decision_tree_space,          50)
    nested_cv("RandomForest",         models.random_forest,          models.random_forest_space,          30)
    nested_cv("LightGBM",             models.lightgbm,               models.lightgbm_space,               60)
    nested_cv("LightGBM-Directional", models.lightgbm_directional,   models.lightgbm_directional_space,   40)
    nested_cv("MLP",                  models.mlp,                    models.mlp_space,                    30)
    nested_cv("MultiTask-NN",         models.multitask_nn,           models.multitask_nn_space,           30)
