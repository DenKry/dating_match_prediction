"""Step 2 - the models, from a constant guess to a two-tower neural network.

For every model there are two functions next to each other:
    <model>(params, seed)   builds the model with the given hyperparameters
    <model>_space(trial)    the Optuna search space of those hyperparameters
Every model has the same interface:
    model.fit(X, Y)              # Y = DataFrame with the 3 targets
    model.predict_proba(X)       # -> P(mutual match) for every row
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data import TARGETS, feature_groups

torch.set_num_threads(1)
bce_logits = nn.functional.binary_cross_entropy_with_logits


def preprocessing():
    """Non-tree models cannot handle NaN: fill with the median, add a 'was missing' flag, standardise."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


def scaled(model):
    return make_pipeline(preprocessing(), model)


class Mutual:
    """Any sklearn classifier trained directly on 'mutual match'."""

    def __init__(self, est, cols=None):
        self.est, self.cols = est, cols

    def fit(self, X, Y):
        self.est.fit(X[self.cols] if self.cols else X, Y.y_mutual)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X[self.cols] if self.cols else X)[:, 1]


# ============================================================================= 0. Prior
class Prior:
    """Always predicts the base rate (reference: AUC = 0.5)."""

    def fit(self, X, Y):
        self.rate = Y.y_mutual.mean()
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate)


def prior(params, seed):
    return Prior()


# ============================================================================= 1. Logistic regression, looks only
def logreg_attract(params, seed):
    return Mutual(scaled(LogisticRegression(C=params["C"], max_iter=2000)), cols=["m_attract", "w_attract"])


def logreg_attract_space(t):
    return {"C": t.suggest_float("C", 1e-3, 10, log=True)}


# ============================================================================= 2. Logistic regression, all features
def logreg(params, seed):
    return Mutual(scaled(LogisticRegression(solver="saga", max_iter=5000, **params)))


def logreg_space(t):
    return {"C": t.suggest_float("C", 1e-3, 10, log=True),
            "l1_ratio": t.suggest_float("l1_ratio", 0.0, 1.0),           # 0 = ridge, 1 = lasso
            "class_weight": t.suggest_categorical("class_weight", [None, "balanced"])}


# ============================================================================= 3. k nearest neighbours
def knn(params, seed):
    return Mutual(scaled(KNeighborsClassifier(**params)))


def knn_space(t):
    return {"n_neighbors": t.suggest_int("n_neighbors", 5, 300, log=True),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "p": t.suggest_categorical("p", [1, 2])}                     # Manhattan or Euclidean


# ============================================================================= 4. Decision tree
def decision_tree(params, seed):
    return Mutual(DecisionTreeClassifier(random_state=seed, **params))


def decision_tree_space(t):
    return {"max_depth": t.suggest_int("max_depth", 2, 12),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 200, log=True),
            "criterion": t.suggest_categorical("criterion", ["gini", "entropy"]),
            "class_weight": t.suggest_categorical("class_weight", [None, "balanced"])}


# ============================================================================= 5. Random forest
def random_forest(params, seed):
    return Mutual(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1, **params))


def random_forest_space(t):
    return {"max_depth": t.suggest_categorical("max_depth", [3, 5, 8, 12, None]),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 50, log=True),
            "max_features": t.suggest_categorical("max_features", ["sqrt", 0.3, 0.6]),
            "class_weight": t.suggest_categorical("class_weight", [None, "balanced_subsample"])}


# ============================================================================= 6. LightGBM (gradient boosting)
def lgbm(params, seed):
    return LGBMClassifier(**{"random_state": seed, "verbose": -1, "n_jobs": 1, "subsample_freq": 1, **params})


def lightgbm(params, seed):
    return Mutual(lgbm(params, seed))


def lightgbm_space(t):
    return {"n_estimators": t.suggest_int("n_estimators", 50, 800, log=True),
            "learning_rate": t.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "num_leaves": t.suggest_int("num_leaves", 3, 31, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 8),
            "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
            "subsample": t.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)}


# ============================================================================= 7. LightGBM, one model per direction
class Directional:
    """'Does he like her?' and 'does she like him?' as two models.  P(match) = P(he) * P(she)."""

    def __init__(self, he, she):
        self.he, self.she = he, she

    def fit(self, X, Y):
        self.he.fit(X, Y.y_m_likes)
        self.she.fit(X, Y.y_w_likes)
        return self

    def predict_directional(self, X):
        return self.he.predict_proba(X)[:, 1], self.she.predict_proba(X)[:, 1]

    def predict_proba(self, X):
        p_he, p_she = self.predict_directional(X)
        return p_he * p_she


def lightgbm_directional(params, seed):
    return Directional(lgbm(params, seed), lgbm(params, seed))


lightgbm_directional_space = lightgbm_space


# ============================================================================= neural networks
class NeuralNet:
    """PyTorch training loop shared by the MLP and the two-tower net.

    With a validation set: early stopping on validation log-loss, remembers `best_epoch`.
    Without one: trains for exactly params["epochs"] epochs.
    """

    def __init__(self, params, seed):
        self.params, self.seed = params, seed

    def to_tensor(self, X):
        return torch.tensor(self.prep.transform(X), dtype=torch.float32)

    def fit(self, X, Y, X_val=None, Y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        p = self.params
        self.prep = preprocessing().fit(X)
        x = self.to_tensor(X)
        y = torch.tensor(Y[TARGETS].values, dtype=torch.float32)
        self.net = self.build(X)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["wd"])
        batch = p.get("batch", 128)

        self.best_epoch, best_loss, best_state, wait = 1, np.inf, None, 0
        for epoch in range(1, p.get("epochs", 300) + 1):
            self.net.train()
            order = torch.randperm(len(x))
            for i in range(0, len(x), batch):
                b = order[i:i + batch]
                if len(b) < 2:                         # BatchNorm needs at least 2 rows
                    continue
                opt.zero_grad()
                self.loss(self.forward(x[b]), y[b]).backward()
                opt.step()

            if X_val is None:
                continue
            pv = np.clip(self.predict_proba(X_val), 1e-6, 1 - 1e-6)
            yv = Y_val.y_mutual.values
            val_loss = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
            if val_loss < best_loss - 1e-5:
                best_loss, best_state, wait = val_loss, copy.deepcopy(self.net.state_dict()), 0
                self.best_epoch = epoch
            else:
                wait += 1
                if wait >= p.get("patience", 25):
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.proba(self.forward(self.to_tensor(X))).numpy()


# ============================================================================= 8. MLP
class MLP(NeuralNet):
    """[Linear -> BatchNorm -> ReLU -> Dropout] x depth, the width halves every layer."""

    def build(self, X):
        p, layers = self.params, []
        d = len(self.prep.get_feature_names_out())    # features + 'missing' flags
        for i in range(p["depth"]):
            width = max(8, int(p["width"] / 2 ** i))
            layers += [nn.Linear(d, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(p["dropout"])]
            d = width
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)[:, 0]

    def loss(self, out, y):
        return bce_logits(out, y[:, 0], pos_weight=torch.tensor(self.params.get("pos_weight", 1.0)))

    def proba(self, out):
        return torch.sigmoid(out)


def mlp(params, seed):
    return MLP(params, seed)


def mlp_space(t):
    return {"width": t.suggest_categorical("width", [16, 32, 64, 128, 256]),
            "depth": t.suggest_int("depth", 1, 3),
            "dropout": t.suggest_float("dropout", 0.0, 0.6),
            "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True),
            "wd": t.suggest_float("wd", 1e-5, 1e-1, log=True),
            "batch": t.suggest_categorical("batch", [64, 128, 256]),
            "pos_weight": t.suggest_categorical("pos_weight", [1.0, 3.0, 6.3])}


# ============================================================================= 9. Multi-task two-tower network
class TwoTowerNet(nn.Module):
    """Man tower and woman tower -> embeddings; a joint head sees
    [man, woman, man * woman, pair features] and outputs 2 logits: he likes her, she likes him."""

    def __init__(self, n_man, n_woman, n_pair, emb, width, dropout):
        super().__init__()

        def tower(n):
            return nn.Sequential(nn.Linear(n, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, emb))

        self.man, self.woman = tower(n_man), tower(n_woman)
        self.head = nn.Sequential(nn.Linear(3 * emb + n_pair, width), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(width, 2))

    def forward(self, xm, xw, xp):
        em, ew = self.man(xm), self.woman(xw)
        return self.head(torch.cat([em, ew, em * ew, xp], 1))


class MultiTaskNN(NeuralNet):
    """Two-tower net trained on both directions.
    loss = BCE(he likes) + BCE(she likes) + lam * BCE(P(he) * P(she), mutual)."""

    def build(self, X):
        # column positions of the man / woman / pair features after preprocessing (incl. 'missing' flags)
        names = self.prep[0].get_feature_names_out()
        self.cols = {g: [i for i, n in enumerate(names) if n.removeprefix("missingindicator_") in cols]
                     for g, cols in feature_groups(X).items()}
        p = self.params
        return TwoTowerNet(len(self.cols["man"]), len(self.cols["woman"]), len(self.cols["pair"]),
                           p["emb"], p["width"], p["dropout"])

    def forward(self, x):
        return self.net(x[:, self.cols["man"]], x[:, self.cols["woman"]], x[:, self.cols["pair"]])

    def loss(self, out, y):
        p_match = (torch.sigmoid(out[:, 0]) * torch.sigmoid(out[:, 1])).clamp(1e-6, 1 - 1e-6)
        return (bce_logits(out[:, 0], y[:, 1]) + bce_logits(out[:, 1], y[:, 2])
                + self.params["lam"] * nn.functional.binary_cross_entropy(p_match, y[:, 0]))

    def proba(self, out):
        return torch.sigmoid(out[:, 0]) * torch.sigmoid(out[:, 1])

    def predict_directional(self, X):
        self.net.eval()
        with torch.no_grad():
            out = torch.sigmoid(self.forward(self.to_tensor(X)))
        return out[:, 0].numpy(), out[:, 1].numpy()


def multitask_nn(params, seed):
    return MultiTaskNN(params, seed)


def multitask_nn_space(t):
    return {"emb": t.suggest_categorical("emb", [4, 8, 16, 32]),
            "width": t.suggest_categorical("width", [16, 32, 64, 128]),
            "dropout": t.suggest_float("dropout", 0.0, 0.6),
            "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True),
            "wd": t.suggest_float("wd", 1e-5, 1e-1, log=True),
            "batch": t.suggest_categorical("batch", [64, 128, 256]),
            "lam": t.suggest_float("lam", 0.0, 3.0)}
