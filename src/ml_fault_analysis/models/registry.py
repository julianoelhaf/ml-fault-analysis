"""Paired scikit-learn estimators for the four PROTECT-90 tasks."""

from inspect import signature

import numpy as np
from sklearn import ensemble as en
from sklearn import linear_model as lm
from sklearn import neighbors, neural_network, svm, tree
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Public family name: classification and line-position regression.
FAMILIES = {
    "ada_boost": (en.AdaBoostClassifier, en.AdaBoostRegressor),
    "bagging": (en.BaggingClassifier, en.BaggingRegressor),
    "decision_tree": (tree.DecisionTreeClassifier, tree.DecisionTreeRegressor),
    "extra_trees": (en.ExtraTreesClassifier, en.ExtraTreesRegressor),
    "hist_gradient_boosting": (en.HistGradientBoostingClassifier, en.HistGradientBoostingRegressor),
    "k_neighbors": (neighbors.KNeighborsClassifier, neighbors.KNeighborsRegressor),
    "linear": (lm.LogisticRegression, lm.LinearRegression),
    "mlp": (neural_network.MLPClassifier, neural_network.MLPRegressor),
    "random_forest": (en.RandomForestClassifier, en.RandomForestRegressor),
    "ridge": (lm.RidgeClassifier, lm.Ridge),
    "sgd": (lm.SGDClassifier, lm.SGDRegressor),
    "stacking": (en.StackingClassifier, en.StackingRegressor),
    "svm": (svm.SVC, svm.SVR),
    "voting": (en.VotingClassifier, en.VotingRegressor),
}
TASKS = ("FD", "FC", "FLI", "FL")
REPORTED = {
    "FD": frozenset(FAMILIES),
    "FLI": frozenset(FAMILIES),
    "FC": frozenset(("mlp", "hist_gradient_boosting", "k_neighbors", "random_forest",
                     "extra_trees", "ridge", "linear")),
    "FL": frozenset(("stacking", "mlp", "voting", "hist_gradient_boosting",
                     "k_neighbors", "decision_tree", "extra_trees")),
}


def model_names(task, *, reported_only=False):
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    return tuple(k for k in FAMILIES if not reported_only or k in REPORTED[task])


def build_model(task, family, *, standardize, train_groups=None, seed=42, jobs=1):
    """Build a fresh estimator. Pass training episode IDs in exact fit-row order."""
    if family not in model_names(task):
        raise ValueError(f"Unknown model: {family}")
    if not isinstance(standardize, bool):
        raise TypeError("Choose standardize=True or False")
    if jobs < 1:
        raise ValueError("jobs must be positive")

    def ordinary(name, workers):
        cls = FAMILIES[name][int(task == "FL")]
        params = signature(cls).parameters
        kwargs = {}
        if "random_state" in params:
            kwargs["random_state"] = seed
        if "n_jobs" in params and cls is not lm.LogisticRegression:
            kwargs["n_jobs"] = workers
        if task in ("FC", "FL"):
            if name in ("extra_trees", "random_forest"):
                kwargs.update(n_estimators=100, max_depth=10)
            elif name == "ada_boost":
                kwargs.update(n_estimators=100)
        estimator = cls(**kwargs)
        return make_pipeline(StandardScaler(), estimator) if standardize else estimator

    if family not in ("stacking", "voting"):
        return ordinary(family, jobs)

    members = (("hist_gradient_boosting", "mlp") if task in ("FC", "FL")
               else ("decision_tree", "linear", "random_forest"))
    # Fit the scaler separately inside every inner training split.
    kwargs = dict(estimators=[(name, ordinary(name, 1)) for name in members], n_jobs=jobs)
    if family == "stacking":
        groups = np.asarray(train_groups)
        if groups.ndim != 1 or np.unique(groups).size < 5:
            raise ValueError("Stacking needs at least five distinct training episodes")
        kwargs["cv"] = list(GroupKFold(5).split(groups, groups=groups))
        kwargs["final_estimator"] = (lm.LinearRegression() if task == "FL"
                                     else lm.LogisticRegression(random_state=seed))
    return FAMILIES[family][int(task == "FL")](**kwargs)
