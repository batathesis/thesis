"""
Σύγκριση των δέντρων απόφασης με μοντέλα αναφοράς, με επαναλαμβανόμενη διασταυρούμενη επικύρωση.

Μοντέλα:
  * Baseline (Dummy, πάντα η συχνότερη κλάση): το κατώτατο όριο
  * Δέντρο απόφασης gini / entropy: το μοντέλο της διπλωματικής (ερμηνεύσιμο)
  * Random Forest / Gradient Boosting: σύνολα δέντρων, συνήθως πιο ακριβή αλλά «μαύρα κουτιά»
  * Logistic Regression: γραμμικό μοντέλο
  * kNN: μοντέλο απόστασης
Gradient Boosting με learning_rate=0.05: με το προεπιλεγμένο 0.1 αποκλίνει στο AI4I (σπάνιες κλάσεις).
Τα LogReg και kNN χρειάζονται κανονικοποίηση (StandardScaler), ενώ τα δέντρα όχι.

Στατιστικός έλεγχος: corrected resampled t-test (Nadeau & Bengio, 2003). Το απλό t-test σε folds CV
είναι υπερβολικά «αισιόδοξο», γιατί τα folds μοιράζονται δεδομένα εκπαίδευσης. Η διόρθωση το αντισταθμίζει.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import SEED

# Σειρά εμφάνισης των μοντέλων και χαρακτηρισμός ερμηνευσιμότητας
MODEL_ORDER = ["Baseline", "Δέντρο (gini)", "Δέντρο (entropy)", "Random Forest", "Gradient Boosting",
               "Logistic Regression", "kNN"]
INTERPRETABLE = {"Baseline": "—", "Δέντρο (gini)": "Ναι", "Δέντρο (entropy)": "Ναι", "Random Forest": "Όχι",
                 "Gradient Boosting": "Όχι", "Logistic Regression": "Μερικώς", "kNN": "Όχι"}


def make_models(tree_params: dict | None = None) -> dict:
    """tree_params: οι ρυθμίσεις του δέντρου από τα προηγούμενα βήματα (max_depth, min_samples_leaf, ...)."""
    tp = tree_params or {}
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Δέντρο (gini)": DecisionTreeClassifier(criterion="gini", random_state=SEED, **tp),
        "Δέντρο (entropy)": DecisionTreeClassifier(criterion="entropy", random_state=SEED, **tp),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(learning_rate=0.05, random_state=SEED),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def split_iter(X, y, groups=None, n_splits=5, n_repeats=5):
    """Επαναλαμβανόμενη CV: stratified, ή ομαδοποιημένη αν δοθούν groups (Hydraulic)."""
    if groups is None:
        yield from RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED).split(X, y)
    else:
        for r in range(n_repeats):
            yield from StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r).split(X, y, groups)


def evaluate(models: dict, X: pd.DataFrame, y: pd.Series, average: str, groups=None,
             n_splits=5, n_repeats=5, dataset="", task="") -> pd.DataFrame:
    """Επιστρέφει ένα σκορ ανά (μοντέλο, fold). Όλα τα μοντέλα βλέπουν ΑΚΡΙΒΩΣ τα ίδια folds (ζευγαρωτή σύγκριση)."""
    rows = []
    splits = list(split_iter(X, y, groups, n_splits, n_repeats))
    for name, model in models.items():
        t0 = time.perf_counter()
        for k, (tr, te) in enumerate(splits):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            pred = m.predict(X.iloc[te])
            rows.append({"dataset": dataset, "task": task, "model": name, "fold": k,
                         "f1": f1_score(y.iloc[te], pred, average=average, zero_division=0),
                         "n_train": len(tr), "n_test": len(te)})
        dt = (time.perf_counter() - t0) / len(splits)
        for r in rows[-len(splits):]:
            r["fit_time_s"] = dt
        print(f"  {dataset:9s} {task:22s} {name:20s} F1 = {np.mean([r['f1'] for r in rows[-len(splits):]]):.3f}  ({dt:.2f} s/fold)")
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Μέσο F1, τυπική απόκλιση και χρόνος ανά μοντέλο και εργασία."""
    s = (scores.groupby(["dataset", "task", "model"])
         .agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), fit_time_s=("fit_time_s", "first"))
         .reset_index())
    s["model"] = pd.Categorical(s["model"], MODEL_ORDER, ordered=True)
    s["interpretable"] = s["model"].astype(str).map(INTERPRETABLE)
    return s.sort_values(["dataset", "task", "model"]).reset_index(drop=True)


def corrected_ttest(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int):
    """Nadeau & Bengio (2003): t = mean(d) / sqrt((1/J + n_test/n_train) * var(d))."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.nan, 1.0 if d.mean() == 0 else 0.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(d.mean()), float(t), float(p)


def pairwise_tests(scores: pd.DataFrame, pairs=(("Δέντρο (gini)", "Δέντρο (entropy)"),
                                                ("Random Forest", "Δέντρο (gini)"),
                                                ("Random Forest", "Δέντρο (entropy)"))) -> pd.DataFrame:
    """Διορθωμένο t-test για κάθε ζεύγος μοντέλων του pairs, σε κάθε εργασία."""
    rows = []
    for (ds, task), g in scores.groupby(["dataset", "task"], sort=False):
        for a, b in pairs:
            sa = g[g.model == a].sort_values("fold")
            sb = g[g.model == b].sort_values("fold")
            diff, t, p = corrected_ttest(sa.f1.values, sb.f1.values, int(sa.n_train.mean()), int(sa.n_test.mean()))
            rows.append({"dataset": ds, "task": task, "A": a, "B": b, "mean_diff_A_minus_B": diff, "t": t, "p_value": p,
                         "significant_5%": "Ναι" if p < 0.05 else "Όχι"})
    return pd.DataFrame(rows)
