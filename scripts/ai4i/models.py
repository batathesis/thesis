"""Εκπαίδευση δέντρων απόφασης (gini / entropy) με GridSearchCV και μετρικές αξιολόγησης."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

from .config import FEATURE_SETS, PRIORITY, SEED
from .plots import to_latex

# Τιμές υπερπαραμέτρων που δοκιμάζει το GridSearchCV
PARAM_GRID = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None],
    "min_samples_leaf": [1, 5, 10, 20],
    "class_weight": [None, "balanced"],
}


def grid_search(X, y, criterion: str, scoring: str, cv, max_depth_cap: int | None = None):
    """
    Αναζήτηση υπερπαραμέτρων του δέντρου με διασταυρούμενη επικύρωση.

    criterion: 'gini' ή 'entropy', scoring: μετρική επιλογής, max_depth_cap: ανώτατο επιτρεπτό βάθος.
    Επιστρέφει το GridSearchCV, εκπαιδευμένο ξανά σε όλο το X με τις καλύτερες παραμέτρους.
    """
    grid = dict(PARAM_GRID)
    if max_depth_cap is not None:
        grid["max_depth"] = [d for d in grid["max_depth"] if d is not None and d <= max_depth_cap]
    gs = GridSearchCV(DecisionTreeClassifier(criterion=criterion, random_state=SEED), grid,
                      scoring=scoring, cv=cv, n_jobs=-1, refit=True)
    gs.fit(X, y)
    return gs


def metrics_binary(y, pred, proba) -> dict:
    """Μετρικές δυαδικής ταξινόμησης. proba: πιθανότητα της κλάσης «βλάβη», για το PR-AUC."""
    return {
        "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "f1": f1_score(y, pred), "pr_auc": average_precision_score(y, proba),
    }


def metrics_multi(y, pred) -> dict:
    """Μετρικές πολυκλασικής ταξινόμησης. Το f1_macro_failures αφορά μόνο τους τύπους βλάβης."""
    return {
        "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro"),
        "f1_macro_failures": f1_score(y, pred, average="macro", labels=PRIORITY),
    }


def run_task(task: str, Xtr_all, ytr, Xte_all, yte, cv, out: Path) -> dict:
    """task: 'binary' ή 'multiclass'. Επιστρέφει πίνακα σύγκρισης + τελικά μοντέλα."""
    scoring = "f1" if task == "binary" else "f1_macro"
    rows, models = [], {}
    for fs, cols in FEATURE_SETS.items():
        for crit in ("gini", "entropy"):
            gs = grid_search(Xtr_all[cols], ytr, crit, scoring, cv)
            i = gs.best_index_
            clf = gs.best_estimator_
            pred = clf.predict(Xte_all[cols])
            if task == "binary":
                m = metrics_binary(yte, pred, clf.predict_proba(Xte_all[cols])[:, 1])
            else:
                m = metrics_multi(yte, pred)
            rows.append({
                "task": task, "features": fs, "criterion": crit,
                "max_depth": gs.best_params_["max_depth"], "min_samples_leaf": gs.best_params_["min_samples_leaf"],
                "class_weight": gs.best_params_["class_weight"] or "none",
                "leaves": clf.get_n_leaves(), "depth": clf.get_depth(),
                f"cv_{scoring}_mean": gs.cv_results_["mean_test_score"][i],
                f"cv_{scoring}_std": gs.cv_results_["std_test_score"][i],
                **{f"test_{k}": v for k, v in m.items()},
            })
            models[(fs, crit)] = clf
            print(f"[{task}] {fs:10s} {crit:7s} best={gs.best_params_}  "
                  f"CV {scoring}={gs.cv_results_['mean_test_score'][i]:.3f}  test={m['f1' if task == 'binary' else 'f1_macro']:.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "tables" / f"{task}_model_comparison.csv", index=False)
    key = f"cv_{scoring}_mean"
    show = table[["features", "criterion", "max_depth", "min_samples_leaf", "class_weight", "leaves",
                  key, f"cv_{scoring}_std", "test_f1" if task == "binary" else "test_f1_macro",
                  "test_recall" if task == "binary" else "test_recall_macro"]].copy()
    show.columns = ["Χαρακτ.", "Κριτήριο", "max_depth", "min_leaf", "class_weight", "Φύλλα",
                    "CV F1", "± std", "Test F1", "Test Recall"]
    show["max_depth"] = show["max_depth"].fillna("None").astype(str).str.replace(".0", "", regex=False)
    to_latex(show, out / "tables" / f"{task}_model_comparison.tex",
             f"Σύγκριση δέντρων απόφασης ({'δυαδική' if task == 'binary' else 'πολυκλασική'} ταξινόμηση). "
             "Υπερπαράμετροι από GridSearchCV με 5-fold stratified CV στο train (80\\%); μετρικές test στο 20\\%.",
             f"tab:{task}_cmp",
             {"CV F1": "{:.3f}", "± std": "{:.3f}", "Test F1": "{:.3f}", "Test Recall": "{:.3f}"})
    return {"table": table, "models": models, "key": key}



def best_model(result: dict):
    """Το καλύτερο μοντέλο κατά CV (όχι κατά test, για να μη διαρρεύσει το test)."""
    row = result["table"].sort_values(result["key"], ascending=False).iloc[0]
    return row, result["models"][(row["features"], row["criterion"])]


def compact_tree(X, y, scoring: str, cv, max_depth: int = 4):
    """Ερμηνεύσιμο δέντρο περιορισμένου βάθους: δοκιμάζει gini και entropy, κρατά το καλύτερο."""
    res = {c: grid_search(X, y, c, scoring, cv, max_depth) for c in ("gini", "entropy")}
    crit = max(res, key=lambda c: res[c].best_score_)
    return crit, res[crit].best_estimator_, res[crit].best_score_
