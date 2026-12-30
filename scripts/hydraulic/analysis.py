"""
Εκπαίδευση / αξιολόγηση / κανόνες για το Hydraulic Systems.

Σημαντικό μεθοδολογικό σημείο: οι κύκλοι καταγράφηκαν σε ΣΥΝΕΧΟΜΕΝΑ ΜΠΛΟΚ με την ίδια κατάσταση
εξαρτημάτων (συνήθως 10 κύκλοι στη σειρά). Γειτονικοί κύκλοι μοιάζουν πολύ, οπότε ένα τυχαίο
train/test split βάζει "σχεδόν ίδιους" κύκλους και στα δύο και δίνει υπεραισιόδοξα αποτελέσματα.
Γι' αυτό η κύρια αξιολόγηση γίνεται με StratifiedGroupKFold, όπου group = μπλοκ συνεχόμενων κύκλων
με ίδια κατάσταση (run). Η τυχαία CV αναφέρεται μόνο για σύγκριση.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import C, SEED
from ai4i.plots import plot_confusion, savefig, to_latex
from ai4i.rules import extract_rules, split_thresholds

from .data import SENSORS, TARGET_SHORT, TARGET_TITLE, TARGETS

COMPONENTS = list(TARGETS)
# Τιμές υπερπαραμέτρων που δοκιμάζει το GridSearchCV
GRID = {"max_depth": [2, 3, 4, 5, 6, 8, 10, None], "min_samples_leaf": [1, 5, 10, 20]}


def runs(df: pd.DataFrame) -> pd.Series:
    """Αύξων αριθμός μπλοκ: αλλάζει κάθε φορά που αλλάζει ο συνδυασμός καταστάσεων."""
    key = df[COMPONENTS].astype(str).agg("-".join, axis=1)
    return (key != key.shift()).cumsum().rename("run")


def grouped_split(df: pd.DataFrame, target: str, groups: pd.Series):
    """Test = ένα fold του StratifiedGroupKFold(5) (~20%), ώστε κανένα μπλοκ να μη μοιράζεται."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(sgkf.split(df, df[target], groups))
    return df.index[tr], df.index[te]


def fit_component(df: pd.DataFrame, X_cols: list[str], target: str, groups: pd.Series, out: Path) -> dict:
    """
    Εκπαιδεύει και αξιολογεί δέντρα Gini και εντροπίας για ένα εξάρτημα.

    Οι υπερπαράμετροι επιλέγονται με ομαδοποιημένη CV. Η τυχαία CV υπολογίζεται μόνο για σύγκριση.
    Επιστρέφει dict με τον πίνακα αποτελεσμάτων, τα μοντέλα, το καλύτερο μοντέλο και τα σύνολα train / test.
    """
    y = df[target]
    idx_tr, idx_te = grouped_split(df, target, groups)
    Xtr, ytr, gtr = df.loc[idx_tr, X_cols], y.loc[idx_tr], groups.loc[idx_tr]
    Xte, yte = df.loc[idx_te, X_cols], y.loc[idx_te]
    cv_g = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_r = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, models = [], {}
    for crit in ("gini", "entropy"):
        gs = GridSearchCV(DecisionTreeClassifier(criterion=crit, random_state=SEED), GRID,
                          scoring="f1_macro", cv=cv_g, n_jobs=-1)
        gs.fit(Xtr, ytr, groups=gtr)
        clf = gs.best_estimator_
        rnd = cross_val_score(clf, Xtr, ytr, cv=cv_r, scoring="f1_macro", n_jobs=-1)
        pred = clf.predict(Xte)
        rows.append({
            "component": target, "criterion": crit,
            "max_depth": gs.best_params_["max_depth"], "min_samples_leaf": gs.best_params_["min_samples_leaf"],
            "leaves": clf.get_n_leaves(),
            "cv_grouped_f1": gs.best_score_, "cv_grouped_std": gs.cv_results_["std_test_score"][gs.best_index_],
            "cv_random_f1": rnd.mean(),
            "test_f1_macro": f1_score(yte, pred, average="macro"), "test_accuracy": accuracy_score(yte, pred),
            "test_balanced_accuracy": balanced_accuracy_score(yte, pred),
        })
        models[crit] = clf
        print(f"[{target:11s}] {crit:7s} {gs.best_params_}  CV(grouped)={gs.best_score_:.3f}  "
              f"CV(random)={rnd.mean():.3f}  test F1={rows[-1]['test_f1_macro']:.3f}")
    table = pd.DataFrame(rows)
    best = table.sort_values("cv_grouped_f1", ascending=False).iloc[0]
    return {"table": table, "models": models, "best_row": best, "best": models[best["criterion"]],
            "train": (Xtr, ytr, gtr), "test": (Xte, yte), "cv": cv_g}


def compact_tree(Xtr, ytr, gtr, cv, max_depth: int = 3):
    """
    Ερμηνεύσιμο δέντρο μικρού βάθους με ομαδοποιημένη CV.

    Επιστρέφει το καλύτερο κριτήριο, το εκπαιδευμένο δέντρο και το macro-F1 της CV.
    """
    res = {}
    for crit in ("gini", "entropy"):
        gs = GridSearchCV(DecisionTreeClassifier(criterion=crit, random_state=SEED),
                          {"max_depth": list(range(1, max_depth + 1)), "min_samples_leaf": [1, 5, 10, 20]},
                          scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(Xtr, ytr, groups=gtr)
        res[crit] = gs
    crit = max(res, key=lambda c: res[c].best_score_)
    return crit, res[crit].best_estimator_, res[crit].best_score_


def rules_for(clf, X_cols, Xtr, ytr, target):
    """Κανόνες IF-THEN του δέντρου, με περιγραφικά ονόματα για τις καταστάσεις του εξαρτήματος."""
    r = extract_rules(clf, X_cols, Xtr, ytr)
    r["THEN"] = r["THEN"].astype(int).map(TARGETS[target])
    return r


def thresholds_for(clf, X_cols, target) -> pd.DataFrame:
    """Κατώφλια του δέντρου μαζί με αισθητήρα, μονάδα μέτρησης και περιγραφή."""
    t = split_thresholds(clf, X_cols)
    t.insert(0, "component", target)
    t["sensor"] = t["feature"].str.split("_").str[0]
    t["unit"] = t["sensor"].map(lambda s: SENSORS[s][0])
    t["description"] = t["sensor"].map(lambda s: SENSORS[s][2])
    return t.rename(columns={"depth_samples": "samples_at_node"})


# ------------------------------------------------------------------ γραφήματα
def plot_conditions_timeline(df: pd.DataFrame, out: Path):
    """Σχήμα H01: κατάσταση κάθε εξαρτήματος ανά κύκλο λειτουργίας."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 6), sharex=True)
    for ax, t in zip(axes, COMPONENTS):
        ax.step(df["cycle"], df[t], where="post", color=C["engineered"], lw=1.2)
        ax.set_ylabel(TARGET_SHORT[t], fontsize=8)
        ax.set_yticks(sorted(TARGETS[t]))
    axes[-1].set_xlabel("Κύκλος λειτουργίας (60 s)")
    fig.suptitle("Κατάσταση εξαρτημάτων ανά κύκλο: τα δεδομένα είναι οργανωμένα σε μπλοκ")
    fig.tight_layout()
    savefig(fig, out, "H01_conditions_timeline")


def plot_class_counts(df: pd.DataFrame, out: Path):
    """Σχήμα H02: πλήθος κύκλων ανά κατάσταση, για κάθε εξάρτημα."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, t in zip(axes, COMPONENTS):
        vc = df[t].value_counts().reindex(list(TARGETS[t]))
        b = ax.bar([str(k) for k in vc.index], vc.values, color=C["engineered"], width=0.6)
        ax.bar_label(b, padding=2, fontsize=8)
        ax.set_title(TARGET_TITLE[t], fontsize=10); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Κύκλοι")
    fig.tight_layout()
    savefig(fig, out, "H02_class_counts")


def plot_top_feature(df: pd.DataFrame, feats: dict[str, str], out: Path):
    """Κατανομή του πιο σημαντικού χαρακτηριστικού ανά κλάση, για κάθε εξάρτημα."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, t in zip(axes, COMPONENTS):
        f = feats[t]
        classes = list(TARGETS[t])
        data = [df.loc[df[t] == k, f] for k in classes]
        ax.boxplot(data, tick_labels=[str(k) for k in classes], widths=0.5, showfliers=False,
                   medianprops={"color": "#191919"}, boxprops={"color": C["engineered"]},
                   whiskerprops={"color": C["engineered"]}, capprops={"color": C["engineered"]})
        unit = SENSORS[f.split("_")[0]][0]
        ax.set_title(f"{TARGET_TITLE[t]}", fontsize=10)
        ax.set_ylabel(f"{f} [{unit}]", fontsize=8)
        ax.set_xlabel("Κατάσταση", fontsize=8)
    fig.tight_layout()
    savefig(fig, out, "H03_top_feature_by_class")


def plot_cv_comparison(table: pd.DataFrame, out: Path):
    """Τυχαία vs ομαδοποιημένη CV: πόσο υπεραισιόδοξη είναι η τυχαία."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    comps = COMPONENTS
    x = np.arange(len(comps))
    w = 0.2
    specs = [("gini", "cv_random_f1", "#9ec5f0", "gini, τυχαία CV"), ("gini", "cv_grouped_f1", C["gini"], "gini, ομαδοπ. CV"),
             ("entropy", "cv_random_f1", "#f8b998", "entropy, τυχαία CV"), ("entropy", "cv_grouped_f1", C["entropy"], "entropy, ομαδοπ. CV")]
    for i, (crit, col, color, lab) in enumerate(specs):
        v = [table.loc[(table.component == c) & (table.criterion == crit), col].iloc[0] for c in comps]
        b = ax.bar(x + (i - 1.5) * w, v, w * 0.92, color=color, label=lab)
        ax.bar_label(b, fmt="%.2f", fontsize=6.5, padding=1)
    ax.set_xticks(x, [TARGET_SHORT[c] for c in comps], fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("macro-F1 (CV στο train)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Τυχαία vs ομαδοποιημένη διασταυρούμενη επικύρωση")
    savefig(fig, out, "H04_cv_random_vs_grouped")


def plot_confusions(results: dict, out: Path):
    """Σχήμα H05: πίνακες σύγχυσης του καλύτερου δέντρου κάθε εξαρτήματος στο σύνολο ελέγχου."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, t in zip(axes, COMPONENTS):
        r = results[t]
        Xte, yte = r["test"]
        labels = list(TARGETS[t])
        cm = confusion_matrix(yte, r["best"].predict(Xte), labels=labels)
        plot_confusion(ax, cm, [str(k) for k in labels], f"{TARGET_TITLE[t]} ({r['best_row']['criterion']})")
    fig.tight_layout()
    savefig(fig, out, "H05_confusion_matrices")


def summary_latex(table: pd.DataFrame, path: Path):
    """Γράφει τον συγκεντρωτικό πίνακα αποτελεσμάτων των τεσσάρων εξαρτημάτων σε LaTeX."""
    t = table[["component", "criterion", "max_depth", "leaves", "cv_random_f1", "cv_grouped_f1",
               "cv_grouped_std", "test_f1_macro"]].copy()
    t["component"] = t["component"].map(TARGET_SHORT)
    t["max_depth"] = t["max_depth"].fillna("None").astype(str).str.replace(".0", "", regex=False)
    t.columns = ["Εξάρτημα", "Κριτήριο", "max_depth", "Φύλλα", "CV τυχαία", "CV ομαδοπ.", "± std", "Test F1"]
    to_latex(t, path, "Δέντρα απόφασης στο Hydraulic Systems (macro-F1). Η ομαδοποιημένη CV κρατά "
             "ολόκληρα μπλοκ συνεχόμενων κύκλων στο ίδιο fold· το test είναι ξεχωριστά μπλοκ (~20\\%).",
             "tab:hyd_cmp", {c: "{:.3f}" for c in ["CV τυχαία", "CV ομαδοπ.", "± std", "Test F1"]})
