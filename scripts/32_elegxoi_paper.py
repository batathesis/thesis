# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 32: Στατιστικοί έλεγχοι και έλεγχοι ευαισθησίας.

1. Πλήθος δειγμάτων OSF ανά τύπο προϊόντος (εξηγεί γιατί δεν ανακτώνται τα κατώφλια M/H).
2. Gini vs εντροπία: διορθωμένο t-test, 90% διάστημα εμπιστοσύνης και έλεγχος ισοδυναμίας TOST (±0,02 και ±0,03 F1).
3. «Κόστος ερμηνευσιμότητας»: καλύτερο δέντρο έναντι του καλύτερου ΜΗ ερμηνεύσιμου μοντέλου (RF, GB, kNN),
   με διόρθωση Holm για πολλαπλούς ελέγχους.
4. Υδραυλικό: ευαισθησία στη σημαία σταθερότητας (stable flag = 0 → σταθερές συνθήκες).

Προαπαιτεί: run_all.py, run_all_hydraulic.py, run_all_sygkrisi.py (διαβάζει fold_scores.csv).
"""
import sys
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import RESULTS, SEED
from ai4i.data import load_data, prepare, split
from hydraulic.analysis import COMPONENTS, runs
from hydraulic.data import feature_columns, load_features

OUT = RESULTS / "paper"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)

# %% 1. OSF ανά τύπο προϊόντος
df = prepare(load_data(None)[0])
df, tr, te, trm, tem = split(df, "priority")
osf = pd.DataFrame({"σύνολο": df[df.OSF == 1].type.value_counts(),
                    "train (πολυκλ.)": trm[trm.y_mc == "OSF"].type.value_counts(),
                    "τύπος στο dataset": df.type.value_counts()})
print("OSF ανά τύπο (κωδικοποίηση L=0, M=1, H=2):\n", osf)
osf.to_csv(OUT / "osf_per_type.csv")


# %% 2-3. Στατιστικοί έλεγχοι στα ίδια folds (Nadeau & Bengio 2003)
def corrected(a, b, n_tr, n_te):
    """
    Διορθωμένη ζευγαρωτή σύγκριση δύο μοντέλων στα ίδια folds (Nadeau & Bengio, 2003).

    a, b: F1 ανά fold, n_tr, n_te: μέγεθος συνόλου εκπαίδευσης και ελέγχου.
    Επιστρέφει τη μέση διαφορά, το διορθωμένο τυπικό σφάλμα και τους βαθμούς ελευθερίας.
    """
    d = a - b
    J = len(d)
    se = np.sqrt((1 / J + n_te / n_tr) * d.var(ddof=1))
    return d.mean(), se, J - 1


def holm(p):
    """Διόρθωση Holm για πολλαπλούς ελέγχους. Επιστρέφει τις προσαρμοσμένες τιμές p στην αρχική σειρά."""
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1.0, run)
    return adj


s = pd.read_csv(RESULTS / "sygkrisi" / "tables" / "fold_scores.csv")
TREES = ["Δέντρο (gini)", "Δέντρο (entropy)"]
BLACK = ["Random Forest", "Gradient Boosting", "kNN"]
rows = []
for (ds, task), g in s.groupby(["dataset", "task"], sort=False):
    get = lambda k: g[g.model == k].sort_values("fold")
    m = g.groupby("model").f1.mean()
    n_tr, n_te = g.n_train.mean(), g.n_test.mean()
    # Gini - εντροπία
    d, se, df_ = corrected(get(TREES[0]).f1.values, get(TREES[1]).f1.values, n_tr, n_te)
    tq = stats.t.ppf(0.95, df_)
    row = {"dataset": ds, "task": task, "gini_minus_entropy": d,
           "p_diff": 2 * stats.t.sf(abs(d / se), df_), "ci90_low": d - tq * se, "ci90_high": d + tq * se}
    for M in (0.02, 0.03):
        row[f"p_TOST_{M}"] = max(stats.t.sf((d + M) / se, df_), stats.t.cdf((d - M) / se, df_))
    # καλύτερο δέντρο vs καλύτερο μαύρο κουτί
    bt, bb = m[TREES].idxmax(), m[BLACK].idxmax()
    d2, se2, df2 = corrected(get(bb).f1.values, get(bt).f1.values, n_tr, n_te)
    row.update({"best_tree": bt, "best_tree_f1": m[bt], "best_black_box": bb, "best_black_box_f1": m[bb],
                "cost": d2, "p_cost": 2 * stats.t.sf(abs(d2 / se2), df2),
                "logreg_f1": m["Logistic Regression"]})
    rows.append(row)
r = pd.DataFrame(rows)
r["p_cost_holm"] = holm(r.p_cost)
r["p_diff_holm"] = holm(r.p_diff)
print(r.round(3).to_string())
r.to_csv(OUT / "paper_stat_tests.csv", index=False)

# %% 4. Υδραυλικό: όλοι οι κύκλοι vs μόνο σταθεροί (stable = 0)
h = load_features()
X_cols = feature_columns(h)
g_all = runs(h)
best = pd.read_csv(RESULTS / "hydraulic" / "tables" / "hydraulic_model_comparison.csv")
best = best.sort_values("cv_grouped_f1", ascending=False).groupby("component").head(1).set_index("component")
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
res = []
for c in COMPONENTS:
    b = best.loc[c]
    md = None if pd.isna(b.max_depth) else int(b.max_depth)
    clf = DecisionTreeClassifier(criterion=b.criterion, max_depth=md, min_samples_leaf=int(b.min_samples_leaf),
                                 random_state=SEED)
    for name, mask in (("όλοι", np.ones(len(h), bool)), ("σταθεροί", (h.stable == 0).values)):
        sc = cross_val_score(clf, h.loc[mask, X_cols], h.loc[mask, c], groups=g_all[mask], cv=cv,
                             scoring="f1_macro", n_jobs=-1)
        res.append({"component": c, "cycles": name, "n": int(mask.sum()), "f1_mean": sc.mean(), "f1_std": sc.std()})
res = pd.DataFrame(res)
print(res.round(3).to_string())
res.to_csv(OUT / "hydraulic_stable_sensitivity.csv", index=False)
