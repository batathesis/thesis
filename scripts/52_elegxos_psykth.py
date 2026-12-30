# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 52: Αυστηρότερος έλεγχος γενίκευσης στο Hydraulic Systems.

Κάθε φορά η εκπαίδευση γίνεται σε δύο καταστάσεις του ψύκτη και ο έλεγχος στην τρίτη
(leave-one-group-out), με τις υπερπαραμέτρους του καλύτερου δέντρου κάθε εξαρτήματος.

    python 52_elegxos_psykth.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import RESULTS, SEED
from hydraulic.data import feature_columns, load_features

# Σύνολα χαρακτηριστικών: όλα, ή χωρίς όσα εξαρτώνται άμεσα από τον ψύκτη
h = load_features()
X = feature_columns(h)
TEMP = ("TS1_", "TS2_", "TS3_", "TS4_", "CE_", "CP_")          # αισθητήρες που εξαρτώνται άμεσα από τον ψύκτη
X2 = [c for c in X if not c.startswith(TEMP)]
# Υπερπαράμετροι του καλύτερου δέντρου κάθε εξαρτήματος
b = pd.read_csv(RESULTS / "hydraulic" / "tables" / "hydraulic_model_comparison.csv")
b = b.sort_values("cv_grouped_f1", ascending=False).groupby("component").head(1).set_index("component")
# Εκπαίδευση σε δύο καταστάσεις του ψύκτη και έλεγχος στην τρίτη
rows = []
for c in ("valve", "pump", "accumulator"):
    q = b.loc[c]
    M = {"Δέντρο": DecisionTreeClassifier(criterion=q.criterion, max_depth=int(q.max_depth),
                                           min_samples_leaf=int(q.min_samples_leaf), random_state=SEED),
         "Random Forest": RandomForestClassifier(300, n_jobs=-1, random_state=SEED),
         "Λογιστική παλινδρόμηση": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))}
    for fs, cols in (("όλα", X), ("χωρίς θερμοκρασίες", X2)):
        for m, clf in M.items():
            r = {"component": c, "features": fs, "model": m}
            for k in (3, 20, 100):
                tr, te = h[h.cooler != k], h[h.cooler == k]
                r[f"cooler_{k}"] = f1_score(te[c], clf.fit(tr[cols], tr[c]).predict(te[cols]), average="macro", zero_division=0)
            r["mean"] = (r["cooler_3"] + r["cooler_20"] + r["cooler_100"]) / 3
            rows.append(r)
t = pd.DataFrame(rows)
(RESULTS / "paper").mkdir(exist_ok=True)
t.to_csv(RESULTS / "paper" / "hydraulic_leave_cooler_out.csv", index=False)
print(len(X2), "χαρακτηριστικά χωρίς θερμοκρασίες/ψύξη\n", t.round(3).to_string())
