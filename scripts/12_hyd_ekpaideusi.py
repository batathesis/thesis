# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 12: Δέντρα απόφασης για κάθε εξάρτημα του υδραυλικού συστήματος.

Για κάθε εξάρτημα (ψύκτης, βαλβίδα, αντλία, συσσωρευτής):
  * GridSearchCV με ΟΜΑΔΟΠΟΙΗΜΕΝΗ CV (ολόκληρα μπλοκ κύκλων στο ίδιο fold), gini vs entropy
  * σύγκριση με τυχαία CV, για να φανεί πόσο υπεραισιόδοξη είναι
  * test σε ξεχωριστά μπλοκ (~20%)
  * ερμηνεύσιμο δέντρο (βάθος <= 3), κανόνες IF-THEN και κρίσιμα κατώφλια
Το κελί 2 θέλει ~20 δευτερόλεπτα.
"""

# %% 0. Ρύθμιση
import sys
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.tree import export_text

from ai4i.config import RESULTS
from ai4i.plots import plot_importance, plot_tree_fig
from ai4i.rules import write_rules
from hydraulic.analysis import (COMPONENTS, compact_tree, fit_component, plot_confusions, plot_cv_comparison,
                                rules_for, runs, thresholds_for)
from hydraulic.data import TARGET_TITLE, feature_columns, load_features

pd.set_option("display.width", 200, "display.max_colwidth", 120)
OUT = RESULTS / "hydraulic"
(OUT / "rules").mkdir(parents=True, exist_ok=True)

# %% 1. Δεδομένα και μπλοκ
df = load_features()
X_cols = feature_columns(df)
groups = runs(df)

# %% 2. Εκπαίδευση για κάθε εξάρτημα
results = {t: fit_component(df, X_cols, t, groups, OUT) for t in COMPONENTS}
table = pd.concat([r["table"] for r in results.values()], ignore_index=True)
table.round(3)

# %% 3. Τυχαία vs ομαδοποιημένη CV (σχήμα H04) και πίνακες σύγχυσης (H05)
plot_cv_comparison(table, OUT)
plot_confusions(results, OUT)

# %% 4. Αναλυτικές μετρικές ανά κατάσταση (το T ορίζει το εξάρτημα)
T = "valve"
Xte, yte = results[T]["test"]
print(TARGET_TITLE[T])
print(classification_report(yte, results[T]["best"].predict(Xte), digits=3))

# %% 5. Σημαντικότητα χαρακτηριστικών (H06)
for t in COMPONENTS:
    plot_importance(results[t]["best"], X_cols, OUT, f"H06_importance_{t}", f"Σημαντικότητα: {TARGET_TITLE[t]}", top=12)

# %% 6. Ερμηνεύσιμο δέντρο, κανόνες IF-THEN, κατώφλια (το T ορίζει το εξάρτημα)
T = "pump"
Xtr, ytr, gtr = results[T]["train"]
crit, tree, cv_score = compact_tree(Xtr, ytr, gtr, results[T]["cv"], max_depth=3)
print(f"{TARGET_TITLE[T]}: {crit}, CV macro-F1 = {cv_score:.3f}")
print(export_text(tree, feature_names=X_cols, decimals=3))
plot_tree_fig(tree, X_cols, [str(c) for c in tree.classes_], OUT, f"H07_tree_{T}",
              f"{TARGET_TITLE[T]}: ερμηνεύσιμο δέντρο ({crit}, βάθος ≤ 3)")
rules = rules_for(tree, X_cols, Xtr, ytr, T)
write_rules(rules, OUT / "rules" / f"rules_{T}")
rules

# %% 7. Κρίσιμα κατώφλια του δέντρου
thresholds_for(tree, X_cols, T)
