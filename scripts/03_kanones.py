# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 3: Ερμηνεύσιμο δέντρο, κανόνες IF-THEN και κρίσιμα κατώφλια.

Εκπαιδεύει ένα μικρό δέντρο (βάθος <= 4) στα engineered χαρακτηριστικά, το σχεδιάζει,
βγάζει κανόνες IF-THEN και συγκρίνει τα κατώφλια του με αυτά που χρησιμοποιήθηκαν
για να παραχθούν οι ετικέτες του AI4I 2020.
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
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import export_text

from ai4i.config import ENG, PRIORITY, RESULTS, SEED
from ai4i.data import load_data, prepare, split
from ai4i.models import compact_tree
from ai4i.plots import plot_tree_fig
from ai4i.rules import (extract_rules, rules_to_latex, split_thresholds, threshold_table,
                        thresholds_to_latex, write_rules)

pd.set_option("display.width", 200, "display.max_colwidth", 120)
OUT = RESULTS
DEPTH = 4          # μέγιστο βάθος του ερμηνεύσιμου δέντρου

# %% 1. Δεδομένα
df = prepare(load_data(None)[0])
df, tr, te, trm, tem = split(df, "priority")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# %% 2. Ερμηνεύσιμα δέντρα (δυαδικό και πολυκλασικό)
crit_b, tree_b, cv_b = compact_tree(tr[ENG], tr["y_bin"], "f1", cv, DEPTH)
crit_m, tree_m, cv_m = compact_tree(trm[ENG], trm["y_mc"], "f1_macro", cv, DEPTH)
print(f"Δυαδικό: {crit_b}, CV F1 = {cv_b:.3f}, φύλλα = {tree_b.get_n_leaves()}")
print(f"Πολυκλασικό: {crit_m}, CV macro-F1 = {cv_m:.3f}, φύλλα = {tree_m.get_n_leaves()}")

# %% 3. Το δέντρο σε κείμενο
print(export_text(tree_m, feature_names=ENG, decimals=2))

# %% 4. Σχήματα δέντρων (13, 14)
plot_tree_fig(tree_b, ENG, ["OK", "Βλάβη"], OUT, "13_tree_binary_compact",
              f"Δέντρο απόφασης (δυαδική, {crit_b}, βάθος ≤ {DEPTH})")
plot_tree_fig(tree_m, ENG, list(tree_m.classes_), OUT, "14_tree_multiclass_compact",
              f"Δέντρο απόφασης (πολυκλασική, {crit_m}, βάθος ≤ {DEPTH})")

# %% 5. Κανόνες IF-THEN
# support = πόσες γραμμές του train πέφτουν στο φύλλο, confidence = πόσες από αυτές είναι σωστές
rules_b = extract_rules(tree_b, ENG, tr, tr["y_bin"], only_classes=[1])
rules_b["THEN"] = "Failure"
rules_m = extract_rules(tree_m, ENG, trm, trm["y_mc"], only_classes=PRIORITY)
(OUT / "rules").mkdir(parents=True, exist_ok=True)
write_rules(rules_b, OUT / "rules" / "rules_binary_compact")
write_rules(rules_m, OUT / "rules" / "rules_multiclass_compact")
rules_to_latex(rules_m, OUT / "tables" / "rules_multiclass.tex")
rules_m

# %% 6. Κρίσιμα κατώφλια σε σύγκριση με τους κανόνες παραγωγής
thr = threshold_table({"Δυαδικό (compact)": split_thresholds(tree_b, ENG),
                       "Πολυκλασικό (compact)": split_thresholds(tree_m, ENG)})
thr.to_csv(OUT / "tables" / "thresholds.csv", index=False)
thresholds_to_latex(thr, OUT / "tables" / "thresholds.tex")
thr
