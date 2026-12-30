# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 2: Εκπαίδευση και αξιολόγηση δέντρων απόφασης.

  * Δυαδική ταξινόμηση: βλάβη ναι/όχι
  * Πολυκλασική: NoFailure / HDF / PWF / OSF / TWF
  * Σύγκριση gini vs entropy και raw vs engineered χαρακτηριστικά
  * GridSearchCV με 5-fold stratified CV στο train (80%), τελική αξιολόγηση στο test (20%)

Το κελί 3 (GridSearch) θέλει περίπου 30 δευτερόλεπτα.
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
from sklearn.model_selection import StratifiedKFold

from ai4i.config import FEATURE_SETS, RESULTS, SEED
from ai4i.data import load_data, prepare, split
from ai4i.models import best_model, run_task
from ai4i.plots import (binary_eval_figure, multiclass_confusion_figure, plot_depth_curves,
                        plot_importance, plot_pruning)

pd.set_option("display.width", 160)
OUT = RESULTS
(OUT / "tables").mkdir(parents=True, exist_ok=True)

# %% 1. Δεδομένα και χωρισμός train/test
# MULTI = "priority": γραμμές με πολλούς τύπους -> HDF > PWF > OSF > TWF
# MULTI = "drop":     εξαιρούνται από την πολυκλασική
MULTI = "priority"
df = prepare(load_data(None)[0])
df, tr, te, trm, tem = split(df, MULTI)
print("train:", len(tr), "test:", len(te), "| βλάβες train/test:", tr.y_bin.sum(), te.y_bin.sum())
print(trm.y_mc.value_counts())

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# %% 2. Επίδραση του βάθους (γράφημα 07) και κλάδεμα CART (γράφημα 08)
plot_depth_curves(tr, tr["y_bin"], cv, OUT, "binary")
plot_depth_curves(trm, trm["y_mc"], cv, OUT, "multiclass")
plot_pruning(tr, tr["y_bin"], cv, OUT)

# %% 3. GridSearchCV: 2 κριτήρια x 2 σύνολα χαρακτηριστικών, για κάθε εργασία
rb = run_task("binary", tr, tr["y_bin"], te, te["y_bin"], cv, OUT)
rm = run_task("multiclass", trm, trm["y_mc"], tem, tem["y_mc"], cv, OUT)
rb["table"]

# %% 4. Πίνακας σύγκρισης πολυκλασικής
rm["table"]

# %% 5. Καλύτερα μοντέλα (επιλογή κατά CV, όχι κατά test)
best_b_row, best_b = best_model(rb)
best_m_row, best_m = best_model(rm)
cols_b = FEATURE_SETS[best_b_row["features"]]
cols_m = FEATURE_SETS[best_m_row["features"]]
print("Δυαδική:", best_b_row["features"], best_b_row["criterion"], "| test F1 =", round(best_b_row["test_f1"], 3))
print("Πολυκλασική:", best_m_row["features"], best_m_row["criterion"], "| test macro-F1 =", round(best_m_row["test_f1_macro"], 3))

# %% 6. Αναλυτικές μετρικές ανά κλάση
print(classification_report(te.y_bin, best_b.predict(te[cols_b]), target_names=["OK", "Failure"], digits=3))
p_m = best_m.predict(tem[cols_m])
print(classification_report(tem.y_mc, p_m, digits=3, zero_division=0))

# %% 7. Γραφήματα αξιολόγησης (09-12)
binary_eval_figure(rb["models"], best_b_row["criterion"], te, OUT)
multiclass_confusion_figure(tem.y_mc, p_m, f"Πολυκλασική, {best_m_row['features']} ({best_m_row['criterion']})", OUT)
plot_importance(best_b, cols_b, OUT, "11_importance_binary", "Σημαντικότητα χαρακτηριστικών (δυαδική)")
plot_importance(best_m, cols_m, OUT, "12_importance_multiclass", "Σημαντικότητα χαρακτηριστικών (πολυκλασική)")
