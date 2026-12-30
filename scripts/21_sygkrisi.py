# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 21: Σύγκριση των δέντρων απόφασης με άλλα μοντέλα (και στα δύο datasets).

  * Μοντέλα: Baseline, Δέντρο gini/entropy, Random Forest, Gradient Boosting, Logistic Regression, kNN
  * Επαναλαμβανόμενη CV 5 x 5-fold, ίδια folds για όλα (AI4I: stratified, Hydraulic: ομαδοποιημένη)
  * Στατιστικός έλεγχος: corrected resampled t-test (Nadeau & Bengio, 2003)
Όλο το βήμα θέλει ~5 λεπτά (κελί 2). Με REPEATS = 1 γίνεται γρήγορη δοκιμή.
"""

# %% 0. Ρύθμιση
import sys
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import warnings
import pandas as pd
from ai4i.config import RESULTS
from sygkrisi.compare import evaluate, make_models, pairwise_tests, summarize
from sygkrisi.plots import plot_accuracy_vs_interpretability, plot_comparison
from sygkrisi.tasks import tasks, tree_params

warnings.filterwarnings("ignore")          # π.χ. ConvergenceWarning της Logistic Regression
pd.set_option("display.width", 200)
OUT = RESULTS / "sygkrisi"
REPEATS = 5

# %% 1. Ποια μοντέλα συγκρίνουμε
make_models({"max_depth": 5})

# %% 2. Αξιολόγηση σε όλες τις εργασίες (~5 λεπτά)
scores = pd.concat([evaluate(make_models(tree_params(ds, task)), X, y, avg, g, n_repeats=REPEATS,
                             dataset=ds, task=task)
                    for ds, task, X, y, avg, g in tasks()], ignore_index=True)

# %% 3. Συγκεντρωτικός πίνακας: μέσο F1 ανά μοντέλο και εργασία
summary = summarize(scores)
summary.pivot_table(index="model", columns=["dataset", "task"], values="f1_mean", observed=True).round(3)

# %% 4. Σχήματα S01 (όλα τα μοντέλα) και S02 (δέντρο vs Random Forest)
plot_comparison(summary, OUT)
plot_accuracy_vs_interpretability(summary, OUT)

# %% 5. Στατιστικοί έλεγχοι: είναι οι διαφορές σημαντικές;
# p < 0.05 -> η διαφορά δεν οφείλεται (πιθανότατα) στην τύχη του χωρισμού των δεδομένων
pairwise_tests(scores).round(4)
