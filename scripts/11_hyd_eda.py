# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 11: EDA του 2ου συνόλου, Condition Monitoring of Hydraulic Systems (UCI id 447).

Υδραυλικό σύστημα δοκιμών (Helwig et al., 2015): 2.205 κύκλοι των 60 s, 17 αισθητήρες,
4 εξαρτήματα με διαβαθμισμένη κατάσταση (ψύκτης, βαλβίδα, αντλία, συσσωρευτής).
Τα σχήματα σώζονται στο results/hydraulic/figures/.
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
from ai4i.config import RESULTS
from hydraulic.analysis import COMPONENTS, plot_class_counts, plot_conditions_timeline, plot_top_feature, runs
from hydraulic.data import SENSORS, feature_columns, load_features

pd.set_option("display.width", 160)
OUT = RESULTS / "hydraulic"

# %% 1. Φόρτωση χαρακτηριστικών
# Το data/hydraulic_features.csv έχει ήδη υπολογισμένα στατιστικά ανά κύκλο.
# Με load_features(rebuild=True) υπολογίζονται από τα ακατέργαστα σήματα (λήψη ~70 MB από το UCI).
df = load_features()
X_cols = feature_columns(df)
print(df.shape, "| χαρακτηριστικά:", len(X_cols))
df.head()

# %% 2. Οι αισθητήρες
pd.DataFrame(SENSORS, index=["Μονάδα", "Hz", "Περιγραφή"]).T

# %% 3. Τα χαρακτηριστικά ανά αισθητήρα
# Για κάθε αισθητήρα και κύκλο: mean, std, min, max, slope (γραμμική τάση μέσα στον κύκλο).
# 17 αισθητήρες x 5 στατιστικά = 85 χαρακτηριστικά. Π.χ. PS1_mean = μέση πίεση PS1 στον κύκλο.
df[[c for c in X_cols if c.startswith("PS1_")]].describe().round(2)

# %% 4. Κατανομή καταστάσεων ανά εξάρτημα (σχήμα H02)
for t in COMPONENTS:
    print(t, df[t].value_counts().sort_index().to_dict())
plot_class_counts(df, OUT)

# %% 5. Τα δεδομένα είναι σε μπλοκ (σχήμα H01)
# Οι καταστάσεις άλλαζαν με προγραμματισμένη σειρά: συνεχόμενοι κύκλοι έχουν την ίδια κατάσταση.
# Συνέπεια: ένα τυχαίο train/test split δίνει υπεραισιόδοξα αποτελέσματα -> ομαδοποιημένη CV (βήμα 12).
g = runs(df)
print("Μπλοκ (runs):", g.nunique(), "| τυπικό μήκος:", g.value_counts().median(), "κύκλοι")
plot_conditions_timeline(df, OUT)

# %% 6. Ένα χαρακτηριστικό ανά εξάρτημα που ξεχωρίζει τις καταστάσεις (σχήμα H03)
plot_top_feature(df, {"cooler": "TS4_mean", "valve": "PS2_slope", "pump": "SE_mean", "accumulator": "TS4_mean"}, OUT)
