# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 1: Διερευνητική ανάλυση δεδομένων (EDA) του AI4I 2020.

Το αρχείο χωρίζεται σε κελιά (# %%), που εκτελούνται ένα ένα στο Spyder με Ctrl+Enter,
με working directory τον φάκελο scripts/. Τα γραφήματα σώζονται στο results/figures/.
"""

# %% 0. Ρύθμιση: προσθήκη του φακέλου scripts/ στη διαδρομή αναζήτησης πακέτων
import sys
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import json
import pandas as pd
from ai4i.config import RESULTS
from ai4i.data import label_report, load_data, prepare
from ai4i.plots import eda

pd.set_option("display.width", 140)

# %% 1. Φόρτωση δεδομένων
# Δοκιμάζει πρώτα το ucimlrepo (UCI id=601). Αν δεν υπάρχει ίντερνετ, διαβάζει το data/ai4i2020.csv.
raw, source = load_data(None)
print("Πηγή:", source)
print(raw.shape)          # 10.000 γραμμές, 14 στήλες
raw.head()

# %% 2. Προεπεξεργασία: μετονομασία στηλών, κωδικοποίηση Type, παράγωγα χαρακτηριστικά
#   dT_K         = T διεργασίας - T αέρα      (θερμική απαγωγή, σχετίζεται με HDF)
#   power_W      = Ροπή * 2*pi*n/60           (μηχανική ισχύς, σχετίζεται με PWF)
#   strain_minNm = Φθορά * Ροπή               (καταπόνηση, σχετίζεται με OSF)
df = prepare(raw)
df[["type", "air_K", "proc_K", "rpm", "torque_Nm", "wear_min", "dT_K", "power_W", "strain_minNm"]].describe().round(2)

# %% 3. Έλεγχος ετικετών: πόσες βλάβες, ασυνέπειες, πολλαπλοί τύποι
rep = label_report(df)
print(json.dumps(rep, indent=2, ensure_ascii=False))
# Αναμενόμενα: 339 βλάβες (3,4%), HDF 115, OSF 98, PWF 95, TWF 46, RNF 19,
# 9 βλάβες χωρίς τύπο, 18 RNF με failure=0, 24 γραμμές με >1 τύπο.

# %% 4. Ποσοστό βλάβης ανά τύπο προϊόντος (L / M / H)
df.groupby("type")["failure"].agg(["count", "sum", "mean"]).rename(index={0: "L", 1: "M", 2: "H"})

# %% 5. Γραφήματα EDA (01-06) και πίνακας περιγραφικών στατιστικών σε LaTeX
(RESULTS / "tables").mkdir(parents=True, exist_ok=True)
eda(df, RESULTS, rep)
print("Σώθηκαν στο", RESULTS / "figures")
