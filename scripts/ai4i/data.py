"""Φόρτωση δεδομένων, παράγωγα χαρακτηριστικά, κανόνας ετικετών, χωρισμός train/test."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CLASSES_MC, DATA_CSV, MODES, PRIORITY, RENAME, SEED

def load_data(csv: Path | None) -> tuple[pd.DataFrame, str]:
    """Πρώτα το τοπικό CSV αν δόθηκε, αλλιώς ucimlrepo, αλλιώς data/ai4i2020.csv."""
    if csv is None:
        try:
            from ucimlrepo import fetch_ucirepo
            d = fetch_ucirepo(id=601)
            df = d.data.original.copy()
            return df, "ucimlrepo (UCI id=601)"
        except Exception as e:  # δίκτυο / proxy / λείπει το πακέτο
            print(f"[load] ucimlrepo απέτυχε ({type(e).__name__}), χρήση τοπικού CSV", file=sys.stderr)
            csv = DATA_CSV
    df = pd.read_csv(csv, encoding="utf-8-sig")
    return df, f"CSV: {csv}"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """
    Μετονομάζει τις στήλες, κωδικοποιεί τον τύπο προϊόντος και προσθέτει τα παράγωγα χαρακτηριστικά.

    Εγείρει ValueError αν λείπει κάποια από τις απαραίτητες στήλες.
    """
    # Το CSV του UCI έχει μονάδες στα ονόματα ("Torque [Nm]"), ενώ το ucimlrepo όχι ("Torque").
    # Η αντιστοίχιση γίνεται με βάση το όνομα χωρίς μονάδες και χωρίς κεφαλαία/κενά.
    key = lambda c: re.sub(r"\s*\[.*?\]", "", str(c)).strip().lower()
    by_key = {key(k): v for k, v in RENAME.items()}
    df = df.rename(columns={c: by_key[key(c)] for c in df.columns if key(c) in by_key}).copy()
    missing = set(RENAME.values()) | set(MODES)
    missing -= set(df.columns)
    if missing:
        raise ValueError(f"Λείπουν στήλες: {missing}")
    # Οι UDI και Product ID είναι αναγνωριστικά: δεν μπαίνουν στο X.
    df["type"] = df["type"].map({"L": 0, "M": 1, "H": 2}).astype(int)
    # Παράγωγα χαρακτηριστικά με φυσική σημασία
    df["dT_K"] = df["proc_K"] - df["air_K"]                       # θερμική διαφορά
    df["power_W"] = df["torque_Nm"] * df["rpm"] * 2 * np.pi / 60  # P = T·ω
    df["strain_minNm"] = df["wear_min"] * df["torque_Nm"]         # μηχανική καταπόνηση
    return df


# --------------------------------------------------------------------------------------
# Ετικέτες
# --------------------------------------------------------------------------------------
def label_report(df: pd.DataFrame) -> dict:
    """Έλεγχος συνέπειας των ετικετών: πλήθος βλαβών, τύποι, αντιφάσεις και πολλαπλοί τύποι ανά γραμμή."""
    n_modes = df[MODES].sum(axis=1)
    return {
        "rows": int(len(df)),
        "machine_failure": int(df["failure"].sum()),
        "failure_rate": round(float(df["failure"].mean()), 4),
        "mode_counts": {m: int(df[m].sum()) for m in MODES},
        "failure1_no_mode": int(((df["failure"] == 1) & (n_modes == 0)).sum()),
        "failure0_with_mode": int(((df["failure"] == 0) & (n_modes > 0)).sum()),
        "failure0_with_RNF": int(((df["failure"] == 0) & (df["RNF"] == 1)).sum()),
        "rows_multiple_modes": int((n_modes > 1).sum()),
        "multi_mode_combinations": (df.loc[n_modes > 1, MODES]
                                    .apply(lambda r: "+".join(m for m in MODES if r[m]), axis=1)
                                    .value_counts().to_dict()),
    }


def multiclass_label(df: pd.DataFrame, multi: str) -> pd.Series:
    """
    Κανόνας ετικέτας τύπου βλάβης:
      * failure = 0                        -> NoFailure (και οι 18 γραμμές με RNF=1, failure=0)
      * failure = 1 χωρίς τύπο (9 γραμμές) -> 'Unknown', εξαιρούνται από το multiclass
      * RNF: τυχαία βλάβη (p=0.1%), καμία γραμμή μόνο με RNF και failure=1 -> αγνοείται
      * πολλοί τύποι (24 γραμμές)          -> priority: HDF > PWF > OSF > TWF
                                              ή drop: εξαιρούνται
    """
    y = pd.Series("NoFailure", index=df.index, dtype=object)
    fail = df["failure"] == 1
    det = df[PRIORITY]
    n = det.sum(axis=1)
    y[fail & (n == 0)] = "Unknown"
    for m in reversed(PRIORITY):  # το τελευταίο που γράφεται είναι το υψηλότερης προτεραιότητας
        y[fail & (df[m] == 1)] = m
    if multi == "drop":
        y[fail & (n > 1)] = "Multiple"
    return y



def split(df: pd.DataFrame, multi: str = "priority"):
    """Προσθέτει y_bin / y_mc και κάνει έναν κοινό stratified χωρισμό 80/20."""
    df = df.copy()
    df["y_bin"] = df["failure"].astype(int)
    df["y_mc"] = multiclass_label(df, multi)
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=df["y_mc"])
    tr, te = df.loc[idx_tr], df.loc[idx_te]
    ok = lambda d: d[d["y_mc"].isin(CLASSES_MC)]
    return df, tr, te, ok(tr), ok(te)
