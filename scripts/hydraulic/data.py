"""
Φόρτωση του Condition Monitoring of Hydraulic Systems (Helwig, Pignanelli & Schütze, 2015)
και εξαγωγή χαρακτηριστικών ανά κύκλο λειτουργίας.

Τα ακατέργαστα δεδομένα είναι 17 αρχεία .txt (ένα ανά αισθητήρα), με 2.205 γραμμές (κύκλοι των 60 s)
και τόσες στήλες όσα τα δείγματα του κύκλου (100 Hz -> 6000, 10 Hz -> 600, 1 Hz -> 60),
και το profile.txt με την κατάσταση των εξαρτημάτων.

Επειδή τα ακατέργαστα είναι ~650 MB, περιλαμβάνεται έτοιμο το data/hydraulic_features.csv
(στατιστικά ανά κύκλο). Αν λείπει, υπολογίζεται από τα ακατέργαστα (data/hydraulic_raw/),
που κατεβαίνουν αυτόματα από το UCI αν δεν υπάρχουν.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT / "data" / "hydraulic_features.csv"
RAW_DIR = ROOT / "data" / "hydraulic_raw"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"

# Αισθητήρας -> (μονάδα, συχνότητα δειγματοληψίας Hz, περιγραφή)
SENSORS = {
    "PS1": ("bar", 100, "Πίεση 1"), "PS2": ("bar", 100, "Πίεση 2"), "PS3": ("bar", 100, "Πίεση 3"),
    "PS4": ("bar", 100, "Πίεση 4"), "PS5": ("bar", 100, "Πίεση 5"), "PS6": ("bar", 100, "Πίεση 6"),
    "EPS1": ("W", 100, "Ισχύς κινητήρα"),
    "FS1": ("l/min", 10, "Ροή 1"), "FS2": ("l/min", 10, "Ροή 2"),
    "TS1": ("°C", 1, "Θερμοκρασία 1"), "TS2": ("°C", 1, "Θερμοκρασία 2"),
    "TS3": ("°C", 1, "Θερμοκρασία 3"), "TS4": ("°C", 1, "Θερμοκρασία 4"),
    "VS1": ("mm/s", 1, "Δόνηση"),
    "CE": ("%", 1, "Απόδοση ψύξης (εικονικός)"), "CP": ("kW", 1, "Ισχύς ψύξης (εικονικός)"),
    "SE": ("%", 1, "Συντελεστής απόδοσης (εικονικός)"),
}
STATS = ["mean", "std", "min", "max", "slope"]

# Στόχοι: εξάρτημα -> {τιμή στο profile.txt: ετικέτα}
TARGETS = {
    "cooler": {3: "3% (σχεδόν αστοχία)", 20: "20% (μειωμένη)", 100: "100% (πλήρης)"},
    "valve": {73: "73% (σχεδόν αστοχία)", 80: "80% (σοβαρή καθυστ.)", 90: "90% (μικρή καθυστ.)",
              100: "100% (άριστη)"},
    "pump": {2: "2 (σοβαρή διαρροή)", 1: "1 (ασθενής διαρροή)", 0: "0 (καμία διαρροή)"},
    "accumulator": {90: "90 bar (σχεδόν αστοχία)", 100: "100 bar (σοβαρά μειωμένη)",
                    115: "115 bar (ελαφρώς μειωμένη)", 130: "130 bar (άριστη)"},
}
TARGET_TITLE = {"cooler": "Ψύκτης", "valve": "Βαλβίδα", "pump": "Αντλία (εσωτ. διαρροή)",
                "accumulator": "Υδραυλικός συσσωρευτής"}
TARGET_SHORT = {"cooler": "Ψύκτης", "valve": "Βαλβίδα", "pump": "Αντλία", "accumulator": "Συσσωρευτής"}
PROFILE_COLS = ["cooler", "valve", "pump", "accumulator", "stable"]


def download_raw(dest: Path = RAW_DIR) -> Path:
    """Κατεβάζει το zip του UCI (~70 MB) και το αποσυμπιέζει στο data/hydraulic_raw/."""
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[hydraulic] Λήψη από {UCI_ZIP} ...")
    with urllib.request.urlopen(UCI_ZIP, timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in z.namelist():
        if name.endswith(".txt"):
            (dest / Path(name).name).write_bytes(z.read(name))
    return dest


def extract_features(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Για κάθε αισθητήρα και κάθε κύκλο: μέση τιμή, τυπική απόκλιση, ελάχιστο, μέγιστο και κλίση
    (γραμμική τάση μέσα στον κύκλο, σε μονάδα/s). Ονόματα στηλών: <αισθητήρας>_<στατιστικό>, π.χ. PS1_mean.
    """
    if not (raw_dir / "profile.txt").exists():
        download_raw(raw_dir)
    feats = {}
    for s, (_, hz, _) in SENSORS.items():
        x = np.loadtxt(raw_dir / f"{s}.txt")
        t = np.arange(x.shape[1]) / hz
        tc = t - t.mean()
        feats[f"{s}_mean"] = x.mean(axis=1)
        feats[f"{s}_std"] = x.std(axis=1)
        feats[f"{s}_min"] = x.min(axis=1)
        feats[f"{s}_max"] = x.max(axis=1)
        feats[f"{s}_slope"] = (x - x.mean(axis=1, keepdims=True)) @ tc / (tc @ tc)
        print(f"[hydraulic] {s}: {x.shape}")
    df = pd.DataFrame(feats).round(5)
    prof = pd.read_csv(raw_dir / "profile.txt", sep="\t", header=None, names=PROFILE_COLS)
    df = pd.concat([df, prof], axis=1)
    df.insert(0, "cycle", np.arange(1, len(df) + 1))
    return df


def load_features(rebuild: bool = False) -> pd.DataFrame:
    """Διαβάζει το έτοιμο CSV χαρακτηριστικών, ή το φτιάχνει από τα ακατέργαστα δεδομένα."""
    if FEATURES_CSV.exists() and not rebuild:
        return pd.read_csv(FEATURES_CSV)
    df = extract_features()
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV, index=False)
    return df


def feature_columns(df: pd.DataFrame, stats=STATS) -> list[str]:
    """Ονόματα των στηλών που είναι χαρακτηριστικά, δηλαδή έχουν μορφή <αισθητήρας>_<στατιστικό>."""
    return [c for c in df.columns if "_" in c and c.split("_", 1)[1] in stats]


def label(df: pd.DataFrame, target: str) -> pd.Series:
    """Περιγραφική ετικέτα της κατάστασης ενός εξαρτήματος για κάθε κύκλο."""
    return df[target].map(TARGETS[target])
