"""Σταθερές: ονόματα στηλών, σύνολα χαρακτηριστικών, κατώφλια παραγωγής, χρώματα."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

SEED = 42
ROOT = Path(__file__).resolve().parent.parent   # ο φάκελος scripts/
DATA_CSV = ROOT / "data" / "ai4i2020.csv"
RESULTS = ROOT / "results"

# Αρχικά ονόματα στηλών -> σύντομα ονόματα
RENAME = {
    "Type": "type",
    "Air temperature [K]": "air_K",
    "Process temperature [K]": "proc_K",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_Nm",
    "Tool wear [min]": "wear_min",
    "Machine failure": "failure",
}
# Τύποι βλάβης και σύνολα χαρακτηριστικών (αρχικά, παράγωγα)
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
RAW = ["type", "air_K", "proc_K", "rpm", "torque_Nm", "wear_min"]
DERIVED = ["dT_K", "power_W", "strain_minNm"]
ENG = RAW + DERIVED
FEATURE_SETS = {"raw": RAW, "engineered": ENG}

# Ετικέτες για γραφήματα / πίνακες
LABEL = {
    "type": "Τύπος (L=0, M=1, H=2)", "air_K": "T αέρα [K]", "proc_K": "T διεργασίας [K]",
    "rpm": "Στροφές n [rpm]", "torque_Nm": "Ροπή [Nm]", "wear_min": "Φθορά εργαλείου [min]",
    "dT_K": "ΔT [K]", "power_W": "Ισχύς P [W]", "strain_minNm": "Φθορά·Ροπή [min·Nm]",
}
# Κατώφλια με τα οποία δημιουργήθηκαν οι ετικέτες (Matzka 2020, UCI dataset description)
TRUE_THRESHOLDS = [
    ("HDF", "dT_K", "< 8.6", 8.6),
    ("HDF", "rpm", "< 1380", 1380.0),
    ("PWF", "power_W", "< 3500", 3500.0),
    ("PWF", "power_W", "> 9000", 9000.0),
    ("OSF", "strain_minNm", "> 11000 (L)", 11000.0),
    ("OSF", "strain_minNm", "> 12000 (M)", 12000.0),
    ("OSF", "strain_minNm", "> 13000 (H)", 13000.0),
    ("TWF", "wear_min", "τυχαία στο [200, 240]", 200.0),
]
# Προτεραιότητα για γραμμές με πολλαπλούς τύπους βλάβης (βλ. data.multiclass_label)
PRIORITY = ["HDF", "PWF", "OSF", "TWF"]
CLASSES_MC = ["NoFailure"] + PRIORITY

# Χρώματα: σταθερή κατηγορική σειρά, γκρι για "χωρίς βλάβη"
C_NONE = "#bdbdbd"
C = {"HDF": "#257de0", "PWF": "#f47230", "OSF": "#00b894", "TWF": "#6a4ce2",
     "raw": "#9e9e9e", "engineered": "#257de0", "gini": "#257de0", "entropy": "#f47230",
     "fail": "#ec4647"}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.bbox": "tight", "figure.dpi": 110,
})


