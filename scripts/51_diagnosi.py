# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 51: Διάγνωση μίας μέτρησης με το ερμηνεύσιμο δέντρο του AI4I 2020.

Είσοδος είναι οι έξι μετρήσεις. Έξοδος είναι ο πιθανός τύπος βλάβης και η διαδρομή στο δέντρο που οδήγησε σε αυτόν.

    python 51_diagnosi.py --type L --air 302.0 --proc 310.5 --rpm 1370 --torque 44.4 --wear 85
"""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import DATA_CSV, ENG, SEED
from ai4i.data import load_data, prepare, split

NAMES = {"type": "Τύπος", "air_K": "T αέρα", "proc_K": "T διεργασίας", "rpm": "Στροφές", "torque_Nm": "Ροπή",
         "wear_min": "Φθορά", "dT_K": "ΔT", "power_W": "Ισχύς", "strain_minNm": "Φθορά×Ροπή"}


def main():
    """Διαβάζει τις μετρήσεις από τη γραμμή εντολών και τυπώνει τη διαδρομή στο δέντρο και τη διάγνωση."""
    ap = argparse.ArgumentParser(description="Διάγνωση βλάβης με κανόνες IF-THEN")
    ap.add_argument("--type", choices=list("LMH"), required=True)
    for a in ("air", "proc", "rpm", "torque", "wear"):
        ap.add_argument(f"--{a}", type=float, required=True)
    a = ap.parse_args()

    # Το ερμηνεύσιμο δέντρο του βήματος 3: εντροπία, βάθος 4, μόνο στο σύνολο εκπαίδευσης
    trm = split(prepare(load_data(DATA_CSV)[0]))[3]
    clf = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED).fit(trm[ENG], trm["y_mc"])

    # Η μέτρηση με τα παράγωγα χαρακτηριστικά, στη σειρά των στηλών της εκπαίδευσης
    x = pd.DataFrame([{"type": "LMH".index(a.type), "air_K": a.air, "proc_K": a.proc, "rpm": a.rpm,
                       "torque_Nm": a.torque, "wear_min": a.wear, "dT_K": a.proc - a.air,
                       "power_W": a.torque * a.rpm * 2 * math.pi / 60, "strain_minNm": a.wear * a.torque}])[ENG]
    print(f"ΔT = {x.dT_K[0]:.1f} K | Ισχύς = {x.power_W[0]:.0f} W | Φθορά×Ροπή = {x.strain_minNm[0]:.0f} min·Nm")
    print("Διαδρομή στο δέντρο:")
    t, path = clf.tree_, clf.decision_path(x).indices
    for i, n in enumerate(path[:-1], 1):
        f, thr = ENG[t.feature[n]], t.threshold[n]
        left = path[i] == t.children_left[n]
        if f == "type":
            print(f"  {i}. Τύπος {'=' if left else '≠'} L")
        else:
            print(f"  {i}. {NAMES[f]} = {x[f][0]:.1f} {'≤' if left else '>'} {thr:.1f}" if abs(thr) > 100
                  else f"  {i}. {NAMES[f]} = {x[f][0]:.2f} {'≤' if left else '>'} {thr:.2f}")
    # Support και confidence από τα δείγματα εκπαίδευσης που καταλήγουν στο ίδιο φύλλο
    y = clf.predict(x)[0]
    leaf = trm["y_mc"][clf.apply(trm[ENG]) == path[-1]]
    print(f"Διάγνωση: {'καμία βλάβη' if y == 'NoFailure' else y}  "
          f"[support={len(leaf)}, confidence={(leaf == y).mean():.3f}]")


if __name__ == "__main__":
    main()
