# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 61: Αναλύσεις ευστάθειας, ευαισθησίας και αισθητήρων.

    python 61_prosthetes_analyseis.py            # όλες οι αναλύσεις
    python 61_prosthetes_analyseis.py a b        # μόνο ορισμένες ομάδες

Ομάδες: a, k = AI4I (ευστάθεια, χωρισμοί, κανόνες) b, b2 = AI4I (χαρακτηριστικά, μάθηση)
        c = AI4I (κόστος, θόρυβος, σημαντικότητα, διασπάσεις ρίζας, κλάδεμα)
        d = Hydraulic (αισθητήρες)       e, f, g = Hydraulic (λάθη, μάθηση, τυποποίηση, επιλογή αισθητήρα)
Τα αποτελέσματα γράφονται ως CSV στο results/prostheta/.
"""
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier as DT

from ai4i.config import DATA_CSV, DERIVED, ENG, RAW, RESULTS, SEED
from ai4i.data import load_data, prepare, split
from hydraulic.analysis import runs
from hydraulic.data import SENSORS, TARGETS, feature_columns, load_features

warnings.filterwarnings("ignore")
OUT = RESULTS / "prostheta"
OUT.mkdir(parents=True, exist_ok=True)
full, tr, te, trm, tem = split(prepare(load_data(DATA_CSV)[0]))
BEST = dict(criterion="gini", max_depth=5, random_state=SEED)          # καλύτερο δυαδικό δέντρο
COMPACT = dict(criterion="entropy", max_depth=4, random_state=SEED)    # ερμηνεύσιμο πολυκλασικό δέντρο


def write(rows, name):
    """Γράφει τα αποτελέσματα στο results/prostheta/<name>.csv, τα τυπώνει και επιστρέφει τον πίνακα."""
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f"{name}.csv", index=False)
    print(f"\n== {name}\n{t.round(4).to_string()}", flush=True)
    return t


def splits_of(clf, cols):
    """Λίστα (χαρακτηριστικό, κατώφλι) για όλους τους εσωτερικούς κόμβους, με πρώτη τη ρίζα."""
    t = clf.tree_
    return [(cols[t.feature[n]], t.threshold[n]) for n in range(t.node_count) if t.children_left[n] != -1]


# ------------------------------------------------------------------------- a
def a():
    """Ευστάθεια στο AI4I: κατώφλια και ρίζα σε δείγματα bootstrap, απόδοση σε 100 διαχωρισμούς 80/20."""
    # Ευστάθεια κατωφλίων: 500 δείγματα bootstrap του συνόλου εκπαίδευσης
    TRUE = [("HDF: ΔT", "dT_K", 8.6), ("HDF: n", "rpm", 1380), ("PWF: P κάτω", "power_W", 3500),
            ("PWF: P άνω", "power_W", 9000), ("OSF: S, τύπος L", "strain_minNm", 11000),
            ("OSF: S, τύπος M", "strain_minNm", 12000), ("OSF: S, τύπος H", "strain_minNm", 13000)]
    rng = np.random.RandomState(SEED)
    got = {k[0]: [] for k in TRUE}; root = []; f1 = []
    for _ in range(500):
        b = trm.iloc[rng.randint(0, len(trm), len(trm))]
        clf = DT(**COMPACT).fit(b[ENG], b.y_mc)
        s = splits_of(clf, ENG); root.append(s[0])
        f1.append(f1_score(tem.y_mc, clf.predict(tem[ENG]), average="macro"))
        for name, f, v in TRUE:
            # Το κατώφλι του δέντρου που βρίσκεται πιο κοντά στο γνωστό όριο
            c = [t for g, t in s if g == f]
            got[name].append(min(c, key=lambda t: abs(t - v)) if c else np.nan)
    rows = []
    for name, f, v in TRUE:
        x = np.array(got[name]); e = np.abs(x - v) / v
        rows.append({"όριο": name, "πραγματικό": v, "εμφανίζεται": np.mean(~np.isnan(x)), "διάμεσος": np.nanmedian(x),
                     "p2.5": np.nanpercentile(x, 2.5), "p97.5": np.nanpercentile(x, 97.5), "εντός 1%": np.mean(e <= .01)})
    write(rows, "bootstrap_katwflia")
    pd.DataFrame(got).to_csv(OUT / "bootstrap_times.csv", index=False)
    r = pd.DataFrame(root, columns=["f", "t"])
    write([{"χαρακτηριστικό ρίζας": k, "ποσοστό": v} for k, v in r.f.value_counts(normalize=True).items()], "bootstrap_riza")
    write([{"macro-F1 μέση": np.mean(f1), "p2.5": np.percentile(f1, 2.5), "p97.5": np.percentile(f1, 97.5)}], "bootstrap_f1")
    # 100 διαφορετικοί διαχωρισμοί 80/20, ίδιες ρυθμίσεις
    rows = []
    for s in range(100):
        i, j = train_test_split(full.index, test_size=.2, random_state=s, stratify=full.y_mc)
        A, B = full.loc[i], full.loc[j]
        for fs, cols, cfg in (("αρχικά", RAW, dict(criterion="gini", min_samples_leaf=5, random_state=SEED)), ("παράγωγα", ENG, BEST)):
            p = DT(**cfg).fit(A[cols], A.y_bin).predict(B[cols])
            rows.append({"split": s, "χαρακτ.": fs, "f1": f1_score(B.y_bin, p), "precision": precision_score(B.y_bin, p), "recall": recall_score(B.y_bin, p)})
        # Πρόβλεψη με τους γνωστούς κανόνες παραγωγής των βλαβών
        K = ((B.dT_K < 8.6) & (B.rpm < 1380)) | (B.power_W < 3500) | (B.power_W > 9000) | (B.strain_minNm > B.type.map({0: 11000, 1: 12000, 2: 13000}))
        rows.append({"split": s, "χαρακτ.": "κανόνες", "f1": f1_score(B.y_bin, K), "precision": precision_score(B.y_bin, K), "recall": recall_score(B.y_bin, K)})
    t = pd.DataFrame(rows); t.to_csv(OUT / "diaxwrismoi.csv", index=False)
    g = t.groupby("χαρακτ.")[["f1", "precision", "recall"]].describe(percentiles=[.05, .95]).stack(0, future_stack=True).reset_index()
    write(g, "diaxwrismoi_synopsi")
    w = t.pivot(index="split", columns="χαρακτ.", values="f1")
    print("παράγωγα > αρχικά σε", (w["παράγωγα"] > w["αρχικά"]).sum(), "/100· διάμεση απόσταση από κανόνες", (w["κανόνες"] - w["παράγωγα"]).median())


# ------------------------------------------------------------------------- b
def b():
    """Συμβολή των παράγωγων χαρακτηριστικών: F1 και recall ανά τύπο βλάβης για κάθε συνδυασμό τους."""
    # Συμβολή κάθε παράγωγου χαρακτηριστικού (βάθος με εσωτερική CV)
    combos = [()] + [(d,) for d in DERIVED] + [(DERIVED[0], DERIVED[1]), (DERIVED[0], DERIVED[2]), (DERIVED[1], DERIVED[2])] + [tuple(DERIVED)]
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(full, full.y_mc))
    rows = []
    for co in combos:
        cols = RAW + list(co); s = []; r = {m: [] for m in ("HDF", "PWF", "OSF")}; lv = []
        for i, j in cv:
            A, B = full.iloc[i], full.iloc[j]
            gs = GridSearchCV(DT(criterion="gini", random_state=SEED), {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [1, 5]},
                              scoring="f1", cv=StratifiedKFold(3, shuffle=True, random_state=SEED)).fit(A[cols], A.y_bin)
            p = gs.predict(B[cols]); s.append(f1_score(B.y_bin, p)); lv.append(gs.best_estimator_.get_n_leaves())
            for m in r: r[m].append(p[(B.y_mc == m).values].mean())
        rows.append({"παράγωγα": "+".join(co) or "κανένα", "f1": np.mean(s), "std": np.std(s, ddof=1), "φύλλα": np.median(lv), **{f"recall {m}": np.mean(v) for m, v in r.items()}})
    write(rows, "symvolh_xarakthristikwn")


def b2():
    """Καμπύλη μάθησης στο AI4I: F1 στο σύνολο ελέγχου ως προς το ποσοστό των δεδομένων εκπαίδευσης."""
    rows = []
    for frac in (.05, .1, .2, .3, .5, .7, 1.0):
        for s in range(20 if frac < 1 else 1):
            A = tr if frac == 1 else train_test_split(tr, train_size=frac, random_state=s, stratify=tr.y_bin)[0]
            for name, cols, clf in (("Δέντρο, αρχικά", RAW, DT(criterion="gini", min_samples_leaf=5, random_state=SEED)),
                                    ("Δέντρο, παράγωγα", ENG, DT(**BEST)),
                                    ("Random Forest, παράγωγα", ENG, RandomForestClassifier(100, random_state=SEED))):
                rows.append({"ποσοστό": frac, "n": len(A), "βλάβες": int(A.y_bin.sum()), "μοντέλο": name,
                             "f1": f1_score(te.y_bin, clf.fit(A[cols], A.y_bin).predict(te[cols]))})
    t = pd.DataFrame(rows); t.to_csv(OUT / "mathisi_ai4i_ola.csv", index=False)
    write(t.groupby(["μοντέλο", "n", "βλάβες"]).f1.agg(["mean", "std"]).reset_index(), "mathisi_ai4i")


# ------------------------------------------------------------------------- c
def c():
    """
    Αναλύσεις του δυαδικού δέντρου στο AI4I.

    Κόστος σφαλμάτων, θόρυβος μέτρησης, σημαντικότητα με αναδιάταξη, διασπάσεις της ρίζας,
    ακολουθία κλαδέματος και μέσες τιμές χαρακτηριστικών ανά τύπο βλάβης.
    """
    # Κόστος: βάρος της κλάσης «βλάβη» και προβλέψεις εκτός πτυχής στο σύνολο εκπαίδευσης
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED); rows = []; y = tr.y_bin
    for w in (1, 2, 5, 10, 20, 50, 100, 200):
        p = cross_val_predict(DT(**BEST, class_weight={0: 1, 1: w}), tr[ENG], y, cv=cv)
        tn, fp, fn, tp = confusion_matrix(y, p).ravel()
        rows.append({"βάρος": w, "TP": tp, "FN": fn, "FP": fp, "precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": f1_score(y, p),
                     **{f"κόστος r={r}": (r * fn + fp) for r in (1, 10, 50, 100, 200)}})
    write(rows, "kostos_varh")
    # Θόρυβος μέτρησης μόνο στο σύνολο ελέγχου (το δέντρο έχει εκπαιδευτεί σε καθαρά δεδομένα)
    clf, raw = DT(**BEST).fit(tr[ENG], y), DT(criterion="gini", min_samples_leaf=5, random_state=SEED).fit(tr[RAW], y)
    rng = np.random.RandomState(SEED); rows = []
    LV = [("θερμοκρασία", "K", s) for s in (0, .1, .2, .5, 1.0)] + [("ροπή", "%", s) for s in (1, 2, 5, 10)] + [("στροφές", "rpm", s) for s in (5, 10, 20, 50)]
    for k, u, s in LV:
        q = {"παράγωγα": [], "αρχικά": []}
        for _ in range(50):
            x = te.copy(); n = len(x)
            if k == "θερμοκρασία": x["air_K"] += rng.normal(0, s, n) if s else 0; x["proc_K"] += rng.normal(0, s, n) if s else 0
            if k == "ροπή": x["torque_Nm"] *= 1 + rng.normal(0, s / 100, n)
            if k == "στροφές": x["rpm"] = x["rpm"] + rng.normal(0, s, n)
            x["dT_K"] = x.proc_K - x.air_K; x["power_W"] = x.torque_Nm * x.rpm * 2 * np.pi / 60; x["strain_minNm"] = x.wear_min * x.torque_Nm
            q["παράγωγα"].append(f1_score(te.y_bin, clf.predict(x[ENG]))); q["αρχικά"].append(f1_score(te.y_bin, raw.predict(x[RAW])))
        rows.append({"μέγεθος": k, "μονάδα": u, "σ": s, **{f"f1 {a}": np.mean(v) for a, v in q.items()}, "std παράγωγα": np.std(q["παράγωγα"])})
    write(rows, "thoryvos")
    # Σημαντικότητα με αναδιάταξη στο σύνολο ελέγχου
    pi = permutation_importance(clf, te[ENG], te.y_bin, scoring="f1", n_repeats=100, random_state=SEED)
    write([{"χαρακτηριστικό": f, "gini": g, "αναδιάταξη": m, "std": s} for f, g, m, s in zip(ENG, clf.feature_importances_, pi.importances_mean, pi.importances_std)], "shmantikothta_anadiataksh")
    # Οι καλύτερες υποψήφιες διασπάσεις της ρίζας, ανά χαρακτηριστικό
    H = lambda p: 0 if p in (0, 1) else -(p * np.log2(p) + (1 - p) * np.log2(1 - p)); G = lambda p: 2 * p * (1 - p); rows = []
    for f in ENG:
        for nm, fn in (("εντροπία", H), ("Gini", G)):
            o = np.argsort(tr[f].values, kind="stable"); v, yy = tr[f].values[o], y.values[o]; cs = np.cumsum(yy); n = len(v); P = cs[-1]; best = (-1, None)
            for i in np.flatnonzero(np.diff(v) > 1e-9):
                nl = i + 1; g = fn(P / n) - nl / n * fn(cs[i] / nl) - (n - nl) / n * fn((P - cs[i]) / (n - nl))
                if g > best[0]: best = (g, (v[i] + v[i + 1]) / 2, nl, cs[i], n - nl, P - cs[i])
            rows.append({"χαρακτηριστικό": f, "κριτήριο": nm, "κέρδος": best[0], "κατώφλι": best[1], "n≤": best[2], "βλάβες≤": best[3], "n>": best[4], "βλάβες>": best[5]})
    write(rows, "diaspaseis_rizas")
    # Ακολουθία κλαδέματος του πλήρους δέντρου
    pa = DT(criterion="gini", random_state=SEED).cost_complexity_pruning_path(tr[ENG], y); rows = []
    for al in np.unique(pa.ccp_alphas.round(12)):
        m = DT(criterion="gini", random_state=SEED, ccp_alpha=max(al, 0)).fit(tr[ENG], y)
        rows.append({"alpha": al, "φύλλα": m.get_n_leaves(), "βάθος": m.get_depth(), "f1 train": f1_score(y, m.predict(tr[ENG])), "f1 test": f1_score(te.y_bin, m.predict(te[ENG]))})
    write(pd.DataFrame(rows).drop_duplicates("φύλλα", keep="last"), "akolouthia_kladematos")
    # Μέση τιμή κάθε χαρακτηριστικού ανά τύπο βλάβης
    write([{"χαρακτηριστικό": f, **{m: trm.loc[trm.y_mc == m, f].mean() for m in ("NoFailure", "HDF", "PWF", "OSF", "TWF")}} for f in ENG], "mesoi_ana_vlavh")


# Δεδομένα Hydraulic και υπερπαράμετροι του καλύτερου δέντρου κάθε εξαρτήματος
h = load_features(); X = feature_columns(h); grp = runs(h)
COMP = ("cooler", "valve", "pump", "accumulator")
q = pd.read_csv(RESULTS / "hydraulic" / "tables" / "hydraulic_model_comparison.csv").sort_values("cv_grouped_f1", ascending=False).groupby("component").head(1).set_index("component")


def tree(c):
    """Δέντρο απόφασης με τις καλύτερες υπερπαραμέτρους του εξαρτήματος c (πίνακας q)."""
    p = q.loc[c]
    return DT(criterion=p.criterion, max_depth=None if pd.isna(p.max_depth) else int(p.max_depth), min_samples_leaf=int(p.min_samples_leaf), random_state=SEED)


def folds(c, reps=3):
    """Διαχωρισμοί ομαδοποιημένης 5-πτυχης CV για το εξάρτημα c, με reps επαναλήψεις."""
    return [s for r in range(reps) for s in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(h, h[c], grp)]


def score(clf, cols, c, cv):
    """Macro-F1 σε κάθε fold του cv, με είσοδο τις στήλες cols και στόχο το εξάρτημα c."""
    return [f1_score(h[c].iloc[j], clf.fit(h[cols].iloc[i], h[c].iloc[i]).predict(h[cols].iloc[j]), average="macro", zero_division=0) for i, j in cv]


# ------------------------------------------------------------------------- d
def d():
    """Απόδοση στο Hydraulic ανά ομάδα αισθητήρων, ανά μεμονωμένο αισθητήρα και ανά στατιστικό μέγεθος."""
    F = lambda *s: [x for x in X if x.split("_")[0] in s]
    G = {"Όλοι": X, "Πιέσεις": F(*[f"PS{i}" for i in range(1, 7)]), "Θερμοκρασίες": F("TS1", "TS2", "TS3", "TS4"), "Παροχές": F("FS1", "FS2"),
         "Ισχύς κινητήρα": F("EPS1"), "Δόνηση": F("VS1"), "Εικονικοί": F("CE", "CP", "SE"), "Χωρίς εικονικούς": [x for x in X if x.split("_")[0] not in ("CE", "CP", "SE")]}
    CV = {c: folds(c) for c in COMP}
    write([{"ομάδα": g, "χαρακτ.": len(cols), **{c: np.mean(score(tree(c), cols, c, CV[c])) for c in COMP}} for g, cols in G.items()], "omades_aisthitirwn")
    write([{"αισθητήρας": s, **{c: np.mean(score(tree(c), F(s), c, CV[c])) for c in COMP}} for s in SENSORS], "enas_aisthitiras")
    write([{"στατιστικό": s, **{c: np.mean(score(tree(c), [x for x in X if x.endswith("_" + s)], c, CV[c])) for c in COMP}} for s in ("mean", "std", "min", "max", "slope")], "statistika")


# ------------------------------------------------------------------------- e
def e():
    """Είδος λαθών ανά εξάρτημα στο Hydraulic και καμπύλη μάθησης ως προς τα μπλοκ εκπαίδευσης."""
    # Λάθη μεταξύ γειτονικών και ακραίων καταστάσεων, από το άθροισμα των πινάκων σύγχυσης
    rows, det = [], []
    for c in COMP:
        cm = 0; lab = sorted(TARGETS[c])
        for i, j in folds(c, 5):
            cm = cm + confusion_matrix(h[c].iloc[j], tree(c).fit(h[X].iloc[i], h[c].iloc[i]).predict(h[X].iloc[j]), labels=lab)
        off = cm.sum() - np.trace(cm); adj = sum(cm[a, b] for a in range(len(lab)) for b in range(len(lab)) if abs(a - b) == 1)
        ext = cm[0, -1] + cm[-1, 0]
        rows.append({"εξάρτημα": c, "λάθη %": 100 * off / cm.sum(), "γειτονικά % λαθών": 100 * adj / off if off else np.nan, "ακραία % λαθών": 100 * ext / off if off else np.nan})
        for k, l in enumerate(lab):
            det.append({"εξάρτημα": c, "κατάσταση": l, "precision": cm[k, k] / cm[:, k].sum(), "recall": cm[k, k] / cm[k].sum(), **{f"→{m}": cm[k, m2] / cm[k].sum() for m2, m in enumerate(range(len(lab)))}})
    write(rows, "eidos_lathwn"); write(det, "ana_katastash")
    # Καμπύλη μάθησης ως προς το πλήθος των μπλοκ εκπαίδευσης
    rows = []
    for c in COMP:
        for fr in (.1, .2, .4, .6, .8, 1.0):
            s, nb = [], []
            for r, (i, j) in enumerate(folds(c, 3)):
                g = grp.iloc[i]; u = g.unique(); rng = np.random.RandomState(r); k = rng.permutation(u)[:max(4, int(round(fr * len(u))))]
                ii = i[np.isin(g, k)]; nb.append(len(k))
                s.append(f1_score(h[c].iloc[j], tree(c).fit(h[X].iloc[ii], h[c].iloc[ii]).predict(h[X].iloc[j]), average="macro", zero_division=0))
            rows.append({"εξάρτημα": c, "ποσοστό": fr, "μπλοκ": np.mean(nb), "f1": np.mean(s), "std": np.std(s, ddof=1)})
    write(rows, "mathisi_hydraulic")


def f():
    """Γενίκευση σε άγνωστη κατάσταση ψύκτη, με και χωρίς τυποποίηση, και ευστάθεια της ρίζας στο Hydraulic."""
    # Άγνωστη κατάσταση ψύκτη: τυποποίηση ανά κατάσταση ψύκτη, χωρίς χρήση των ετικετών του εξαρτήματος
    Z = h.copy(); Z[X] = h.groupby("cooler")[X].transform(lambda v: (v - v.mean()) / (v.std() + 1e-12)); rows = []
    for c in ("valve", "pump", "accumulator"):
        for m, clf in (("Δέντρο", tree(c)), ("Random Forest", RandomForestClassifier(300, random_state=SEED, n_jobs=2)),
                       ("Λογιστική παλινδρόμηση", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)))):
            for nm, D in (("απόλυτες", h), ("τυποποιημένες", Z)):
                v = [f1_score(D.loc[D.cooler == k, c], clf.fit(D.loc[D.cooler != k, X], D.loc[D.cooler != k, c]).predict(D.loc[D.cooler == k, X]), average="macro", zero_division=0) for k in (3, 20, 100)]
                rows.append({"εξάρτημα": c, "μοντέλο": m, "τιμές": nm, "3%": v[0], "20%": v[1], "100%": v[2], "μέση": np.mean(v)})
    write(rows, "typopoihsh_ana_psykth")
    # Ευστάθεια της ρίζας: bootstrap σε επίπεδο μπλοκ
    rows = []; u = grp.unique(); ix = {k: np.flatnonzero(grp.values == k) for k in u}
    for c in COMP:
        rng = np.random.RandomState(SEED); r = []
        for _ in range(200):
            i = np.concatenate([ix[k] for k in rng.choice(u, len(u))]); m = DT(criterion="gini", max_depth=1, random_state=SEED).fit(h[X].iloc[i], h[c].iloc[i])
            r.append((X[m.tree_.feature[0]], m.tree_.threshold[0]))
        r = pd.DataFrame(r, columns=["f", "t"]); vc = r.f.value_counts(normalize=True)
        for k in vc.index[:3]: rows.append({"εξάρτημα": c, "ρίζα": k, "ποσοστό": vc[k], "διάμεσο κατώφλι": r[r.f == k].t.median(), "p2.5": r[r.f == k].t.quantile(.025), "p97.5": r[r.f == k].t.quantile(.975), "διαφορετικά": len(vc)})
    write(rows, "bootstrap_riza_hydraulic")


def g():
    """Σύγκριση ενός μόνο αισθητήρα με όλους μαζί, με εμφωλευμένη CV για την επιλογή του αισθητήρα."""
    # Επιλογή ενός αισθητήρα μόνο από τα δεδομένα εκπαίδευσης (εμφωλευμένη CV), ώστε να μην ευνοείται ο καλύτερος εκ των υστέρων
    from sygkrisi.compare import corrected_ttest
    rows = []
    for c in COMP:
        one, al, pick = [], [], []
        for i, j in folds(c):
            A = h.iloc[i]; inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(A, A[c], grp.iloc[i])); best = (-1, None)
            for s in SENSORS:
                cols = [x for x in X if x.split("_")[0] == s]
                m = np.mean([f1_score(A[c].iloc[b], tree(c).fit(A[cols].iloc[a], A[c].iloc[a]).predict(A[cols].iloc[b]), average="macro", zero_division=0) for a, b in inner])
                if m > best[0]: best = (m, s)
            pick.append(best[1]); cols = [x for x in X if x.split("_")[0] == best[1]]
            one += score(tree(c), cols, c, [(i, j)]); al += score(tree(c), X, c, [(i, j)])
        dd, t, p = corrected_ttest(np.array(one), np.array(al), 4, 1); vc = pd.Series(pick).value_counts()
        rows.append({"εξάρτημα": c, "ένας αισθητήρας": np.mean(one), "όλοι": np.mean(al), "διαφορά": dd, "p": p, "επιλογές": " ".join(f"{k}:{v}" for k, v in vc.items())})
    write(rows, "emfwleymenh_epilogh")


def k():
    """Έλεγχος κανόνων στο σύνολο ελέγχου, δέντρα της βαλβίδας με τον PS2, κατάταξη και νίκες των μοντέλων ανά fold."""
    # Οι κανόνες του ερμηνεύσιμου δέντρου στο σύνολο ελέγχου
    from ai4i.rules import extract_rules
    clf = DT(**COMPACT).fit(trm[ENG], trm.y_mc)
    a1, b1 = extract_rules(clf, ENG, trm[ENG], trm.y_mc), extract_rules(clf, ENG, tem[ENG], tem.y_mc)
    write(a1.merge(b1, on=["IF", "THEN"], how="left", suffixes=("_train", "_test")), "kanones_elegxos")
    # Ερμηνεύσιμο δέντρο της βαλβίδας μόνο με τον PS2, για διάφορα βάθη
    F = [x for x in X if x.startswith("PS2_")]; cv = folds("valve", 5); rows = []
    for name, cols in (("PS2", F), ("PS2 κλίση", ["PS2_slope"]), ("όλοι", X)):
        for dp in (2, 3, 4, 5, 6):
            v = score(DT(criterion="gini", max_depth=dp, min_samples_leaf=10, random_state=SEED), cols, "valve", cv)
            rows.append({"χαρακτηριστικά": name, "βάθος": dp, "f1": np.mean(v), "std": np.std(v, ddof=1)})
    write(rows, "valvida_ps2")
    m = DT(criterion="gini", max_depth=3, min_samples_leaf=10, random_state=SEED).fit(h[F], h.valve)
    r = extract_rules(m, F, h[F], h.valve); write(r, "valvida_ps2_kanones")
    # Μέση κατάταξη και πλήθος νικών κάθε μοντέλου στα ίδια folds
    s = pd.read_csv(RESULTS / "sygkrisi" / "tables" / "fold_scores.csv"); s = s[s.model != "Baseline"]
    s["rank"] = s.groupby(["dataset", "task", "fold"]).f1.rank(ascending=False)
    write(s.groupby(["dataset", "task", "model"])["rank"].mean().unstack().reset_index(), "mesh_katataxh")
    s["win"] = s.groupby(["dataset", "task", "fold"]).f1.transform("max") == s.f1
    write(s.groupby(["dataset", "task", "model"]).win.sum().unstack().reset_index(), "nikes_folds")


if __name__ == "__main__":
    for part in sys.argv[1:] or ("a", "b", "b2", "c", "d", "e", "f", "g", "k"):
        globals()[part]()
