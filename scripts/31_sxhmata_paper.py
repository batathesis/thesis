# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 31: Σχήματα του επιστημονικού άρθρου σε μέγεθος εκτύπωσης (στήλη IEEE ≈ 3,5 in, πλήρες πλάτος ≈ 7 in).

Χρησιμοποιεί μέγεθος γραμμάτων κατάλληλο για εκτύπωση, ελληνικά ονόματα χαρακτηριστικών
και την ορολογία του κειμένου (π.χ. PR-AUC).
Γράφει στο ../paper/figures/.

Προαπαιτεί: run_all.py, run_all_hydraulic.py, run_all_sygkrisi.py, 32_elegxoi_paper.py.
"""
import sys
from pathlib import Path
try:
    ROOT = Path(__file__).resolve().parent
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import C, C_NONE, ENG, FEATURE_SETS, RAW, RESULTS, SEED
from ai4i.data import load_data, prepare, split
from ai4i.models import compact_tree
from hydraulic.analysis import COMPONENTS
from hydraulic.data import TARGET_SHORT, TARGETS, load_features

FIG = ROOT.parent / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
COL, FULL = 3.5, 7.0
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def gr(x, nd=1):
    """Αριθμός με ελληνική υποδιαστολή."""
    return f"{x:.{nd}f}".replace(".", ",")


def save(fig, name):
    """Αποθηκεύει το σχήμα σε PDF και PNG στον φάκελο FIG και το κλείνει."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("->", FIG / f"{name}.pdf")


# %% Δεδομένα AI4I
df = prepare(load_data(None)[0])
df, tr, te, trm, tem = split(df, "priority")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# %% Σχ. HDF (στήλη)
ok = df.failure == 0
fig, ax = plt.subplots(figsize=(COL, 2.4))
ax.scatter(df.loc[ok, "rpm"], df.loc[ok, "dT_K"], s=2, c=C_NONE, label="Χωρίς βλάβη", rasterized=True)
m = df.HDF == 1
ax.scatter(df.loc[m, "rpm"], df.loc[m, "dT_K"], s=8, c=C["HDF"], label="HDF")
ax.axhline(8.6, ls="--", c="k", lw=.8); ax.axvline(1380, ls="--", c="k", lw=.8)
ax.set_xlabel("Στροφές n [rpm]"); ax.set_ylabel("ΔT [K]")
ax.legend(markerscale=2, frameon=False, loc="upper right")
save(fig, "04_hdf")

# %% Σχ. καμπύλη βάθους (από το CSV του βήματος 2)
dc = pd.read_csv(RESULTS / "tables" / "depth_curve_binary.csv")
fig, ax = plt.subplots(figsize=(COL, 2.5))
names = {"raw": "αρχικά", "engineered": "με παράγωγα", "gini": "Gini", "entropy": "εντροπία"}
for (fs, crit), g in dc.groupby(["features", "criterion"]):
    ax.plot(g.max_depth, g["mean"], ls="-" if crit == "gini" else "--", lw=1.5, color=C[fs], marker="o", ms=2.5,
            label=f"{names[fs]}, {names[crit]}")
ax.set_xlabel("Μέγιστο βάθος"); ax.set_ylabel("F1 (5-πτυχη CV)"); ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="lower right")
save(fig, "07_depth_curve_binary")

# %% Σχ. πίνακες σύγχυσης + PR (πλήρες πλάτος). Παράμετροι = καλύτερα δέντρα Gini του βήματος 2.
bm = pd.read_csv(RESULTS / "tables" / "binary_model_comparison.csv")
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.25]})
proba = {}
for ax, fs in zip(axes[:2], ("raw", "engineered")):
    p = bm[(bm.features == fs) & (bm.criterion == "gini")].iloc[0]
    clf = DecisionTreeClassifier(criterion="gini", random_state=SEED,
                                 max_depth=None if pd.isna(p.max_depth) else int(p.max_depth),
                                 min_samples_leaf=int(p.min_samples_leaf)).fit(tr[FEATURE_SETS[fs]], tr.y_bin)
    cm = confusion_matrix(te.y_bin, clf.predict(te[FEATURE_SETS[fs]]))
    proba[fs] = clf.predict_proba(te[FEATURE_SETS[fs]])[:, 1]
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] / cm[i].sum() > .5 else "black")
    ax.set_xticks([0, 1], ["Κανονική", "Βλάβη"]); ax.set_yticks([0, 1], ["Κανονική", "Βλάβη"])
    ax.set_xlabel("Πρόβλεψη"); ax.set_ylabel("Πραγματική"); ax.grid(False)
    ax.set_title("Αρχικά χαρακτηριστικά" if fs == "raw" else "Με παράγωγα χαρακτηριστικά")
for fs, pr in proba.items():
    prec, rec, _ = precision_recall_curve(te.y_bin, pr)
    axes[2].step(rec, prec, where="post", lw=1.5, color=C[fs],
                 label=f"{'αρχικά' if fs == 'raw' else 'παράγωγα'}: {gr(average_precision_score(te.y_bin, pr), 2)}")
axes[2].axhline(te.y_bin.mean(), ls=":", c="k", lw=.8, label="τυχαίο")
axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].set_ylim(0, 1.02)
axes[2].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.06), title="PR-AUC", title_fontsize=7.5, handlelength=1.5); axes[2].set_title("Καμπύλη precision–recall")
fig.tight_layout(w_pad=1.5)
save(fig, "09_binary_confusion_pr")

# %% Σχ. ερμηνεύσιμο ΠΟΛΥΚΛΑΣΙΚΟ δέντρο (από αυτό βγαίνουν οι κανόνες και ο πίνακας κατωφλίων)
crit_m, tree_m, cv_m = compact_tree(trm[ENG], trm["y_mc"], "f1_macro", cv, 4)
FEAT = {"type": "Τύπος", "air_K": "T αέρα [K]", "proc_K": "T διεργ. [K]", "rpm": "n [rpm]",
        "torque_Nm": "Ροπή [Nm]", "wear_min": "Φθορά [min]", "dT_K": "ΔT [K]", "power_W": "P [W]",
        "strain_minNm": "Φθορά×Ροπή"}
CLS = {"NoFailure": "Καμία\nβλάβη", "HDF": "HDF", "PWF": "PWF", "OSF": "OSF", "TWF": "TWF"}
CCOL = {"NoFailure": "#eeeeee", "HDF": "#cfe2f9", "PWF": "#fde0cf", "OSF": "#c9efe5", "TWF": "#ddd5f8"}
t = tree_m.tree_
classes = list(tree_m.classes_)
pos, leaf_i = {}, [0]


def layout(n, d):
    """
    Υπολογίζει αναδρομικά τις θέσεις των κόμβων.

    Τα φύλλα παίρνουν διαδοχικές θέσεις στον οριζόντιο άξονα και κάθε γονέας μπαίνει στο μέσο των παιδιών του.
    n: κόμβος, d: βάθος. Επιστρέφει την οριζόντια θέση του κόμβου.
    """
    if t.children_left[n] == -1:
        pos[n] = (leaf_i[0], d); leaf_i[0] += 1
        return pos[n][0]
    a = layout(t.children_left[n], d + 1); b = layout(t.children_right[n], d + 1)
    pos[n] = ((a + b) / 2, d)
    return pos[n][0]


layout(0, 0)
n_leaves, depth = leaf_i[0], tree_m.get_depth()
fig, ax = plt.subplots(figsize=(FULL, 3.6))
ax.set_xlim(-0.6, n_leaves - 0.4); ax.set_ylim(depth + 0.55, -0.45); ax.axis("off")


def cond(n):
    """Κείμενο της συνθήκης που ελέγχει ο εσωτερικός κόμβος n."""
    f, thr = ENG[t.feature[n]], t.threshold[n]
    if f == "type":   # κωδικοποίηση L=0, M=1, H=2
        return "Τύπος = L" if thr < 1 else "Τύπος ∈ {L, M}"
    nd = 0 if abs(thr) >= 1000 else 2
    return f"{FEAT[f]}\n≤ {gr(thr, nd if nd else 1)}"


for n, (x, y) in pos.items():
    for ch, lab in ((t.children_left[n], "ναι"), (t.children_right[n], "όχι")):
        if ch != -1:
            x2, y2 = pos[ch]
            ax.plot([x, x2], [y + 0.18, y2 - 0.2], c="#888888", lw=0.8, zorder=1)
            ax.text((x + x2) / 2 + (-0.12 if lab == "ναι" else 0.12), (y + y2) / 2, lab, fontsize=6.5,
                    ha="center", va="center", color="#555555", style="italic")
    if t.children_left[n] == -1:
        cls = classes[int(np.argmax(t.value[n][0]))]
        txt, fc = f"{CLS[cls]}\nn={t.n_node_samples[n]}", CCOL[cls]
    else:
        txt, fc = cond(n), "white"
    ax.text(x, y, txt, ha="center", va="center", fontsize=7, zorder=3, linespacing=1.15,
            bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec="#666666", lw=0.7))
save(fig, "13_tree_multiclass_compact")
print(f"πολυκλασικό compact: {crit_m}, φύλλα {tree_m.get_n_leaves()}, CV macro-F1 {cv_m:.3f}")

# %% Σχ. H01: μπλοκ καταστάσεων (στήλη)
h = load_features()
fig, axes = plt.subplots(4, 1, figsize=(COL, 3.4), sharex=True)
for ax, c in zip(axes, COMPONENTS):
    ax.step(h["cycle"], h[c], where="post", color=C["engineered"], lw=0.9)
    ax.set_ylabel(TARGET_SHORT[c], fontsize=7.5, rotation=0, ha="right", va="center")
    ax.set_yticks(sorted(TARGETS[c])); ax.tick_params(axis="y", labelsize=6.5)
axes[-1].set_xlabel("Κύκλος λειτουργίας (60 s)")
fig.tight_layout(h_pad=0.3)
save(fig, "H01_conditions_timeline")

# %% Σχ. H04: τυχαία vs ομαδοποιημένη CV (στήλη)
tab = pd.read_csv(RESULTS / "hydraulic" / "tables" / "hydraulic_model_comparison.csv")
fig, ax = plt.subplots(figsize=(COL, 2.5))
x = np.arange(len(COMPONENTS)); w = 0.2
specs = [("gini", "cv_random_f1", "#9ec5f0", "Gini, τυχαία"), ("gini", "cv_grouped_f1", C["gini"], "Gini, ομαδοπ."),
         ("entropy", "cv_random_f1", "#f8b998", "εντροπία, τυχαία"), ("entropy", "cv_grouped_f1", C["entropy"], "εντροπία, ομαδοπ.")]
for i, (crit, col, color, lab) in enumerate(specs):
    v = [tab.loc[(tab.component == c) & (tab.criterion == crit), col].iloc[0] for c in COMPONENTS]
    ax.bar(x + (i - 1.5) * w, v, w * 0.92, color=color, label=lab)
ax.set_xticks(x, [TARGET_SHORT[c] for c in COMPONENTS]); ax.set_ylim(0, 1.05); ax.set_yticks(np.arange(0, 1.01, .2))
ax.set_ylabel("macro-F1 (CV)"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
save(fig, "H04_cv_random_vs_grouped")

# %% Σχ. S02: καλύτερο δέντρο vs καλύτερο μη ερμηνεύσιμο μοντέλο (από το βήμα 32)
st = pd.read_csv(RESULTS / "paper" / "paper_stat_tests.csv")
TASK = {"δυαδική, raw": "AI4I δυαδ. (αρχικά)", "δυαδική, engineered": "AI4I δυαδ. (παράγωγα)",
        "τύπος βλάβης": "AI4I τύπος βλάβης"}
SHORT = {"Random Forest": "RF", "Gradient Boosting": "GB", "kNN": "kNN"}
labels = [f"{TASK.get(r.task, r.task)} [{SHORT[r.best_black_box]}]" for r in st.itertuples()]
fig, ax = plt.subplots(figsize=(COL, 2.6))
y = np.arange(len(st))[::-1]
cols = ["#ec4647" if p < 0.05 else "#9e9e9e" for p in st.p_cost]
ax.barh(y, st.cost, color=cols, height=0.6)
for yi, d, p in zip(y, st.cost, st.p_cost):
    ax.text(d + (0.004 if d >= 0 else -0.004), yi, f"{d:+.3f}".replace(".", ",") + (" *" if p < 0.05 else ""),
            va="center", ha="left" if d >= 0 else "right", fontsize=7)
ax.axvline(0, c="k", lw=.8); ax.set_yticks(y, labels)
ax.set_xlim(-0.06, 0.13); ax.set_xticks([-0.05, 0, 0.05, 0.10], ["−0,05", "0", "0,05", "0,10"]); ax.set_xlabel("Διαφορά F1: καλύτερο μαύρο κουτί − καλύτερο δέντρο")
ax.grid(axis="y", visible=False)
save(fig, "S02_tree_vs_rf")
