# -*- coding: utf-8 -*-
"""
ΒΗΜΑ 41: Όλα τα σχήματα του κειμένου της διπλωματικής.

Λιτό ύφος (πλαίσιο, λεπτές μαύρες γραμμές, γραμματοσειρά με πατούρες, χωρίς πλέγμα) και ενιαία παλέτα.
Διαβάζει τα CSV του results/ και εκπαιδεύει μόνο τα δέντρα που χρειάζονται για τα σχήματα.

    python 41_sxhmata_diplomatikis.py --out ../diplomatiki/figures
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.tree import DecisionTreeClassifier

from ai4i.config import CLASSES_MC, DATA_CSV, ENG, FEATURE_SETS, RESULTS, SEED
from ai4i.data import load_data, prepare, split
from hydraulic.analysis import COMPONENTS, grouped_split, runs
from hydraulic.data import SENSORS, TARGET_SHORT, TARGETS, feature_columns, load_features

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, default=ROOT.parent / "diplomatiki" / "figures")
FIG = ap.parse_args().out
FIG.mkdir(parents=True, exist_ok=True)

P = ["#9B2C45", "#2590BC", "#C07F0E", "#5B5EB5", "#6A9A2B", "#A24FA0"]   # παλέτα χρωμάτων
GREY = "#b9b9b9"
MODE = {"HDF": P[0], "PWF": P[1], "OSF": P[2], "TWF": P[3]}
CM = LinearSegmentedColormap.from_list("p", ["#ffffff", P[1]])
W = 5.7  # πλάτος κειμένου σε ίντσες (Α4, περιθώρια 3,17 cm)
plt.rcdefaults()
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.grid": False, "lines.linewidth": 1.3, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "pdf.fonttype": 42})


def gr(x, nd=2, sign=False):
    """Μορφοποιεί αριθμό με ελληνική υποδιαστολή, nd δεκαδικά και προαιρετικά πρόσημο."""
    return f"{x:{'+' if sign else ''}.{nd}f}".replace(".", ",").replace("-", "−")


def comma(ax, which="y", nd=1):
    """Εμφανίζει τις τιμές ενός άξονα με ελληνική υποδιαστολή."""
    f = matplotlib.ticker.FuncFormatter(lambda v, _: gr(v, nd))
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(f)


def save(fig, name):
    """Αποθηκεύει το σχήμα σε PDF και PNG στον φάκελο FIG και το κλείνει."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=220)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec="black", fs=8, **k):
    """Σχεδιάζει ορθογώνιο πλαίσιο με κέντρο (x, y), διαστάσεις w × h και κείμενο στη μέση."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="square,pad=0", fc=fc, ec=ec, lw=0.7))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.25, **k)


def arrow(ax, a, b, **k):
    """Σχεδιάζει βέλος από το σημείο a στο σημείο b."""
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", shrinkA=0, shrinkB=0, mutation_scale=8, **k))


def canvas(w, h, xl, yl):
    """Κενό σχήμα χωρίς άξονες, για διαγράμματα ροής και δέντρα. Επιστρέφει (fig, ax)."""
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.axis("off")
    return fig, ax


def draw_tree(clf, name, cond, cls, color, w=W, h=3.2, fs=7, yes="ναι", no="όχι"):
    """
    Σχεδιάζει ένα εκπαιδευμένο δέντρο απόφασης και το αποθηκεύει.

    cond(n, t): κείμενο συνθήκης του κόμβου n, cls(c): όνομα της κλάσης c, color(c): χρώμα του φύλλου.
    w, h: διαστάσεις σε ίντσες, fs: μέγεθος γραμμάτων, yes / no: ετικέτες των δύο κλάδων.
    """
    t = clf.tree_; pos, k = {}, [0]
    def lay(n, d):
        """Θέση του κόμβου n σε βάθος d: τα φύλλα στη σειρά, κάθε γονέας στο μέσο των παιδιών του."""
        if t.children_left[n] == -1:
            pos[n] = (k[0], d); k[0] += 1
        else:
            a, b = lay(t.children_left[n], d + 1), lay(t.children_right[n], d + 1); pos[n] = ((a + b) / 2, d)
        return pos[n][0]
    lay(0, 0)
    fig, ax = canvas(w, h, (-.6, k[0] - .4), (clf.get_depth() + .45, -.4))
    for n, (x, y) in pos.items():
        for ch, lab in ((t.children_left[n], yes), (t.children_right[n], no)):
            if ch != -1:
                x2, y2 = pos[ch]; ax.plot([x, x2], [y, y2], c="black", lw=.6, zorder=1)
                ax.text(x + .5 * (x2 - x), y + .5 * (y2 - y), lab, fontsize=fs - .8, style="italic", ha="center",
                        va="center", bbox=dict(fc="white", ec="none", pad=.6), zorder=2)
        leaf = t.children_left[n] == -1
        c = clf.classes_[int(np.argmax(t.value[n][0]))]
        ax.text(x, y, f"{cls(c)}\nn = {t.n_node_samples[n]}" if leaf else cond(n, t), ha="center", va="center",
                fontsize=fs, zorder=3, linespacing=1.1, color="white" if leaf and color(c) not in ("white", "#e6e6e6") else "black",
                bbox=dict(boxstyle="square,pad=.25", fc=color(c) if leaf else "white", ec="black", lw=.6))
    save(fig, name)


def cmplot(ax, cm, labels, title, rot=0, fs=8.5, ylab=True):
    """Σχεδιάζει πίνακα σύγχυσης: πλήθη στα κελιά, χρώμα ανάλογο με το ποσοστό της πραγματικής κλάσης."""
    r = cm / cm.sum(1, keepdims=True)
    ax.imshow(r, cmap=CM, vmin=0, vmax=1, aspect="equal")
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=fs, color="white" if r[i, j] > .75 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=rot, ha="right" if rot else "center"); ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0); ax.set_xlabel("Πρόβλεψη"); ax.set_title(title)
    if ylab: ax.set_ylabel("Πραγματική κλάση")


# ---------------------------------------------------------------- Κεφ. 2: θεωρία
# Εντροπία και δείκτης Gini για δύο κλάσεις
p = np.linspace(1e-9, 1 - 1e-9, 400)
H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
fig, ax = plt.subplots(figsize=(3.6, 2.9))
ax.plot(p, H, c=P[0], label="Εντροπία H (bits)"); ax.plot(p, 2 * p * (1 - p), c=P[1], label="Δείκτης Gini G")
ax.plot(p, 4 * p * (1 - p), c=P[1], ls="--", lw=1, label="2G (για σύγκριση)")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.32); ax.set_xlabel("Ποσοστό p της μίας κλάσης"); ax.set_ylabel("Ανομοιογένεια")
comma(ax); comma(ax, "x"); ax.legend(loc="upper center", ncol=2, fontsize=7.5, columnspacing=1)
save(fig, "f_entropia_gini")

# Μικρό παράδειγμα δέντρου απόφασης
fig, ax = canvas(4.4, 2.1, (0, 10), (0, 5))
box(ax, 5, 4.4, 2.6, .8, "ΔT ≤ 8,6 K;"); box(ax, 2.8, 2.5, 2.8, .8, "n ≤ 1380 rpm;"); box(ax, 7.6, 2.5, 2.6, .8, "Κανονική", "#e6e6e6")
box(ax, 1.3, .6, 2.2, .8, "Βλάβη", P[0], color="white"); box(ax, 4.5, .6, 2.6, .8, "Κανονική", "#e6e6e6")
for a, b, l in (((5, 4), (2.8, 2.9), "ναι"), ((5, 4), (7.6, 2.9), "όχι"), ((2.8, 2.1), (1.3, 1), "ναι"), ((2.8, 2.1), (4.5, 1), "όχι")):
    ax.plot(*zip(a, b), c="black", lw=.7); ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, l, style="italic", fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
save(fig, "f_mikro_dentro")

# Τυχαία και ομαδοποιημένη διασταυρούμενη επικύρωση (σχηματικά)
fig, axes = plt.subplots(2, 1, figsize=(W, 2.9))
rng = np.random.default_rng(3); blocks = np.repeat(np.arange(10), 6)
for ax, title, f in zip(axes, ("(α) Τυχαία διασταυρούμενη επικύρωση", "(β) Ομαδοποιημένη διασταυρούμενη επικύρωση"),
                        (rng.permutation(np.arange(60) % 5), rng.permutation(np.repeat(np.arange(5), 2))[blocks])):
    for i in range(60):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, fc=P[f[i]], ec="white", lw=.5))
    for b in range(11): ax.plot([b * 6] * 2, [-.15, 1.15], c="black", lw=1)
    ax.set_xlim(-.3, 60.3); ax.set_ylim(-.55, 1.2); ax.axis("off"); ax.set_title(title, loc="left")
    for b in range(10): ax.text(b * 6 + 3, -.2, f"μπλοκ {b + 1}", ha="center", va="top", fontsize=7)
axes[1].legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in P[:5]], [f"fold {i + 1}" for i in range(5)], ncol=5, loc="upper center", bbox_to_anchor=(.5, -.02), fontsize=8)
save(fig, "f_cv_sxhma")

# ---------------------------------------------------------------- Κεφ. 3: διαγράμματα
# Ροή επεξεργασίας
fig, ax = canvas(W, 4, (0, 12), (0, 9)); plt.rcParams["font.size"] = 8.5
box(ax, 3, 8.4, 5.8, .9, "AI4I 2020\n10.000 εγγραφές"); box(ax, 9, 8.4, 5.8, .9, "Hydraulic Systems\n2.205 κύκλοι × 17 αισθητήρες")
box(ax, 3, 6.8, 5.8, .9, "Έλεγχος συνέπειας, κανόνας ετικετών,\nπαράγωγα χαρακτηριστικά"); box(ax, 9, 6.8, 5.8, .9, "Στατιστικά ανά κύκλο (85 χαρακτ.),\nεντοπισμός μπλοκ")
box(ax, 3, 5.2, 5.8, .9, "Διαστρωματωμένος διαχωρισμός 80/20"); box(ax, 9, 5.2, 5.8, .9, "Ομαδοποιημένος διαχωρισμός ≈80/20")
box(ax, 6, 3.6, 9, .9, "GridSearchCV: CART με Gini ή εντροπία, επιλογή από την CV")
for x, t in ((2, "Αξιολόγηση\nστο test"), (6, "Κανόνες IF–THEN\nκαι κατώφλια"), (10, "Σύγκριση με 5 μοντέλα,\nστατιστικοί έλεγχοι")): box(ax, x, 1.9, 3.7, 1, t)
box(ax, 6, .4, 11.7, .7, "Σχήματα (PDF/PNG), πίνακες (CSV/LaTeX), κανόνες (TXT/CSV), summary.json")
for x in (3, 9): arrow(ax, (x, 7.95), (x, 7.25)); arrow(ax, (x, 6.35), (x, 5.65)); arrow(ax, (x, 4.75), (x if x != 3 else 3, 4.05))
for x in (3.4, 6, 8.6): arrow(ax, (x, 3.15), ({3.4: 2, 6: 6, 8.6: 10}[x], 2.4))
for x in (2, 6, 10): arrow(ax, (x, 1.4), (x, .75))
save(fig, "f_arxitektonikh")

# Σενάρια και πακέτα
fig, ax = canvas(W, 2.9, (0, 12), (0, 7))
box(ax, 2, 6.2, 3.4, 1, "01, 02, 03\nrun_all.py"); box(ax, 6, 6.2, 3.4, 1, "11, 12\nrun_all_hydraulic.py"); box(ax, 10, 6.2, 3.4, 1, "21\nrun_all_sygkrisi.py")
box(ax, 2, 3.7, 3.4, 1.5, "πακέτο ai4i\nconfig, data, models,\nrules, plots"); box(ax, 6, 3.7, 3.4, 1.5, "πακέτο hydraulic\ndata, analysis"); box(ax, 10, 3.7, 3.4, 1.5, "πακέτο sygkrisi\ntasks, compare, plots")
box(ax, 6, 1.1, 11.4, 1, "scikit-learn, pandas, NumPy, SciPy, matplotlib")
for x in (2, 6, 10): arrow(ax, (x, 5.7), (x, 4.45)); arrow(ax, (x, 2.95), (x, 1.6))
arrow(ax, (4.3, 3.7), (3.7, 3.7)); arrow(ax, (8.3, 3.7), (7.7, 3.7))
ax.plot([10.8, 10.8, 1.2], [2.95, 2.3, 2.3], c="black", lw=.7); arrow(ax, (1.2, 2.3), (1.2, 2.95))
save(fig, "f_paketa")

# ---------------------------------------------------------------- AI4I
df = prepare(load_data(DATA_CSV)[0]); df, tr, te, trm, tem = split(df, "priority")
ok = df.failure == 0
# Πλήθος βλαβών ανά τύπο και ποσοστό ανά τύπο προϊόντος
fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.4, 1]})
c = df[["HDF", "OSF", "PWF", "TWF", "RNF"]].sum(); b = axes[0].bar(c.index, c, .55, color=[MODE.get(k, GREY) for k in c.index]); axes[0].bar_label(b, padding=1, fontsize=8.5)
axes[0].set_ylim(0, 135); axes[0].set_ylabel("Εγγραφές"); axes[0].set_title("Τύποι βλάβης")
r = df.groupby("type").failure.mean() * 100; b = axes[1].bar(["L", "M", "H"], r, .5, color=P[1]); axes[1].bar_label(b, [gr(v) + "%" for v in r], padding=1, fontsize=8.5)
axes[1].set_ylim(0, 4.8); axes[1].set_ylabel("Ποσοστό βλαβών (%)"); axes[1].set_title("Ανά τύπο προϊόντος"); fig.tight_layout(); save(fig, "f_ai4i_plithi")

# Κατανομές χαρακτηριστικών με και χωρίς βλάβη
LAB = {"air_K": "T αέρα [K]", "proc_K": "T διεργασίας [K]", "rpm": "Στροφές [rpm]", "torque_Nm": "Ροπή [Nm]", "wear_min": "Φθορά [min]",
       "dT_K": "ΔT [K]", "power_W": "Ισχύς P [W]", "strain_minNm": "Φθορά×Ροπή [min·Nm]"}
fig, axes = plt.subplots(4, 2, figsize=(W, 6.6))
for ax, (k, l) in zip(axes.flat, LAB.items()):
    bins = np.histogram_bin_edges(df[k], bins=35)
    ax.hist(df.loc[ok, k], bins=bins, density=True, color="#d9d9d9", label="Χωρίς βλάβη"); ax.hist(df.loc[~ok, k], bins=bins, density=True, histtype="step", lw=1.2, color=P[0], label="Με βλάβη")
    ax.set_xlabel(l); ax.set_yticks([])
axes[0, 0].legend(fontsize=7.5, loc="upper left", handlelength=1.2); axes[0, 0].set_ylim(0, axes[0, 0].get_ylim()[1] * 1.35)
fig.supylabel("Πυκνότητα", fontsize=9.5); fig.tight_layout(); save(fig, "f_ai4i_katanomes")

# Πίνακας συσχέτισης
cols = ["type", *LAB, "failure"]; cr = df[cols].corr(); L = ["Τύπος", *LAB.values(), "Βλάβη"]; L = [x.split(" [")[0] for x in L]
fig, ax = plt.subplots(figsize=(4.9, 4.3)); im = ax.imshow(cr, cmap=LinearSegmentedColormap.from_list("d", [P[1], "#ffffff", P[0]]), vmin=-1, vmax=1)
for i in range(10):
    for j in range(10): ax.text(j, i, gr(cr.iloc[i, j]), ha="center", va="center", fontsize=6.5, color="white" if abs(cr.iloc[i, j]) > .7 else "black")
ax.set_xticks(range(10), L, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(10), L, fontsize=8); ax.tick_params(length=0); cb = fig.colorbar(im, shrink=.8, ticks=[-1, -.5, 0, .5, 1]); cb.set_label("Συντελεστής Pearson"); cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: gr(v, 1))); save(fig, "f_ai4i_sysxetish")


def scat(ax, x, y, modes):
    """Διάγραμμα διασποράς δύο μεγεθών του AI4I, με τονισμένους τους τύπους βλάβης της λίστας modes."""
    ax.scatter(df.loc[ok, x], df.loc[ok, y], s=1.5, c=GREY, label="Χωρίς βλάβη", rasterized=True, lw=0)
    for m, mk in modes: ax.scatter(df.loc[df[m] == 1, x], df.loc[df[m] == 1, y], s=11, c=MODE[m], marker=mk, label=m, lw=.8 if mk == "x" else 0)
    ax.set_xlabel(LAB[x]); ax.set_ylabel(LAB[y])


# Μηχανισμοί βλάβης HDF, PWF και OSF/TWF, με τα γνωστά όρια
fig, ax = plt.subplots(figsize=(4.7, 3)); scat(ax, "rpm", "dT_K", [("HDF", "o")]); ax.axhline(8.6, ls="--", c="k", lw=.7); ax.axvline(1380, ls="--", c="k", lw=.7)
ax.text(2700, 8.5, "ΔT = 8,6 K", ha="right", va="top", fontsize=8); ax.text(1395, 12.25, "n = 1380 rpm", fontsize=8); ax.set_ylim(7.4, 12.6); ax.legend(markerscale=2.2, loc="upper right"); save(fig, "f_hdf")
fig, ax = plt.subplots(figsize=(4.7, 3)); scat(ax, "rpm", "torque_Nm", [("PWF", "o")]); n = np.linspace(1150, 2900, 200)
for q in (3500, 9000): ax.plot(n, q / (n * 2 * np.pi / 60), "k--", lw=.7); ax.text(2350, q / (2350 * 2 * np.pi / 60) + 2, f"P = {q} W", fontsize=8)
ax.set_ylim(0, 82); ax.legend(markerscale=2.2, loc="upper right"); save(fig, "f_pwf")
fig, ax = plt.subplots(figsize=(4.7, 3.1)); scat(ax, "wear_min", "torque_Nm", [("OSF", "o"), ("TWF", "x")]); w = np.linspace(140, 256, 200)
for q, ls, t in ((11000, "--", "11000 (L)"), (12000, "-.", "12000 (M)"), (13000, ":", "13000 (H)")): ax.plot(w, q / w, c="k", ls=ls, lw=.8, label=t)
ax.set_ylim(0, 118); ax.legend(ncol=3, fontsize=7.5, loc="upper left", markerscale=1.5); save(fig, "f_osf_twf")

# Επίδραση του μέγιστου βάθους
NM = {"raw": "αρχικά", "engineered": "με παράγωγα", "gini": "Gini", "entropy": "εντροπία"}
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
for ax, k, t in zip(axes, ("binary", "multiclass"), ("(α) Πρόβλεψη βλάβης, F1", "(β) Τύπος βλάβης, macro-F1")):
    d = pd.read_csv(RESULTS / "tables" / f"depth_curve_{k}.csv")
    for fs, col in (("engineered", P[0]), ("raw", P[1])):
        for cr_, ls in (("gini", "-"), ("entropy", "--")):
            g = d[(d.features == fs) & (d.criterion == cr_)]; ax.plot(g.max_depth, g["mean"], ls=ls, c=col, marker="o", ms=2.2, lw=1.1, label=f"{NM[fs]}, {NM[cr_]}")
    ax.set_title(t); ax.set_xlabel("Μέγιστο βάθος"); ax.set_ylim(0, 1); comma(ax)
axes[0].set_ylabel("Μέση τιμή 5-πτυχης CV"); axes[0].legend(loc="lower right", fontsize=7.5); fig.tight_layout(); save(fig, "f_vathos")

# F1 ως προς το μέγεθος του δέντρου μετά το κλάδεμα
d = pd.read_csv(RESULTS / "tables" / "ccp_pruning.csv"); fig, ax = plt.subplots(figsize=(4.3, 2.7)); ax.plot(d.leaves, d.cv_f1, c=P[0], marker="o", ms=2.6, lw=1.1); ax.set_xscale("log")
ax.set_xticks([2, 5, 10, 20, 40, 88], ["2", "5", "10", "20", "40", "88"]); ax.minorticks_off(); ax.set_xlabel("Φύλλα του δέντρου μετά το κλάδεμα (λογαριθμική κλίμακα)"); ax.set_ylabel("F1 (5-πτυχη CV)"); comma(ax); save(fig, "f_kladema")

# Πρόβλεψη βλάβης: πίνακες σύγχυσης και καμπύλη precision-recall
bm = pd.read_csv(RESULTS / "tables" / "binary_model_comparison.csv"); fig, axes = plt.subplots(1, 3, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.25]})
for i, (ax, fs) in enumerate(zip(axes, ("raw", "engineered"))):
    q = bm[(bm.features == fs) & (bm.criterion == "gini")].iloc[0]
    clf = DecisionTreeClassifier(criterion="gini", random_state=SEED, max_depth=None if pd.isna(q.max_depth) else int(q.max_depth), min_samples_leaf=int(q.min_samples_leaf)).fit(tr[FEATURE_SETS[fs]], tr.y_bin)
    cmplot(ax, confusion_matrix(te.y_bin, clf.predict(te[FEATURE_SETS[fs]])), ["Καν.", "Βλάβη"], ("Αρχικά", "Με παράγωγα")[i], ylab=i == 0)
    s = clf.predict_proba(te[FEATURE_SETS[fs]])[:, 1]; a, b, _ = precision_recall_curve(te.y_bin, s)
    axes[2].step(b, a, where="post", c=P[1 - i], lw=1.2, label=f"{NM[fs]}: {gr(average_precision_score(te.y_bin, s))}")
axes[2].axhline(te.y_bin.mean(), ls=":", c="k", lw=.7); axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].set_ylim(0, 1.04); axes[2].set_yticks(np.arange(0, 1.01, .2)); axes[2].set_title("Καμπύλη precision–recall"); axes[2].legend(title="PR-AUC", title_fontsize=8, fontsize=7.5, loc="lower left", bbox_to_anchor=(-.03, .05), handlelength=1.1); comma(axes[2]); comma(axes[2], "x"); fig.tight_layout(w_pad=.8); save(fig, "f_dyadikh")

# Τύπος βλάβης: πίνακας σύγχυσης και σημαντικότητα χαρακτηριστικών
full = DecisionTreeClassifier(criterion="entropy", max_depth=12, random_state=SEED).fit(trm[ENG], trm.y_mc); fig, ax = plt.subplots(figsize=(3.7, 3.2))
cmplot(ax, confusion_matrix(tem.y_mc, full.predict(tem[ENG]), labels=CLASSES_MC), ["Καμία", "HDF", "PWF", "OSF", "TWF"], ""); save(fig, "f_polyklasikh")
binm = DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=SEED).fit(tr[ENG], tr.y_bin); FL = ["Τύπος", *[v.split(" [")[0] for v in LAB.values()]]
fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True); o = np.argsort(binm.feature_importances_)
for ax, m, t, c in zip(axes, (binm, full), ("(α) Πρόβλεψη βλάβης", "(β) Τύπος βλάβης"), (P[0], P[1])):
    v = m.feature_importances_[o]; ax.barh(range(9), v, .6, color=c); ax.set_yticks(range(9), [FL[i] for i in o]); ax.set_xlim(0, .4); ax.set_title(t); ax.set_xlabel("Σημαντικότητα"); comma(ax, "x")
    for i, x in enumerate(v): ax.text(x + .006, i, gr(x), va="center", fontsize=7.5)
fig.tight_layout(); save(fig, "f_shmantikothta")

# Ερμηνεύσιμο δέντρο του AI4I
comp = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED).fit(trm[ENG], trm.y_mc)
S = {"type": "Τύπος", "rpm": "n", "dT_K": "ΔT", "power_W": "P", "strain_minNm": "Φθ.×Ροπή"}
def cond(n, t):
    """Κείμενο της συνθήκης του κόμβου n για το ερμηνεύσιμο δέντρο του AI4I."""
    f, v = ENG[t.feature[n]], t.threshold[n]
    return "Τύπος = L" if f == "type" else f"{S[f]}\n≤ {gr(v, 1 if abs(v) >= 100 else 2)}"
draw_tree(comp, "f_dentro_ai4i", cond, lambda c: {"NoFailure": "Καμία"}.get(c, c), lambda c: MODE.get(c, "#e6e6e6"), h=3.7, fs=6.6)

# ---------------------------------------------------------------- Hydraulic
h = load_features(); X = feature_columns(h); g = runs(h)
# Κατάσταση εξαρτημάτων ανά κύκλο (δομή σε μπλοκ)
fig, axes = plt.subplots(4, 1, figsize=(W, 3.9), sharex=True)
for ax, c, col in zip(axes, COMPONENTS, P): ax.step(h.cycle, h[c], where="post", c=col, lw=.8); ax.set_ylabel(TARGET_SHORT[c], rotation=0, ha="right", va="center"); ax.set_yticks(sorted(TARGETS[c])); ax.tick_params(axis="y", labelsize=7); ax.margins(y=.15)
axes[-1].set_xlabel("Κύκλος λειτουργίας (60 s)"); axes[-1].set_xlim(0, 2205); fig.tight_layout(h_pad=.2); save(fig, "f_hyd_mplok")
# Πλήθος κύκλων ανά κατάσταση
fig, axes = plt.subplots(1, 4, figsize=(W, 2)); 
for ax, c, col in zip(axes, COMPONENTS, P): v = h[c].value_counts().reindex(sorted(TARGETS[c])); b = ax.bar(v.index.astype(str), v, .6, color=col); ax.bar_label(b, fontsize=7, padding=1); ax.set_ylim(0, 1400); ax.set_title(TARGET_SHORT[c]); ax.set_yticks([0, 500, 1000] if ax is axes[0] else []); ax.tick_params(axis="x", labelsize=8)
axes[0].set_ylabel("Κύκλοι"); fig.tight_layout(w_pad=.4); save(fig, "f_hyd_plithi")
# Χαρακτηριστικό που διακρίνει καλύτερα τις καταστάσεις κάθε εξαρτήματος
tf = {"cooler": "TS4_mean", "valve": "PS2_slope", "pump": "SE_mean", "accumulator": "TS4_mean"}; fig, axes = plt.subplots(2, 2, figsize=(W, 4))
for ax, c, col in zip(axes.flat, COMPONENTS, P):
    ks = sorted(TARGETS[c]); bp = ax.boxplot([h.loc[h[c] == k, tf[c]] for k in ks], tick_labels=[str(k) for k in ks], widths=.5, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
    for q in bp["boxes"]: q.set(facecolor=col, alpha=.55, lw=.7)
    u = SENSORS[tf[c].split("_")[0]][0]; ax.set_ylabel(f"{tf[c]} [{u}{'/s' if 'slope' in tf[c] else ''}]"); ax.set_title(TARGET_SHORT[c]); comma(ax, nd=2 if "slope" in tf[c] else 0)
fig.tight_layout(); save(fig, "f_hyd_xarakt")
# Πίνακες σύγχυσης ανά εξάρτημα
hb = pd.read_csv(RESULTS / "hydraulic" / "tables" / "hydraulic_model_comparison.csv"); best = hb.sort_values("cv_grouped_f1", ascending=False, kind="stable").groupby("component").head(1).set_index("component")
fig, axes = plt.subplots(2, 2, figsize=(W, 4.9))
for ax, c in zip(axes.flat, COMPONENTS):
    a, e = grouped_split(h, c, g); q = best.loc[c]; m = DecisionTreeClassifier(criterion=q.criterion, max_depth=None if pd.isna(q.max_depth) else int(q.max_depth), min_samples_leaf=int(q.min_samples_leaf), random_state=SEED).fit(h.loc[a, X], h.loc[a, c]); ks = sorted(TARGETS[c])
    cmplot(ax, confusion_matrix(h.loc[e, c], m.predict(h.loc[e, X]), labels=ks), [str(k) for k in ks], TARGET_SHORT[c])
fig.tight_layout(); save(fig, "f_hyd_sygxysh")
# Ερμηνεύσιμα δέντρα για τον ψύκτη και την αντλία
U = {"TS4_mean": "TS4 μέση", "CP_max": "CP μέγιστη", "SE_mean": "SE μέση", "SE_std": "SE τυπ. απόκλ.", "PS1_min": "PS1 ελάχιστη"}
hc = lambda n, t: f"{U.get(X[t.feature[n]], X[t.feature[n]])}\n≤ {gr(t.threshold[n])}"
for c, dep, nm, w_, h_ in (("cooler", 2, "f_dentro_psykths", 3.8, 2), ("pump", 3, "f_dentro_antlia", W, 2.7)):
    a, e = grouped_split(h, c, g); m = DecisionTreeClassifier(criterion="gini", max_depth=dep, random_state=SEED).fit(h.loc[a, X], h.loc[a, c]); ks = sorted(TARGETS[c])
    draw_tree(m, nm, hc, (lambda k: f"{k}%") if c == "cooler" else (lambda k: f"Διαρροή {k}"), lambda k: dict(zip(ks, (P[0], P[2], "#e6e6e6") if c == "cooler" else ("#e6e6e6", P[2], P[0])))[k], w=w_, h=h_, fs=8)
    print(c, m.get_n_leaves(), [round(v, 2) for v in m.tree_.threshold if v != -2])
# Τυχαία και ομαδοποιημένη CV ανά κριτήριο
fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True); x = np.arange(4)
for ax, k in zip(axes, ("gini", "entropy")):
    for i, (col, l, c) in enumerate((("cv_random_f1", "τυχαία", P[1]), ("cv_grouped_f1", "ομαδοποιημένη", P[0]))):
        v = [hb[(hb.component == q) & (hb.criterion == k)][col].iloc[0] for q in COMPONENTS]; b = ax.bar(x + (i - .5) * .38, v, .36, color=c, label=l); ax.bar_label(b, [gr(z) for z in v], fontsize=6.8, padding=1)
    ax.set_xticks(x, [TARGET_SHORT[q] for q in COMPONENTS], fontsize=8); ax.set_ylim(0, 1.3); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_title(("Gini", "Εντροπία")[k == "entropy"]); comma(ax)
axes[0].set_ylabel("macro-F1 (CV)"); axes[0].legend(ncol=2, loc="upper left", fontsize=7.5); fig.tight_layout(); save(fig, "f_hyd_cv")

# ---------------------------------------------------------------- Σύγκριση
# F1 όλων των μοντέλων στις επτά εργασίες
s = pd.read_csv(RESULTS / "sygkrisi" / "tables" / "model_comparison.csv"); st = pd.read_csv(RESULTS / "paper" / "paper_stat_tests.csv")
T = [("δυαδική, raw", "AI4I βλάβη (αρχικά)"), ("δυαδική, engineered", "AI4I βλάβη (παράγωγα)"), ("τύπος βλάβης", "AI4I τύπος βλάβης"), ("Ψύκτης",) * 2, ("Βαλβίδα",) * 2, ("Αντλία",) * 2, ("Συσσωρευτής",) * 2]
M = [("Δέντρο (gini)", "Δέντρο (Gini)", P[0], "o"), ("Δέντρο (entropy)", "Δέντρο (εντροπία)", P[0], "s"), ("Random Forest", "Random Forest", P[1], "^"), ("Gradient Boosting", "Gradient Boosting", P[2], "D"), ("Logistic Regression", "Λογιστική παλινδρόμηση", P[3], "v"), ("kNN", "kNN", P[4], "x")]
fig, ax = plt.subplots(figsize=(W, 4.6))
for i, (k, l) in enumerate(T):
    if i % 2 == 0: ax.axhspan(6.5 - i, 5.5 - i, color="#f3f3f3", lw=0)
    for j, (m, ml, c, mk) in enumerate(M):
        r = s[(s.task == k) & (s.model == m)].iloc[0]; ax.errorbar(r.f1_mean, 6 - i + (2.5 - j) * .14, xerr=r.f1_std, fmt=mk, ms=4, c=c, mfc="white" if mk == "s" else c, elinewidth=.8, capsize=1.5, label=ml if i == 0 else None)
ax.set_yticks(range(7), [l for _, l in T][::-1]); ax.set_ylim(-.5, 6.5); ax.set_xlim(0, 1.08); ax.set_xlabel("F1 ή macro-F1 (μέση τιμή ± τυπική απόκλιση, 5×5 CV)"); comma(ax, "x"); ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.4, 1), fontsize=8); save(fig, "f_sygkrish")
# Κόστος ερμηνευσιμότητας
fig, ax = plt.subplots(figsize=(W, 2.6)); y = np.arange(7)[::-1]; SH = {"Random Forest": "RF", "Gradient Boosting": "GB", "kNN": "kNN"}; st = st.set_index("task").loc[[k for k, _ in T]]
ax.barh(y, st.cost, .55, color=[P[0] if q < .05 else GREY for q in st.p_cost])
for yi, d, q in zip(y, st.cost, st.p_cost): ax.text(d + (.003 if d >= 0 else -.003), yi, gr(d, 3, True) + (" *" if q < .05 else ""), va="center", ha="left" if d >= 0 else "right", fontsize=8)
ax.axvline(0, c="k", lw=.7); ax.set_yticks(y, [f"{l} [{SH[b]}]" for (_, l), b in zip(T, st.best_black_box)]); ax.set_xlim(-.04, .115); comma(ax, "x", 2); ax.set_xlabel("Διαφορά F1: καλύτερο μη ερμηνεύσιμο μοντέλο − καλύτερο δέντρο"); save(fig, "f_kostos")
# Χρόνοι εκτέλεσης
fig, ax = plt.subplots(figsize=(W, 2.5)); q = s[s.model != "Baseline"].groupby("model").fit_time_s.agg(["min", "max", "mean"]).loc[[m for m, *_ in M]]
for i, (m, ml, c, mk) in enumerate(M): r = q.loc[m]; ax.plot([r["min"], r["max"]], [5 - i] * 2, c=c, lw=3, solid_capstyle="butt"); ax.text(r["max"] * 1.12, 5 - i, f"{gr(r['min'], 2)}–{gr(r['max'], 2)} s", va="center", fontsize=8)
ax.set_xscale("log"); ax.set_xlim(.008, 4); ax.set_ylim(-.6, 5.6); ax.set_xticks([.01, .1, 1], ["0,01", "0,1", "1"]); ax.set_yticks(range(6), [m[1] for m in M][::-1]); ax.set_xlabel("Χρόνος εκπαίδευσης και πρόβλεψης ανά fold [s] (εύρος στις 7 εργασίες)"); save(fig, "f_xronos"); print(q)


# ---------------------------------------------------------------- Πρόσθετες αναλύσεις (βήμα 61)
PR = RESULTS / "prostheta"
rd = lambda n: pd.read_csv(PR / f"{n}.csv")
_full, _tr, _te, _trm, _tem = split(prepare(load_data(DATA_CSV)[0]))

# Δέντρο ID3 για το παράδειγμα του Quinlan (1986)
fig, ax = canvas(5.6, 2.4, (0, 12), (0, 5.4))
box(ax, 6, 4.9, 2.6, .8, "Ουρανός")
for x, t, l in ((2, "Υγρασία", "αίθριος"), (6, "P", "συννεφιά"), (10, "Άνεμος", "βροχή")):
    ax.plot([6, x], [4.5, 3.2], c="black", lw=.7); ax.text((6 + x) / 2, 3.85, l, style="italic", fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
    box(ax, x, 2.8, 2.2, .8, t, P[1] if t == "P" else "white", color="white" if t == "P" else "black")
for x0, x, t, l in ((2, .9, "N", "υψηλή"), (2, 3.1, "P", "κανονική"), (10, 8.9, "N", "ισχυρός"), (10, 11.1, "P", "ασθενής")):
    ax.plot([x0, x], [2.4, 1], c="black", lw=.7); ax.text((x0 + x) / 2, 1.7, l, style="italic", fontsize=8, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
    box(ax, x, .6, 1.5, .8, t, P[1] if t == "P" else P[0], color="white")
save(fig, "f_id3_kairos")

# Κέρδος πληροφορίας ως προς το κατώφλι
Hb = lambda q: -(q * np.log2(np.clip(q, 1e-12, 1)) + (1 - q) * np.log2(np.clip(1 - q, 1e-12, 1)))
fig, axs = plt.subplots(1, 3, figsize=(W, 2.1), sharey=True)
for ax, f, l, c in zip(axs, ("strain_minNm", "rpm", "power_W"), ("Φθορά×Ροπή [min·Nm]", "Στροφές [rpm]", "Ισχύς [W]"), (P[2], P[0], P[1])):
    o = np.argsort(_tr[f].values, kind="stable"); v = _tr[f].values[o]; y = _tr.y_bin.values[o]; n = len(v); cs = np.cumsum(y); i = np.flatnonzero(np.diff(v) > 1e-9)
    g = Hb(cs[-1] / n) - (i + 1) / n * Hb(cs[i] / (i + 1)) - (n - i - 1) / n * Hb((cs[-1] - cs[i]) / (n - i - 1)); th = (v[i] + v[i + 1]) / 2
    ax.plot(th, g, c=c, lw=1); k = g.argmax(); ax.axvline(th[k], c="black", ls=":", lw=.8); ax.set_title(f"μέγιστο στο {gr(th[k], 1)}", fontsize=8.5); ax.set_xlabel(l); ax.locator_params(axis="x", nbins=4)
axs[0].set_ylabel("Κέρδος [bits]"); axs[0].set_ylim(0, .048); comma(axs[0], nd=2); fig.tight_layout(w_pad=.6); save(fig, "f_kerdos_katwfli")

# Περιοχές απόφασης στο επίπεδο στροφών-ροπής: μόνο βλάβες PWF
_d = _tr.assign(y=(_tr.y_mc == "PWF").astype(int)); fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
r, m = np.meshgrid(np.linspace(1160, 2900, 700), np.linspace(3, 77, 500))
for ax, cols, t in ((axs[0], ["rpm", "torque_Nm"], "(α) στροφές και ροπή"), (axs[1], ["power_W"], "(β) ισχύς")):
    clf = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(_d[cols], _d.y)
    gx = pd.DataFrame({"rpm": r.ravel(), "torque_Nm": m.ravel(), "power_W": (r * m * 2 * np.pi / 60).ravel()})[cols]
    ax.contourf(r, m, clf.predict(gx).reshape(r.shape), levels=[-.5, .5, 1.5], colors=["white", "#c9e4ef"])
    s = _d[_d.y == 0].sample(1500, random_state=0); ax.scatter(s.rpm, s.torque_Nm, s=1, c=GREY, lw=0); q = _d[_d.y == 1]; ax.scatter(q.rpm, q.torque_Nm, s=7, c=P[1], lw=0)
    n = np.linspace(1160, 2900, 200)
    for pw in (3500, 9000): ax.plot(n, pw / (2 * np.pi * n / 60), c="black", ls="--", lw=.8)
    ax.set_ylim(3, 77); ax.set_xlim(1160, 2900); ax.set_xlabel("Στροφές [rpm]"); ax.set_title(f"{t}: {clf.get_n_leaves()} φύλλα")
    print("PWF", cols, clf.get_n_leaves(), clf.get_depth())
axs[0].set_ylabel("Ροπή [Nm]"); fig.tight_layout(); save(fig, "f_perioxes_apofashs")

# Ευστάθεια κατωφλίων
b = pd.read_csv(PR / "bootstrap_times.csv"); fig, axs = plt.subplots(2, 3, figsize=(W, 3.5))
for ax, (c, v, rg, l) in zip(axs.flat, (("HDF: ΔT", 8.6, (8.4, 8.8), "ΔT [K]"), ("HDF: n", 1380, (1370, 1390), "n [rpm]"), ("PWF: P κάτω", 3500, (3440, 3560), "P κάτω [W]"),
                                 ("PWF: P άνω", 9000, (8960, 9040), "P άνω [W]"), ("OSF: S, τύπος L", 11000, (10900, 11100), "S, τύπος L"), ("OSF: S, τύπος M", 12000, (10900, 13300), "S, τύπος M"))):
    ax.hist(b[c].dropna().clip(*rg), bins=np.linspace(*rg, 31), color=P[1]); ax.axvline(v, c=P[0], lw=1.2, ls="--"); ax.set_xlabel(l); ax.set_yticks([]); ax.locator_params(axis="x", nbins=4)
comma(axs[0, 0], "x"); fig.tight_layout(h_pad=.8); save(fig, "f_bootstrap")

# Κατανομή του F1 σε 100 διαφορετικούς διαχωρισμούς
t = pd.read_csv(PR / "diaxwrismoi.csv"); fig, ax = plt.subplots(figsize=(4.6, 2.4)); bn = np.arange(.54, .93, .01)
for k, c in (("αρχικά", P[1]), ("παράγωγα", P[0])): ax.hist(t[t["χαρακτ."] == k].f1, bins=bn, color=c, label=f"{k} χαρακτηριστικά")
ax.axvline(.912, c="black", ls="--", lw=1, label="πραγματικοί κανόνες"); ax.set_xlabel("F1 στο σύνολο ελέγχου"); ax.set_ylabel("Διαχωρισμοί"); comma(ax, "x", 2); ax.legend(loc="upper left", fontsize=7.5); save(fig, "f_diaxwrismoi")

# Καμπύλες μάθησης
t = pd.read_csv(PR / "mathisi_ai4i_ola.csv"); g = t.groupby(["μοντέλο", "ποσοστό"]).agg(b=("βλάβες", "mean"), m=("f1", "mean"), s=("f1", "std")).reset_index().fillna(0)
hy = rd("mathisi_hydraulic"); fig, axs = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
for (k, c, mk) in (("Δέντρο, παράγωγα", P[0], "o"), ("Random Forest, παράγωγα", P[2], "s"), ("Δέντρο, αρχικά", P[1], "^")):
    q = g[g["μοντέλο"] == k]; axs[0].errorbar(q.b, q.m, q.s, c=c, marker=mk, ms=3, lw=1.1, elinewidth=.6, label=k)
for c, n, col, mk in (("cooler", "Ψύκτης", P[1], "o"), ("pump", "Αντλία", P[2], "s"), ("valve", "Βαλβίδα", P[0], "^"), ("accumulator", "Συσσωρευτής", P[3], "D")):
    q = hy[hy["εξάρτημα"] == c]; axs[1].plot(q["μπλοκ"], q.f1, c=col, marker=mk, ms=3, lw=1.1, label=n)
axs[0].set_xlabel("Βλάβες στην εκπαίδευση"); axs[1].set_xlabel("Μπλοκ στην εκπαίδευση"); axs[0].set_ylabel("F1 ή macro-F1"); axs[0].set_title("(α) AI4I, πρόβλεψη βλάβης"); axs[1].set_title("(β) Hydraulic Systems")
axs[0].set_ylim(.2, 1.03); comma(axs[0])
for a in axs: a.legend(loc="lower right", fontsize=7.2)
fig.tight_layout(); save(fig, "f_mathisi")

# Επίδραση του θορύβου μέτρησης
t = rd("thoryvos"); z = t.iloc[0]; fig, axs = plt.subplots(1, 3, figsize=(W, 2.2), sharey=True)
for ax, k, l in zip(axs, ("θερμοκρασία", "ροπή", "στροφές"), ("σ θερμοκρασίας [K]", "σ ροπής [%]", "σ στροφών [rpm]")):
    q = t[t["μέγεθος"] == k]; x = [0] + list(q["σ"][q["σ"] > 0])
    for n, c, mk in (("παράγωγα", P[0], "o"), ("αρχικά", P[1], "^")): ax.plot(x, [z[f"f1 {n}"]] + list(q[f"f1 {n}"][q["σ"] > 0]), c=c, marker=mk, ms=3.5, label=n)
    ax.set_xlabel(l)
comma(axs[0], "x"); axs[0].set_ylabel("F1 στο σύνολο ελέγχου"); axs[0].set_ylim(.5, .95); comma(axs[0]); axs[2].legend(fontsize=7.5, loc="upper right"); fig.tight_layout(w_pad=.6); save(fig, "f_thoryvos")

# Κόστος ως προς τον λόγο r
t = rd("kostos_varh"); r = np.logspace(0, 2.5, 100); fig, ax = plt.subplots(figsize=(4.4, 2.6))
for w, c, ls in ((1, P[0], "-"), (5, P[2], "-."), (20, P[4], ":"), (50, P[1], "--")):
    q = t[t["βάρος"] == w].iloc[0]; ax.plot(r, (r * q.FN + q.FP) / (r * 271), c=c, ls=ls, label=f"βάρος {w}")
ax.set_xscale("log"); ax.set_ylim(0, .6); ax.set_xlabel("Λόγος κόστους r (χαμένη βλάβη προς ψευδή συναγερμό)"); ax.set_ylabel("Σχετικό κόστος"); ax.set_xticks([1, 10, 100], ["1", "10", "100"]); comma(ax); ax.legend(ncol=2, fontsize=8); save(fig, "f_kostos_logos")

# Σημαντικότητα: Gini και αναδιάταξη
t = rd("shmantikothta_anadiataksh").sort_values("gini"); NM = {"type": "Τύπος", "air_K": "T αέρα", "proc_K": "T διεργασίας", "rpm": "Στροφές", "torque_Nm": "Ροπή", "wear_min": "Φθορά", "dT_K": "ΔT", "power_W": "Ισχύς P", "strain_minNm": "Φθορά×Ροπή"}
fig, ax = plt.subplots(figsize=(4.6, 2.9)); y = np.arange(len(t)); ax.barh(y + .2, t.gini, .38, color=P[1], label="μείωση Gini"); ax.barh(y - .2, t["αναδιάταξη"], .38, xerr=t["std"], color=P[0], error_kw=dict(lw=.7), label="πτώση F1 με αναδιάταξη")
ax.set_yticks(y, [NM[f] for f in t["χαρακτηριστικό"]]); ax.set_xlabel("Σημαντικότητα"); comma(ax, "x", 2); ax.legend(loc="lower right"); save(fig, "f_anadiataksh")

# Ένας αισθητήρας τη φορά
t = rd("enas_aisthitiras").set_index("αισθητήρας"); fig, ax = plt.subplots(figsize=(W, 1.9)); A = t.T.values
ax.imshow(A, cmap=CM, vmin=0, vmax=1, aspect="auto")
for i in range(4):
    for j in range(17): ax.text(j, i, gr(A[i, j]), ha="center", va="center", fontsize=6.6, color="white" if A[i, j] > .7 else "black", weight="bold" if A[i, j] == A[i].max() else "normal")
ax.set_yticks(range(4), ["Ψύκτης", "Βαλβίδα", "Αντλία", "Συσσωρευτής"]); ax.set_xticks(range(17), t.index, fontsize=7.3); ax.tick_params(length=0); save(fig, "f_enas_aisthitiras")

# Μετατόπιση από τη θερμοκρασία
h = load_features(); fig, axs = plt.subplots(1, 2, figsize=(W, 2.7)); VC = {73: P[0], 80: P[2], 90: P[3], 100: P[1]}
for k, c in VC.items(): q = h[h.valve == k]; axs[0].scatter(q.TS4_mean, q.PS2_slope, s=2, c=c, lw=0, label=f"{k}%")
z = h.groupby("cooler")[["PS2_slope", "TS4_mean"]].transform(lambda v: (v - v.mean()) / v.std())
for j, (ck, mk) in enumerate(((3, "3%"), (20, "20%"), (100, "100%"))):
    for i, (k, c) in enumerate(VC.items()):
        v = z.PS2_slope[(h.cooler == ck) & (h.valve == k)]; bp = axs[1].boxplot([v], positions=[j * 5 + i], widths=.7, showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=.8), boxprops=dict(fc=c, lw=.5), whiskerprops=dict(lw=.6), capprops=dict(lw=.6))
axs[1].set_xticks([1.5, 6.5, 11.5], ["3%", "20%", "100%"]); axs[1].set_xlabel("Κατάσταση ψύκτη"); axs[1].set_ylabel("Τυποποιημένη κλίση PS2"); axs[0].set_xlabel("Μέση TS4 [°C]"); axs[0].set_ylabel("Κλίση PS2 [bar/s]"); comma(axs[0], nd=2)
axs[0].set_ylim(1.64, 2.1); axs[0].legend(title="Βαλβίδα", title_fontsize=7.5, fontsize=7.5, markerscale=3, loc="upper left", handletextpad=.1); axs[0].set_title("(α) απόλυτες τιμές"); axs[1].set_title("(β) ανά κατάσταση ψύκτη"); fig.tight_layout(); save(fig, "f_metatopish")

# Απόλυτες και τυποποιημένες τιμές
t = rd("typopoihsh_ana_psykth"); fig, axs = plt.subplots(1, 3, figsize=(W, 2.3), sharey=True)
for ax, c, n in zip(axs, ("valve", "pump", "accumulator"), ("Βαλβίδα", "Αντλία", "Συσσωρευτής")):
    for i, (k, col) in enumerate((("απόλυτες", P[1]), ("τυποποιημένες", P[0]))):
        q = t[(t["εξάρτημα"] == c) & (t["τιμές"] == k)]["μέση"].values; ba = ax.bar(np.arange(3) + (i - .5) * .38, q, .36, color=col, label=k); ax.bar_label(ba, [gr(v) for v in q], fontsize=7, padding=1)
    ax.set_xticks(range(3), ["Δέντρο", "RF", "Λογ."]); ax.set_title(n)
axs[0].set_ylim(0, 1); axs[0].set_ylabel("macro-F1, άγνωστος ψύκτης"); comma(axs[0]); axs[2].legend(loc="upper right", fontsize=7.5); fig.tight_layout(w_pad=.6); save(fig, "f_typopoihsh")

print("σχήματα:", len(list(FIG.glob("f_*.pdf"))))
