"""
make_figures.py - draws the figures that compare the three candidate models. Run verify.py for all three rules first
(it writes the results/<experiment>_<rule>.json files read here), and word_relations.py for figure 9.
Needs matplotlib. Matrices show seed 0; curves are means over the seeds, bars show the lowest and highest seed.

    python make_figures.py --mnist FOLDER          all figures
    python make_figures.py --only tree,words       some of them
Each figure is saved twice in figures/: name.png, and name_caption.png with the caption in a separate strip below.
"""
# options, results, line breaks in captions
import argparse, json, textwrap
# arrays
import numpy as np
# plotting library
import matplotlib
# draw to files, no window
matplotlib.use("Agg")
# plotting functions
import matplotlib.pyplot as plt
# the experiments, the model and the data generators
from verify import *

# common look of all figures
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.spines.top": False,
                     # no frame at the right side and around legends
                     "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8.5, "savefig.dpi": 170})
# the three candidates: name in the code, name in the figures, color, symbol
CAND = (("input-mean", "Input-mean", "#1f5fa8", "o"), ("learn-mean", "Learn-mean", "#d1661a", "s"), ("balance", "Balance", "#2e8b6f", "^"))
# color of reference lines
GREY = "#6b6b6b"
# letters of the panels
ABC = "abcdefghijklmnopqrstuvwxyz"
# captions of all figures drawn in this run
CAP = {}


# FUNCTION res: read the results of one experiment for one candidate
def res(name, rule):
    # one list of rows (one per seed) for every condition
    return json.load(open(HERE / "results" / f"{name}_{rule}.json"))


# FUNCTION save: write a figure without and with its caption strip
def save(fig, name, caption):
    # full path without ending
    path = str(HERE / "figures" / name)
    # the figure alone
    fig.savefig(path + ".png", bbox_inches="tight", facecolor="white")
    # free the memory
    plt.close(fig)
    # read it back to learn its size in pixels
    im = plt.imread(path + ".png"); h, w = im.shape[:2]
    # break the caption into lines that fit the width
    lines = textwrap.wrap(caption, int(w / 170 * 15.5))
    # height of the caption strip in pixels
    strip = (0.18 * len(lines) + 0.25) * 170
    # new, taller figure
    f = plt.figure(figsize=(w / 170, (h + strip) / 170))
    # the picture fills the upper part
    ax = f.add_axes([0, strip / (h + strip), 1, h / (h + strip)])
    # draw it without axes
    ax.imshow(im, aspect="auto"); ax.axis("off")
    # the caption fills the strip below
    f.text(0.1 / (w / 170), (strip - 20) / (h + strip), "\n".join(lines), va="top", fontsize=9.5, linespacing=1.25)
    # write the version with caption
    f.savefig(path + "_caption.png", facecolor="white"); plt.close(f)
    # keep the text for captions.json
    CAP[name] = caption


# FUNCTION mat: draw one matrix; groups: class boundaries, names: (position, text) of the row labels
def mat(ax, M, title="", cmap="RdBu_r", v=(-1, 1), groups=(), names=None):
    # the matrix as colored squares; large matrices are smoothed when they are reduced in size
    h = ax.imshow(M, cmap=cmap, vmin=v[0], vmax=v[1], interpolation="nearest" if len(M) < 400 else "antialiased")
    # title, no ticks
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    # thin frame on all four sides
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.6)
    # one horizontal and one vertical line per class boundary
    for q in groups: ax.axhline(q - .5, color="k", lw=.35, alpha=.6); ax.axvline(q - .5, color="k", lw=.35, alpha=.6)
    # row names, if given
    if names:
        # position and text
        ax.set_yticks([c for c, _ in names]); ax.set_yticklabels([t for _, t in names], fontsize=8); ax.tick_params(length=0)
    # needed for the color bar
    return h


# FUNCTION bar: color bar beside one or several axes
def bar(fig, h, axes, label):
    # thin bar with its label
    c = fig.colorbar(h, ax=axes, shrink=.75, pad=.012, aspect=18); c.set_label(label); c.outline.set_linewidth(.5)


# FUNCTION curve: mean over the seeds, bars from the lowest to the highest seed
#   rows: one list of results per x value; q, i: name and position of the number to plot
def curve(ax, x, rows, q, i, color, label, ls="-", marker="o"):
    # table: x values x seeds
    v = np.array([[np.ravel(r[q])[i] for r in row] for row in rows])
    # line with bars
    ax.errorbar(x, v.mean(1), [v.mean(1) - v.min(1), v.max(1) - v.mean(1)], color=color, label=label, ls=ls, marker=marker, ms=5, lw=1.5, elinewidth=1)


# FUNCTION train: a trained candidate model with seed 0
def train(rule, S, schedule, **options):
    # same scaffold and start weights for the three candidates
    return MeshCluster(seed=0, rule=rule, **options).fit(S, schedule)


# ------------------------------------------------------------------ 1, 2: MNIST
# FIGURES 1 and 2: images
def fig_mnist(a):
    # images and digits
    tr, te, y = load_mnist(a.mnist)
    # 1,000 training images, as in verify.py with seed 0
    S = tr[np.random.default_rng(1000).permutation(60000)[:1000]]
    # 600 test images sorted by digit; positions of the digit boundaries and names
    o = np.argsort(y[:600], kind="stable"); X, d = te[:600][o], y[:600][o]; b = np.flatnonzero(np.diff(d)) + 1
    # center of every digit block
    nm = [(np.flatnonzero(d == q).mean(), str(q)) for q in range(10)]
    # input images relative to the mean training image, length 1
    x = unit(X - S.mean(0))
    # ---- figure 1: k = 1
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.4), layout="constrained")
    # panel a: similarity of the inputs
    h = mat(ax[0, 0], x @ x.T, "a  Input images", groups=b, names=nm); ax[0, 0].set_ylabel("true digit")
    # one column per candidate
    for j, (rule, name, col, mk) in enumerate(CAND, 1):
        # trained with k = 1
        m = train(rule, S, [(1, 60)], NL=30, NH=1000)
        # decoded patterns of the test images
        D = unit(m.decode(m.assign(X, 1))); mat(ax[0, j], D @ D.T, f"{ABC[j]}  Decoded, {name}", groups=b)
        # how many of the 10,000 test images take each label
        n = m.assign(te, 1).sum(0); order = np.argsort(-n, kind="stable")
        # pattern of every label, with the mean image added back
        P = m.decode(np.eye(30, dtype=np.float32)) + m.s_mean
        # empty 5 x 6 picture
        grid = np.full((5 * 29, 6 * 29), 1.0)
        # most used label first; unused labels stay white
        for q, l in enumerate(order):
            # place the 28 x 28 pattern
            if n[l] > 0: grid[q // 6 * 29:q // 6 * 29 + 28, q % 6 * 29:q % 6 * 29 + 28] = P[l].reshape(28, 28)
        # draw the grid
        ax[1, j].imshow(grid, cmap="gray", vmin=-1, vmax=1); ax[1, j].axis("off"); ax[1, j].set_title(f"{ABC[j + 4]}  Label patterns, {name}")
        # panel e: agreement with the digits against labels in use, one symbol per seed
        r = res("rules", rule)["feedback error (this model)"]; ax[1, 0].plot([q["labels_used"] for q in r], [q["ami"] for q in r], mk, color=col, ms=7, label=name)
    # k-means on the same images with 30 and with 10 clusters, for comparison
    r = [q for K in (30, 10) for q in res("rules", "learn-mean")[f"k-means, {K} clusters"]]; ax[1, 0].plot([q["labels_used"] for q in r], [q["ami"] for q in r], "x", color=GREY, ms=7, label="k-means (10 or 30)")
    # true number of digits
    ax[1, 0].axvline(10, color=GREY, ls=":", lw=1); ax[1, 0].text(10.4, .385, "10 digits", color=GREY, fontsize=8.5)
    # axis texts
    ax[1, 0].set_xlabel("labels in use (of 30)"); ax[1, 0].set_ylabel("AMI with the digits"); ax[1, 0].set_title("e  Clustering of new images"); ax[1, 0].legend(loc="lower left", bbox_to_anchor=(.02, .08)); ax[1, 0].set(xlim=(8, 31.5), ylim=(.38, .58), xticks=(10, 15, 20, 25, 30))
    # color bar and x labels
    bar(fig, h, ax[0, 3], "cosine similarity")
    # the four matrices show the same images
    for q in ax[0]: q.set_xlabel("600 test images, by digit")
    # write figure 1
    save(fig, "fig1_mnist_k1", "Figure 1. The three candidates with k = 1 on MNIST (30 labels, N_H = 1000, trained on 1,000 images for 60 rounds, shown on new test images). (a) Sample × sample: x and y are the same 600 test images, sorted by their true digit; color: cosine similarity of two images after subtracting the mean image. (b-d) Same images and order; color: cosine similarity of the patterns decoded from their active label. (e) x: number of labels active for at least one of 10,000 test images; y: adjusted mutual information (AMI) between labels and true digits: 1 = identical, 0 = chance; using more labels than needed is not rewarded; one symbol per seed (3 seeds). (f-h) Pattern decoded from each label, most used label first, read left to right; labels that are never active are left white. Digits are used only for sorting and scoring.")
    # ---- figure 2: k = 3
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.4), layout="constrained"); xs = np.arange(4)
    # panel a: similarity of the inputs
    h = mat(ax[0, 0], x @ x.T, "a  Input images", groups=b, names=nm); ax[0, 0].set_ylabel("true digit")
    # one column per candidate
    for j, (rule, name, col, mk) in enumerate(CAND, 1):
        # trained and read with k = 3
        m = train(rule, S, [(3, 60)], NL=30); g = m.assign(X, 3)
        # shared labels of every pair of images
        h2 = mat(ax[0, j], g @ g.T / 3, f"{ABC[j]}  Shared labels, {name}", "Blues", (0, 1), b)
        # fraction of the test images for which each label is active, most used label first
        ax[1, 0].plot(np.arange(1, 31), np.sort(m.assign(te, 3).mean(0))[::-1], color=col, marker=mk, ms=4, lw=1.3, label=name)
        # results of the three seeds
        r = res("soft", rule)
        # panel f: mean similarity for each number of shared labels
        v = np.array([q["image_similarity_by_shared"] for q in r["k=3"]]); ax[1, 1].errorbar(xs, v.mean(0), [v.mean(0) - v.min(0), v.max(0) - v.mean(0)], color=col, marker=mk, ms=5, lw=1.5, label=name)
        # panels g and h: rank correlation and purity for k = 1, 2, 3
        for q, key in ((2, "rank_corr"), (3, "ami")): curve(ax[1, q], (1, 2, 3), [r[f"k={k}"] for k in (1, 2, 3)], key, 0, col, name, marker=mk)
    # if all labels were used equally often
    ax[1, 0].axhline(.1, color=GREY, ls=":", lw=1); ax[1, 0].text(30, .115, "equal use", color=GREY, ha="right", fontsize=8.5)
    # axis texts
    ax[1, 0].set(xlabel="label, most used first", ylabel="fraction of images", title="e  Use of the labels, k = 3", ylim=(0, None)); ax[1, 0].legend()
    # axis texts
    ax[1, 1].set(xlabel="labels shared by two images", ylabel="mean cosine similarity", title="f  Similarity of image pairs", xticks=xs)
    # axis texts
    ax[1, 2].set(xlabel="k (training and readout)", ylabel="rank correlation", title="g  Shared labels vs similarity", xticks=(1, 2, 3), ylim=(0, .75))
    # axis texts
    ax[1, 3].set(xlabel="k (training and readout)", ylabel="AMI with the digits", title="h  Label sets vs digits", xticks=(1, 2, 3), ylim=(0, .6))
    # x labels of the matrices
    for q in ax[0]: q.set_xlabel("600 test images, by digit")
    # color bars
    bar(fig, h, ax[0, 0], "cosine similarity"); bar(fig, h2, ax[0, 3], "shared labels / 3")
    # write figure 2
    save(fig, "fig2_mnist_soft", "Figure 2. Soft clustering of MNIST with the three candidates (30 labels, N_H = 2000, trained on 1,000 images for 60 rounds, shown on new test images). (a) Sample × sample: x and y are the same 600 test images, sorted by true digit; color: cosine similarity after subtracting the mean image. (b-d) Same images and order, trained and read with k = 3; color: number of active labels two images share, divided by 3. (e) x: labels, most used first; y: fraction of 10,000 test images for which the label is active (one seed); dotted: all labels used equally. (f) x: number of labels two images share (k = 3); y: mean cosine similarity of all such pairs. (g) y: Spearman rank correlation between the number of shared labels and the cosine similarity of an image pair. (h) y: adjusted mutual information (AMI) between the sets of active labels and the digits; it falls with k because the images are divided into many more sets than there are digits. In (g, h) x is the k used for training and readout. Curves: mean of 3 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 3, 4: hierarchy
# FIGURES 3 and 4: hierarchical data
def fig_tree(a):
    # 1,000 patterns; 10 large x 10 middle classes x 10 patterns
    S, cl = tree_patterns(seed=0); x = unit(S - S.mean(0))
    # zoom: the first two large classes; class boundaries
    z = slice(0, 200); large, middle = np.arange(100, 1000, 100), np.arange(10, 200, 10)
    # one row per candidate
    fig, ax = plt.subplots(3, 5, figsize=(13, 8), layout="constrained")
    # first column: inputs
    h = mat(ax[0, 0], x @ x.T, "a  Input, all", groups=large); mat(ax[1, 0], x[z] @ x[z].T, "b  Input, zoom", groups=middle); ax[2, 0].axis("off")
    # one row per candidate
    for i, (rule, name, col, mk) in enumerate(CAND):
        # trained with k = 1, then 2, then 3
        m = train(rule, S, GROW)
        # readout k = 3 and k = 1
        for q, k in ((1, 3), (3, 1)):
            # decoded patterns
            D = unit(m.decode(m.assign(S, k)))
            # all patterns, and the zoom
            mat(ax[i, q], D @ D.T, f"{ABC[2 + 4 * i + q - 1]}  k = {k}, all", groups=large); mat(ax[i, q + 1], D[z] @ D[z].T, f"{ABC[2 + 4 * i + q]}  k = {k}, zoom", groups=middle)
        # name of the candidate
        ax[i, 1].set_ylabel(name, fontsize=12, fontweight="bold")
    # color bar
    bar(fig, h, ax[:, 4], "cosine similarity")
    # write figure 3
    save(fig, "fig3_tree_matrices", "Figure 3. Hierarchical data: similarity between patterns for the three candidates. Data: 1,000 generated patterns, 10 large classes × 10 middle classes × 10 patterns; each network (20 labels, N_H = 2000) was trained with k = 1, then 2, then 3 (40 rounds each). All panels are sample × sample: x and y are the same patterns in the same order. \"All\": 1,000 patterns, thin lines separate large classes (100 patterns each). \"Zoom\": the first two large classes, thin lines separate middle classes (10 patterns each). Color: cosine similarity of the input patterns (a, b) or of the patterns decoded at readout k (c-n). One row per candidate. Small squares along the diagonal mean that middle classes are kept apart; one uniform large square means that a whole large class decodes to one pattern.")
    # ---- figure 4: levels
    ks = (1, 2, 3, 5); fig, ax = plt.subplots(2, 5, figsize=(14, 6), layout="constrained")
    # one row per training
    for i, t in enumerate(TRAIN):
        # one curve per candidate in every panel
        for rule, name, col, mk in CAND:
            # results of the three seeds
            r = res("tree", rule); rows = [r[f"{t} | read k={k}"] for k in ks]
            # similarity to the pattern, its middle-class mean, its large-class mean
            for q in range(3): curve(ax[i, q], ks, rows, "cos", q, col, name, marker=mk)
            # number of attractors in use
            curve(ax[i, 4], ks, rows, "attractors", 0, col, name, marker=mk)
            # agreement of the attractors with the middle classes (solid) and the large classes (dashed)
            curve(ax[i, 3], ks, rows, "ami", 0, col, "middle classes", marker=mk); curve(ax[i, 3], ks, rows, "ami", 1, col, "large classes", ls="--", marker=mk)
        # the same network before learning, candidate Learn-mean
        r = res("tree", "learn-mean"); v = [np.mean([q["cos"] for q in r[f"not trained | read k={k}"]], 0) for k in ks]
        # dotted reference lines
        for q in range(3): ax[i, q].plot(ks, [w[q] for w in v], color=GREY, ls=":", lw=1.2, label="before training"); ax[i, q].set_ylim(-.06, .95)
        # titles
        for q, s in enumerate(("the pattern itself", "its middle-class mean", "its large-class mean")): ax[i, q].set_title(f"{ABC[5 * i + q]}  Similarity to {s}", fontsize=9.5)
        # y label with the training
        ax[i, 0].set_ylabel(("trained with k = 3" if i == 0 else "trained with k = 1, then 2, then 3") + "\n\ncosine similarity")
        # last panel: number of attractors
        ax[i, 4].set(title=f"{ABC[5 * i + 4]}  Attractors in use", ylabel="number", yscale="log"); ax[i, 4].set_yticks((20, 50, 100, 200, 500)); ax[i, 4].set_yticklabels((20, 50, 100, 200, 500)); ax[i, 4].minorticks_off()
        # agreement panel
        ax[i, 3].set(title=f"{ABC[5 * i + 3]}  Attractors vs classes", ylabel="AMI", ylim=(0, 1)); ax[i, 3].legend(*[v[-2:] for v in ax[i, 3].get_legend_handles_labels()], loc="lower left")
        # x axis
        for q in ax[i]: q.set_xticks(ks); q.set_xlabel("readout k")
    # one legend
    ax[0, 0].legend(loc="upper left")
    # write figure 4
    save(fig, "fig4_tree_levels", "Figure 4. Which level does the decoded pattern resemble? Same data as Figure 3 (1,000 patterns, 10 large × 10 middle classes). x: number of labels kept at readout (readout k). (a-c, f-h) y: cosine similarity between the pattern decoded for a sample and the sample itself, the mean of its middle class, or the mean of its large class, averaged over samples; dotted: the network before training. (d, i) y: adjusted mutual information (AMI) between the sets of active labels and the middle classes (solid) or the large classes (dashed); 1 = identical, 0 = chance. (e, j) y: number of different sets of active labels taken by the 1,000 patterns (logarithmic). Top row: trained with k = 3 for 120 rounds; bottom row: k = 1, then 2, then 3, 40 rounds each. Mean of 3 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 5: load
# FIGURE 5: number of patterns
def fig_load(a):
    # numbers of patterns
    ns = (100, 300, 1000, 3000); fig, ax = plt.subplots(4, 4, figsize=(11.5, 11.5), layout="constrained")
    # one row per candidate
    for i, (rule, name, col, mk) in enumerate(CAND):
        # one column per number of patterns
        for j, n in enumerate(ns):
            # always 5 large x 5 middle classes
            S, cl = tree_patterns((5, 5, n // 25), seed=0); m = train(rule, S, GROW); D = unit(m.decode(m.assign(S, 3)))
            # similarity of the decoded patterns
            h = mat(ax[i, j], D @ D.T, f"{ABC[4 * i + j]}  {n:,} patterns", groups=np.arange(1, 25) * n // 25)
        # name of the candidate
        ax[i, 0].set_ylabel(name, fontsize=12, fontweight="bold")
        # results of the three seeds; solid: k = 1, 2, 3, dashed: fixed k = 3
        r = res("load", rule)
        # both trainings
        for t, ls in (("k=1 then 2 then 3", "-"), ("fixed k=3", "--")):
            # one list of rows per number of patterns
            rows = [r[f"{n} patterns | {t} | read k=3"] for n in ns]
            # attractors, patterns that recall themselves, similarity to the pattern and to the middle-class mean
            for q, (key, p) in enumerate((("attractors", 0), ("finds", 0), ("cos", 0), ("cos", 1))): curve(ax[3, q], ns, rows, key, p, col, name + (", fixed k = 3" if ls == "--" else ""), ls=ls, marker=mk)
    # color bar
    bar(fig, h, ax[:3, 3], "cosine similarity")
    # reference lines of the first curve panel
    for v, s in ((1140, "capacity (1,140)"), (25, "25 middle classes")): ax[3, 0].axhline(v, color=GREY, ls=":", lw=1); ax[3, 0].text(95, v * 1.08, s, color=GREY, fontsize=8.5)
    # logarithmic number axis
    ax[3, 0].set(yscale="log", ylim=(18, 2500), ylabel="number")
    # titles
    for q, s in enumerate(("Attractors in use", "Patterns that recall themselves", "Decoded vs pattern itself", "Decoded vs middle-class mean")): ax[3, q].set_title(f"{ABC[12 + q]}  {s}", fontsize=9.5)
    # y labels
    ax[3, 1].set_ylabel("fraction of patterns"); ax[3, 2].set_ylabel("cosine similarity"); ax[3, 3].set_ylabel("cosine similarity")
    # range of the last three panels
    for q in ax[3, 1:]: q.set_ylim(0, 1.03)
    # logarithmic x axis with the four sizes
    for q in ax[3]: q.set_xscale("log"); q.set_xticks(ns); q.set_xticklabels([f"{n:,}" for n in ns]); q.minorticks_off(); q.set_xlabel("number of patterns")
    # legend below the panels
    fig.legend(*ax[3, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    # write figure 5
    save(fig, "fig5_load", "Figure 5. Effect of the number of patterns for the three candidates. Data: always 5 large × 5 middle classes; only the number of patterns per middle class changes (4, 12, 40, 120). Network: 20 labels, N_H = 2000, read at k = 3, where C(20,3) = 1,140 different label sets exist (capacity). (a-l) Sample × sample, trained with k = 1, then 2, then 3: x and y are the same patterns in class order; color: cosine similarity of the decoded patterns; thin lines separate middle classes. Fine structure inside a small square means that single patterns are kept; a uniform square means that the class decodes to one pattern. (m-p) x: number of patterns (logarithmic). (m) y: number of different sets of active labels in use. (n) y: fraction of patterns whose decoded pattern is, among all stored patterns, most similar to the pattern itself. (o, p) y: cosine similarity of the decoded pattern to the pattern itself or to the mean of its middle class. Solid: trained with k = 1, then 2, then 3; dashed: fixed k = 3. Mean of 3 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 6: labels in use
# FIGURE 6: unrelated classes
def fig_labels(a):
    # example data: 5 classes, 20% flipped, sorted by class
    S, y = flat_classes(5, .2, seed=0); o = np.argsort(y, kind="stable"); x = unit(S - S.mean(0))[o]; b = np.arange(120, 600, 120); Cs = (3, 5, 10, 15)
    # layout
    fig, ax = plt.subplots(4, 4, figsize=(12, 11.8), layout="constrained"); h = mat(ax[0, 0], x @ x.T, "a  Input samples", groups=b)
    # one column per candidate
    for j, (rule, name, col, mk) in enumerate(CAND, 1):
        # small learning rate, k = 3
        m = train(rule, S, [(3, 60)], NH=1000, eta=.01); g = m.assign(S, 3)[o]
        # shared labels of every pair of samples
        h2 = mat(ax[0, j], g @ g.T / 3, f"{ABC[j]}  Shared labels, {name}", "Blues", (0, 1), b)
        # results of the three seeds
        r = res("labels", rule)
        # number of sets at 20% noise, agreement with the classes at 20% and at 35% noise
        for i, (noise, key) in enumerate(((.2, "sets_used"), (.2, "ami"), (.35, "ami"))):
            # k = 1: labels in use; k = 3: sets of labels in use
            for q, (k, eta) in enumerate(((1, .1), (1, .01), (3, .1), (3, .01))): curve(ax[i + 1, q], Cs, [r[f"k={k} classes={C} noise={noise} samples=600 eta={eta}"] for C in Cs], key, 0, col, name, marker=mk)
    # titles and axes of the twelve panels
    for i, noise in enumerate((20, 20, 35)):
        # one panel per k and learning rate
        for q, (k, eta) in enumerate(((1, .1), (1, .01), (3, .1), (3, .01))):
            # reference: one attractor per class
            p = ax[i + 1, q]; p.set_title(f"{ABC[4 + 4 * i + q]}  k = {k}, η = {eta}, {noise}% flipped", fontsize=9.5)
            # axes; logarithmic because k = 3 can use hundreds of sets
            p.set(xlabel="classes in the data", xticks=Cs)
            # numbers of attractors, with the ideal line
            if i == 0: p.plot(Cs, Cs, color=GREY, ls="--", lw=1.2, label="one per class"); p.set(yscale="log", ylim=(2, 100)); p.set_yticks((3, 10, 30)); p.set_yticklabels((3, 10, 30)); p.minorticks_off()
            # agreement
            else: p.set_ylim(0, 1.05)
        # y label
        ax[i + 1, 0].set_ylabel("attractors in use" if i == 0 else "AMI with the classes")
    # legend, axis texts, color bars
    ax[1, 0].legend(loc="upper left"); bar(fig, h, ax[0, 0], "cosine similarity"); bar(fig, h2, ax[0, 3], "shared labels / 3")
    # the four matrices show the same samples
    for q in ax[0]: q.set_xlabel("600 samples, by class")
    # write figure 6
    save(fig, "fig6_unused_labels", "Figure 6. Do only the needed attractors become active? Data: 3 to 15 unrelated random classes, 600 samples; a sample is its class prototype with some features flipped. Network: 20 labels, N_H = 1000, 60 rounds. (a) Sample × sample for 5 classes with 20% flipped features: x and y are the same samples, sorted by class; color: cosine similarity after subtracting the mean. (b-d) Same samples; color: number of active labels two samples share, divided by 3 (trained and read with k = 3, learning rate η = 0.01). (e-p) x: number of classes in the data. (e-h) y: number of different sets of active labels in use (attractors; for k = 1 this is the number of labels in use), logarithmic; dashed: one per class. (i-p) y: adjusted mutual information (AMI) between these sets and the true classes: 1 = exactly one set per class, 0 = chance; both splitting a class and merging classes lower it. Mean of 3 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 7: learning rate
# FIGURE 7: learning rate on hierarchical data
def fig_smalleta(a):
    # 5 large x 5 middle classes x 40 patterns
    S, cl = tree_patterns((5, 5, 40), seed=0); E = (.1, .01, .003, .001); fig, ax = plt.subplots(4, 4, figsize=(11.5, 11.5), layout="constrained")
    # one row per candidate
    for i, (rule, name, col, mk) in enumerate(CAND):
        # one column per learning rate
        for j, e in enumerate(E):
            # decoded at k = 1
            m = train(rule, S, GROW, eta=e); D = unit(m.decode(m.assign(S, 1))); h = mat(ax[i, j], D @ D.T, f"{ABC[4 * i + j]}  η = {e}", groups=np.arange(40, 1000, 40))
        # name of the candidate
        ax[i, 0].set_ylabel(name, fontsize=12, fontweight="bold")
        # results of the three seeds
        r = res("smalleta", rule); R = lambda k: [r[f"k=1 then 2 then 3 | eta={e} | read k={k}"] for e in E]
        # attractors at k = 1; agreement with the large classes at k = 1 and with the middle classes at k = 3
        curve(ax[3, 0], E, R(1), "attractors", 0, col, name, marker=mk); curve(ax[3, 1], E, R(1), "ami", 1, col, name, marker=mk); curve(ax[3, 2], E, R(3), "ami", 0, col, name, marker=mk)
        # similarity to the large-class mean at k = 1
        curve(ax[3, 3], E, R(1), "cos", 2, col, name, marker=mk)
    # color bar and legend
    bar(fig, h, ax[:3, 3], "cosine similarity"); fig.legend(*ax[3, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    # reference line: true number of classes
    for q, v, s in ((0, 5, "5 large classes"),): ax[3, q].axhline(v, color=GREY, ls=":", lw=1); ax[3, q].text(.105, v * .96, s, color=GREY, fontsize=8.5, va="top")
    # titles
    for q, s in enumerate(("Labels in use, k = 1", "Labels vs large classes, k = 1", "Sets vs middle classes, k = 3", "Large-class mean, k = 1")): ax[3, q].set_title(f"{ABC[12 + q]}  {s}", fontsize=9.5)
    # y axes
    ax[3, 0].set(ylabel="number", ylim=(0, 21), yticks=(0, 5, 10, 15, 20)); ax[3, 1].set(ylabel="AMI", ylim=(0, 1.03)); ax[3, 2].set(ylabel="AMI", ylim=(0, 1.03)); ax[3, 3].set(ylabel="cosine similarity", ylim=(0, 1.03))
    # learning rate decreases to the right
    for q in ax[3]: q.set_xscale("log"); q.set_xticks(E); q.set_xticklabels(E); q.minorticks_off(); q.invert_xaxis(); q.set_xlabel("learning rate η")
    # write figure 7
    save(fig, "fig7_learning_rate", "Figure 7. Effect of the learning rate on hierarchical data for the three candidates. Data: 1,000 patterns, 5 large × 5 middle classes × 40 patterns; 20 labels, N_H = 2000, trained with k = 1, then 2, then 3 (40 rounds each). (a-l) Sample × sample: x and y are the same patterns in class order; color: cosine similarity of the patterns decoded at readout k = 1; thin lines separate middle classes (40 patterns each), and five neighboring middle classes form one large class. (m-p) x: learning rate η, decreasing to the right. (m) y: number of labels in use at readout k = 1; dotted: number of large classes. (n) y: adjusted mutual information (AMI) between the active label at k = 1 and the large classes; 1 = exactly one label per large class, 0 = chance. (o) y: AMI between the sets of active labels at k = 3 and the middle classes. (p) y: cosine similarity of the pattern decoded at k = 1 to the mean of its large class. Mean of 3 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 8: words
# FIGURE 8: words, three candidates
def fig_words(a):
    # word vectors and class names
    z = np.load(HERE / "words_data.npz"); W, Q = word_codes(z["vec"], z["category_vec"], seed=0); names = list(z["category_names"])
    # sort the words by large class, then middle class
    o = np.lexsort(([names.index(q) for q in z["middle"]], [names.index(q) for q in z["large"]])); mi = z["middle"][o]
    # class boundaries and positions of the class names
    b = np.flatnonzero(mi[1:] != mi[:-1]) + 1; nm = [(np.flatnonzero(mi == q).mean(), q) for q in names[:12]]
    # layout; input similarity
    x = unit(W - W.mean(0))[o]; fig, ax = plt.subplots(3, 4, figsize=(12.5, 9.4), layout="constrained"); h = mat(ax[0, 0], x @ x.T, "a  Input words", groups=b, names=nm); ks = (1, 2, 3, 5)
    # one column per candidate
    for j, (rule, name, col, mk) in enumerate(CAND, 1):
        # trained with k = 1, then 2, then 3, without category words
        m = train(rule, W, GROW)
        # decoded at k = 3 (first row) and k = 1 (second row)
        for i, k in ((0, 3), (1, 1)): D = unit(m.decode(m.assign(W, k)))[o]; mat(ax[i, j], D @ D.T, f"{ABC[3 * i + j]}  {name}, k = {k}", groups=b)
        # results of the three seeds
        r = res("words", rule); R = lambda t: [r[f"category words {t} | k=1 then 2 then 3 | read k={k}"] for k in ks]
        # similarity to the word itself, its middle class, its large class
        for q in range(3): curve(ax[2, q], ks, R("not trained"), "cos", q, col, name, marker=mk)
        # is any of the 15 category words the closest word? without and with training on them
        curve(ax[2, 3], ks, R("not trained"), "nearest_is_a_category_word", 0, col, name, marker=mk); curve(ax[2, 3], ks, R("also trained"), "nearest_is_a_category_word", 0, col, name + ", also trained", ls="--", marker=mk)
    # panel e: legend of the curves
    ax[1, 0].axis("off"); ax[1, 0].legend(*ax[2, 3].get_legend_handles_labels(), loc="center", title="curves in (h-k)", fontsize=9.5)
    # chance level of the last panel
    ax[2, 3].axhline(15 / 186, color=GREY, ls=":", lw=1); ax[2, 3].text(3, 15 / 186 + .015, "chance", color=GREY, ha="center", fontsize=8.5)
    # titles and ranges
    for q, s in enumerate(("Similarity to the word itself", "Similarity to middle-class mean", "Similarity to large-class mean", "Closest word is a category word")): ax[2, q].set(title=f"{'hijk'[q]}  {s}", xlabel="readout k", xticks=ks, ylim=(0, 1)); ax[2, q].title.set_fontsize(9.5)
    # y labels and color bar
    ax[2, 0].set_ylabel("cosine similarity"); ax[2, 3].set_ylabel("fraction of words"); bar(fig, h, ax[:2, 3], "cosine similarity")
    # write figure 8
    save(fig, "fig8_words", "Figure 8. Words with the three candidates. Data: 171 nouns in 12 middle classes (names at the left) and 3 large classes (animal, food, artifact) from WordNet; spaCy word vectors turned into -1/+1 codes with 784 features. Networks: 20 labels, N_H = 2000, trained with k = 1, then 2, then 3. (a-d, e-g) Word × word: x and y are the same words, sorted by class; color: cosine similarity of the input codes (a) or of the patterns decoded at readout k = 3 (b-d) or k = 1 (e-g); thin lines separate middle classes. (h-j) x: readout k; y: cosine similarity of the decoded pattern to the word itself, the mean of its middle class, or the mean of its large class. (k) y: fraction of words whose decoded pattern is closer to one of the 15 category words (animal, food, fruit, bird, ...) than to any of the 171 words. Solid: category words were not trained; dashed: they were trained as additional samples; dotted: chance. Mean of 3 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 9: category words and their members
# FIGURE 9: the relation between broader and narrower words
def fig_relation(a):
    # results of word_relations.py
    d = json.load(open(HERE / "results/word_relations.json")); r, net = d["relations"], d["network"]
    # layout
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained"); ax = ax.ravel()
    # panel a: mean similarity of four kinds of pairs
    v = r["mean cosine"]; ax[0].barh(range(4), list(v.values())[::-1], color=["#c9c9c9", "#c9c9c9", "#7a4fa3", "#8fb0d6"]); ax[0].set_yticks(range(4)); ax[0].set_yticklabels([q.replace(" and ", " -\n") for q in v][::-1])
    # numbers at the end of the bars
    for i, q in enumerate(list(v.values())[::-1]): ax[0].text(max(q, 0) + .005, i, f"{q:.2f}", va="center")
    # axis texts
    ax[0].set(xlabel="mean cosine similarity", title="a  A category word is as close as a peer", xlim=(0, .26))
    # panel b: outside words that are closer to the class mean
    v = r["outside words closer to the class mean than"]; x = np.arange(2); col = ("#7a4fa3", "#8fb0d6")
    # median ranks of the category word and of a left-out member
    ax[1].bar(x, [q["median_rank"] - 1 for q in v.values()], color=col, width=.6); ax[1].set_xticks(x); ax[1].set_xticklabels(["the category\nword", "a left-out\nmember"])
    # numbers above the bars
    for i, q in enumerate(v.values()): ax[1].text(i, q["median_rank"] + .5, f"{q['median_rank'] - 1:.0f}", ha="center")
    # axis texts
    ax[1].set(ylabel="outside words that are closer\nto the class mean (median)", title="b  It does not lie at the centre", ylim=(0, 82))
    # panel c: similarity by number of steps
    s = r["steps up"]; k = [int(q) for q in s]; ax[2].plot(k, [q["to_mean"] for q in s.values()], "-o", color="#8fb0d6", label="mean of the category's other words"); ax[2].plot(k, [q["to_name"] for q in s.values()], "-s", color="#7a4fa3", label="category word")
    # axis texts
    ax[2].set(xlabel="steps between word and category", ylabel="cosine similarity to the ...", title="c  The broader the word, the less similar", ylim=(0, .48), xticks=k); ax[2].set_xticklabels([*k[:-1], "≥7"]); ax[2].legend(loc="upper right")
    # panel d: composition of a category word
    v = r["share of the category word"]; left = 0
    # one piece per part
    for (q, w), c in zip(v.items(), ("#8fb0d6", "#e0a030", "#d9d9d9")): ax[3].barh([0], [w], left=left, color=c, height=.45, label=f"{q} ({100 * w:.0f}%)"); left += w
    # legend above the bar
    ax[3].legend(loc="upper left", bbox_to_anchor=(0, .98)); ax[3].set(yticks=[], xlabel="share of the squared length of its vector", title="d  What a category word consists of", ylim=(-.4, 1.4), xlim=(0, 1))
    # panels e and f: names returned by the network
    for p, (src, t) in enumerate((("word vectors", "e  Network, word vectors"), ("WordNet features", "f  Network, WordNet features")), 4):
        # one group of bars per candidate
        for j, (rule, name, c, mk) in enumerate(CAND):
            # one bar per readout k
            for i, kk in enumerate((3, 2, 1)):
                # three seeds of this condition
                w = net[f"{src} | {rule} | read k={kk}"]; m, l = np.mean([q["own_middle"] for q in w]), np.mean([q["own_large"] for q in w]); xp = j * 4 + i
                # correct middle name in color, correct large name in black on top
                ax[p].bar(xp, m, color=c, width=.8); ax[p].bar(xp, l, bottom=m, color="k", width=.8)
                # range over the seeds
                e = [q["own_middle"] for q in w]; ax[p].plot([xp, xp], [min(e), max(e)], color="k", lw=1)
                # readout k below the bar
                ax[p].text(xp, -.012, f"k={kk}", ha="center", va="top", fontsize=8)
            # name of the candidate
            ax[p].text(j * 4 + 1, -.055, name, ha="center", va="top", fontsize=9.5)
        # axis texts
        ax[p].set(xticks=[], ylim=(0, .6), title=t); ax[p].set_ylabel("fraction of words that return\nthe name of their middle class")
    # write figure 9
    save(fig, "fig9_word_relation", f"Figure 9. How a category word relates to the words below it. (a-d) Word vectors only, no network: {r['categories']} WordNet nouns that have 8 to 1,000 other nouns below them (\"category words\", for example food) and those nouns (\"members\", for example bread), in a vocabulary of {r['vocabulary']:,} nouns; averages over categories. (a) Mean cosine similarity for four kinds of word pairs; outside words are nouns that do not belong to the category. (b) y: number of outside words that are closer to the mean vector of the category than the category word itself is, or than one randomly chosen member is (this member is left out of the mean); median over categories. (c) x: number of WordNet steps from a word up to the category; y: cosine similarity of the word to the category word, or to the mean of the category's other members. (d) Squared length of a category word's vector, split into the part along the mean of its members, the part along a direction shared by category words (estimated from unrelated categories only), and the rest. (e, f) The 171 words of Figure 8 in the three candidates (trained with k = 1, then 2, then 3, without category words). y: fraction of words whose decoded pattern is closest, among all 186 words, to the name of their middle class; no word returned the name of its large class (it would be shown in black). (e) Codes from word vectors. (f) Codes from WordNet feature lists: a word has one feature for itself and one for every more general term above it, so a category word has fewer features than its members; this hierarchy was put in on purpose. Mean of 3 seeds; lines: lowest and highest seed.")


# ------------------------------------------------------------------ 10: what the category word has beyond its members
# FIGURE 10: finer analysis of the relation
def fig_finer(a):
    # results of word_relations.py; colors: category word, member, other
    f = json.load(open(HERE / "results/word_relations.json"))["finer"]; V, B, G = "#7a4fa3", "#8fb0d6", "#c9c9c9"
    # layout
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 7.4), layout="constrained", width_ratios=(1, 1, 1.15)); ax = ax.ravel()
    # panel a: distance to the class mean, inside and outside the directions along which members differ
    d = f["squared distance to the class mean"]; keys = ("along the 10 main directions of difference", "in all other directions")
    # one pair of bars per kind of direction
    for i, (who, c, lab) in enumerate((("category_word", V, "category word"), ("left_out_member", B, "left-out member"))):
        # height of the bars
        v = [d[k][who] for k in keys]; ax[0].bar(np.arange(2) + (i - .5) * .36, v, .34, color=c, label=lab)
        # numbers above the bars
        for q, w in enumerate(v): ax[0].text(q + (i - .5) * .36, w + .01, f"{w:.2f}", ha="center", fontsize=9)
    # axis texts
    ax[0].set(xticks=(0, 1), ylabel="squared distance to the class mean", title="a  Not blank where members differ", ylim=(0, .78)); ax[0].set_xticklabels(("along the 10 directions in\nwhich members differ most", "in all other\ndirections"), fontsize=9); ax[0].legend(loc="upper left")
    # panel b: how much of a word can be built from the members
    d = f["share explained by the members"]
    # three words are compared
    for i, (who, c, lab) in enumerate((("category_word", V, "category word"), ("left_out_member", B, "left-out member"), ("unrelated_category_word", G, "unrelated category word"))):
        # mean alone, best weighted sum
        v = [d["mean"][who], d["best weighted sum"][who]]; ax[1].bar(np.arange(2) + (i - 1) * .27, v, .25, color=c, label=lab)
        # numbers above the bars
        for q, w in enumerate(v): ax[1].text(q + (i - 1) * .27, w + .01, f"{w:.2f}", ha="center", fontsize=9)
    # axis texts
    ax[1].set(xticks=(0, 1), ylabel="share of the word's squared length", title="b  Half of it is not in the members", ylim=(0, .78)); ax[1].set_xticklabels(("mean of the\nmembers", "best weighted sum\nof the members"), fontsize=9); ax[1].legend(loc="upper left")
    # panel c: order of the levels along the shared direction
    d = f["higher word further along the shared direction"]
    # two kinds of pairs
    for k, c, m in (("word and category above it", B, "o"), ("category and category above it", V, "s")):
        # pairs with too few examples are left out
        e = [(int(s), q["share"]) for s, q in d[k].items() if q["pairs"] >= 30]; ax[2].plot(*zip(*e), "-" + m, color=c, label=k)
    # chance level and axis texts
    ax[2].axhline(.5, color=GREY, ls=":", lw=1); ax[2].text(1, .51, "chance", color=GREY, fontsize=8.5); ax[2].set(xlabel="steps between the two words", ylabel="fraction of pairs in the right order", title="c  Levels are ordered along a shared direction", ylim=(.4, 1), xticks=range(1, 7)); ax[2].set_xticklabels([1, 2, 3, 4, 5, "≥6"]); ax[2].legend(loc="lower right", bbox_to_anchor=(1, .16))
    # panel d: finding the category word
    d = f["finding the category word"]; lab = ("similarity to the\nclass mean", "+ shared direction", "ignoring usual\ndifferences", "both"); v = [q["median_rank"] for q in d.values()]
    # median ranks
    ax[3].barh(range(4), v[::-1], color=[V, B, B, G]); ax[3].set_yticks(range(4)); ax[3].set_yticklabels(lab[::-1], fontsize=9)
    # numbers at the end of the bars
    for i, w in enumerate(v[::-1]): ax[3].text(w + 1, i, f"{w:.0f}", va="center")
    # axis texts
    ax[3].set(xlabel="median rank of the category word (1 = found)", title="d  Finding the category word", xlim=(0, 88))
    # panels e and f together: words closest to the extra part
    ax[5].remove(); ax[4].remove(); g = fig.add_subplot(ax[0].get_gridspec()[1, 1:]); g.axis("off"); g.set_title("e  Words closest to the part of a category word that is not in its class mean")
    # one line per category
    for i, k in enumerate(("food", "vehicle", "furniture", "clothing", "animal", "bird", "person")):
        # name in bold, then the closest six words
        g.text(0, .9 - i * .135, k, fontweight="bold", transform=g.transAxes); g.text(.17, .9 - i * .135, ", ".join(f["extra part"][k][:6]), transform=g.transAxes)
    # write figure 10
    save(fig, "fig10_beyond_the_mean", f"Figure 10. What does a category word contain beyond the average of its members? Word vectors only, no network; same category words and members as in Figure 9. (a) y: squared distance of a word to the mean of the category's members, split into the 10 directions along which the members differ most and all other directions; compared are the category word and a member left out of the mean ({f['squared distance to the class mean']['categories']} categories with at least 20 members). If a category word had only the features that all members share, its left bar would be much lower than that of a member. (b) y: share of a word's squared length that is reproduced by the mean of the members, or by the best possible weighted sum of the members, for the category word, a left-out member, and the category word of an unrelated category ({f['share explained by the members']['categories']} categories with at most 100 members). (c) x: number of WordNet steps between a word and a category above it, or between two categories; y: fraction of pairs in which the higher word lies further along the direction that category words share (estimated from unrelated categories only). (d) x: median rank of the category word when all 5,794 words are sorted by four scores: similarity to the class mean; the same plus 0.5 × the position along the shared direction; a similarity that gives little weight to directions along which members usually differ (learned from unrelated categories); both. (e) For seven category words: the six words closest to the part that is left after removing the direction of the class mean.")


# ------------------------------------------------------------------ 11: larger range of k
# FIGURE 11: does a larger range of k give more levels?
def fig_krange(a):
    # generated data with 4, 16 and 64 classes; the first 256 patterns are one of the 4 large classes
    S, cl = tree_patterns((4, 4, 4, 16), seed=0); ks = (1, 2, 3, 5, 8); eta = .01; o = np.arange(0, 1024, 2)
    # layout: one row per training, one row for the comparison with the plain average
    fig, ax = plt.subplots(4, 5, figsize=(14.5, 12), layout="constrained"); LEV = (("64 small classes", "#c9a227", "o"), ("16 middle classes", "#7a4fa3", "s"), ("4 large classes", "#222222", "^"))
    # results of the three candidates
    R = {rule: res("krange", rule) for rule, *_ in CAND}; two = "tree 4x4x4x16"
    # one row per training
    for i, (name, sched) in enumerate(RANGE.items()):
        # network of the candidate Input-mean, seed 0
        m = train("input-mean", S, sched, eta=eta)
        # decoded patterns of every second sample, read with k = 1, 3, 8
        for j, k in enumerate((1, 3, 8)):
            # similarity of the decoded patterns; lines separate the 16 middle classes
            D = unit(m.decode(m.assign(S, k)))[o]; h = mat(ax[i, j], D @ D.T, f"{ABC[5 * i + j]}  read at k = {k}", groups=np.arange(32, 512, 32))
        # name of the training
        ax[i, 0].set_ylabel("trained with\n" + name, fontsize=10, fontweight="bold")
        # similarity to, and agreement with, the three levels; Input-mean solid, Balance dashed
        for rule, ls in (("input-mean", "-"), ("balance", "--")):
            # one curve per level
            for q, (lab, c, mk) in enumerate(LEV):
                # results of the three seeds
                rows = [R[rule][f"{two} | eta={eta} | {name} | read k={k}"] for k in ks]
                # cosine similarity (position 0 is the pattern itself) and AMI
                curve(ax[i, 3], ks, rows, "cos", q + 1, c, lab + (", Balance" if ls == "--" else ""), ls=ls, marker=mk); curve(ax[i, 4], ks, rows, "ami", q, c, lab, ls=ls, marker=mk)
        # axis texts
        ax[i, 3].set(title=f"{ABC[5 * i + 3]}  Decoded vs class mean", ylabel="cosine similarity", ylim=(0, 1.03)); ax[i, 4].set(title=f"{ABC[5 * i + 4]}  Sets of labels vs classes", ylabel="AMI", ylim=(0, 1.03))
        # range of k used in training
        for p in ax[i, 3:]: p.axvspan(.7, max(k for k, _ in sched) + .3, color="#eef2f7", zorder=0); p.set(xticks=ks, xlabel="readout k", xlim=(.7, 8.4))
    # color bar of the matrices, in the free cell at the bottom right
    cb = fig.colorbar(h, cax=ax[3, 4].inset_axes([.08, .98, .84, .05]), orientation="horizontal"); cb.set_label("cosine similarity (matrices)", fontsize=9)
    # panel p: overlap of the scaffold states of nested label sets, measured with the network m
    G = np.zeros((2000, 20)); r = np.random.default_rng(0).random((2000, 20)).argsort(1); O = np.zeros((5, 5))
    # nested sets: the first k labels of a random order
    H = {k: m.g_to_h(np.array([np.isin(np.arange(20), q[:k]) for q in r], np.float32)) for k in ks}
    # mean overlap of the state with k labels and the state with q labels
    for i, k in enumerate(ks):
        # all pairs
        for j, q in enumerate(ks): O[i, j] = (H[k] * H[q]).mean()
    # draw it with numbers
    ax[3, 0].imshow(O, cmap="Blues", vmin=0, vmax=1); ax[3, 0].set(xticks=range(5), yticks=range(5), xlabel="labels in the second set", ylabel="labels in the first set", title="p  Overlap of nested states"); ax[3, 0].set_xticklabels(ks); ax[3, 0].set_yticklabels(ks)
    # one number per cell
    for i in range(5):
        # white on dark cells
        for j in range(5): ax[3, 0].text(j, i, f"{O[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="w" if O[i, j] > .55 else "k")
    # panels q and r: is the readout the average of the single-label patterns? two learning rates
    for p, e in ((ax[3, 1], .1), (ax[3, 2], .01)):
        # one curve per training
        for name, c, mk in zip(RANGE, ("#c9a227", "#7a4fa3", "#222222"), "os^"): curve(p, ks, [R["input-mean"][f"{two} | eta={e} | {name} | read k={k}"] for k in ks], "cos_with_average", 0, c, name, marker=mk)
        # axis texts
        p.set(title=f"{'q' if e == .1 else 'r'}  Decoded vs average, η = {e}", xlabel="readout k", ylabel="cosine similarity", xticks=ks, ylim=(.35, 1.03))
    # legend of these panels
    ax[3, 1].legend(loc="lower left", fontsize=8)
    # panel s: words, large range in turn
    for q, (lab, c, mk) in enumerate((("the word itself", "#c9a227", "o"), ("middle class (12)", "#7a4fa3", "s"), ("large class (3)", "#222222", "^"))): curve(ax[3, 3], ks, [R["input-mean"][f"words | eta={eta} | k = 1, 2, 3, 5, 8 in turn | read k={k}"] for k in ks], "cos", q, c, lab, marker=mk)
    # axis texts
    ax[3, 3].set(title="s  Words, trained in turn", xlabel="readout k", ylabel="cosine similarity", xticks=ks, ylim=(0, 1.03)); ax[3, 3].legend(loc="lower center", fontsize=8.5)
    # last panel: legend of the curves above
    ax[3, 4].axis("off"); ax[3, 4].legend(*ax[0, 3].get_legend_handles_labels(), loc="lower center", title="curves in d, e, i, j, n, o", fontsize=9)
    # write figure 11
    save(fig, "fig11_range_of_k", "Figure 11. Does a larger range of k give more levels? Generated data with three levels: 4 large × 4 middle × 4 small classes × 16 patterns (1,024 patterns; 4, 16 and 64 classes); 20 labels, N_H = 2000, learning rate η = 0.01 unless stated. One row per training; every k is used for 40 rounds: k = 1, 2, 3 in order; k = 1, 2, 3, 5, 8 in order; the same five values in turn (one round each, repeated 40 times). (a-c, f-h, k-m) Sample × sample, candidate Input-mean, one seed: x and y are every second pattern in class order; color: cosine similarity of the patterns decoded at readout k; thin lines separate the 16 middle classes, four neighboring ones form a large class. (d, i, n) x: readout k; y: cosine similarity of the decoded pattern to the mean of its small, middle or large class. (e, j, o) y: adjusted mutual information (AMI) between the sets of active labels and the classes of each level; 1 = identical, 0 = chance. Solid: Input-mean; dashed: Balance; shaded: k used in training. (p) Overlap (fraction of equal minus fraction of different hidden units) between the scaffold states of a set of labels and of a subset of it, for all pairs of set sizes; 1 on the diagonal, 0 = independent. (q, r) y: cosine similarity between the pattern decoded from k labels together and the average of the patterns decoded from the same labels one by one; 1 would mean that the readout is a plain average (Input-mean; colors: training). (s) Words, trained in turn: cosine similarity of the decoded pattern to the word itself, the mean of its middle class or of its large class. Mean of 3 seeds; bars: lowest and highest seed.")


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); p.add_argument("--only", default="mnist,tree,load,labels,smalleta,words,relation,finer,krange"); a = p.parse_args()
    # make the output folder
    (HERE / "figures").mkdir(exist_ok=True)
    # call the chosen drawing functions one after the other
    for w in a.only.split(","): globals()["fig_" + w](a); print("drawn", w, flush=True)
    # captions from earlier runs, if any
    f = HERE / "figures/captions.json"; old = json.loads(f.read_text()) if f.exists() else {}
    # add the new ones and store them
    f.write_text(json.dumps({**old, **CAP}, indent=1, ensure_ascii=False))
