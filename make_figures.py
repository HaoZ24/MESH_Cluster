"""
make_figures.py - draws the figures of the summary. Run verify.py first (it writes the results/*.json files read here).
Needs matplotlib. Matrices use seed 0; curves are means over the seeds, bars show the lowest and highest seed.

    python make_figures.py --mnist FOLDER
Each figure is saved twice in figures/: name.png, and name_caption.png with the caption in a separate strip below.
"""
# options, results, line breaks in captions
import argparse, json, textwrap
# arrays
import numpy as np
# plotting
import matplotlib
# draw to files, no window
matplotlib.use("Agg")
# plotting functions
import matplotlib.pyplot as plt
# the experiments, the model and the data
from verify import *

# common look of all figures
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 170})
# colors of the curves
BLUE, ORANGE, GREEN, GREY = "#1f5fa8", "#d1661a", "#2e8b6f", "#6b6b6b"
# one blue per k
KCOL = {1: "#9ecae1", 2: "#5fa2d0", 3: "#2070b4", 5: "#08306b"}
# FUNCTION res: read the results of one experiment
res = lambda n: json.load(open(HERE / "results" / f"{n}.json"))


# FUNCTION save: write a figure without and with its caption strip
def save(fig, name, caption):
    # full path
    name = str(HERE / "figures" / name)
    # the figure alone
    fig.savefig(name + ".png", bbox_inches="tight", facecolor="white")
    # free the memory
    plt.close(fig)
    # read it back; size in pixels
    im = plt.imread(name + ".png"); h, w = im.shape[:2]
    # break the caption into lines; height of the strip in pixels
    lines = textwrap.wrap(caption, int(w / 170 * 16.5)); strip = (0.17 * len(lines) + 0.25) * 170
    # new, taller figure
    f = plt.figure(figsize=(w / 170, (h + strip) / 170))
    # picture at the top
    f.add_axes([0, strip / (h + strip), 1, h / (h + strip)]).imshow(im, aspect="auto"); f.axes[0].axis("off")
    # caption below it
    f.text(0.1 / (w / 170), (strip - 20) / (h + strip), "\n".join(lines), va="top", fontsize=9, linespacing=1.25)
    # write it
    f.savefig(name + "_caption.png", facecolor="white"); plt.close(f)
    # keep the text for captions.json
    CAP[Path(name).name] = caption


# FUNCTION mat: draw one matrix; v: color range, names: (position, text) of the row labels
def mat(ax, M, title="", cmap="RdBu_r", v=(-1, 1), groups=None, names=None, size=None):
    """sample x sample matrix; groups = boundaries drawn as thin lines"""
    # the matrix as colored squares
    h = ax.imshow(M, cmap=cmap, vmin=v[0], vmax=v[1], interpolation="nearest" if len(M) < 400 else "antialiased")
    # title, no ticks
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    # thin frame
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.6)
    # if class boundaries are given
    if groups is not None:
        # one horizontal and one vertical line per boundary
        for q in groups: ax.axhline(q - .5, color="k", lw=.35, alpha=.6); ax.axvline(q - .5, color="k", lw=.35, alpha=.6)
    # if row names are given
    if names:
        # write them without tick marks
        ax.set_yticks([c for c, _ in names]); ax.set_yticklabels([t for _, t in names]); ax.tick_params(length=0)
    # needed for the color bar
    return h


# FUNCTION bars: add color bars; items: (image, axes, label)
def bars(fig, items):
    # one bar per item
    for h, axes, label in items: c = fig.colorbar(h, ax=axes, shrink=.7, pad=.012, aspect=18); c.set_label(label); c.outline.set_linewidth(.5)


# FUNCTION curve: mean over the seeds with bars from the lowest to the highest seed
#   rows: one list of results per x; q, i: name and position of the number to plot
def curve(ax, x, rows, q, i, color, label, ls="-", marker="o"):
    # numbers as a matrix: x values x seeds
    v = np.array([[np.ravel(r[q])[i] for r in row] for row in rows])
    # draw the curve
    ax.errorbar(x, v.mean(1), [v.mean(1) - v.min(1), v.max(1) - v.mean(1)], color=color, label=label, ls=ls, marker=marker, ms=4.5, lw=1.5, elinewidth=1)


# ------------------------------------------------------------------ 1, 2: MNIST
# FIGURES 1 and 2: MNIST
def fig_mnist(a):
    # images and digits
    train, test, y = load_mnist(a.mnist)
    # 1,000 training images (seed 0)
    S = train[np.random.default_rng(1000).permutation(60000)[:1000]]
    # one model trained with k = 1, one with k = 3
    model = {k: MeshCluster(NL=30, seed=0).fit(S, [(k, 60)]) for k in (1, 3)}
    # figure 1
    # label of every test image; T: count of every digit for every label
    m = model[1]; g = m.assign(test, 1); lab = g.argmax(1); T = np.array([[((lab == j) & (y == d)).sum() for d in range(10)] for j in range(30)])
    # order the labels by their most frequent digit
    ord_ = sorted(range(30), key=lambda j: (T[j].argmax(), -T[j].max())); pos = np.argsort(ord_)
    # 600 test images sorted by label; inputs, decoded patterns and class boundaries in this order
    X = test[:600]; l = pos[lab[:600]]; o = np.lexsort((y[:600], l)); x = unit(X - m.s_mean)[o]; d = unit(m.decode(m.assign(X, 1)))[o]; b = np.flatnonzero(np.diff(l[o])) + 1
    # four panels
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.7), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, .62, .85]))
    # panels a and b: similarity of the inputs and of the decoded patterns
    h = mat(ax[0], x @ x.T, "a  Input images, sample × sample", groups=b); mat(ax[1], d @ d.T, "b  Decoded patterns, sample × sample", groups=b)
    # x label of both
    for q in (0, 1): ax[q].set_xlabel("600 test images, sorted by active label")
    # y label
    ax[0].set_ylabel("test images, same order")
    # panel c: fraction of each digit for every label
    R = T[ord_] / np.maximum(T[ord_].sum(1, keepdims=True), 1); hh = ax[2].imshow(R, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax[2].set_title("c  Label × digit")
    # axis texts
    ax[2].set_xticks(range(10)); ax[2].set_xlabel("true digit"); ax[2].set_ylabel("label (30)"); ax[2].set_yticks([])
    # panel d: pattern of each label, with the mean image added back
    P = m.decode(np.eye(30, dtype=np.float32)) + m.s_mean; grid = np.full((5 * 29, 6 * 29), 1.0)
    # place the patterns in a 5 x 6 grid
    for q, j in enumerate(ord_): grid[q // 6 * 29:q // 6 * 29 + 28, q % 6 * 29:q % 6 * 29 + 28] = P[j].reshape(28, 28)
    # draw the grid
    ax[3].imshow(grid, cmap="gray", vmin=-1, vmax=1); ax[3].axis("off"); ax[3].set_title("d  Decoded pattern of each label")
    # color bars
    bars(fig, [(h, ax[1], "cosine similarity"), (hh, ax[2], "fraction of the label's images")])
    # write figure 1
    save(fig, "fig1_k1_mnist", "k = 1 on MNIST (30 labels, trained on 1,000 images, shown on new test images). (a) x and y: the same 600 test images, sorted by their active label; color: cosine similarity of two images after subtracting the mean image. Thin lines separate labels. (b) Same order, but similarity of the decoded patterns; with k = 1 all images of one label decode to the same pattern, so blocks on the diagonal are uniform. (c) x: true digit, y: label; color: fraction of the label's test images (10,000 images) that show this digit. (d) Pattern decoded from each label, in the row order of (c), read left to right. Digits are used only for sorting and display.")
    # figure 2
    # now sort the same images by digit; boundaries and positions of the digit names
    o = np.lexsort((lab[:600], y[:600])); b = np.flatnonzero(np.diff(y[:600][o])) + 1; mid_ = [(np.flatnonzero(y[:600][o] == q).mean(), str(q)) for q in range(10)]
    # inputs in this order; four panels
    x = unit(X - m.s_mean)[o]; fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1, .85]))
    # panel a: similarity of the inputs
    h = mat(ax[0], x @ x.T, "a  Input images, sample × sample", groups=b, names=mid_); ax[0].set_ylabel("true digit")
    # panels b and c: k = 1 and k = 3
    for q, k in ((1, 1), (2, 3)):
        # number of shared labels divided by k
        g = model[k].assign(X, k)[o]; h2 = mat(ax[q], g @ g.T / k, f"{'abc'[q]}  Shared labels, k = {k}", "Blues", (0, 1), b, mid_)
    # x labels
    for q in range(3): ax[q].set_xlabel("600 test images, sorted by digit")
    # results of the experiment "soft"
    r = res("soft")
    # one curve per k
    for k, c, mk in ((1, KCOL[1], "s"), (2, KCOL[2], "^"), (3, KCOL[5], "o")):
        # mean similarity for each number of shared labels
        v = np.array([w["image_similarity_by_shared"] for w in r[f"k={k}"]]); xs = np.arange(k + 1)
        # draw it with bars from the lowest to the highest seed
        ax[3].errorbar(xs, v.mean(0), [v.mean(0) - v.min(0), v.max(0) - v.mean(0)], color=c, marker=mk, label=f"k = {k}", lw=1.5, ms=5)
    # axis texts of panel d
    ax[3].set_xticks(range(4)); ax[3].set_xlabel("number of labels two images share"); ax[3].set_ylabel("mean cosine similarity of the images"); ax[3].legend(); ax[3].set_title("d  More shared labels, more similar")
    # color bars
    bars(fig, [(h, ax[0], "cosine similarity"), (h2, ax[2], "shared labels / k")])
    # write figure 2
    save(fig, "fig2_soft_mnist", "Shared labels reflect image similarity (MNIST, 30 labels, trained and read with the same k, test images). (a) x and y: the same 600 test images sorted by digit; color: cosine similarity of the images after subtracting the mean image. (b, c) Same images and order; color: number of active labels that two images share, divided by k. With k = 1 two images are either the same (1) or different (0); with k = 3 there are intermediate values. (d) x: number of shared labels; y: mean cosine similarity of all image pairs that share this many. Mean of 5 seeds; bars (mostly smaller than the symbols): lowest and highest seed.")


# ------------------------------------------------------------------ 3, 4: hierarchy
# FIGURES 3 and 4: hierarchical data
def fig_tree(a):
    # patterns, trained model, inputs, labels and decoded patterns at k = 3, 2, 1
    S, cl = tree_patterns(seed=0); m = MeshCluster(seed=0).fit(S, GROW); x = unit(S - m.s_mean); ks = (3, 2, 1); G = {k: m.assign(S, k) for k in ks}; D = {k: unit(m.decode(G[k])) for k in ks}
    # zoom: first 200 patterns; class boundaries
    z = slice(0, 200); large, middle = np.arange(100, 1000, 100), np.arange(10, 200, 10)
    # 3 x 4 panels
    fig, ax = plt.subplots(3, 4, figsize=(13, 10), layout="constrained")
    # left column: inputs, all and zoom
    h = mat(ax[0, 0], x @ x.T, "Input", groups=large); mat(ax[1, 0], x[z] @ x[z].T, "Input, zoom", groups=middle)
    # one column per readout k
    for j, k in enumerate(ks, 1):
        # decoded patterns, all and zoom
        mat(ax[0, j], D[k] @ D[k].T, f"Decoded, read at k = {k}", groups=large); mat(ax[1, j], D[k][z] @ D[k][z].T, f"Decoded, zoom, k = {k}", groups=middle)
        # shared labels, zoom
        h2 = mat(ax[2, j], G[k][z] @ G[k][z].T / k, f"Shared labels, zoom, k = {k}", "Blues", (0, 1), middle)
    # empty panel; row texts
    ax[2, 0].axis("off"); ax[0, 0].set_ylabel("all 1,000 patterns\n(one large square = one large class)"); ax[1, 0].set_ylabel("first 200 patterns\n(one small square = one middle class)"); ax[2, 1].set_ylabel("first 200 patterns")
    # color bars
    bars(fig, [(h, ax[0, 3], "cosine similarity"), (h, ax[1, 3], "cosine similarity"), (h2, ax[2, 3], "shared labels / k")])
    # write figure 3
    save(fig, "fig3_hierarchy_matrices", "Similarity between patterns at different readout k. Data: 1,000 generated patterns, 10 large classes × 10 middle classes × 10 patterns; one network (20 labels) trained with k = 1, then 2, then 3. All panels are sample × sample: x and y are the same patterns in the same order. Top row: all patterns; thin lines separate large classes (100 patterns each). Middle row: the first two large classes only; thin lines separate middle classes (10 patterns each). Color in both rows: cosine similarity of the input patterns (left) or of the patterns decoded at readout k. Bottom row: number of active labels that two patterns share, divided by k. At k = 3 the middle classes are partly separated. At k = 1 there are only 20 labels for 100 middle classes: in many large classes all patterns take the same label and decode to the same pattern, so the small squares disappear.")
    # results of the experiment "tree"; three panels
    r = res("tree"); ks = (1, 2, 3, 5); fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained", sharey=True)
    # one panel per training
    for q, name in enumerate(["fixed k=3", "k=1 then 2 then 3", "not trained"]):
        # one curve per level
        for i, (t, c, mk) in enumerate((("the pattern itself", BLUE, "o"), ("mean of its middle class", ORANGE, "s"), ("mean of its large class", GREEN, "^"))):
            # similarity of the decoded pattern to this level
            curve(ax[q], ks, [r[f"{name} | read k={k}"] for k in ks], "cos", i, c, t, marker=mk)
        # axis texts
        ax[q].set_xticks(ks); ax[q].set_xlabel("readout k"); ax[q].set_title(f"{'abc'[q]}  " + {"fixed k=3": "Trained with k = 3", "k=1 then 2 then 3": "Trained with k = 1, then 2, then 3", "not trained": "Before training"}[name])
    # y label and legend
    ax[0].set_ylabel("cosine similarity of the\ndecoded pattern to ..."); ax[2].legend(loc="upper right")
    # write figure 4
    save(fig, "fig4_hierarchy_levels", "Which level does the decoded pattern resemble? Same data as the similarity matrices (1,000 patterns). x: number of labels kept at readout (readout k). y: cosine similarity between the pattern decoded for a sample and the sample itself, the mean pattern of its middle class, or the mean pattern of its large class (averaged over samples). The highest curve tells the level that is decoded best at this k. Mean of 5 seeds; bars: lowest and highest seed. (c) The same network before learning.")


# ------------------------------------------------------------------ 5: load
# FIGURE 5: number of patterns
def fig_load(a):
    # results of the experiment "load"; 3 x 4 panels
    r = res("load"); ns = (100, 300, 1000, 3000); fig, ax = plt.subplots(3, 4, figsize=(13, 10), layout="constrained")
    # one row per training
    for i, name in enumerate(TRAIN):
        # one column per number of patterns
        for j, n in enumerate(ns):
            # patterns, trained model, decoded patterns at k = 3
            S, cl = tree_patterns((5, 5, n // 25), seed=0); m = MeshCluster(seed=0).fit(S, TRAIN[name]); d = unit(m.decode(m.assign(S, 3)))
            # their similarity
            h = mat(ax[i, j], d @ d.T, f"{'abcdefgh'[4 * i + j]}  {n:,} patterns ({100 * n / 1140:.0f}% of 1,140)", groups=np.arange(1, 25) * n // 25)
        # row text
        ax[i, 0].set_ylabel(("Trained with k = 3" if i == 0 else "Trained with k = 1, then 2, then 3") + "\ndecoded at k = 3, sample × sample")
        # color bar
        bars(fig, [(h, ax[i, 3], "cosine similarity")])
    # results of one condition
    K = lambda t, n: r[f"{n} patterns | {t} | read k=3"]
    # one curve per training
    for t, c, mk, lab in (("fixed k=3", ORANGE, "s", "trained with k = 3"), ("k=1 then 2 then 3", BLUE, "o", "trained with k = 1, 2, 3")):
        # panel i: attractors in use; panel j: patterns that recall themselves
        curve(ax[2, 0], ns, [K(t, n) for n in ns], "attractors", 0, c, lab, marker=mk); curve(ax[2, 1], ns, [K(t, n) for n in ns], "finds", 0, c, lab, marker=mk)
        # panels k and l: similarity to the pattern and to the middle-class mean
        for j, i in ((2, 0), (3, 1)): curve(ax[2, j], ns, [K(t, n) for n in ns], "cos", i, c, lab, marker=mk)
    # reference lines: one attractor per pattern, capacity
    ax[2, 0].plot(ns, ns, color=GREY, ls=":", lw=1); ax[2, 0].text(260, 330, "one per pattern", color=GREY, rotation=38, fontsize=8); ax[2, 0].axhline(1140, color=GREY, ls="--", lw=1); ax[2, 0].text(95, 1250, "capacity (1,140)", color=GREY, fontsize=8)
    # reference line: number of middle classes; logarithmic axis
    ax[2, 0].axhline(25, color=GREEN, ls="--", lw=1); ax[2, 0].text(95, 27, "number of middle classes (25)", color=GREEN, fontsize=8); ax[2, 0].set_yscale("log"); ax[2, 0].set_ylim(18, 4000); ax[2, 0].set_ylabel("number")
    # titles
    for j, t in enumerate(("i  Attractors in use", "j  Patterns that recall themselves", "k  Decoded vs the pattern itself", "l  Decoded vs middle-class mean")): ax[2, j].set_title(t)
    # y label of panel j
    ax[2, 1].set_ylabel("fraction of patterns")
    # range of panels j to l
    for q in ax[2, 1:]: q.set_ylim(0, 1.02)
    # y label of panels k and l
    for q in ax[2, 2:]: q.set_ylabel("cosine similarity")
    # logarithmic x axis with the four sizes
    for q in ax[2]: q.set_xscale("log"); q.set_xticks(ns); q.set_xticklabels([f"{n:,}" for n in ns]); q.minorticks_off(); q.set_xlabel("number of patterns")
    # legend
    ax[2, 1].legend(loc="upper right")
    # write figure 5
    save(fig, "fig5_load", "Effect of the number of patterns. Data: always 5 large × 5 middle classes; only the number of patterns per middle class changes (4, 12, 40, 120). Network: 20 labels; everything is read at k = 3, where C(20,3) = 1,140 different label sets exist (capacity). (a-h) Sample × sample: x and y are the same patterns in class order; color: cosine similarity of the decoded patterns; thin lines separate middle classes. Fine structure inside a small square means that single patterns are kept; a uniform square means that the whole class decodes to one pattern. (i) x: number of patterns; y: number of different sets of active labels in use (attractors). (j) y: fraction of patterns whose decoded pattern is, among all stored patterns, most similar to the pattern itself. (k, l) y: cosine similarity of the decoded pattern to the pattern itself or to the mean of its middle class. Mean of 5 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 6: unused labels
# FIGURE 6: labels in use
def fig_labels(a):
    # results of the experiment "labels"; layout
    r = res("labels"); fig = plt.figure(figsize=(14, 6.6), layout="constrained"); gs = fig.add_gridspec(2, 4)
    # example data sorted by class; class boundaries
    S, y = flat_classes(5, .2, seed=0); o = np.argsort(y, kind="stable"); b = np.arange(120, 600, 120)
    # panels a to d: two values of k, two learning rates
    for j, (k, eta) in enumerate(((1, .1), (1, .01), (3, .1), (3, .01))):
        # trained model; active labels of the sorted samples
        m = MeshCluster(NH=1000, eta=eta, seed=0).fit(S, [(k, 60)]); g = m.assign(S, k)[o]
        # order the labels by the class they respond to; unused labels last
        L = np.argsort([(-1e4 if g[:, q].any() else 1e4) + (np.flatnonzero(g[:, q]).mean() if g[:, q].any() else q) for q in range(20)])
        # draw labels x samples
        ax = fig.add_subplot(gs[0, j]); ax.imshow(g[:, L].T, cmap="Blues", aspect="auto", vmin=0, vmax=1, interpolation="nearest")
        # class boundaries
        for q in b: ax.axvline(q - .5, color="k", lw=.5)
        # title with the number of labels in use; class names
        ax.set_title(f"{'abcd'[j]}  k = {k}, η = {eta}: {int((g.sum(0) > 0).sum())} of 20 labels used"); ax.set_xticks(np.arange(60, 600, 120)); ax.set_xticklabels([f"class {q}" for q in range(1, 6)], fontsize=8); ax.set_yticks([])
        # y label of the first panel
        if j == 0: ax.set_ylabel("label (20)")
    # the four data conditions with colors and symbols
    conds = ((.05, 600, "5% flipped"), (.2, 600, "20% flipped"), (.35, 600, "35% flipped"), (.35, 1800, "35% flipped, 3× samples")); cols = (KCOL[1], KCOL[3], ORANGE, GREEN); mks = "osD^"
    # panels e to h
    for j, (k, eta) in enumerate(((1, .1), (1, .01), (3, .1), (3, .01))):
        # one panel each
        ax = fig.add_subplot(gs[1, j])
        # labels in use against the number of classes
        for (noise, n, t), c, mk in zip(conds, cols, mks): curve(ax, (3, 5, 10, 15), [r[f"k={k} classes={C} noise={noise} samples={n} eta={eta}"] for C in (3, 5, 10, 15)], "labels_used", 0, c, t, marker=mk)
        # reference line: one label per class
        if k == 1: ax.plot((3, 15), (3, 15), color=GREY, ls="--", lw=1); ax.text(9, 7, "one per class", color=GREY, fontsize=8, rotation=32)
        # axes
        ax.set_ylim(0, 21.5); ax.set_yticks((0, 5, 10, 15, 20)); ax.set_xticks((3, 5, 10, 15)); ax.set_xlabel("number of classes in the data"); ax.set_title(f"{'efgh'[j]}  k = {k}, η = {eta}")
        # y label of the first panel
        if j == 0: ax.set_ylabel("labels in use (of 20)")
        # legend in the last panel
        if j == 3: ax.legend(fontsize=8, loc="lower right")
    # write figure 6
    save(fig, "fig6_unused_labels", "Are all labels used? Data: 3 to 15 unrelated random classes; a sample is its class prototype with some features flipped. Network: 20 labels. (a-d) Example with 5 classes, 20% flipped. x: 600 samples, sorted by class; y: the 20 labels; blue: label active for this sample; white rows: labels that are never active. η: learning rate. (e-h) x: number of classes; y: number of labels that are active for at least one sample. Colors: percentage of flipped features (600 samples, or 1,800 where stated). Mean of 5 seeds; bars: lowest and highest seed. Dashed line: one label per class.")


# ------------------------------------------------------------------ 7: learning rate, hierarchical data
# FIGURE 7: learning rate
def fig_smalleta(a):
    # results of the experiment "smalleta"; patterns; layout
    r = res("smalleta"); S, cl = tree_patterns((5, 5, 40), seed=0); etas = (.1, .01, .001); fig, ax = plt.subplots(2, 4, figsize=(13, 6.8), layout="constrained")
    # one column per learning rate
    for j, e in enumerate(etas):
        # trained model
        m = MeshCluster(eta=e, seed=0).fit(S, GROW)
        # top row k = 3, bottom row k = 1
        for i, k in enumerate((3, 1)):
            # similarity of the decoded patterns
            d = unit(m.decode(m.assign(S, k))); h = mat(ax[i, j], d @ d.T, f"{'abcefg'[3 * i + j]}  η = {e}, read at k = {k}", groups=np.arange(40, 1000, 40))
    # row texts
    for i, k in enumerate((3, 1)): ax[i, 0].set_ylabel(f"Decoded at k = {k}\n1,000 patterns, sample × sample")
    # color bars; learning rates of the curves; results of one condition
    bars(fig, [(h, ax[0, 2], "cosine similarity"), (h, ax[1, 2], "cosine similarity")]); E = (.1, .01, .003, .001); q = lambda e, k: r[f"k=1 then 2 then 3 | eta={e} | read k={k}"]
    # curves for k = 1 and k = 3
    for k, c, mk in ((1, ORANGE, "s"), (3, BLUE, "o")):
        # panel d: attractors in use; panel h: similarity to the class means
        curve(ax[0, 3], E, [q(e, k) for e in E], "attractors", 0, c, f"read at k = {k}", marker=mk); curve(ax[1, 3], E, [q(e, k) for e in E], "cos", 2, c, f"large class, k = {k}", marker=mk); curve(ax[1, 3], E, [q(e, k) for e in E], "cos", 1, c, f"middle class, k = {k}", ls="--", marker=mk)
    # axes of panel d
    ax[0, 3].set_yscale("log"); ax[0, 3].set_yticks((5, 10, 25, 50, 100)); ax[0, 3].set_yticklabels((5, 10, 25, 50, 100)); ax[0, 3].set_ylim(4, 170); ax[0, 3].set_ylabel("attractors in use"); ax[0, 3].set_title("d  Attractors in use")
    # reference lines: true numbers of classes
    for y, s in ((25, "25 middle classes"), (5, "5 large classes")): ax[0, 3].axhline(y, color=GREY, ls=":", lw=1); ax[0, 3].text(.115, y * 1.06, s, color=GREY, fontsize=8)
    # axes of panel h
    ax[1, 3].set_ylim(.4, 1.25); ax[1, 3].set_yticks((.4, .6, .8, 1)); ax[1, 3].set_ylabel("cosine similarity of the decoded\npattern to the class mean"); ax[1, 3].set_title("h  Level that is decoded"); ax[1, 3].legend(fontsize=7.5, ncols=2, loc="upper center", columnspacing=1, handlelength=2.6); ax[0, 3].legend(fontsize=8, loc="upper right")
    # learning rate decreases to the right
    for b in ax[:, 3]: b.set_xscale("log"); b.set_xticks(E); b.set_xticklabels(E); b.minorticks_off(); b.invert_xaxis(); b.set_xlabel("learning rate η")
    # write figure 7
    save(fig, "fig7_learning_rate", "A smaller learning rate leaves fewer labels in use for hierarchical data. Data: 1,000 patterns, 5 large × 5 middle classes × 40 patterns; 20 labels, trained with k = 1, then 2, then 3. (a-c, e-g) Sample × sample: x and y are the same patterns in class order; color: cosine similarity of the patterns decoded at k = 3 (top) or k = 1 (bottom); thin lines separate middle classes. (d) x: learning rate η, decreasing to the right; y: number of different sets of active labels in use (attractors); dotted lines: true numbers of classes. (h) y: cosine similarity of the decoded pattern to the mean of its large class (solid) or middle class (dashed). Mean of 5 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 8: words
# FIGURE 8: words
def fig_words(a):
    # words, results and codes
    z = np.load(HERE / "words_data.npz"); r = res("words"); W, Q = word_codes(z["vec"], z["category_vec"], seed=0); names = list(z["category_names"])
    # sort the words by large and middle class
    o = np.lexsort(([names.index(q) for q in z["middle"]], [names.index(q) for q in z["large"]])); mi = z["middle"][o]; la = z["large"][o]
    # trained model; inputs in this order; class boundaries and names
    m = MeshCluster(seed=0).fit(W, GROW); x = unit(W - m.s_mean)[o]; b = np.flatnonzero(mi[1:] != mi[:-1]) + 1; nm = [(np.flatnonzero(mi == q).mean(), q) for q in names[:12]]
    # layout
    fig = plt.figure(figsize=(14, 7.2), layout="constrained"); gs = fig.add_gridspec(2, 12)
    # panel a: similarity of the inputs
    A = [fig.add_subplot(gs[0, 3 * j:3 * j + 3]) for j in range(4)]; h = mat(A[0], x @ x.T, "a  Input, word × word", groups=b, names=nm); A[0].tick_params(labelsize=7.5)
    # panels b to d: decoded patterns at k = 3, 2, 1
    for j, k in enumerate((3, 2, 1), 1): d = unit(m.decode(m.assign(W, k)))[o]; mat(A[j], d @ d.T, f"{'abcd'[j]}  Decoded, read at k = {k}", groups=b)
    # color bar; readout k; results of one condition
    bars(fig, [(h, A[3], "cosine similarity")]); ks = (1, 2, 3, 5); R = lambda t, k: r[f"category words {t} | k=1 then 2 then 3 | read k={k}"]
    # panel e
    ax = fig.add_subplot(gs[1, :4])
    # one curve per level
    for i, (t, c, mk) in enumerate((("the word itself", BLUE, "o"), ("mean of its middle class", ORANGE, "s"), ("mean of its large class", GREEN, "^"))): curve(ax, ks, [R("not trained", k) for k in ks], "cos", i, c, t, marker=mk)
    # axis texts
    ax.set_ylabel("cosine similarity of the\ndecoded pattern to ..."); ax.set_ylim(.3, 1.08); ax.legend(fontsize=8, loc="upper right"); ax.set_title("e  Level that is decoded")
    # panel f
    ax = fig.add_subplot(gs[1, 4:8])
    # is the correct category name the closest one? middle and large names
    curve(ax, ks, [R("not trained", k) for k in ks], "own_middle_name", 0, ORANGE, "middle: fruit, bird, ... (12 names)", marker="s"); curve(ax, ks, [R("not trained", k) for k in ks], "own_large_name", 0, GREEN, "large: food, animal, artifact (3 names)", marker="^")
    # chance levels
    ax.axhline(1 / 12, color=ORANGE, ls=":", lw=1); ax.axhline(1 / 3, color=GREEN, ls=":", lw=1); ax.set_ylim(0, 1.05); ax.set_ylabel("fraction of words"); ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, .33)); ax.set_title("f  Correct name closest among the category names")
    # panel g
    ax = fig.add_subplot(gs[1, 8:])
    # is the closest word a category name?
    curve(ax, ks, [R("not trained", k) for k in ks], "nearest_is_a_category_word", 0, BLUE, "category words not trained"); curve(ax, ks, [R("also trained", k) for k in ks], "nearest_is_a_category_word", 0, ORANGE, "category words also trained", marker="s")
    # chance level
    ax.axhline(15 / (len(W) + 15), color=GREY, ls=":", lw=1); ax.text(5, 15 / (len(W) + 15) + .015, "chance", color=GREY, ha="right", fontsize=8); ax.set_ylim(0, 1.05); ax.set_ylabel("fraction of words"); ax.legend(fontsize=8); ax.set_title("g  Closest of all words is a category name")
    # x axes of the three lower panels
    for q in fig.axes[-3:]: q.set_xticks(ks); q.set_xlabel("readout k")
    # write figure 8
    save(fig, "fig8_words", f"{len(W)} nouns (12 middle classes, 3 large classes from WordNet; spaCy word vectors turned into -1/+1 codes), 20 labels, trained with k = 1, then 2, then 3. (a-d) Word × word: x and y are the same words, sorted by class; color: cosine similarity of the input codes (a) or of the patterns decoded at readout k (b-d); thin lines separate middle classes. (e) x: readout k; y: cosine similarity of the decoded pattern to the word itself or to the mean of its class. (f) y: fraction of words whose decoded pattern is closer to the correct category name than to the other category names of that level; dotted lines: chance. (g) y: fraction of words whose decoded pattern is closest to any category name when all words compete. Mean of 5 seeds; bars: lowest and highest seed.")


# run from the command line
if __name__ == "__main__":
    # options; make the output folder
    p = argparse.ArgumentParser(); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); p.add_argument("--only", default="mnist,tree,load,labels,smalleta,words"); a = p.parse_args(); (HERE / "figures").mkdir(exist_ok=True)
    # captions are collected here
    CAP = {}
    # call the chosen drawing functions
    for w in a.only.split(","): globals()["fig_" + w](a); print("drawn", w, flush=True)
    # captions from earlier runs
    old = json.load(open(HERE / "figures/captions.json")) if (HERE / "figures/captions.json").exists() else {}
    # update and store them
    json.dump({**old, **CAP}, open(HERE / "figures/captions.json", "w"), indent=1, ensure_ascii=False)
