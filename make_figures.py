"""
make_figures.py - draws the figures of the summary. Run verify.py first (it writes the results/*.json files read here).
Needs matplotlib. Matrices use seed 0; curves are means over the seeds, bars show the lowest and highest seed.

    python make_figures.py --mnist FOLDER
Each figure is saved twice in figures/: name.png, and name_caption.png with the caption in a separate strip below.
"""
import argparse, json, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify import *

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 170})
BLUE, ORANGE, GREEN, GREY = "#1f5fa8", "#d1661a", "#2e8b6f", "#6b6b6b"
KCOL = {1: "#9ecae1", 2: "#5fa2d0", 3: "#2070b4", 5: "#08306b"}
res = lambda n: json.load(open(HERE / "results" / f"{n}.json"))


def save(fig, name, caption):
    name = str(HERE / "figures" / name)
    fig.savefig(name + ".png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = plt.imread(name + ".png"); h, w = im.shape[:2]
    lines = textwrap.wrap(caption, int(w / 170 * 16.5)); strip = (0.17 * len(lines) + 0.25) * 170
    f = plt.figure(figsize=(w / 170, (h + strip) / 170))
    f.add_axes([0, strip / (h + strip), 1, h / (h + strip)]).imshow(im, aspect="auto"); f.axes[0].axis("off")
    f.text(0.1 / (w / 170), (strip - 20) / (h + strip), "\n".join(lines), va="top", fontsize=9, linespacing=1.25)
    f.savefig(name + "_caption.png", facecolor="white"); plt.close(f)
    CAP[Path(name).name] = caption


def mat(ax, M, title="", cmap="RdBu_r", v=(-1, 1), groups=None, names=None, size=None):
    """sample x sample matrix; groups = boundaries drawn as thin lines"""
    h = ax.imshow(M, cmap=cmap, vmin=v[0], vmax=v[1], interpolation="nearest" if len(M) < 400 else "antialiased")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(.6)
    if groups is not None:
        for q in groups: ax.axhline(q - .5, color="k", lw=.35, alpha=.6); ax.axvline(q - .5, color="k", lw=.35, alpha=.6)
    if names:
        ax.set_yticks([c for c, _ in names]); ax.set_yticklabels([t for _, t in names]); ax.tick_params(length=0)
    return h


def bars(fig, items):
    for h, axes, label in items: c = fig.colorbar(h, ax=axes, shrink=.7, pad=.012, aspect=18); c.set_label(label); c.outline.set_linewidth(.5)


def curve(ax, x, rows, q, i, color, label, ls="-", marker="o"):
    v = np.array([[np.ravel(r[q])[i] for r in row] for row in rows])
    ax.errorbar(x, v.mean(1), [v.mean(1) - v.min(1), v.max(1) - v.mean(1)], color=color, label=label, ls=ls, marker=marker, ms=4.5, lw=1.5, elinewidth=1)


# ------------------------------------------------------------------ 1, 2: MNIST
def fig_mnist(a):
    train, test, y = load_mnist(a.mnist)
    S = train[np.random.default_rng(1000).permutation(60000)[:1000]]
    model = {k: MeshCluster(NL=30, seed=0).fit(S, [(k, 60)]) for k in (1, 3)}
    # figure 1
    m = model[1]; g = m.assign(test, 1); lab = g.argmax(1); T = np.array([[((lab == j) & (y == d)).sum() for d in range(10)] for j in range(30)])
    ord_ = sorted(range(30), key=lambda j: (T[j].argmax(), -T[j].max())); pos = np.argsort(ord_)
    X = test[:600]; l = pos[lab[:600]]; o = np.lexsort((y[:600], l)); x = unit(X - m.s_mean)[o]; d = unit(m.decode(m.assign(X, 1)))[o]; b = np.flatnonzero(np.diff(l[o])) + 1
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.7), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, .62, .85]))
    h = mat(ax[0], x @ x.T, "a  Input images, sample × sample", groups=b); mat(ax[1], d @ d.T, "b  Decoded patterns, sample × sample", groups=b)
    for q in (0, 1): ax[q].set_xlabel("600 test images, sorted by active label")
    ax[0].set_ylabel("test images, same order")
    R = T[ord_] / np.maximum(T[ord_].sum(1, keepdims=True), 1); hh = ax[2].imshow(R, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax[2].set_title("c  Label × digit")
    ax[2].set_xticks(range(10)); ax[2].set_xlabel("true digit"); ax[2].set_ylabel("label (30)"); ax[2].set_yticks([])
    P = m.decode(np.eye(30, dtype=np.float32)) + m.s_mean; grid = np.full((5 * 29, 6 * 29), 1.0)
    for q, j in enumerate(ord_): grid[q // 6 * 29:q // 6 * 29 + 28, q % 6 * 29:q % 6 * 29 + 28] = P[j].reshape(28, 28)
    ax[3].imshow(grid, cmap="gray", vmin=-1, vmax=1); ax[3].axis("off"); ax[3].set_title("d  Decoded pattern of each label")
    bars(fig, [(h, ax[1], "cosine similarity"), (hh, ax[2], "fraction of the label's images")])
    save(fig, "fig1_k1_mnist", "k = 1 on MNIST (30 labels, trained on 1,000 images, shown on new test images). (a) x and y: the same 600 test images, sorted by their active label; color: cosine similarity of two images after subtracting the mean image. Thin lines separate labels. (b) Same order, but similarity of the decoded patterns; with k = 1 all images of one label decode to the same pattern, so blocks on the diagonal are uniform. (c) x: true digit, y: label; color: fraction of the label's test images (10,000 images) that show this digit. (d) Pattern decoded from each label, in the row order of (c), read left to right. Digits are used only for sorting and display.")
    # figure 2
    o = np.lexsort((lab[:600], y[:600])); b = np.flatnonzero(np.diff(y[:600][o])) + 1; mid_ = [(np.flatnonzero(y[:600][o] == q).mean(), str(q)) for q in range(10)]
    x = unit(X - m.s_mean)[o]; fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1, .85]))
    h = mat(ax[0], x @ x.T, "a  Input images, sample × sample", groups=b, names=mid_); ax[0].set_ylabel("true digit")
    for q, k in ((1, 1), (2, 3)):
        g = model[k].assign(X, k)[o]; h2 = mat(ax[q], g @ g.T / k, f"{'abc'[q]}  Shared labels, k = {k}", "Blues", (0, 1), b, mid_)
    for q in range(3): ax[q].set_xlabel("600 test images, sorted by digit")
    r = res("soft")
    for k, c, mk in ((1, KCOL[1], "s"), (2, KCOL[2], "^"), (3, KCOL[5], "o")):
        v = np.array([w["image_similarity_by_shared"] for w in r[f"k={k}"]]); xs = np.arange(k + 1)
        ax[3].errorbar(xs, v.mean(0), [v.mean(0) - v.min(0), v.max(0) - v.mean(0)], color=c, marker=mk, label=f"k = {k}", lw=1.5, ms=5)
    ax[3].set_xticks(range(4)); ax[3].set_xlabel("number of labels two images share"); ax[3].set_ylabel("mean cosine similarity of the images"); ax[3].legend(); ax[3].set_title("d  More shared labels, more similar")
    bars(fig, [(h, ax[0], "cosine similarity"), (h2, ax[2], "shared labels / k")])
    save(fig, "fig2_soft_mnist", "Shared labels reflect image similarity (MNIST, 30 labels, trained and read with the same k, test images). (a) x and y: the same 600 test images sorted by digit; color: cosine similarity of the images after subtracting the mean image. (b, c) Same images and order; color: number of active labels that two images share, divided by k. With k = 1 two images are either the same (1) or different (0); with k = 3 there are intermediate values. (d) x: number of shared labels; y: mean cosine similarity of all image pairs that share this many. Mean of 5 seeds; bars (mostly smaller than the symbols): lowest and highest seed.")


# ------------------------------------------------------------------ 3, 4: hierarchy
def fig_tree(a):
    S, cl = tree_patterns(seed=0); m = MeshCluster(seed=0).fit(S, GROW); x = unit(S - m.s_mean); ks = (3, 2, 1); G = {k: m.assign(S, k) for k in ks}; D = {k: unit(m.decode(G[k])) for k in ks}
    z = slice(0, 200); large, middle = np.arange(100, 1000, 100), np.arange(10, 200, 10)
    fig, ax = plt.subplots(3, 4, figsize=(13, 10), layout="constrained")
    h = mat(ax[0, 0], x @ x.T, "Input", groups=large); mat(ax[1, 0], x[z] @ x[z].T, "Input, zoom", groups=middle)
    for j, k in enumerate(ks, 1):
        mat(ax[0, j], D[k] @ D[k].T, f"Decoded, read at k = {k}", groups=large); mat(ax[1, j], D[k][z] @ D[k][z].T, f"Decoded, zoom, k = {k}", groups=middle)
        h2 = mat(ax[2, j], G[k][z] @ G[k][z].T / k, f"Shared labels, zoom, k = {k}", "Blues", (0, 1), middle)
    ax[2, 0].axis("off"); ax[0, 0].set_ylabel("all 1,000 patterns\n(one large square = one large class)"); ax[1, 0].set_ylabel("first 200 patterns\n(one small square = one middle class)"); ax[2, 1].set_ylabel("first 200 patterns")
    bars(fig, [(h, ax[0, 3], "cosine similarity"), (h, ax[1, 3], "cosine similarity"), (h2, ax[2, 3], "shared labels / k")])
    save(fig, "fig3_hierarchy_matrices", "Similarity between patterns at different readout k. Data: 1,000 generated patterns, 10 large classes × 10 middle classes × 10 patterns; one network (20 labels) trained with k = 1, then 2, then 3. All panels are sample × sample: x and y are the same patterns in the same order. Top row: all patterns; thin lines separate large classes (100 patterns each). Middle row: the first two large classes only; thin lines separate middle classes (10 patterns each). Color in both rows: cosine similarity of the input patterns (left) or of the patterns decoded at readout k. Bottom row: number of active labels that two patterns share, divided by k. At k = 3 the middle classes are partly separated. At k = 1 there are only 20 labels for 100 middle classes: in many large classes all patterns take the same label and decode to the same pattern, so the small squares disappear.")
    r = res("tree"); ks = (1, 2, 3, 5); fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained", sharey=True)
    for q, name in enumerate(["fixed k=3", "k=1 then 2 then 3", "not trained"]):
        for i, (t, c, mk) in enumerate((("the pattern itself", BLUE, "o"), ("mean of its middle class", ORANGE, "s"), ("mean of its large class", GREEN, "^"))):
            curve(ax[q], ks, [r[f"{name} | read k={k}"] for k in ks], "cos", i, c, t, marker=mk)
        ax[q].set_xticks(ks); ax[q].set_xlabel("readout k"); ax[q].set_title(f"{'abc'[q]}  " + {"fixed k=3": "Trained with k = 3", "k=1 then 2 then 3": "Trained with k = 1, then 2, then 3", "not trained": "Before training"}[name])
    ax[0].set_ylabel("cosine similarity of the\ndecoded pattern to ..."); ax[2].legend(loc="upper right")
    save(fig, "fig4_hierarchy_levels", "Which level does the decoded pattern resemble? Same data as the similarity matrices (1,000 patterns). x: number of labels kept at readout (readout k). y: cosine similarity between the pattern decoded for a sample and the sample itself, the mean pattern of its middle class, or the mean pattern of its large class (averaged over samples). The highest curve tells the level that is decoded best at this k. Mean of 5 seeds; bars: lowest and highest seed. (c) The same network before learning.")


# ------------------------------------------------------------------ 5: load
def fig_load(a):
    r = res("load"); ns = (100, 300, 1000, 3000); fig, ax = plt.subplots(3, 4, figsize=(13, 10), layout="constrained")
    for i, name in enumerate(TRAIN):
        for j, n in enumerate(ns):
            S, cl = tree_patterns((5, 5, n // 25), seed=0); m = MeshCluster(seed=0).fit(S, TRAIN[name]); d = unit(m.decode(m.assign(S, 3)))
            h = mat(ax[i, j], d @ d.T, f"{'abcdefgh'[4 * i + j]}  {n:,} patterns ({100 * n / 1140:.0f}% of 1,140)", groups=np.arange(1, 25) * n // 25)
        ax[i, 0].set_ylabel(("Trained with k = 3" if i == 0 else "Trained with k = 1, then 2, then 3") + "\ndecoded at k = 3, sample × sample")
        bars(fig, [(h, ax[i, 3], "cosine similarity")])
    K = lambda t, n: r[f"{n} patterns | {t} | read k=3"]
    for t, c, mk, lab in (("fixed k=3", ORANGE, "s", "trained with k = 3"), ("k=1 then 2 then 3", BLUE, "o", "trained with k = 1, 2, 3")):
        curve(ax[2, 0], ns, [K(t, n) for n in ns], "attractors", 0, c, lab, marker=mk); curve(ax[2, 1], ns, [K(t, n) for n in ns], "finds", 0, c, lab, marker=mk)
        for j, i in ((2, 0), (3, 1)): curve(ax[2, j], ns, [K(t, n) for n in ns], "cos", i, c, lab, marker=mk)
    ax[2, 0].plot(ns, ns, color=GREY, ls=":", lw=1); ax[2, 0].text(260, 330, "one per pattern", color=GREY, rotation=38, fontsize=8); ax[2, 0].axhline(1140, color=GREY, ls="--", lw=1); ax[2, 0].text(95, 1250, "capacity (1,140)", color=GREY, fontsize=8)
    ax[2, 0].axhline(25, color=GREEN, ls="--", lw=1); ax[2, 0].text(95, 27, "number of middle classes (25)", color=GREEN, fontsize=8); ax[2, 0].set_yscale("log"); ax[2, 0].set_ylim(18, 4000); ax[2, 0].set_ylabel("number")
    for j, t in enumerate(("i  Attractors in use", "j  Patterns that recall themselves", "k  Decoded vs the pattern itself", "l  Decoded vs middle-class mean")): ax[2, j].set_title(t)
    ax[2, 1].set_ylabel("fraction of patterns")
    for q in ax[2, 1:]: q.set_ylim(0, 1.02)
    for q in ax[2, 2:]: q.set_ylabel("cosine similarity")
    for q in ax[2]: q.set_xscale("log"); q.set_xticks(ns); q.set_xticklabels([f"{n:,}" for n in ns]); q.minorticks_off(); q.set_xlabel("number of patterns")
    ax[2, 1].legend(loc="upper right")
    save(fig, "fig5_load", "Effect of the number of patterns. Data: always 5 large × 5 middle classes; only the number of patterns per middle class changes (4, 12, 40, 120). Network: 20 labels; everything is read at k = 3, where C(20,3) = 1,140 different label sets exist (capacity). (a-h) Sample × sample: x and y are the same patterns in class order; color: cosine similarity of the decoded patterns; thin lines separate middle classes. Fine structure inside a small square means that single patterns are kept; a uniform square means that the whole class decodes to one pattern. (i) x: number of patterns; y: number of different sets of active labels in use (attractors). (j) y: fraction of patterns whose decoded pattern is, among all stored patterns, most similar to the pattern itself. (k, l) y: cosine similarity of the decoded pattern to the pattern itself or to the mean of its middle class. Mean of 5 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 6: unused labels
def fig_labels(a):
    r = res("labels"); fig = plt.figure(figsize=(14, 6.6), layout="constrained"); gs = fig.add_gridspec(2, 4)
    S, y = flat_classes(5, .2, seed=0); o = np.argsort(y, kind="stable"); b = np.arange(120, 600, 120)
    for j, (k, eta) in enumerate(((1, .1), (1, .01), (3, .1), (3, .01))):
        m = MeshCluster(NH=1000, eta=eta, seed=0).fit(S, [(k, 60)]); g = m.assign(S, k)[o]
        L = np.argsort([(-1e4 if g[:, q].any() else 1e4) + (np.flatnonzero(g[:, q]).mean() if g[:, q].any() else q) for q in range(20)])
        ax = fig.add_subplot(gs[0, j]); ax.imshow(g[:, L].T, cmap="Blues", aspect="auto", vmin=0, vmax=1, interpolation="nearest")
        for q in b: ax.axvline(q - .5, color="k", lw=.5)
        ax.set_title(f"{'abcd'[j]}  k = {k}, η = {eta}: {int((g.sum(0) > 0).sum())} of 20 labels used"); ax.set_xticks(np.arange(60, 600, 120)); ax.set_xticklabels([f"class {q}" for q in range(1, 6)], fontsize=8); ax.set_yticks([])
        if j == 0: ax.set_ylabel("label (20)")
    conds = ((.05, 600, "5% flipped"), (.2, 600, "20% flipped"), (.35, 600, "35% flipped"), (.35, 1800, "35% flipped, 3× samples")); cols = (KCOL[1], KCOL[3], ORANGE, GREEN); mks = "osD^"
    for j, (k, eta) in enumerate(((1, .1), (1, .01), (3, .1), (3, .01))):
        ax = fig.add_subplot(gs[1, j])
        for (noise, n, t), c, mk in zip(conds, cols, mks): curve(ax, (3, 5, 10, 15), [r[f"k={k} classes={C} noise={noise} samples={n} eta={eta}"] for C in (3, 5, 10, 15)], "labels_used", 0, c, t, marker=mk)
        if k == 1: ax.plot((3, 15), (3, 15), color=GREY, ls="--", lw=1); ax.text(9, 7, "one per class", color=GREY, fontsize=8, rotation=32)
        ax.set_ylim(0, 21.5); ax.set_yticks((0, 5, 10, 15, 20)); ax.set_xticks((3, 5, 10, 15)); ax.set_xlabel("number of classes in the data"); ax.set_title(f"{'efgh'[j]}  k = {k}, η = {eta}")
        if j == 0: ax.set_ylabel("labels in use (of 20)")
        if j == 3: ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig6_unused_labels", "Are all labels used? Data: 3 to 15 unrelated random classes; a sample is its class prototype with some features flipped. Network: 20 labels. (a-d) Example with 5 classes, 20% flipped. x: 600 samples, sorted by class; y: the 20 labels; blue: label active for this sample; white rows: labels that are never active. η: learning rate. (e-h) x: number of classes; y: number of labels that are active for at least one sample. Colors: percentage of flipped features (600 samples, or 1,800 where stated). Mean of 5 seeds; bars: lowest and highest seed. Dashed line: one label per class.")


# ------------------------------------------------------------------ 7: learning rate, hierarchical data
def fig_smalleta(a):
    r = res("smalleta"); S, cl = tree_patterns((5, 5, 40), seed=0); etas = (.1, .01, .001); fig, ax = plt.subplots(2, 4, figsize=(13, 6.8), layout="constrained")
    for j, e in enumerate(etas):
        m = MeshCluster(eta=e, seed=0).fit(S, GROW)
        for i, k in enumerate((3, 1)):
            d = unit(m.decode(m.assign(S, k))); h = mat(ax[i, j], d @ d.T, f"{'abcefg'[3 * i + j]}  η = {e}, read at k = {k}", groups=np.arange(40, 1000, 40))
    for i, k in enumerate((3, 1)): ax[i, 0].set_ylabel(f"Decoded at k = {k}\n1,000 patterns, sample × sample")
    bars(fig, [(h, ax[0, 2], "cosine similarity"), (h, ax[1, 2], "cosine similarity")]); E = (.1, .01, .003, .001); q = lambda e, k: r[f"k=1 then 2 then 3 | eta={e} | read k={k}"]
    for k, c, mk in ((1, ORANGE, "s"), (3, BLUE, "o")):
        curve(ax[0, 3], E, [q(e, k) for e in E], "attractors", 0, c, f"read at k = {k}", marker=mk); curve(ax[1, 3], E, [q(e, k) for e in E], "cos", 2, c, f"large class, k = {k}", marker=mk); curve(ax[1, 3], E, [q(e, k) for e in E], "cos", 1, c, f"middle class, k = {k}", ls="--", marker=mk)
    ax[0, 3].set_yscale("log"); ax[0, 3].set_yticks((5, 10, 25, 50, 100)); ax[0, 3].set_yticklabels((5, 10, 25, 50, 100)); ax[0, 3].set_ylim(4, 170); ax[0, 3].set_ylabel("attractors in use"); ax[0, 3].set_title("d  Attractors in use")
    for y, s in ((25, "25 middle classes"), (5, "5 large classes")): ax[0, 3].axhline(y, color=GREY, ls=":", lw=1); ax[0, 3].text(.115, y * 1.06, s, color=GREY, fontsize=8)
    ax[1, 3].set_ylim(.4, 1.25); ax[1, 3].set_yticks((.4, .6, .8, 1)); ax[1, 3].set_ylabel("cosine similarity of the decoded\npattern to the class mean"); ax[1, 3].set_title("h  Level that is decoded"); ax[1, 3].legend(fontsize=7.5, ncols=2, loc="upper center", columnspacing=1, handlelength=2.6); ax[0, 3].legend(fontsize=8, loc="upper right")
    for b in ax[:, 3]: b.set_xscale("log"); b.set_xticks(E); b.set_xticklabels(E); b.minorticks_off(); b.invert_xaxis(); b.set_xlabel("learning rate η")
    save(fig, "fig7_learning_rate", "A smaller learning rate leaves fewer labels in use for hierarchical data. Data: 1,000 patterns, 5 large × 5 middle classes × 40 patterns; 20 labels, trained with k = 1, then 2, then 3. (a-c, e-g) Sample × sample: x and y are the same patterns in class order; color: cosine similarity of the patterns decoded at k = 3 (top) or k = 1 (bottom); thin lines separate middle classes. (d) x: learning rate η, decreasing to the right; y: number of different sets of active labels in use (attractors); dotted lines: true numbers of classes. (h) y: cosine similarity of the decoded pattern to the mean of its large class (solid) or middle class (dashed). Mean of 5 seeds; bars: lowest and highest seed.")


# ------------------------------------------------------------------ 8: words
def fig_words(a):
    z = np.load(HERE / "words_data.npz"); r = res("words"); W, Q = word_codes(z["vec"], z["category_vec"], seed=0); names = list(z["category_names"])
    o = np.lexsort(([names.index(q) for q in z["middle"]], [names.index(q) for q in z["large"]])); mi = z["middle"][o]; la = z["large"][o]
    m = MeshCluster(seed=0).fit(W, GROW); x = unit(W - m.s_mean)[o]; b = np.flatnonzero(mi[1:] != mi[:-1]) + 1; nm = [(np.flatnonzero(mi == q).mean(), q) for q in names[:12]]
    fig = plt.figure(figsize=(14, 7.2), layout="constrained"); gs = fig.add_gridspec(2, 12)
    A = [fig.add_subplot(gs[0, 3 * j:3 * j + 3]) for j in range(4)]; h = mat(A[0], x @ x.T, "a  Input, word × word", groups=b, names=nm); A[0].tick_params(labelsize=7.5)
    for j, k in enumerate((3, 2, 1), 1): d = unit(m.decode(m.assign(W, k)))[o]; mat(A[j], d @ d.T, f"{'abcd'[j]}  Decoded, read at k = {k}", groups=b)
    bars(fig, [(h, A[3], "cosine similarity")]); ks = (1, 2, 3, 5); R = lambda t, k: r[f"category words {t} | k=1 then 2 then 3 | read k={k}"]
    ax = fig.add_subplot(gs[1, :4])
    for i, (t, c, mk) in enumerate((("the word itself", BLUE, "o"), ("mean of its middle class", ORANGE, "s"), ("mean of its large class", GREEN, "^"))): curve(ax, ks, [R("not trained", k) for k in ks], "cos", i, c, t, marker=mk)
    ax.set_ylabel("cosine similarity of the\ndecoded pattern to ..."); ax.set_ylim(.3, 1.08); ax.legend(fontsize=8, loc="upper right"); ax.set_title("e  Level that is decoded")
    ax = fig.add_subplot(gs[1, 4:8])
    curve(ax, ks, [R("not trained", k) for k in ks], "own_middle_name", 0, ORANGE, "middle: fruit, bird, ... (12 names)", marker="s"); curve(ax, ks, [R("not trained", k) for k in ks], "own_large_name", 0, GREEN, "large: food, animal, artifact (3 names)", marker="^")
    ax.axhline(1 / 12, color=ORANGE, ls=":", lw=1); ax.axhline(1 / 3, color=GREEN, ls=":", lw=1); ax.set_ylim(0, 1.05); ax.set_ylabel("fraction of words"); ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, .33)); ax.set_title("f  Correct name closest among the category names")
    ax = fig.add_subplot(gs[1, 8:])
    curve(ax, ks, [R("not trained", k) for k in ks], "nearest_is_a_category_word", 0, BLUE, "category words not trained"); curve(ax, ks, [R("also trained", k) for k in ks], "nearest_is_a_category_word", 0, ORANGE, "category words also trained", marker="s")
    ax.axhline(15 / (len(W) + 15), color=GREY, ls=":", lw=1); ax.text(5, 15 / (len(W) + 15) + .015, "chance", color=GREY, ha="right", fontsize=8); ax.set_ylim(0, 1.05); ax.set_ylabel("fraction of words"); ax.legend(fontsize=8); ax.set_title("g  Closest of all words is a category name")
    for q in fig.axes[-3:]: q.set_xticks(ks); q.set_xlabel("readout k")
    save(fig, "fig8_words", f"{len(W)} nouns (12 middle classes, 3 large classes from WordNet; spaCy word vectors turned into -1/+1 codes), 20 labels, trained with k = 1, then 2, then 3. (a-d) Word × word: x and y are the same words, sorted by class; color: cosine similarity of the input codes (a) or of the patterns decoded at readout k (b-d); thin lines separate middle classes. (e) x: readout k; y: cosine similarity of the decoded pattern to the word itself or to the mean of its class. (f) y: fraction of words whose decoded pattern is closer to the correct category name than to the other category names of that level; dotted lines: chance. (g) y: fraction of words whose decoded pattern is closest to any category name when all words compete. Mean of 5 seeds; bars: lowest and highest seed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); p.add_argument("--only", default="mnist,tree,load,labels,smalleta,words"); a = p.parse_args(); (HERE / "figures").mkdir(exist_ok=True)
    CAP = {}
    for w in a.only.split(","): globals()["fig_" + w](a); print("drawn", w, flush=True)
    old = json.load(open(HERE / "figures/captions.json")) if (HERE / "figures/captions.json").exists() else {}
    json.dump({**old, **CAP}, open(HERE / "figures/captions.json", "w"), indent=1, ensure_ascii=False)
