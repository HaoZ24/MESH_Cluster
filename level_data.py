"""Train each level of a hierarchy with its own k, without any class information.

High-level patterns are presented with a small k, low-level patterns with a large k. The network is never told which
low-level pattern belongs to which high-level one. Encoder and decoder learn from every pattern, as in the other experiments.

  tree    10 large nodes, 100 middle nodes, 1,000 leaves of a random branching tree (every step flips 15% of the features)
  words   3 large names, 12 middle names, 171 nouns

  condition   large   middle   low
  matched     k = 1   k = 2    k = 3     the question
  all k = 3   k = 3   k = 3    k = 3     is it k, or only that the high-level patterns are trained at all?
  reversed    k = 3   k = 2    k = 1     control
  low only    -       -        k = 3     control: high-level patterns are never shown

    python level_data.py          all runs, saved in results/level_data.json
    python level_data.py figure   figure 17
    python level_data.py kmeans   the tree data with standard k-means
"""
# files
import json
# arrays
import numpy as np
# the experiments' folder, attractor check, model
from verify import HERE, check
from mesh_core import MeshCluster, word_codes, unit

# k of the large, middle and low level; 0 = not trained
COND = {"matched": (1, 2, 3), "all k = 3": (3, 3, 3), "reversed": (3, 2, 1), "low only": (0, 0, 3)}


# FUNCTION tree: patterns of all nodes, and the parents of the leaves
def tree(seed, shape=(10, 10, 10), flip=.15, Ns=784):
    # root pattern; the levels one after the other
    rng = np.random.default_rng(seed); level = rng.choice([-1., 1.], (1, Ns)); out = []
    # every node gets n children that differ from it in 15% of the features
    for n in shape: level = np.repeat(level, n, 0); level = level * np.where(rng.random(level.shape) < flip, -1, 1); out.append(level)
    # large node and middle node of every leaf
    i = np.arange(len(level)); return out, i // 100, i // 10


# FUNCTION words: codes of names and nouns, and the classes of the nouns (used only for the evaluation)
def words(seed):
    # vectors -> codes
    z = np.load(HERE / "words_data.npz"); names = list(z["category_names"]); W, Q = [v.astype(float) for v in word_codes(z["vec"], z["category_vec"], seed=seed)]
    # large names, middle names, nouns
    return [Q[12:], Q[:12], W], np.array([names.index(v) - 12 for v in z["large"]]), np.array([names.index(v) for v in z["middle"]])


# FUNCTION balanced: accuracy averaged over the classes, so that always giving the same answer scores 1 / number of classes
def balanced(ok, y):
    # mean per class, then mean over the classes that occur
    return float(np.mean([ok[y == c].mean() for c in np.unique(y)]))


# FUNCTION run: one condition, one seed
def run(data, cond, s, rounds=120):
    # patterns of the three levels; classes of the low level; one fifth of the low level is never trained
    (big, mid, low), yb, ym = tree(s) if data == "tree" else words(s); new = np.random.default_rng(50 + s).random(len(low)) < .2
    # network with 20 labels and 2,000 hidden units; attractor check; mean of all trained patterns
    m = MeshCluster(NL=20, seed=s, rule="input-mean"); check(m, 3); ks = COND[cond]; m.s_mean = np.vstack([low[~new]] + ([big, mid] if ks[0] else [])).mean(0)
    # every round shows all levels, each with its own k
    for _ in range(rounds): [m.train_round_fast(X, k) for X, k in zip((big, mid, low[~new]), ks) if k]
    # space of the single-label codes: the part of a scaffold state that is a sum of labels
    B = np.linalg.qr(np.sign(m.Wpg).astype(float))[0]; ub, um, ul = (unit(v - m.s_mean) for v in (big, mid, low)); out = {}; every = np.vstack([ub, um, ul]); nb, nm = len(big), len(mid)
    # trained and new low-level patterns as cues, every readout
    for who, sel in (("trained", ~new), ("new", new)):
        for k in (1, 2, 3):
            # state, whole or only the part made of single-label codes
            h = m.g_to_h(m.assign(low[sel], k)).astype(float)
            for part, v in (("", h), (" | single-label part", h @ B @ B.T), (" | rest", h - h @ B @ B.T)):
                # nothing remains for k = 1
                if part and k == 1: continue
                # decoded pattern; most similar one of all patterns
                d = unit(v @ m.Wsp.T / m.NH); a = (d @ every.T).argmax(1)
                # is it the pattern itself, any middle or large one? then: right one among the middle and among the large ones, chance = 1 / number
                out[f"{who} | read k={k}{part}"] = dict(itself=float((a == nb + nm + np.where(sel)[0]).mean()), own_middle=float((a == nb + ym[sel]).mean()), own_large=float((a == yb[sel]).mean()), any_middle=float(((a >= nb) & (a < nb + nm)).mean()), any_large=float((a < nb).mean()),
                    choice_middle=balanced((d @ um.T).argmax(1) == ym[sel], ym[sel]), choice_large=balanced((d @ ub.T).argmax(1) == yb[sel], yb[sel]), cos=[float((d * u).sum(1).mean()) for u in (ul[sel], um[ym[sel]], ub[yb[sel]])])
    # high-level patterns as cues, at the k they were trained with (k = 1, 2 if they were not trained)
    for name, X, U, k, y in (("large", big, ub, ks[0] or 1, yb), ("middle", mid, um, ks[1] or 2, ym)):
        # own labels; are they shared by the low-level patterns that belong to it, compared with the others?
        g = m.assign(X, k); gl = m.assign(low[~new], k); a = g @ gl.T / k; own = np.arange(len(X))[:, None] == y[~new][None]
        # recall of the pattern itself; shared labels
        out[f"cue {name}"] = dict(itself=float(((unit(m.decode(g)) @ U.T).argmax(1) == np.arange(len(X))).mean()), shared_own=float(a[own].mean()), shared_other=float(a[~own].mean()), states=len({tuple(q) for q in g}))
    # all measures
    return out


# FUNCTION kmeans: standard k-means on the low level only, read with the 1, 2 or 3 nearest centers
def kmeans(K, s):
    # same tree, same left-out leaves
    from sklearn.cluster import KMeans
    (big, mid, low), yb, ym = tree(s); keep = ~(np.random.default_rng(50 + s).random(len(low)) < .2); T = low[keep]; mu = T.mean(0); every = np.vstack([unit(v - mu) for v in (big, mid, low)])
    # training; centers in the order of their distance
    C = KMeans(K, n_init=10, random_state=s).fit(T).cluster_centers_; order = np.argsort((C ** 2).sum(1) - 2 * T @ C.T, 1); out = {}
    for k in (1, 2, 3):
        # average of the k nearest centers; most similar one of all patterns
        a = (unit(C[order[:, :k]].mean(1) - mu) @ every.T).argmax(1); out[f"read k={k}"] = dict(itself=float((a == len(big) + len(mid) + np.where(keep)[0]).mean()), own_middle=float((a == len(big) + ym[keep]).mean()), own_large=float((a == yb[keep]).mean()))
    # shares of the answers
    return out


# FUNCTION figure: what is returned for a low-level cue, at every readout k
def figure(R):
    # style of the other figures; one row per data set, one column per condition
    import make_figures as F
    fig, ax = F.plt.subplots(2, 4, figsize=(14, 7.6), layout="constrained", sharey=True)
    # parts of a bar: name, color
    part = (("the cue itself", "#1f5fa8"), ("another low-level pattern", "#c6d8ec"), ("its own middle-level pattern", "#d1661a"), ("a wrong middle-level pattern", "#f3cfae"), ("its own high-level pattern", "#2e8b6f"), ("a wrong high-level pattern", "#bfe0d2"))
    # data sets and names of their levels
    for i, (data, name) in enumerate((("tree", "Tree"), ("words", "Words"))):
        # conditions with the k of the high, middle and low level
        for j, (cond, ks) in enumerate(COND.items()):
            # mean over the seeds for every readout k
            c = ax[i, j]
            for k in (1, 2, 3):
                # shares of the answers; the rest are other low-level patterns
                v = {q: np.mean([z[f"trained | read k={k}"][q] for z in R[f"{data} | {cond}"]]) for q in ("itself", "own_middle", "own_large", "any_middle", "any_large")}
                size = (v["itself"], 1 - v["itself"] - v["any_middle"] - v["any_large"], v["own_middle"], v["any_middle"] - v["own_middle"], v["own_large"], v["any_large"] - v["own_large"]); low = 0
                # stacked bar with the larger shares written on it
                for s, (label, color) in zip(size, part):
                    c.bar(k, s, .75, bottom=low, color=color, label=label if k == 1 else None)
                    if s >= .08: c.text(k, low + s / 2, f"{100 * s:.0f}", ha="center", va="center", fontsize=9, color="white" if color in ("#1f5fa8", "#2e8b6f", "#d1661a") else "black")
                    low += s
            # texts
            c.set(title=f"{F.ABC[4 * i + j]}  {name}: " + (f"trained with k = {ks[0]}, {ks[1]}, {ks[2]}" if ks[0] else "only low level, k = 3"), xticks=(1, 2, 3), xlabel="k of the readout", ylim=(0, 1))
        # y axis of the row
        ax[i, 0].set_ylabel("fraction of cues")
    # common legend
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=6, fontsize=9.5)
    # write figure 17
    F.save(fig, "fig17_level_data", "Figure 17. Training every level with its own k, without class information. The network sees high-, middle- and low-level patterns (tree: 10, 100 and 1,000 nodes; words: 3 large category names, 12 middle category names and 171 nouns; one fifth of the low level is left out). It is never told which pattern belongs to which. The title gives the k used in training for the high, middle and low level: (a, e) small k for high levels; (b, f) k = 3 for all; (c, g) reversed; (d, h) high and middle levels never shown. Test: a trained low-level pattern is the cue; the k strongest labels are chosen and decoded. x: this readout k. y: fraction of cues for which the decoded pattern is closest, among all patterns of all levels, to the kind of pattern given by the color. Numbers: percent. 20 labels, 2,000 hidden units, mean of 3 seeds.")
    # keep the caption with the others
    f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # only the figure, from the saved results
    import sys
    # comparison with standard k-means
    if sys.argv[1:] == ["kmeans"]:
        R = {K: [kmeans(K, s) for s in range(3)] for K in (10, 20, 100)}; (HERE / "results/level_data_kmeans.json").write_text(json.dumps(R))
        for K, v in R.items(): print(K, {r: {q: round(float(np.mean([z[r][q] for z in v])), 2) for q in v[0][r]} for r in v[0]})
        raise SystemExit
    if sys.argv[1:] == ["figure"]: figure(json.loads((HERE / "results/level_data.json").read_text())); raise SystemExit
    # both data sets, all conditions
    R = {}
    for data in ("words", "tree"):
        for cond in COND:
            # three seeds; mean values on the screen
            R[f"{data} | {cond}"] = r = [run(data, cond, s) for s in range(3)]; print("==", data, "|", cond)
            # one line per cue and readout
            for q in r[0]: print("  ", q.ljust(40), {v: np.round(np.mean([z[q][v] for z in r], 0), 2).tolist() for v in r[0][q]}, flush=True)
            # keep them
            (HERE / "results/level_data.json").write_text(json.dumps(R))
