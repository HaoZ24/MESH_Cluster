"""Published soft and overlapping versions of k-means, written after the formulas in the papers.

  c_prime   k-means-C' (Luecke & Forster 2019, arXiv:1704.04812, algorithm 3): only the C' nearest centers of a sample get a weight.
            C' = 1 is k-means; C' = all centers is EM for a Gaussian mixture with one common variance, that is, soft k-means with a learned stiffness.
  okm       overlapping k-means (Cleuziou 2008; report RR-2007-15): a sample is described by the average of its centers; the number of centers is free.
  neo       NEO-K-Means (Whang, Dhillon & Gleich 2015, algorithm 1) with beta = 0: (1 + alpha) n labels in total, at least one per sample.
  fuzzy     fuzzy c-means (Bezdek), from the package scikit-fuzzy.

Reading: every method except OKM and NEO-K-Means gives a sample its k nearest centers; these two use their own assignment step.
The pattern of a set of labels is the average of its centers. No pseudoinverse is used here.

    python soft_kmeans.py check                                                              # functions against known special cases
    python soft_kmeans.py run    --mnist path/to/MNIST/raw --data path/to/clones             # same measures as shared_features.py, and the tree data
    python soft_kmeans.py figure --mnist path/to/MNIST/raw --data path/to/clones             # figures 24 and 25
"""
# command line, results
import argparse, json
# arrays
import numpy as np
# starting centers and reference
from sklearn.cluster import KMeans, kmeans_plusplus


# FUNCTION distance: squared Euclidean distances, samples x centers
def distance(X, C): return np.maximum((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1), 0)


# FUNCTION nearest: 0/1 labels of the k nearest centers
def nearest(X, C, k):
    # positions of the k smallest distances
    g = np.zeros((len(X), len(C)), np.float32); np.put_along_axis(g, np.argsort(distance(X, C), 1, kind="stable")[:, :k], 1, 1); return g


# FUNCTION weights: equation 5 of k-means-C': softmax over the C' nearest centers, 0 elsewhere
def weights(X, C, var, c):
    # distances; the smallest one of every sample is subtracted before the exponential
    d = distance(X, C); near = nearest(X, C, c) > 0; q = np.where(near, np.exp(-(d - d.min(1, keepdims=True)) / (2 * var)), 0); return q / q.sum(1, keepdims=True)


# FUNCTION c_prime: k-means-C'; returns centers, common variance and the free energy after every round
def c_prime(X, C, c, rounds=300, tol=1e-7):
    # start: variance around the nearest starting center
    D = X.shape[1]; var = distance(X, C).min(1).mean() / D; track = []
    for _ in range(rounds):
        # weights, then equation 6: weighted means and common variance; a center without weight keeps its place
        q = weights(X, C, var, c); n = q.sum(0); C = np.where(n[:, None] > 1e-12, q.T @ X / np.maximum(n, 1e-12)[:, None], C); var = max((q * distance(X, C)).sum() / (D * len(X)), 1e-12)
        # free energy, equation 18
        track.append(-np.log(len(C)) - D / 2 * np.log(2 * np.pi * np.e * var) - (q * np.log(np.where(q > 0, q, 1))).sum() / len(X))
        # finished
        if len(track) > 1 and abs(track[-1] - track[-2]) < tol * abs(track[-1]): break
    # result
    return C, var, track


# FUNCTION okm_labels: ASSIGN of OKM; old labels are kept unless the new ones describe the sample better
def okm_labels(X, C, old=None):
    # centers from near to far
    order = np.argsort(distance(X, C), 1, kind="stable"); i = np.arange(len(X)); g = np.zeros((len(X), len(C)), np.float32); g[i, order[:, 0]] = 1; total = C[order[:, 0]].copy(); size = np.ones(len(X)); error = ((X - total) ** 2).sum(1); open_ = np.ones(len(X), bool)
    for t in range(1, len(C)):
        # add the next center as long as the average gets closer to the sample
        j = order[:, t]; new = ((X - (total + C[j]) / (size + 1)[:, None]) ** 2).sum(1); open_ &= new < error
        # samples that stop here never continue
        if not open_.any(): break
        s = np.where(open_)[0]; g[s, j[s]] = 1; total[s] += C[j[s]]; size[s] += 1; error[s] = new[s]
    # comparison with the old labels
    if old is not None: before = ((X - old @ C / old.sum(1, keepdims=True)) ** 2).sum(1); keep = before <= error; g[keep] = old[keep]
    return g


# FUNCTION okm_error: criterion of OKM
def okm_error(X, C, g): return float(((X - g @ C / g.sum(1, keepdims=True)) ** 2).sum())


# FUNCTION okm: overlapping k-means; returns centers, labels, criterion after every round
def okm(X, C, rounds=300, tol=1e-7):
    # first labels
    C = C.copy(); g = okm_labels(X, C); track = [okm_error(X, C, g)]
    for _ in range(rounds):
        # centers one after the other: weighted mean of the ideal positions, weight 1 / (number of labels)^2
        size = g.sum(1)
        for j in range(len(C)):
            # members of the class; ideal position = size * x - sum of the other centers
            s = g[:, j] > 0
            if s.any(): w = 1 / size[s] ** 2; ideal = size[s][:, None] * X[s] - (g[s] @ C - C[j]); C[j] = w @ ideal / w.sum()
        # labels, criterion
        g = okm_labels(X, C, g); track.append(okm_error(X, C, g))
        # finished
        if track[-2] - track[-1] < tol * track[0]: break
    # result
    return C, g, track


# FUNCTION neo_labels: assignment step of NEO-K-Means with beta = 0
def neo_labels(X, C, alpha):
    # phase 1: every sample goes to its nearest center
    d = distance(X, C); g = nearest(X, C, 1); rest = np.where(g > 0, np.inf, d).ravel()
    # phase 2: the alpha n smallest remaining distances, for any sample
    m = int(round(alpha * len(X))); g = g.ravel()
    if m: g[np.argpartition(rest, m - 1)[:m]] = 1
    return g.reshape(d.shape)


# FUNCTION neo: NEO-K-Means; returns centers, labels, objective after every round
def neo(X, C, alpha, rounds=300, tol=1e-7):
    # results
    C = C.copy(); track = []
    for _ in range(rounds):
        # labels, then every center = mean of its members
        g = neo_labels(X, C, alpha); n = g.sum(0); C = np.where(n[:, None] > 0, g.T @ X / np.maximum(n, 1)[:, None], C); track.append(float((g * distance(X, C)).sum()))
        # finished
        if len(track) > 1 and track[-2] - track[-1] < tol * track[0]: break
    # result
    return C, neo_labels(X, C, alpha), track


# FUNCTION fuzzy: fuzzy c-means of scikit-fuzzy; m = fuzziness, 1 = k-means
def fuzzy(X, K, m, seed):
    # the package wants features x samples; memberships are samples x centers
    import skfuzzy
    C, u, _, _, track, _, _ = skfuzzy.cmeans(X.T, K, m, error=1e-5, maxiter=1000, seed=seed); return C, u.T, track


# FUNCTION starts: k-means++ starting centers; the best of several starts is used for every method
def starts(X, K, seed, count=5): return [kmeans_plusplus(X, K, random_state=1000 * seed + i)[0] for i in range(count)]


# FUNCTION fit: all methods with K centers; name -> centers and the function that gives a sample its labels
def fit(X, K, seed, k=3):
    # standard k-means and starting centers
    S = starts(X, K, seed); out = {}; C = KMeans(K, n_init=5, random_state=seed).fit(X).cluster_centers_; out["k-means"] = (C, lambda Z, C=C: nearest(Z, C, k), {})
    # fuzzy c-means: usual fuzziness 2 and a weak one
    for m in (2, 1.1): C, u, _ = fuzzy(X, K, m, seed); out[f"fuzzy c-means, m = {m}"] = (C, lambda Z, C=C: nearest(Z, C, k), dict(largest=float(u.max(1).mean())))
    # soft k-means and k-means-C'
    for name, c in (("soft k-means", K), (f"k-means-C', C' = {k}", k)):
        C, var, _ = max((c_prime(X, s, c) for s in S), key=lambda r: r[2][-1]); out[name] = (C, lambda Z, C=C: nearest(Z, C, k), dict(largest=float(weights(X, C, var, c).max(1).mean())))
    # overlapping k-means: its own number of labels
    C, g, _ = min((okm(X, s) for s in S), key=lambda r: r[2][-1]); out["OKM"] = (C, lambda Z, C=C: okm_labels(Z, C), dict(own=g))
    # NEO-K-Means: k labels per sample on average
    C, g, _ = min((neo(X, s, k - 1) for s in S), key=lambda r: r[2][-1]); out["NEO-K-Means"] = (C, lambda Z, C=C: neo_labels(Z, C, k - 1), dict(own=g))
    # all methods
    return out


# FUNCTION measure: the measures of shared_features.py for one method; ga = labels of the training images, gb = labels of the new images
def measure(ga, gb, decode, A, B, yb, mean):
    # images relative to the mean; the same random pairs of new images as in shared_features.py
    from shared_features import changes, consistency
    from soft_scores import soft_ari
    from mesh_core import rank_corr, unit
    X, Z = A - mean, B - mean; rng = np.random.default_rng(0); i, j = rng.integers(0, len(B), (2, 200000)); i, j = i[i != j], j[i != j]; U = unit(Z)
    # labels as vectors of length 1: their product is (number of shared labels) / 3 if both images have 3 labels
    G = gb / np.sqrt(gb.sum(1, keepdims=True)); part = lambda T, g: float(1 - ((T - decode(g)) ** 2).sum() / (T ** 2).sum())
    # a method whose labels do not differ between images has no changes to compare
    D = changes(gb, B, yb); same = consistency(D)[1] if len({a for a, _ in D}) > 1 else float("nan")
    # ARI for overlapping labels wants a fixed number of labels; the general form uses vectors of length 1 as well
    return dict(same_label=same, rank=rank_corr((G[i] * G[j]).sum(1), (U[i] * U[j]).sum(1)), ari=soft_ari(gb[:3000].astype(float), yb[:3000]) if np.ptp(gb.sum(1)) == 0 else general_ari(G[:3000], yb[:3000]), explained=part(X, ga), explained_new=part(Z, gb), labels=float(gb.sum(1).mean()))


# FUNCTION general_ari: ARI for overlapping labels when the number of labels differs between samples; same formula as soft_ari
def general_ari(G, y):
    # similarity of the labels and of the classes for every pair
    p = np.triu_indices(len(y), 1); a = (G @ G.T)[p]; s = (y[:, None] == y[None])[p]; e = a.sum() * s.sum() / a.size; return float(((a * s).sum() - e) / ((a.sum() + s.sum()) / 2 - e))


# FUNCTION images: all methods on one data set, one seed
def images(S, y, seed):
    # same split and same trained network as in shared_features.py
    from shared_features import methods, split
    A, _, B, yb = split(S, y, seed); M, mean = methods(A, seed); assign, decode, ga, _ = M["ours"]; rows = [dict(method="ours", seed=seed, **measure(ga, assign(B), decode, A, B, yb, mean))]
    # the published methods; pattern = average of the centers
    for name, (C, read, extra) in fit((A - mean).astype(float), 30, seed).items():
        # OKM and NEO: labels found during training, otherwise the nearest centers
        ga = extra.get("own", None); ga = read((A - mean).astype(float)) if ga is None else ga; pattern = lambda g, C=C: g @ C / g.sum(1, keepdims=True)
        # largest = mean weight of the strongest center (1 = the method has become k-means); apart = size of the differences between the centers relative to that of the images
        rows.append(dict(method=name, seed=seed, largest=extra.get("largest"), apart=float(C.var(0).sum() / (A - mean).var(0).sum()), **measure(ga, read((B - mean).astype(float)), pattern, A, B, yb, mean)))
    # all methods
    return rows


# FUNCTION tree_levels: tree data, only the leaves shown, K centers; what is the average of the labels of a leaf most similar to?
def tree_levels(K, seed):
    # same tree and same left-out leaves as in level_data.py
    from level_data import tree
    from mesh_core import unit
    (big, mid, low), yb, ym = tree(seed); keep = ~(np.random.default_rng(50 + seed).random(len(low)) < .2); mu = low[keep].mean(0); T = low[keep] - mu; every = np.vstack([unit(v - mu) for v in (big, mid, low)]); out = {}
    for name, (C, read, extra) in fit(T, K, seed).items():
        # the k nearest centers for k = 1, 2, 3; own sets for OKM and NEO
        for k, g in ({"own": extra["own"]} if "own" in extra else {k: nearest(T, C, k) for k in (1, 2, 3)}).items():
            # most similar one of all patterns
            a = (unit(g @ C / g.sum(1, keepdims=True)) @ every.T).argmax(1); out[f"{name} | {k}"] = dict(large=float((a == yb[keep]).mean()), middle=float((a == len(big) + ym[keep]).mean()), itself=float((a == len(big) + len(mid) + np.where(keep)[0]).mean()), labels=float(g.sum(1).mean()))
    # shares of the answers
    return out


# colors, symbols and names of the figures
LOOK = {"ours": ("#1f5fa8", "o"), "k-means": ("#c9a227", "^"), "k-means-C', C' = 3": ("#d9772b", "v"), "soft k-means": ("#7a5195", "D"), "fuzzy c-means, m = 1.1": ("#2f8f6b", "P"), "fuzzy c-means, m = 2": ("#9a9a9a", "X"), "OKM": ("#b03060", "s"), "NEO-K-Means": ("#222222", "*")}


# FUNCTION figure_numbers: figure 24, all methods on the four data sets
def figure_numbers(R):
    # measures
    import make_figures as F
    from shared_features import DATA
    Q = (("same_label", "a  Same label, different classes", "agreement of the change (cosine)"), ("rank", "b  Labels reflect similarity", "rank correlation"), ("ari", "c  Labels reflect the classes", "ARI for overlapping labels"), ("explained", "d  Training images explained", "1 - relative squared error"), ("explained_new", "e  New images explained", "1 - relative squared error"), ("labels", "f  Labels per image", "mean number, new images")); fig, ax = F.plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for a, (q, t, l) in zip(ax.flat, Q):
        # one group per data set, one symbol per method, bars from the lowest to the highest seed
        for n, (m, (c, k)) in enumerate(LOOK.items()):
            v = [[r[q] for r in R[d] if r["method"] == m] for d in DATA]; mean = np.array([np.mean(u) for u in v]); a.errorbar(np.arange(4) + .1 * (n - 3.5), mean, [mean - [min(u) for u in v], [max(u) for u in v] - mean], color=c, marker=k, ls="none", ms=8, label=m)
        # texts and borders between the data sets
        a.set(title=t, ylabel=l, xticks=range(4), xticklabels=["MNIST", "Fashion-MNIST", "Omniglot", "dSprites"], xlim=(-.5, 3.5)); a.set_ylim(min(-.05, a.get_ylim()[0])); [a.axvline(x, color="#dddddd", lw=.8, zorder=0) for x in (.5, 1.5, 2.5)]; a.axhline(0, color="k", lw=.6)
    # legend and file
    fig.legend(*ax.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=8, fontsize=10); F.save(fig, "fig24_soft_kmeans", "Figure 24. Our model against published soft and overlapping versions of k-means. x: data set; one symbol per method. Ours: clustering model, candidate Input-mean, k = 3. k-means, k-means-C', soft k-means and fuzzy c-means: each image is read with its 3 nearest centers; OKM and NEO-K-Means: labels from their own assignment step. The pattern of a set of labels is the average of its centers. (a) y: for the same label, cosine similarity between two classes of the change that the label makes to the images (missing: labels do not vary enough). (b) y: rank correlation between the similarity of the labels (cosine) and the similarity of the images, 200,000 pairs of new images. (c) y: ARI for overlapping labels with the true classes (0 = chance). (d) y: part of the squared size of the training images, relative to the mean image, explained by the decoded pattern. (e) The same for 10,000 new images. (f) y: labels per image. 1,000 training images, 30 labels or centers; mean of 3 seeds, bars: lowest and highest seed.")
    return F


# FUNCTION figure_labels: figure 25, the single labels of every method and decoded images
def figure_labels(S, y, side, name):
    # training as in run, seed 0
    import make_figures as F
    from shared_features import methods, picture, split
    A, ya, _, _ = split(S, y, 0); M, mean = methods(A, 0); X = (A - mean).astype(float); rows = {"ours": (M["ours"][1](np.eye(30, dtype=np.float32)), M["ours"][2], M["ours"][1])}
    for m, (C, read, extra) in fit(X, 30, 0).items(): rows[m] = (C, extra.get("own", read(X)), lambda g, C=C: g @ C / g.sum(1, keepdims=True))
    # one image of eight classes; one block per method
    pick = [np.where(ya == c)[0][0] for c in range(8)]; fig = F.plt.figure(figsize=(19, 13), layout="constrained"); blocks = fig.subfigures(2, 4, wspace=.03, hspace=.03)
    for letter, b, m in zip("abcdefgh", blocks.flat, LOOK):
        # most used labels first
        P, g, decode = rows[m]; ax = b.subplots(7, 6, gridspec_kw=dict(hspace=.05)); b.suptitle(f"{letter}  {m[0].upper() + m[1:] if m == 'ours' else m}", x=.02, ha="left", fontsize=11)
        for a, j in zip(ax[:5].flat, np.argsort(-g.sum(0), kind="stable")): picture(a, P[j], side)
        # below: training images and what their labels return
        for n in range(6): picture(ax[5, n], X[pick[n]], side); picture(ax[6, n], decode(g[pick[n]][None])[0], side)
        ax[5, 0].set_ylabel("image", fontsize=8); ax[6, 0].set_ylabel("decoded", fontsize=8)
    # file
    F.save(fig, f"fig25_soft_labels_{name}", f"Figure 25 ({name}). What do the labels of the different methods look like? Upper five rows of every block: patterns of the 30 single labels (ours: each label decoded alone; other methods: centers), most used label first. Row 'image': six training images, the same in every block. Row 'decoded': pattern returned by the labels of the image above (ours: decoder; other methods: average of the centers). Red = more ink than the mean image, blue = less, every picture scaled to its own maximum. 1,000 training images, one seed.")
    return F


# run from the command line
if __name__ == "__main__":
    # options
    from pathlib import Path
    H = Path(__file__).resolve().parent; p = argparse.ArgumentParser(); p.add_argument("what", choices=("check", "run", "figure")); p.add_argument("--mnist", default=str(H / "data/MNIST/raw")); p.add_argument("--data", default=str(H / "data")); o = p.parse_args(); f = H / "results/soft_kmeans.json"
    if o.what == "run":
        # four data sets, three seeds
        from shared_features import DATA, load
        R = {}; show = lambda rows, keys: {q: round(float(np.nanmean([r[q] for r in rows])), 2) for q in keys if rows[0].get(q) is not None}
        for d in DATA:
            S, y, _, _ = load(d, o.mnist, o.data); R[d] = [r for s in range(3) for r in images(S, y, s)]
            for m in LOOK: print(d.ljust(9), m.ljust(24), show([r for r in R[d] if r["method"] == m], ("same_label", "rank", "ari", "explained", "explained_new", "labels", "largest", "apart")), flush=True)
        # tree data with 20 and 100 centers
        for K in (20, 100):
            R[f"tree {K}"] = v = [tree_levels(K, s) for s in range(3)]
            for q in v[0]: print(f"tree K={K}", q.ljust(30), show([z[q] for z in v], ("large", "middle", "itself", "labels")), flush=True)
        f.write_text(json.dumps(R))
    if o.what == "figure":
        # numbers, then pictures for digits and clothes
        from shared_features import load
        F = figure_numbers(json.loads(f.read_text()))
        for d in ("mnist", "fashion"): S, y, side, _ = load(d, o.mnist, o.data); figure_labels(S, y, side, d)
        # keep the captions with the others
        g = H / "figures/captions.json"; g.write_text(json.dumps({**json.loads(g.read_text()), **F.CAP}, indent=1, ensure_ascii=False))
    if o.what == "check":
        # three groups in 20 dimensions
        rng = np.random.default_rng(0); X = np.vstack([rng.normal(c, 1.5, (100, 20)) for c in rng.normal(0, 1, (6, 20))]); s = starts(X, 6, 0)[0]; ref = KMeans(6, init=s, n_init=1, tol=0, max_iter=1000).fit(X)
        # C' = 1 and alpha = 0 are k-means
        print("C' = 1 against k-means:", np.abs(c_prime(X, s, 1, tol=0)[0] - ref.cluster_centers_).max()); print("NEO alpha = 0 against k-means:", np.abs(neo(X, s, 0, tol=0)[0] - ref.cluster_centers_).max())
        # every round improves the criterion
        F = np.diff(c_prime(X, s, 3)[2]); G = np.diff(okm(X, s)[2]); H = np.diff(neo(X, s, 2)[2]); print("smallest gain of the free energy (C' = 3):", F.min(), "| largest change OKM:", G.max(), "| largest change NEO:", H.max())
        # OKM: exactly two overlapping groups; samples in the middle must get both labels
        a, b = np.eye(20)[0] * 20, np.eye(20)[1] * 20; Y = np.vstack([rng.normal(m, .5, (50, 20)) for m in (a, b, (a + b) / 2)]); C, g, _ = min((okm(Y, t) for t in starts(Y, 2, 0)), key=lambda r: r[2][-1]); print("OKM, labels per sample in the three groups:", [float(g[i:i + 50].sum(1).mean()) for i in (0, 50, 100)])
        # NEO-K-Means: three labels per sample on average, at least one
        g = neo(X, s, 2)[1]; print("NEO labels per sample:", float(g.sum(1).mean()), "minimum", float(g.sum(1).min()))
