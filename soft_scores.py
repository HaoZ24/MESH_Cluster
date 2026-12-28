"""Scores for k > 1, where a sample has k active labels and clusters overlap - and what their values mean.

Two questions, two kinds of score:
  1. Do samples of one class get the same labels?      soft_ari, soft_ami   (needs the true classes)
  2. Do similar samples get similar labels?            rank_score           (needs no classes)
All of them are 0 for random labels and 1 for an ideal assignment, and soft_ari and soft_ami are the usual ARI and AMI if k = 1.

    python soft_scores.py                 # theory against numbers on constructed data, and figure 12
    python soft_scores.py --mnist FOLDER  # also the three candidates on MNIST, k = 1, 2, 3 (about 15 minutes)
"""
# command line, files
import argparse, json
# arrays
import numpy as np
# the usual scores, to check the case k = 1
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
# data generators and rank correlation
from mesh_core import tree_patterns, flat_classes, rank_corr, state_id, unit


# FUNCTION entropy: of a table of probabilities, in nats
def entropy(p):
    # empty cells do not count
    p = np.ravel(p); return float(-(p[p > 0] * np.log(p[p > 0])).sum())


# FUNCTION one_hot: class numbers -> matrix samples x classes
def one_hot(y):
    # renumber the classes 0, 1, 2, ...; one row per sample
    y = np.unique(y, return_inverse=True)[1].ravel(); return np.eye(y.max() + 1)[y]


# FUNCTION shared: for all pairs of samples, the fraction of labels they share; and the pairs themselves
def shared(g):
    # number of labels per sample; each pair once
    k = g[0].sum(); pairs = np.triu_indices(len(g), 1)
    # 0 = no common label, 1 = same labels
    return (g @ g.T / k)[pairs], pairs


# FUNCTION soft_ari: ARI with "fraction of shared labels" in place of "same cluster"
def soft_ari(g, y):
    # shared fraction and same class (0 or 1) of every pair
    a, p = shared(g); s = (one_hot(y) @ one_hot(y).T)[p]
    # value expected if labels and classes were unrelated
    e = a.sum() * s.sum() / a.size
    # (observed - expected) / (maximum - expected)
    return float(((a * s).sum() - e) / ((a.sum() + s.sum()) / 2 - e))


# FUNCTION soft_ami: AMI between the class of a sample and one of its active labels, drawn at random
def soft_ami(g, y, repeats=20, seed=0):
    # probability of each label for each sample; classes; random generator
    k = g[0].sum(); P = g / k; Y = one_hot(y); rng = np.random.default_rng(seed)
    # information between class and label, from their joint table
    def mi(Q): J = Y.T @ Q / len(Q); return entropy(J.sum(1)) + entropy(J.sum(0)) - entropy(J)
    # value expected by chance: labels given to the wrong samples
    e = np.mean([mi(P[rng.permutation(len(P))]) for _ in range(repeats)])
    # information of the label about the class, and about the sample itself. The second is H(label) - log k, because
    # each sample still leaves k equally likely labels. The first can never exceed either of the two terms averaged here.
    top = (entropy(Y.mean(0)) + entropy(P.mean(0)) - np.log(k)) / 2
    # (observed - expected) / (maximum - expected)
    return float((mi(P) - e) / (top - e)) if top - e > 1e-9 else 0.


# FUNCTION rank_limit: the largest rank correlation that is possible with these labels
def rank_limit(a):
    # pairs with equal shared fraction are tied; f = fraction of pairs at each value
    f = np.unique(np.round(a, 6), return_counts=True)[1] / a.size
    # even perfectly ordered groups cannot order the pairs inside a group
    return float(np.sqrt(max(1 - (f ** 3).sum(), 0)))


# FUNCTION rank_score: rank correlation of shared labels and similarity; as measured, and relative to its limit
def rank_score(g, sim, n=300000, seed=0):
    # shared fraction of all pairs; a random part of them if there are many
    a, p = shared(g); q = np.random.default_rng(seed).integers(0, a.size, n) if a.size > n else np.arange(a.size)
    # nothing to order if all pairs share equally much
    if np.ptp(a) < 1e-9: return 0., 0., 0.
    # measured value, limit, ratio
    r, top = rank_corr(np.round(a[q], 6), sim[p][q]), rank_limit(a); return r, top, r / top


# FUNCTION all_scores: everything for one assignment
def all_scores(g, y, sim):
    # pairs, same class
    a, p = shared(g); s = (one_hot(y) @ one_hot(y).T)[p] > 0; r = rank_score(g, sim)
    # shared fraction inside and between classes, then the scores; "set_ami" treats each different set of labels as one cluster
    return dict(inside=float(a[s].mean()), between=float(a[~s].mean()), ari=soft_ari(g, y), ami=soft_ami(g, y), rank=r[0], rank_limit=r[1], rank_ratio=r[2],
                set_ami=float(adjusted_mutual_info_score(np.unique(y, return_inverse=True)[1].ravel(), state_id(g))))


# FUNCTION ari_formula: soft ARI from the shared fraction inside (w) and between (b) classes; pi = fraction of pairs in the same class
def ari_formula(w, b, pi):
    # algebra of soft_ari with the sums written as averages
    m = pi * w + (1 - pi) * b; return 2 * pi * (1 - pi) * (w - b) / (m + pi - 2 * m * pi)


# FUNCTION labels_from: write lists of k labels as rows of 0/1
def labels_from(rows, NL):
    # all off, then switch on the listed ones
    g = np.zeros((len(rows), NL)); np.put_along_axis(g, np.asarray(rows), 1, 1); return g


# FUNCTION replace: every active label is replaced with probability q by one that the class does not own
def replace(own, NL, q, rng):
    # output rows
    out = []
    # one sample after the other
    for o in own:
        # which labels are replaced, and by which
        hit = rng.random(len(o)) < q; new = rng.permutation(np.setdiff1d(np.arange(NL), o))[:len(o)]
        # new label where hit, old one elsewhere
        out.append(np.where(hit, new, o))
    # rows of 0/1
    return labels_from(out, NL)


# FUNCTION constructed: assignments whose quality is known in advance, for 10 classes in 2 large classes, k = 3
def constructed(cl, NL=30, seed=0):
    # large class 0-1, class 0-9, random generator
    big = np.unique(cl[0], return_inverse=True)[1].ravel(); y = np.unique(cl[1], return_inverse=True)[1].ravel(); rng = np.random.default_rng(seed)
    # own labels of every class; the ten different triples of five labels
    own = np.stack([3 * y, 3 * y + 1, 3 * y + 2], 1); tri = np.array([[a, b, c] for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)])
    # name -> samples x labels
    return {"every class has\nits own 3 labels": labels_from(own, NL),
            "2 own labels, 1 shared\nby the large class": labels_from(np.stack([2 * y, 2 * y + 1, 20 + big], 1), NL),
            "1 own label,\n2 random labels": labels_from(np.stack([[c, *(10 + rng.permutation(20)[:2])] for c in y]), NL),
            "two classes have\nthe same labels": labels_from(np.stack([3 * (y // 2), 3 * (y // 2) + 1, 3 * (y // 2) + 2], 1), NL),
            "10 different sets\nof only 5 labels": labels_from(tri[y], NL),
            "random labels": labels_from(np.stack([rng.permutation(NL)[:3] for _ in y]), NL),
            "all samples have\nthe same labels": labels_from(np.zeros((len(y), 3), int) + np.arange(3), NL)}, own, y


# FUNCTION theory_noise: expected scores for 10 equal classes with 3 own labels each, replaced with probability q
def theory_noise(q, n=200, C=10, k=3, NL=30):
    # an own label is active with probability t, a foreign one with probability u
    t, u = 1 - q, k * q / (NL - k)
    # shared fraction inside and between classes; fraction of pairs of the same class
    w, b, pi = t * t + (NL - k) / k * u * u, 2 * t * u + (NL - 2 * k) / k * u * u, (n / C - 1) / (n - 1)
    # joint table of class and drawn label for many samples
    J = np.full((C, NL), u / k / C)
    # own labels of every class
    for c in range(C): J[c, k * c:k * c + k] = t / k / C
    # information relative to its largest possible value
    I = entropy(J.sum(1)) + entropy(J.sum(0)) - entropy(J); return ari_formula(w, b, pi), I / ((np.log(C) + np.log(NL) - np.log(k)) / 2)


# FUNCTION figure: figure 12
def figure(rows, S, cl, sil):
    # drawing helpers and common look of the other figures
    import make_figures as F
    # assignments, input similarity
    G, own, y = constructed(cl); x = unit(S - S.mean(0)); sim = x @ x.T; edges = np.arange(20, 200, 20)
    # three rows: labels, shared labels, dependence on noise
    fig = F.plt.figure(figsize=(16, 11.5), layout="constrained"); top, low = fig.subfigures(2, 1, height_ratios=[1.45, 1]); ax = top.subplots(2, 8, height_ratios=[1, 1])
    # first column: the data
    ax[0, 0].axis("off"); ax[0, 0].text(0, .5, "samples × labels\n(black = active)\n\nbelow:\nsamples × samples", fontsize=10.5, va="center"); h1 = F.mat(ax[1, 0], sim, "similarity of the samples", groups=edges)
    # one column per constructed assignment
    for i, (name, g) in enumerate(G.items()):
        # which labels are active
        ax[0, i + 1].imshow(g, cmap="Greys", aspect="auto", interpolation="nearest"); ax[0, i + 1].set(xticks=[], yticks=[], title=f"{F.ABC[i]}  {name}", xlabel="30 labels")
        # shared fraction of all pairs
        h2 = F.mat(ax[1, i + 1], g @ g.T / 3, "", "Blues", (0, 1), groups=edges)
        # the scores under the matrix
        r = rows[name]; ax[1, i + 1].set_xlabel(f"ARI {r['ari']:.2f}   AMI {r['ami']:.2f}\nrank correlation {r['rank']:.2f}\n(limit {r['rank_limit']:.2f}, ratio {r['rank_ratio']:.2f})\ninside {r['inside']:.2f}, between {r['between']:.2f}", fontsize=9)
    # color bars
    F.bar(top, h1, ax[1, 0], "cosine similarity"); F.bar(top, h2, ax[1, -1], "shared labels / 3")
    # lower part: five noise levels and three curves
    b = low.subplots(2, 6, width_ratios=[1, 1, 1, 1.35, 1.35, 1.35], squeeze=False); rng = np.random.default_rng(1)
    # matrices for increasing noise
    for i, q in enumerate((0., .2, .4, .5, .6, .8)):
        # assignment and scores
        g = replace(own, 30, q, rng); c = b[i // 3, i % 3]; F.mat(c, g @ g.T / 3, f"{F.ABC[7 + i]}  {q:.0%} replaced", "Blues", (0, 1), groups=edges); c.set_xlabel(f"ARI {soft_ari(g, y):.2f}   AMI {soft_ami(g, y):.2f}", fontsize=9)
    # the curves use both rows
    for j in (3, 4, 5): b[0, j].remove(); b[1, j].remove()
    # axes over two rows
    gs = b[0, 0].get_gridspec(); c = [low.add_subplot(gs[:, j]) for j in (3, 4, 5)]; Q = np.linspace(0, 1, 41); v = np.array([theory_noise(q) for q in Q])
    # theory as lines, numbers as symbols
    for j, (n, col) in enumerate((("ARI", "#7a4fa3"), ("AMI", "#c9a227"))): c[0].plot(Q, v[:, j], color=col, label=f"{n}, theory"); c[0].plot(rows["noise"]["q"], rows["noise"][n], "o", color=col, ms=5, label=f"{n}, constructed data")
    # texts
    c[0].set(title="n  Scores against replaced labels", xlabel="fraction of labels replaced at random", ylabel="score", ylim=(-.03, 1.03)); c[0].legend()
    # limit of the rank correlation for equal classes that own their labels
    K = np.array([2, 3, 5, 10, 20, 30, 50]); c[1].plot(K, np.sqrt(1 - (1 - 1 / K) ** 3 - 1 / K ** 3), color="#7a4fa3", label="theory"); c[1].plot(rows["limit"]["K"], rows["limit"]["best"], "o", color="#7a4fa3", ms=5, label="perfect order, numbers")
    # texts
    c[1].set(title="o  Limit of the rank correlation, k = 1", xlabel="number of equally large clusters", ylabel="largest possible value", ylim=(0, 1.03)); c[1].legend()
    # silhouette of the true classes
    p = np.linspace(0, .5, 50); c[2].plot(p, (1 - 2 * p) ** 2, color="#222222", label="(1 − 2p)²"); c[2].plot(sil["p"], sil["value"], "o", color="#222222", ms=5, label="true classes, numbers")
    # texts
    c[2].set(title="p  Silhouette of the true classes", xlabel="fraction p of features flipped in every sample", ylabel="silhouette", ylim=(-.03, 1.03)); c[2].legend()
    # write figure 12
    F.save(fig, "fig12_meaning_of_scores", "Figure 12. What do the scores mean? Constructed data: 200 patterns, 10 classes of 20 in 2 large classes; labels are set by hand, no network. (a-g) Seven assignments with 3 of 30 labels per sample. Upper row: x: labels, y: samples in class order, black: active. Lower row: x and y are the same samples; color: number of shared labels divided by 3 (leftmost matrix: cosine similarity of the samples). Below: ARI and AMI with the 10 classes, both generalized to overlapping labels; rank correlation between shared labels and similarity of the samples, its largest possible value for these labels, and the ratio of the two; mean shared fraction for pairs inside a class and between classes. (h-m) Every class owns 3 labels, and each active label is replaced by a random foreign one with the given probability. (n) x: this probability; y: ARI and AMI. (o) x: number of equally large clusters with one label per sample; y: largest rank correlation that is possible, because all pairs inside a cluster and all pairs between clusters are tied. (p) x: probability that a feature is flipped; y: silhouette (cosine distance) of 5 unrelated classes when the true classes are used as clusters. Lines: theory; symbols: computed on constructed data.")
    # keep the caption with the others
    f = F.HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # options
    o = argparse.ArgumentParser(); o.add_argument("--mnist"); a = o.parse_args(); rows = {}
    # check: with k = 1 the scores are the usual ones
    rng = np.random.default_rng(0); y = rng.integers(0, 5, 400); c = np.where(rng.random(400) < .6, y, rng.integers(0, 8, 400)); g = np.eye(8)[c]
    # both pairs of numbers must agree (AMI up to the random estimate of the chance level)
    print("k = 1: soft ARI %.4f, usual ARI %.4f | soft AMI %.4f, usual AMI %.4f" % (soft_ari(g, y), adjusted_rand_score(y, c), soft_ami(g, y, 200), adjusted_mutual_info_score(y, c)))
    # constructed data with known classes
    S, cl = tree_patterns((2, 5, 20), seed=0); x = unit(S - S.mean(0)); sim = x @ x.T; G, own, y = constructed(cl); pi = 19 / 199
    # scores of the seven assignments, ARI also from the formula
    for n, g in G.items(): rows[n] = r = all_scores(g, y, sim); print(n.replace("\n", " ").ljust(46), {q: round(v, 3) for q, v in r.items()}, "ARI from formula %.3f" % ari_formula(r["inside"], r["between"], pi))
    # noise: mean of 20 repetitions against theory
    qs = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9]; v = np.array([np.mean([(lambda g: (soft_ari(g, y), soft_ami(g, y)))(replace(own, 30, q, np.random.default_rng(s))) for s in range(20)], 0) for q in qs]); rows["noise"] = dict(q=qs, ARI=v[:, 0].tolist(), AMI=v[:, 1].tolist())
    # print both
    for q, m in zip(qs, v): print("replaced %.1f  numbers ARI %.3f AMI %.3f   theory ARI %.3f AMI %.3f" % (q, *m, *theory_noise(q)))
    # limit of the rank correlation: K equal clusters, pairs inside a cluster are always the most similar ones
    best = [(lambda s: rank_corr(s, s + np.random.default_rng(0).random(s.size) * .5))(shared(np.eye(K)[np.repeat(np.arange(K), 600 // K)])[0]) for K in (2, 3, 5, 10, 20, 30, 50)]; rows["limit"] = dict(K=[2, 3, 5, 10, 20, 30, 50], best=best)
    # against the formula
    print("limit of the rank correlation, k = 1:", {K: (round(b, 3), round(float(np.sqrt(1 - (1 - 1 / K) ** 3 - 1 / K ** 3)), 3)) for K, b in zip(rows["limit"]["K"], best)})
    # silhouette of the true classes for increasing noise
    ps = [0, .05, .1, .15, .2, .25, .3, .35, .4]; sil = dict(p=ps, value=[(lambda D: float(silhouette_score(D[0] - D[0].mean(0), D[1], metric="cosine")))(flat_classes(5, p, seed=0)[:2]) for p in ps]); print("silhouette:", {p: (round(s, 3), round((1 - 2 * p) ** 2, 3)) for p, s in zip(ps, sil["value"])})
    # figure 12
    figure(rows, S, cl, sil)
    # the candidates on MNIST
    if a.mnist:
        # the experiments' own functions
        import verify as V
        # images; results
        train, test, y = V.load_mnist(a.mnist); test, y = test[:5000], y[:5000]; out = {}
        # candidates, number of labels, seeds
        for V.RULE in ("input-mean", "learn-mean", "balance"):
            # train and read with the same k
            for k in (1, 2, 3):
                # three seeds
                for s in range(3):
                    # 1,000 training images, 60 rounds; similarity of the test images
                    T = train[np.random.default_rng(1000 + s).permutation(60000)[:1000]]; m = V.new_model(NL=30, seed=s).fit(T, [(k, 60)]); x = unit(test - m.s_mean)
                    # all scores
                    out.setdefault(f"{V.RULE} | k={k}", []).append(all_scores(m.assign(test, k).astype(float), y, x @ x.T))
                # mean over the seeds
                print(V.RULE, k, V.mean(out[f"{V.RULE} | k={k}"]), flush=True)
        # keep them
        (V.HERE / "results/soft_scores.json").write_text(json.dumps(out))
