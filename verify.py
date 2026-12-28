"""
verify.py - reruns every experiment of the summary with mesh_core.py and prints the numbers.

    python verify.py rules      k = 1 on MNIST: three learning rules and k-means
    python verify.py soft       k = 1, 2, 3 on MNIST: do shared labels reflect image similarity?
    python verify.py tree       1000 generated patterns, 10 large x 10 middle classes, read at different k
    python verify.py load       100 / 300 / 1000 / 3000 patterns from the same 5 large x 5 middle classes
    python verify.py labels     fewer classes than labels: how many labels are used?
    python verify.py smalleta   the same question for hierarchical data
    python verify.py words      171 nouns: which level is decoded at which k? do category words come out?
    python verify.py krange     data with several levels: does a larger range of k (1 to 8) give more levels?
    python verify.py candidates the three candidate rules and the control on every kind of data
    python verify.py wordbase   the same word tests without a network
    python verify.py all
Options: --rule input-mean | learn-mean | balance (the candidate model, default learn-mean)
         --seeds N (default 5)   --mnist FOLDER (the unzipped idx files)
True classes are used only to score the results. Numbers are also written to results/<name>_<rule>.json
"""
# command line and json output
import argparse, json
# file paths
from pathlib import Path
# arrays
import numpy as np
# standard clustering scores
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score
# the model, the data generators and the measures
from mesh_core import *

# 120 rounds with k = 3
FIXED3 = [(3, 120)]
# 40 rounds each with k = 1, 2, 3
GROW = [(1, 40), (2, 40), (3, 40)]
# the two standard trainings
TRAIN = {"fixed k=3": FIXED3, "k=1 then 2 then 3": GROW}
# folder of this file
HERE = Path(__file__).resolve().parent
# average every number over the seeds, 3 decimals
mean = lambda rows: {q: np.round(np.mean([r[q] for r in rows], axis=0), 3).tolist() for q in rows[0]}


# the candidate rule used by all experiments below; set by the option --rule
RULE = "learn-mean"


# FUNCTION new_model: a model with the chosen candidate rule and otherwise the given options
def new_model(**options):
    # everything except the rule is the same for the three candidates
    return MeshCluster(rule=RULE, **options)


# FUNCTION check: test the attractor property before an experiment
def check(model, kmax):
    """Every experiment starts here: stop if the k-hot states are not attractors."""
    # worst recovery over all k that will be used
    r = min(model.check_attractors(k) for k in range(1, kmax + 1))
    # stop with a message if it is too low
    assert r > 0.98, f"attractors fail (recovery {r:.2f}): raise NH or lower k"


# ------------------------------------------------------------------ MNIST
# FUNCTION load_mnist: read the four MNIST files
def load_mnist(folder):
    # folder with the files
    f = Path(folder)
    # images: skip the 16-byte header, one row per image, gray value above 127 -> +1, else -1
    im = lambda n: np.where(np.fromfile(f / n, np.uint8)[16:].reshape(-1, 784) > 127, 1, -1).astype(np.float32)
    # digits: skip the 8-byte header
    lab = lambda n: np.fromfile(f / n, np.uint8)[8:].astype(int)
    # training images, test images, digits of the test images
    return im("train-images-idx3-ubyte"), im("t10k-images-idx3-ubyte"), lab("t10k-labels-idx1-ubyte")


# FUNCTION scores: standard measures of a clustering
#   x: samples relative to the mean input; cluster: cluster number of every sample; y: true class of every sample
def scores(x, cluster, y):
    # number of clusters; the silhouette needs at least 2 and fewer than the number of samples
    n = len(np.unique(cluster)); ok = 1 < n < len(x)
    # AMI: shared information of clusters and classes, corrected for chance; 1 = identical, 0 = chance.
    #      Splitting a class over several clusters lowers it, so using more labels than needed is not rewarded.
    return dict(ami=float(adjusted_mutual_info_score(y, cluster)),
                # ARI: agreement over pairs of samples, corrected for chance; also 1 = identical, 0 = chance
                ari=float(adjusted_rand_score(y, cluster)),
                # silhouette with cosine distance: are samples closer to their own cluster than to the next one?
                # uses no class labels; -1 to 1; a cluster with a single sample counts as 0
                silhouette=float(silhouette_score(x, cluster, metric="cosine")) if ok else 0.0)


# FUNCTION hebbian_rounds: comparison rule without an error term
def hebbian_rounds(m, S, rounds, average, eta=0.01):
    """Plain Hebbian learning, k = 1. average=False: sum over samples; True: mean over the samples of each label."""
    # 64-bit samples
    S = S.astype(np.float64)
    # mean input
    m.s_mean = S.mean(axis=0)
    # deviation from the mean input
    x = S - m.s_mean
    # repeat the round
    for _ in range(rounds):
        # active label of every sample (k = 1)
        g = m.assign(S, 1)
        # divide by the number of samples of each label, or not at all
        n = np.maximum(g.sum(0), 1) if average else 1
        # weight change: code of the label x (sum or mean) of its samples
        m.Wps += eta * m.g_to_h(np.eye(m.NL, dtype=np.float32)).T @ ((g / n).T @ x)
    # the trained model
    return m


# FUNCTION kmeans: standard k-means, for comparison; returns the K centres
def kmeans(S, K, seed, rounds=100):
    # random generator for the start
    r = np.random.default_rng(seed)
    # start from K random samples
    S = S.astype(np.float64); C = S[r.permutation(len(S))[:K]].copy()
    # repeat the two steps of k-means
    for _ in range(rounds):
        # step 1: nearest centre of every sample (|s|^2 is the same for all centres and is left out)
        a = ((C ** 2).sum(1) - 2 * S @ C.T).argmin(1)
        # step 2: go through the centres
        for j in range(K):
            # move the centre to the mean of its samples
            if (a == j).any(): C[j] = S[a == j].mean(0)
    # the centres
    return C


# EXPERIMENT rules: which learning rule keeps all labels in use? MNIST, k = 1
def rules(a):
    # images; empty table of results
    train, test, y = load_mnist(a.mnist); out = {}
    # repeat with different seeds
    for s in range(a.seeds):
        # 1,000 random training images
        S = train[np.random.default_rng(1000 + s).permutation(60000)[:1000]]
        # a new model with the same scaffold and start weights each time
        new = lambda: new_model(NL=30, NH=1000, seed=s)
        # attractor check
        check(new(), 1)
        # the error rule of this model
        models = {"feedback error (this model)": new().fit(S, [(1, 60)])}
        # comparison rules, needed only once: Hebbian, sum or mean over the samples of a label
        if RULE == "learn-mean":
            # sum over all samples of a label
            models["Hebbian, sum over samples"] = hebbian_rounds(new(), S, 60, False)
            # mean over the samples of a label
            models["Hebbian, mean over each label"] = hebbian_rounds(new(), S, 60, True)
        # test every model
        for name, m in models.items():
            # active label of every test image
            c = m.assign(test, 1).argmax(1)
            # store the number of labels in use and the scores
            out.setdefault(name, []).append(dict(labels_used=len(np.unique(c)), **scores(test - S.mean(0), c, y)))
        # k-means on the same images, with 30 clusters and with the true number of classes
        for K in (30, 10) if RULE == "learn-mean" else ():
            # nearest centre of every test image
            C = kmeans(S, K, s); c = ((C ** 2).sum(1) - 2 * test @ C.T).argmin(1)
            # store the same numbers
            out.setdefault(f"k-means, {K} clusters", []).append(dict(labels_used=len(np.unique(c)), **scores(test - S.mean(0), c, y)))
        # the digits themselves, as a reference for the silhouette
        if RULE == "learn-mean": out.setdefault("true digits", []).append(dict(labels_used=10, **scores(test - S.mean(0), y, y)))
    # one list of rows per rule
    return out


# EXPERIMENT soft: do images that share labels look alike? MNIST, k = 1, 2, 3
def soft(a):
    # images; empty table of results
    train, test, y = load_mnist(a.mnist); out = {}
    # repeat with different seeds
    for s in range(a.seeds):
        # 1,000 random training images
        S = train[np.random.default_rng(1000 + s).permutation(60000)[:1000]]
        # 200,000 random pairs of test images, without pairs of an image with itself
        r = np.random.default_rng(s); i, j = r.integers(0, len(test), (2, 200000)); i, j = i[i != j], j[i != j]
        # train and read with the same k
        for k in (1, 2, 3):
            # new model, attractor check, 60 rounds
            m = new_model(NL=30, seed=s); check(m, k); m.fit(S, [(k, 60)])
            # active labels of the test images; images relative to the mean, length 1
            g = m.assign(test, k); x = unit(test - m.s_mean)
            # for every pair: cosine similarity of the images, and number of shared labels
            sim, shared = (x[i] * x[j]).sum(1), (g[i] * g[j]).sum(1)
            # average of a pair quantity for every pair of digits (10 x 10)
            D = lambda v: np.array([[v[((y[i] == p) & (y[j] == q)) | ((y[i] == q) & (y[j] == p))].mean() for q in range(10)] for p in range(10)])
            # upper triangle: each pair of different digits once
            up = np.triu_indices(10, 1)
            # labels in use, label sets in use, scores of the label sets
            out.setdefault(f"k={k}", []).append(dict(labels_used=int((g.sum(0) > 0).sum()), sets_used=int(state_id(g).max() + 1), **scores(test - m.s_mean, state_id(g), y),
                # mean similarity for 0, 1, ... k shared labels; rank correlation of the two
                image_similarity_by_shared=[float(sim[shared == q].mean()) for q in range(k + 1)], rank_corr=rank_corr(shared, sim),
                # the same relation at the level of digits
                digit_pair_corr=float(np.corrcoef(D(shared)[up], D(sim)[up])[0, 1])))
    # one list of rows per k
    return out


# ------------------------------------------------------------------ hierarchy
# FUNCTION levels: compare decoded patterns with the sample, its middle class and its large class
def levels(m, S, classes, k):
    """classes: middle and large class of every pattern. What does the decoded pattern look like at readout k?"""
    # samples relative to the mean input; active labels at readout k
    x, g = S - m.s_mean, m.assign(S, k)
    # decoded patterns (length 1); number of the attractor of each sample
    d, st = unit(m.decode(g)), state_id(g)
    nearest = (d @ unit(x).T).argmax(1)                  # stored pattern most similar to the decoded one
    # 200,000 random pairs; samples with length 1
    r = np.random.default_rng(0); i, j = r.integers(0, len(S), (2, 200000)); i, j = i[i != j], j[i != j]; ux = unit(x)
    # number of attractors and of labels in use
    return dict(attractors=int(st.max() + 1), labels_used=int((g.sum(0) > 0).sum()),
                # cosine similarity of the decoded pattern to the sample, its middle-class mean, its large-class mean
                cos=[float((d * unit(q)).sum(1).mean()) for q in [x] + [class_means(x, c) for c in classes]],
                # is the most similar stored pattern the sample itself, one of its middle class, one of its large class?
                finds=[float((nearest == np.arange(len(S))).mean())] + [float((c[nearest] == c).mean()) for c in classes],
                # agreement of the attractors with the middle and the large classes
                hom_comp=[list(homogeneity_completeness(st, c)) for c in classes],
                # AMI and ARI of the attractors with every level of classes; silhouette of the attractors
                ami=[scores(x, st, c)["ami"] for c in classes], ari=[scores(x, st, c)["ari"] for c in classes], silhouette=scores(x, st, st)["silhouette"],
                # rank correlation of shared labels and similarity
                rank_corr_labels=rank_corr((g[i] * g[j]).sum(1), (ux[i] * ux[j]).sum(1)))


# EXPERIMENT tree: hierarchical data, read at several k
def tree(a, branches=(10, 10, 10), tag=""):
    # empty table of results
    out = {}
    # the two trainings, and the untrained network as control
    for name, sched in list(TRAIN.items()) + [("not trained", [])]:
        # repeat with different seeds
        for s in range(a.seeds):
            # patterns and their classes
            S, cl = tree_patterns(branches, seed=s)
            # new model, attractor check, training
            m = new_model(seed=s); check(m, 5); m.fit(S, sched)
            # the same weights are read with different k
            for k in (1, 2, 3, 5):
                # store all measures
                out.setdefault(f"{tag}{name} | read k={k}", []).append(levels(m, S, [cl[1], cl[0]], k))
    # one list of rows per training and k
    return out


# EXPERIMENT load: the same classes with more and more patterns
def load(a):
    # empty table of results
    out = {}
    # patterns per middle class
    for leaves in (4, 12, 40, 120):
        # 25 middle classes, so 100, 300, 1,000, 3,000 patterns
        out.update(tree(a, (5, 5, leaves), f"{25 * leaves} patterns | "))
    # all results together
    return out


# ------------------------------------------------------------------ larger range of k
# trainings with a small and a large range of k; every k is used for 40 rounds in total
RANGE = {"k = 1, 2, 3 in order": [(k, 40) for k in (1, 2, 3)], "k = 1, 2, 3, 5, 8 in order": [(k, 40) for k in (1, 2, 3, 5, 8)],
         # one round with each k, repeated 40 times
         "k = 1, 2, 3, 5, 8 in turn": [(k, 1) for k in (1, 2, 3, 5, 8)] * 40}


# FUNCTION not_average: is the pattern decoded from k labels just the average of the patterns of the single labels?
def not_average(m, S, k):
    # active labels; decoded pattern of the whole set
    g = m.assign(S, k); d = m.decode(g)
    # pattern decoded from every label alone, averaged over the active labels of each sample
    single = m.decode(np.eye(m.NL, dtype=np.float32)); a = g @ single / k
    # samples relative to the mean input; squared error of a reconstruction, relative to the size of the samples
    x = S - m.s_mean; err = lambda p: float(((x - p) ** 2).sum() / (x ** 2).sum())
    # best common scale for the average, so that it is not worse only because of its size
    a = a * (a * d).sum() / (a * a).sum()
    # cosine between the two patterns; reconstruction error of both
    return dict(cos_with_average=float((unit(d) * unit(a)).sum(1).mean()), error_decoded=err(d), error_average=err(a))


# EXPERIMENT krange: do more levels come out when k covers a larger range?
def krange(a):
    # word vectors and classes; helper that renumbers classes; empty table of results
    z = np.load(HERE / "words_data.npz"); to_int = lambda v: np.unique(v, return_inverse=True)[1].ravel(); out = {}
    # learning rates; the three trainings
    for eta in (0.1, 0.01):
        # small range, large range in order, large range in turn
        for name, sched in RANGE.items():
            # repeat with different seeds
            for s in range(a.seeds):
                # generated data with three levels of classes: 4, 16 and 64 classes, 16 patterns in each of the 64
                T, cl = tree_patterns((4, 4, 4, 16), seed=s)
                # classes from fine to coarse
                data = {"tree 4x4x4x16": (T, [cl[2], cl[1], cl[0]]), "words": (word_codes(z["vec"], seed=s), [to_int(z["middle"]), to_int(z["large"])])}
                # both data sets
                for d, (S, c) in data.items():
                    # new model; attractor check up to k = 8; training
                    m = new_model(eta=eta, seed=s); check(m, 8); m.fit(S, sched)
                    # the same weights are read with every k
                    for k in (1, 2, 3, 5, 8):
                        # similarity to every level, agreement with every level, comparison with the plain average
                        out.setdefault(f"{d} | eta={eta} | {name} | read k={k}", []).append(dict(levels(m, S, c, k), **not_average(m, S, k)))
    # all rows
    return out


# ------------------------------------------------------------------ unused labels
# EXPERIMENT labels: how many labels are used when there are fewer classes than labels?
def labels(a):
    # empty table of results
    out = {}
    # number of active labels in training and readout
    for k in (1, 3):
        # number of true classes
        for C in (3, 5, 10, 15):
            # fraction of flipped features, number of samples
            for noise, n in ((0.2, 600), (0.35, 600), (0.35, 1800)):
                # learning rate
                for eta in (0.1, 0.01):
                    # repeat with different seeds
                    for s in range(a.seeds):
                        # samples and classes
                        S, y = flat_classes(C, noise, n=n, seed=s)
                        # new model, attractor check, 60 rounds
                        m = new_model(NH=1000, eta=eta, seed=s); check(m, k); m.fit(S, [(k, 60)])
                        # active labels; agreement with the classes
                        g = m.assign(S, k); hc = homogeneity_completeness(state_id(g), y)
                        # one row per condition
                        out.setdefault(f"k={k} classes={C} noise={noise} samples={n} eta={eta}", []).append(dict(
                            # labels in use, label sets in use, agreement
                            labels_used=int((g.sum(0) > 0).sum()), sets_used=int(state_id(g).max() + 1), homogeneity=hc[0], completeness=hc[1], **scores(S - m.s_mean, state_id(g), y)))
    # all rows
    return out


# EXPERIMENT smalleta: effect of the learning rate on hierarchical data
def smalleta(a):
    """Hierarchical data (5 large x 5 middle x 40): does a smaller learning rate leave only the needed labels in use?"""
    # empty table of results
    out = {}
    # training with k = 1, then 2, then 3
    for name, sched in {"k=1 then 2 then 3": GROW}.items():
        # learning rate
        for eta in (0.1, 0.01, 0.003, 0.001):
            # repeat with different seeds
            for s in range(a.seeds):
                # 1,000 patterns
                S, cl = tree_patterns((5, 5, 40), seed=s)
                # new model, attractor check, training
                m = new_model(eta=eta, seed=s); check(m, 3); m.fit(S, sched)
                # readout k
                for k in (1, 2, 3):
                    # store all measures
                    out.setdefault(f"{name} | eta={eta} | read k={k}", []).append(levels(m, S, [cl[1], cl[0]], k))
    # all rows
    return out


# ------------------------------------------------------------------ words
# EXPERIMENT words: which level is decoded for nouns, and do category words come out?
def words(a):
    # word vectors and classes; the 15 category names
    z = np.load(HERE / "words_data.npz"); names = list(z["category_names"]); out = {}
    # class of every word as a number (0-11 middle, 12-14 large)
    mid = np.array([names.index(q) for q in z["middle"]]); large = np.array([names.index(q) for q in z["large"]])
    # number of words; helper that renumbers classes 0, 1, ...
    n = len(mid); to_int = lambda v: np.unique(v, return_inverse=True)[1].ravel()
    # word codes with the mean word vector removed before coding, and with the mean kept
    for coding, center in (("", True), ("mean kept | ", False)):
        # train without and with the 15 category words
        for with_names in (False, True):
            # the two standard trainings
            for name, sched in TRAIN.items():
                # repeat with different seeds
                for s in range(a.seeds):
                    # -1/+1 codes of the words W and of the category words Q
                    W, Q = word_codes(z["vec"], z["category_vec"], seed=s, center=center)
                    # training samples
                    S = np.vstack([W, Q]) if with_names else W
                    # new model, attractor check, training
                    m = new_model(seed=s); check(m, 5); m.fit(S, sched)
                    # category words with length 1; all words that can be the answer
                    q = unit(Q - m.s_mean); vocab = np.vstack([unit(W - m.s_mean), q])
                    # readout k
                    for k in (1, 2, 3, 5):
                        # decoded level (only when the category words were not trained)
                        row = levels(m, W, [to_int(mid), to_int(large)], k) if not with_names else {}
                        # decoded pattern of every word and its similarity to the category words
                        g = m.assign(W, k); d = unit(m.decode(g)); c = d @ q.T
                        # is the correct middle and large category name the closest one?
                        row.update(own_middle_name=float((c[:, :12].argmax(1) == mid).mean()), own_large_name=float((c[:, 12:].argmax(1) + 12 == large).mean()),
                                   # is any category word closer than every ordinary word?
                                   nearest_is_a_category_word=float(((d @ vocab.T).argmax(1) >= n).mean()))
                        # only possible when the category words were trained too
                        if with_names:                       # does the category word share the active labels of its members?
                            # labels of the category words; fraction of labels shared with each word
                            gq = m.assign(Q, k); same = (g @ gq.T) / k
                            # shared with the own middle category, and with the other ones
                            row.update(shared_with_middle_name=[float(np.mean([same[i, mid[i]] for i in range(n)])), float(np.mean([same[i, [j for j in range(12) if j != mid[i]]].mean() for i in range(n)]))],
                                       # shared with the own large category, and with the other ones
                                       shared_with_large_name=[float(np.mean([same[i, large[i]] for i in range(n)])), float(np.mean([same[i, [j for j in range(12, 15) if j != large[i]]].mean() for i in range(n)]))])
                        # store the row
                        out.setdefault(f"{coding}category words {'also trained' if with_names else 'not trained'} | {name} | read k={k}", []).append(row)
    # all rows
    return out


# EXPERIMENT wordbase: the limits set by the word vectors themselves
def wordbase(a):
    """No network: how close do the category words lie to their members and to the true class means?"""
    # word vectors and classes
    z = np.load(HERE / "words_data.npz"); names = list(z["category_names"]); out = {"input words": []}
    # class numbers; number of words
    mid = np.array([names.index(q) for q in z["middle"]]); large = np.array([names.index(q) for q in z["large"]]); n = len(mid)
    # repeat with different random projections
    for s in range(a.seeds):
        # codes relative to the mean, length 1; similarity of words and category words
        W, Q = word_codes(z["vec"], z["category_vec"], seed=s); w, q = unit(W - W.mean(0)), unit(Q - W.mean(0)); c = w @ q.T
        # similarity of every word to all words, leaving out the word itself
        both = np.vstack([w, q]); near = w @ both.T; near[np.arange(n), np.arange(n)] = -1
        # is the own category name the closest one?
        out["input words"].append(dict(own_middle_name=float((c[:, :12].argmax(1) == mid).mean()), own_large_name=float((c[:, 12:].argmax(1) + 12 == large).mean()),
                                       # is the closest word a category name?
                                       nearest_is_a_category_word=float((near.argmax(1) >= n).mean())))
        # print the detailed list once
        if s == 0:
            # go through the 15 categories
            for j, name in enumerate(names):
                # true mean of the category; similarity of all words to it
                m = unit((W[(mid if j < 12 else large) == j] - W.mean(0)).mean(0)[None])[0]; sim = both @ m
                # rank of the category name among all words
                print(f"  mean of all {name} words: rank of the word '{name}' = {int((sim > sim[n + j]).sum()) + 1} of {n + 15}; closest words: "
                      # the three closest words
                      + ", ".join((list(z["words"]) + [x.upper() for x in names])[i] for i in np.argsort(-sim)[:3]))
    # the table
    return out


# ------------------------------------------------------------------ candidate rules
# EXPERIMENT candidates: compare the rules for removing the shared part
def candidates(a):
    """Same data, same scaffold, same number of rounds; only `rule` differs. NH = 1000, k = 1, 2, 3 for 20 rounds each
    on hierarchical data and words. drive_ratio: rms of Wps s_mean divided by rms of Wps (s - s_mean)."""
    # 5,000 test images are enough here
    train, test, y = load_mnist(a.mnist); test, y = test[:5000], y[:5000]
    # word vectors; helper that renumbers classes
    z = np.load(HERE / "words_data.npz"); to_int = lambda v: np.unique(v, return_inverse=True)[1].ravel()
    # classes of the words; short training; empty table of results
    word_cl = [to_int(z["middle"]), to_int(z["large"])]; short = [(1, 20), (2, 20), (3, 20)]; out = {}
    # FUNCTION ratio: size of the shared part of the drive relative to the part that differs between samples
    def ratio(m, S):
        # o = drive by the mean input alone, one value per hidden unit
        o = m.Wps @ m.s_mean; return float(np.sqrt((o ** 2).mean() / (((S - m.s_mean) @ m.Wps.T) ** 2).mean()))
    # normal and small learning rate
    for eta in (0.1, 0.01):
        # repeat with different seeds
        for s in range(a.seeds):
            # 1,000 random training images
            mnist = train[np.random.default_rng(1000 + s).permutation(60000)[:1000]]
            # two hierarchical data sets and ten unrelated classes
            t5, t10, f10 = tree_patterns((5, 5, 40), seed=s), tree_patterns((10, 10, 10), seed=s), flat_classes(10, 0.2, seed=s)
            # name -> (samples, k or classes, rounds or k)
            data = {"MNIST k=1": (mnist, 1, 30), "MNIST k=3": (mnist, 3, 30), "tree 5x5x40": (t5[0], t5[1][1::-1], 0), "tree 10x10x10": (t10[0], t10[1][1::-1], 0),
                    # unrelated classes, trained and read with k = 1 or 3
                    "10 unrelated classes k=1": (f10[0], f10[1], 1), "10 unrelated classes k=3": (f10[0], f10[1], 3),
                    # words with the mean removed in the coding, and with the mean kept
                    "words": (word_codes(z["vec"], seed=s), word_cl, 0), "words, mean kept": (word_codes(z["vec"], seed=s, center=False), word_cl, 0)}
            # every kind of data
            for name, (S, info, n) in data.items():
                # three candidates and the control
                for rule in ("input-mean", "learn-mean", "balance", "none"):
                    # same seed = same scaffold and start weights for every rule; attractor check
                    m = MeshCluster(NL=30 if "MNIST" in name else 20, NH=1000, eta=eta, seed=s, rule=rule); check(m, 3)
                    # images: train on 1,000, test on 5,000 others
                    if "MNIST" in name:
                        # 30 rounds with k = 1 or 3
                        g = m.fit(S, [(info, 30)]).assign(test, info)
                        # labels in use, share of images on the most used label, scores, ratio
                        row = dict(labels_used=int((g.sum(0) > 0).sum()), busiest=float(g.mean(0).max()), **scores(test - m.s_mean, state_id(g), y), drive_ratio=ratio(m, test))
                    # unrelated classes
                    elif "unrelated" in name:
                        # 40 rounds; agreement with the classes
                        g = m.fit(S, [(n, 40)]).assign(S, n); hc = homogeneity_completeness(state_id(g), info)
                        # attractors in use and agreement
                        row = dict(attractors=int(state_id(g).max() + 1), homogeneity=hc[0], completeness=hc[1], **scores(S - m.s_mean, state_id(g), info), drive_ratio=ratio(m, S))
                    # hierarchical data and words
                    else:
                        # k = 1, 2, 3 for 20 rounds each; read at k = 3 and k = 1
                        m.fit(S, short); r3, r1 = levels(m, S, info, 3), levels(m, S, info, 1)
                        # attractors, middle level at k = 3, large level at k = 1 (cosine and AMI), ratio
                        row = dict(attractors_k3=r3["attractors"], cos_middle_k3=r3["cos"][1], cos_large_k1=r1["cos"][2], ami_middle_k3=r3["ami"][0], ami_large_k1=r1["ami"][1], drive_ratio=ratio(m, S))
                    # squared length of the mean input (at most 784)
                    row["shared_part"] = float((m.s_mean ** 2).sum())
                    # store the row
                    out.setdefault(f"eta={eta} | {name} | {rule}", []).append(row)
    # all rows
    return out


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser()
    # which experiment
    p.add_argument("what", choices=["rules", "soft", "tree", "load", "labels", "smalleta", "words", "wordbase", "candidates", "krange", "all"])
    # number of seeds
    p.add_argument("--seeds", type=int, default=5)
    # folder of the MNIST files
    p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw"))
    # which candidate rule
    p.add_argument("--rule", default="learn-mean", choices=["input-mean", "learn-mean", "balance"])
    # read the options; make the output folder
    a = p.parse_args(); (HERE / "results").mkdir(exist_ok=True); RULE = a.rule
    # one experiment, or all of them in turn
    for w in (["rules", "soft", "tree", "load", "labels", "smalleta", "words", "wordbase", "candidates", "krange"] if a.what == "all" else [a.what]):
        # call the function with this name and store every single row
        out = globals()[w](a); json.dump(out, open(HERE / "results" / (f"{w}.json" if w in ("candidates", "wordbase") else f"{w}_{a.rule}.json"), "w"))
        # heading
        print(f"\n===== {w}: mean over {a.seeds} seeds")
        # print the averages over the seeds
        for key, rows in out.items(): print(key, " ".join(f"{q}={v}" for q, v in mean(rows).items()), flush=True)
