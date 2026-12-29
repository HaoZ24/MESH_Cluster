"""Does a label that is shared by different classes stand for a shared feature? Our model, the original MESH and k-means.

Five ways to give every image 3 of 30 labels:
  ours              clustering model, candidate Input-mean, trained with k = 3
  not trained       the same network before learning (control)
  MESH paper        every image gets its own set of 3 labels in advance; pseudoinverse in both directions
  k-means, 3 nearest    ordinary k-means; an image gets its 3 nearest centers
  k-means of sets   k-means trained with 3 labels per image: an image is described by the average of its 3 centers

Data, all as -1/+1 images: mnist, fashion (Fashion-MNIST), omniglot (hand-drawn characters, class = alphabet),
dsprites (one square, ellipse or heart with varying size, angle and place, class = shape).

    git clone --depth 1 https://github.com/zalandoresearch/fashion-mnist        # into the folder given by --data
    git clone --depth 1 https://github.com/brendenlake/omniglot
    git clone --depth 1 https://github.com/deepmind/dsprites-dataset
    python shared_features.py run    --mnist path/to/MNIST/raw --data path/to/clones
    python shared_features.py figure --mnist path/to/MNIST/raw --data path/to/clones    # figures 19 to 22
"""
# command line, files
import argparse, gzip, io, json, zipfile
# file paths
from pathlib import Path
# arrays
import numpy as np
# comparison
from sklearn.cluster import KMeans
# folder of the experiments, attractor check, the model
from verify import HERE, check, load_mnist
from mesh_core import MeshCluster, rank_corr, state_id, unit
# scores for overlapping labels, states given in advance
from soft_scores import soft_ari
from capacity import given_states

# names of the data sets and of the methods, in the order of the figures
DATA = ("mnist", "fashion", "omniglot", "dsprites")
METHODS = ("ours", "not trained", "MESH paper", "k-means, 3 nearest", "k-means of sets")


# FUNCTION load: images as -1/+1 rows, class numbers, side length, class names
def load(name, mnist, data):
    # digits: training images, threshold 127 as in all other experiments
    if name == "mnist": return load_mnist(mnist)[0], np.fromfile(f"{mnist}/train-labels-idx1-ubyte", np.uint8)[8:].astype(int), 28, [str(i) for i in range(10)]
    # clothes: a lower threshold keeps most of the dark pieces
    if name == "fashion":
        # unpack the two files
        f = Path(data) / "fashion-mnist/data/fashion"; read = lambda n, skip: np.frombuffer(gzip.open(f / n).read(), np.uint8)[skip:]
        # gray value above 63 -> +1
        return np.where(read("train-images-idx3-ubyte.gz", 16).reshape(-1, 784) > 63, 1, -1).astype(np.float32), read("train-labels-idx1-ubyte.gz", 8).astype(int), 28, ["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]
    # characters: 964 characters of 30 alphabets, 20 drawings each
    if name == "omniglot":
        # only this script needs to read png files
        from PIL import Image
        # drawings in the archive; the folder below the top one is the alphabet
        z = zipfile.ZipFile(Path(data) / "omniglot/python/images_background.zip"); names = sorted(n for n in z.namelist() if n.endswith(".png")); alpha = [n.split("/")[1] for n in names]; kinds = sorted(set(alpha))
        # shrink 105 x 105 to 28 x 28; a pixel is ink if at least 15% of its area is
        S = np.stack([np.where(np.asarray(Image.fromarray(np.where(np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L")) < 128, 255, 0).astype(np.uint8)).resize((28, 28), Image.BOX)) >= .15 * 255, 1, -1).ravel() for n in names]).astype(np.float32)
        # images and alphabets
        return S, np.array([kinds.index(a) for a in alpha]), 28, kinds
    # simple shapes: a fixed random part of the 737,280 images, every second pixel
    z = np.load(Path(data) / "dsprites-dataset/dsprites_ndarray_co1sh3sc6or40x32y32_64x64.npz"); i = np.sort(np.random.default_rng(0).permutation(737280)[:30000])
    # class = shape
    return np.where(z["imgs"][i][:, ::2, ::2].reshape(len(i), -1) > 0, 1, -1).astype(np.float32), z["latents_classes"][i][:, 1].astype(int), 32, ["square", "ellipse", "heart"]


# FUNCTION nearest_sets: k-means of sets; every image gets the 3 centers whose average is closest to it
def nearest_sets(X, C, k=3):
    # start without centers; sum of the chosen ones
    g = np.zeros((len(X), len(C)), np.float32); total = np.zeros_like(X); size = (C ** 2).sum(1); dot = C @ C.T
    # add the best center three times; after t centers the average is their sum / t
    for t in range(1, k + 1):
        # squared distance of x to (total + c) / t for every center c, without the part that is the same for all c
        d = (size + 2 * g @ dot) / t ** 2 - 2 * X @ C.T / t; d[g > 0] = np.inf; j = d.argmin(1)
        # switch the best one on
        g[np.arange(len(X)), j] = 1; total += C[j]
    # labels
    return g


# FUNCTION kmeans_sets: train the centers for sets of 3
def kmeans_sets(X, C, k=3, rounds=60):
    # labels for the start centers
    g = nearest_sets(X, C, k)
    # as in k-means: best centers for the present labels, then new labels
    for _ in range(rounds):
        # least squares: average of 3 centers = image; a small term keeps unused centers finite
        C = np.linalg.solve(g.T @ g / k ** 2 + 1e-3 * np.eye(len(C)), g.T @ X / k); new = nearest_sets(X, C, k)
        # an image changes its labels only if this lowers its error
        better = ((X - new @ C / k) ** 2).sum(1) < ((X - g @ C / k) ** 2).sum(1) - 1e-6
        # finished
        if not better.any(): break
        g[better] = new[better]
    # centers
    return C


# FUNCTION methods: train everything on S; returns for every method: images -> labels, labels -> pattern relative to the mean image, labels of S
def methods(S, seed, NL=30, NH=2000, k=3, rounds=60):
    # images relative to their mean
    mean = S.mean(0).astype(np.float64); X = S - mean; out = {}
    # the clustering model before and after learning
    for name in ("not trained", "ours"):
        # network, attractor check
        m = MeshCluster(Ns=S.shape[1], NH=NH, NL=NL, seed=seed, rule="input-mean"); check(m, k); m.s_mean = mean
        # learning
        if name == "ours": m.fit(S, [(k, rounds)])
        # functions; m=m keeps the network of this turn of the loop
        out[name] = (lambda Z, m=m: m.assign(Z, k), lambda g, m=m: m.decode(g), m.assign(S, k), lambda g, m=m: m.g_to_h(g))
    # the paper: one set of labels per image, chosen at random; images as they are
    m = MeshCluster(Ns=S.shape[1], NH=NH, NL=NL, seed=seed, rule="none"); g = given_states(NL, k, len(S), np.random.default_rng(1000 + seed)); H = m.g_to_h(g).astype(np.float64); m.s_mean = mean
    # pseudoinverse in both directions; tiny singular values are left out because images can be linearly dependent
    m.Wps = H.T @ np.linalg.pinv(S.astype(np.float64).T, rcond=1e-6); W = X.T @ np.linalg.pinv(H.T, rcond=1e-6)
    # decoded patterns are shown relative to the mean image: the pseudoinverse of S is that of S - mean plus a part along the mean image, which is left out
    out["MESH paper"] = (lambda Z, m=m: m.assign(Z, k), lambda g, m=m: m.g_to_h(g) @ W.T, g, lambda g, m=m: m.g_to_h(g))
    # ordinary k-means; 3 nearest centers, pattern of a set = average of its centers
    C = KMeans(NL, n_init=5, random_state=seed).fit(X).cluster_centers_; near = lambda Z, C=C: np.eye(NL, dtype=np.float32)[np.argsort(((Z - mean) ** 2).sum(1)[:, None] - 2 * (Z - mean) @ C.T + (C ** 2).sum(1), 1)[:, :k]].sum(1)
    out["k-means, 3 nearest"] = (near, lambda g, C=C: g @ C / g.sum(1, keepdims=True), near(S), None)
    # k-means of sets, started from these centers
    D = kmeans_sets(X, C.copy(), k, rounds); sets = lambda Z, D=D: nearest_sets(Z - mean, D, k); out["k-means of sets"] = (sets, lambda g, D=D: g @ D / g.sum(1, keepdims=True), sets(S), None)
    # all methods
    return out, mean


# FUNCTION changes: what does a label add to the images of a class? mean image with the label minus mean image without it
def changes(g, S, y, least=20):
    # one entry per label and class with enough images on both sides
    D = {}
    for c in np.unique(y):
        # images of this class and their labels
        s = S[y == c]; a = g[y == c]; n = a.sum(0); total = s.sum(0)
        # sum of the images with each label
        w = a.T @ s
        # difference of the two means, length 1
        for j in np.where((n >= least) & (len(s) - n >= least))[0]: v = w[j] / n[j] - (total - w[j]) / (len(s) - n[j]); D[int(j), int(c)] = v / max(np.linalg.norm(v), 1e-12)
    # all differences
    return D


# FUNCTION consistency: is the change the same in different classes? for every label, and for different labels as control
def consistency(D):
    # keys as arrays, all cosines
    K = np.array(list(D)); V = np.stack(list(D.values())); C = V @ V.T; same = (K[:, None, 0] == K[None, :, 0]); other = K[:, None, 1] != K[None, :, 1]
    # per label: mean cosine between its changes in two different classes
    per = {int(j): float(C[(same & other) & (K[:, None, 0] == j)].mean()) for j in np.unique(K[:, 0]) if (K[:, 0] == j).sum() >= 2}
    # mean over labels; control with two different labels in two different classes
    return per, float(np.mean(list(per.values()))), float(C[~same & other].mean())


# FUNCTION number: effective number of classes among some images (exponential of the entropy)
def number(y):
    # shares of the classes
    p = np.bincount(y) / len(y); p = p[p > 0]; return float(np.exp(-(p * np.log(p)).sum()))


# FUNCTION split: 1,000 images for training and 10,000 other ones for testing
def split(S, y, seed):
    # random order
    i = np.random.default_rng(500 + seed).permutation(len(S)); return S[i[:1000]], y[i[:1000]], S[i[1000:11000]], y[i[1000:11000]]


# FUNCTION run: all numbers for one data set and one seed
def run(S, y, seed):
    # training and test images, all methods
    A, ya, B, yb = split(S, y, seed); M, mean = methods(A, seed); rows = []; Z = B - mean; rng = np.random.default_rng(0); i, j = rng.integers(0, len(B), (2, 200000)); i, j = i[i != j], j[i != j]; U = unit(Z); sim = (U[i] * U[j]).sum(1)
    # one row per method
    for name, (assign, decode, ga, _) in M.items():
        # labels of the test images, changes, patterns of the single labels
        g = assign(B); D = changes(g, B, yb); per, same, control = consistency(D); P = unit(decode(np.eye(30, dtype=np.float32))); used = np.where(g.sum(0) > 0)[0]; d = decode(ga); X = A - mean
        # numbers
        rows.append(dict(method=name, seed=seed, same_label=same, other_label=control, pattern_vs_change=float(np.mean([P[a] @ v for (a, _), v in D.items()])), classes_per_label=float(np.mean([number(yb[g[:, a] > 0]) for a in used])), labels=len(used), sets=int(state_id(ga).max() + 1),
                         # labels against classes, labels against similarity of the images, part of the training and of the new images that is explained, similarity of the decoded to the training image
                         ari=soft_ari(g[:3000].astype(float), yb[:3000]), rank=rank_corr((g[i] * g[j]).sum(1), sim), explained=float(1 - ((X - d) ** 2).sum() / (X ** 2).sum()), explained_new=float(1 - ((Z - decode(g)) ** 2).sum() / (Z ** 2).sum()), itself=float((unit(d) * unit(X)).sum(1).mean())))
    # all methods
    return rows


# colors of the frames
PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17a2b8", "#e377c2", "#8c564b")


# FUNCTION picture: one pattern; red = more ink than the mean image, blue = less; optional frame and title
def picture(ax, v, side, title="", frame=None):
    # own scale for every picture
    s = max(np.abs(v).max(), 1e-9); ax.imshow(np.reshape(v, (side, side)), cmap="RdBu_r", vmin=-s, vmax=s); ax.set(xticks=[], yticks=[]); ax.set_title(title, fontsize=8, loc="center", pad=2)
    # frame only for marked labels
    [e.set(visible=frame is not None, color=frame, linewidth=3.2) for e in ax.spines.values()]


# FUNCTION figure_similarity: figure 19, sample x sample matrices of all data sets
def figure_similarity(sets):
    # one row per data set
    import make_figures as F
    fig, ax = F.plt.subplots(4, 7, figsize=(21, 12.6), layout="constrained")
    for row, (d, (S, y, _, M, mean)) in zip(ax, sets.items()):
        # 300 training images in the order of their classes
        i = np.arange(300); i = i[np.argsort(y[i], kind="stable")]; X = S[i] - mean; U = unit(X); edge = np.cumsum(np.bincount(y[i]))[:-1]; edge = edge if len(edge) < 12 else []
        # labels: shared labels / 3; hidden states: cosine similarity
        lab = lambda m: M[m][2][i] @ M[m][2][i].T / 3
        def hid(m): h = M[m][3](M[m][2][i]).astype(float); return h @ h.T / h.shape[1]
        # seven matrices, x and y the same images
        for c, (name, A) in zip(row, (("Images", U @ U.T), ("MESH paper: labels", lab("MESH paper")), ("MESH paper: hidden", hid("MESH paper")), ("Ours: labels", lab("ours")), ("Ours: hidden", hid("ours")), ("k-means, 3 nearest: labels", lab("k-means, 3 nearest")), ("k-means of sets: labels", lab("k-means of sets")))):
            # agreement with the image similarity, over all pairs
            u = np.triu_indices(300, 1); r = "" if name == "Images" else f"  ({rank_corr(np.round(A[u], 5), (U @ U.T)[u]):.2f})"; h = F.mat(c, A, name + r, groups=edge)
        # name of the data set
        row[0].set_ylabel({"mnist": "MNIST", "fashion": "Fashion-MNIST", "omniglot": "Omniglot", "dsprites": "dSprites"}[d], fontsize=13)
    # color bar and file
    F.bar(fig, h, ax[:, -1], "similarity")
    F.save(fig, "fig19_similarity", "Figure 19. Similarity between images, hidden states and labels. Sample × sample: x and y are the same 300 training images, sorted by class (lines: class borders; not drawn for the 30 alphabets of Omniglot; dSprites: square, ellipse, heart). Color: cosine similarity of the images relative to the mean image (first column) or of the hidden states; for labels the number of shared labels divided by 3. MESH paper: every image has its own label set given in advance. Ours: clustering model, candidate Input-mean, k = 3. k-means, 3 nearest: ordinary k-means, 3 nearest centers. k-means of sets: k-means trained with 3 centers per image. Number in the title: Spearman rank correlation with the image similarity over all pairs. 1,000 training images, 30 labels, N_H = 2,000, one seed.")
    return F


# FUNCTION figure_labels: figure 20, what does every label stand for? four methods side by side
def figure_labels(d, sets):
    # one block per method
    import make_figures as F
    S, y, side, M, mean = sets[d]; X = S - mean; names = NAMES[d]; fig = F.plt.figure(figsize=(21, 13.2), layout="constrained"); blocks = fig.subfigures(1, 4, wspace=.03)
    for letter, b, m in zip("abcd", blocks, ("MESH paper", "ours", "k-means, 3 nearest", "k-means of sets")):
        # patterns of the 30 single labels; labels of the training images
        _, decode, g, _ = M[m]; P = decode(np.eye(30, dtype=np.float32)); top, low = b.subfigures(2, 1, height_ratios=[1, 1.5]); top.suptitle(f"{letter}  {m.replace("ours", "Ours")}: single labels", x=.02, ha="left", fontsize=11)
        for a, j in zip(top.subplots(5, 6).flat, np.argsort(-g.sum(0), kind="stable")): picture(a, P[j], side)
        # label whose effect agrees best between the classes (measured on the training images, at least 5 images on each side)
        per, _, _ = consistency(changes(g, S, y, 5)); j = max(per, key=per.get); a = low.subplots(6, 5); low.suptitle(f"Sets that share label {j}", x=.02, ha="left", fontsize=11)
        # for the classes that use this label most often: the most frequent set with this label
        c = np.argsort(-np.bincount(y[g[:, j] > 0], minlength=len(names)), kind="stable")[:6] if len(names) >= 6 else np.tile(np.arange(len(names)), 2)
        for n, (row, q) in enumerate(zip(a, c)):
            # images of the class with this label; their most frequent set (a further one if the class is shown twice)
            i = np.where((y == q) & (g[:, j] > 0))[0]; ids = state_id(g[i]); order = np.argsort(-np.bincount(ids), kind="stable"); k = n // len(names)
            # nothing to show
            if len(order) <= k: [z.axis("off") for z in row]; continue
            # the shared label first, the two others, together, one image that uses the set
            i = i[ids == order[k]]; others = [l for l in np.where(g[i[0]] > 0)[0] if l != j]
            for z, v, t, f in zip(row, (P[j], P[others[0]], P[others[1]], decode(g[i[:1]])[0], X[i[0]]), (f"label {j}", f"label {others[0]}", f"label {others[1]}", "together", names[q][:14]), (PALETTE[0], None, None, None, None)): picture(z, v, side, t, f)
    # file
    F.save(fig, f"fig20_labels_{d}", f"Figure 20 ({d}). What does a label stand for? Every picture is a pattern relative to the mean image: red = more ink, blue = less ink, each scaled to its own maximum. Upper part: patterns of the 30 labels, each decoded alone, most used label first; for k-means the centers. Lower part: sets of 3 labels that share one label (blue frame), for the classes that use this label most often. Columns: the shared label, the two other labels, pattern of all three together, one training image with this set and its class. The shared label is chosen by the same rule for every method: the label whose effect on the images is most similar in different classes. 1,000 training images, 30 labels, k = 3, one seed.")
    return F


# FUNCTION figure_sets: figure 21, several sets of every class for one method
def figure_sets(d, m, sets, number, count=4):
    # labels of the training images and their patterns
    import make_figures as F
    S, y, side, M, mean = sets[d]; X = S - mean; names = NAMES[d]; _, decode, g, _ = M[m]; P = decode(np.eye(30, dtype=np.float32)); ids = state_id(g); size = np.bincount(ids); major = np.array([np.bincount(y[ids == s]).argmax() for s in range(len(size))]); mix = np.random.default_rng(0).permutation(len(size))
    # rows = classes, blocks = sets
    fig = F.plt.figure(figsize=(21, 1.27 * len(names) + .6), layout="constrained"); blocks = fig.subfigures(1, count, wspace=.04); grid = [b.subplots(len(names), 5, squeeze=False) for b in blocks]
    [b.suptitle(f"{letter}  Set {n + 1} of the class", x=.02, ha="left", fontsize=11) for n, (letter, b) in enumerate(zip("abcdefgh", blocks))]
    for c in range(len(names)):
        # most frequent sets in which this class is the most common one, equally frequent ones in random order; how often is a label used in them?
        best = [s for s in mix[np.argsort(-size[mix], kind="stable")] if major[s] == c][:count]; use = np.zeros(30, int)
        for s in best: use += (g[np.where(ids == s)[0][0]] > 0)
        # one color for every label that occurs in at least two sets of this row
        color = {j: PALETTE[n % 8] for n, j in enumerate(np.argsort(-use, kind="stable")[: (use > 1).sum()])}
        for n in range(count):
            # empty if the class has fewer sets
            row = grid[n][c]
            if n >= len(best): [z.axis("off") for z in row]; continue
            # three labels, together, mean of the images with this set
            i = np.where(ids == best[n])[0]; lab = np.where(g[i[0]] > 0)[0]
            for z, j in zip(row, lab): picture(z, P[j], side, f"label {j}", color.get(j))
            picture(row[3], decode(g[i[:1]])[0], side, "together"); picture(row[4], X[i].mean(0), side, f"{len(i)} image" + "s" * (len(i) > 1) + f", {round(100 * (y[i] == c).mean())}%")
            # class name at the left
            if n == 0: row[0].set_ylabel(names[c], fontsize=11, rotation=0, ha="right", va="center")
    # file
    short = m.split(",")[0].replace(" ", "_").replace("-", ""); F.save(fig, f"fig21_sets_{d}_{short}", f"Figure 21{number}. Several label sets of the same class: {d}, {m}. Row = class; for every class the {count} most frequent sets in which this class is the most common one, equally frequent ones in random order. Pictures of a set: patterns of its three labels, each decoded alone; pattern of all three together; mean of the training images with this set, with their number and the percentage that belongs to the class. Frames: labels that occur in at least two sets of the same row, one color per label; colors are chosen anew in every row, the label numbers are the same everywhere. No frame: label occurs in one of these sets only. Red = more ink than the mean image, blue = less, each picture scaled to its own maximum. 1,000 training images, 30 labels, k = 3, one seed.")
    return F


# FUNCTION figure_numbers: figure 22, all data sets and methods
def figure_numbers(R):
    # measures
    import make_figures as F
    Q = (("same_label", "a  Same label, different classes", "agreement of the change (cosine)"), ("rank", "b  Labels reflect similarity", "rank correlation"), ("ari", "c  Labels reflect the classes", "ARI for overlapping labels"), ("explained", "d  Training images explained", "1 - relative squared error"), ("explained_new", "e  New images explained", "1 - relative squared error")); fig, ax = F.plt.subplots(1, 5, figsize=(21, 4.6), layout="constrained")
    LOOK = {"ours": ("#1f5fa8", "o"), "not trained": ("#9a9a9a", "v"), "MESH paper": ("#222222", "s"), "k-means, 3 nearest": ("#c9a227", "^"), "k-means of sets": ("#d1661a", "D")}
    for a, (q, t, l) in zip(ax, Q):
        # one group per data set, one symbol per method, bars from the lowest to the highest seed
        for n, (m, (c, k)) in enumerate(LOOK.items()):
            v = [[r[q] for r in R[d] if r["method"] == m] for d in DATA]; mean = np.array([np.mean(u) for u in v]); a.errorbar(np.arange(4) + .13 * (n - 2), mean, [mean - [min(u) for u in v], [max(u) for u in v] - mean], color=c, marker=k, ls="none", ms=7, label=m)
        # texts; very negative values (paper's method on new images) are cut off
        a.set(title=t, ylabel=l, xticks=range(4), xticklabels=["MNIST", "Fashion", "Omniglot", "dSprites"], ylim=(-.6 if q == "explained_new" else -.05, 1.35 if q == "rank" else 1.05)); a.axhline(0, color="k", lw=.6)
    # legend and file
    ax[1].legend(fontsize=9, loc="upper left"); F.save(fig, "fig22_shared_features", "Figure 22. Is the shared feature specific to our model? x: data set; one symbol per method (see legend and Figure 19; not trained: our network before learning). (a) For every label and class: mean of the 10,000 new images with the label minus mean of those without it. y: cosine similarity of this change between two different classes, same label, averaged over labels; two different labels give -0.03 to 0. (b) y: rank correlation between the number of shared labels and the image similarity over 200,000 pairs of new images. (c) y: ARI for overlapping labels with the true classes (0 = chance). (d) y: part of the squared size of the training images, relative to the mean image, that the decoded pattern of their labels explains. (e) The same for new images; values below -0.6 are cut off. 1,000 training images, 30 labels, k = 3; mean of 3 seeds, bars: lowest and highest seed.")
    return F


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("run", "figure")); p.add_argument("--seeds", type=int, default=3); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); p.add_argument("--data", default=str(HERE / "data")); a = p.parse_args()
    # result file
    f = HERE / "results/shared_features.json"
    # all numbers
    if a.what == "run":
        # data sets, seeds
        R = {}
        for d in DATA:
            # images; one list of rows per data set
            S, y, _, _ = load(d, a.mnist, a.data); R[d] = []
            for s in range(a.seeds): R[d] += run(S, y, s); f.write_text(json.dumps(R))
            # mean over the seeds
            for m in METHODS: print(d.ljust(9), m.ljust(19), {q: round(float(np.mean([r[q] for r in R[d] if r["method"] == m])), 2) for q in R[d][0] if q not in ("method", "seed")}, flush=True)
    # figures, from the saved numbers and one new training per data set (seed 0)
    if a.what == "figure":
        # class names, training images and trained methods
        NAMES, sets = {}, {}
        for d in DATA: S, y, side, NAMES[d] = load(d, a.mnist, a.data); A, ya, _, _ = split(S, y, 0); M, mean = methods(A, 0); sets[d] = (A, ya, side, M, mean)
        # all figures
        F = figure_numbers(json.loads(f.read_text())); figure_similarity(sets); [figure_labels(d, sets) for d in DATA]
        # several sets per class: ours, the paper, k-means
        for n, (d, m) in enumerate((d, m) for d in ("mnist", "fashion") for m in ("ours", "MESH paper", "k-means of sets")): figure_sets(d, m, sets, "abcdef"[n])
        # keep the captions with the others
        g = HERE / "figures/captions.json"; g.write_text(json.dumps({**json.loads(g.read_text()), **F.CAP}, indent=1, ensure_ascii=False))
