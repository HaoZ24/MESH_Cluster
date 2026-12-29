"""What does one label stand for? Label patterns and class prototypes for k = 1 and k > 1 (candidate Input-mean).

For every trained network three kinds of pattern are compared with averages of the samples:
  one label, k = 1             the pattern decoded from one active label
  one label of a k = 3 network the pattern decoded from one of its labels alone
  a set of 3 labels            the pattern decoded from the whole set

    python prototypes.py --mnist path/to/MNIST/raw
"""
# command line, files
import argparse, json
# arrays
import numpy as np
# comparison with k-means
from sklearn.cluster import KMeans
# pairs every label with the most similar k-means center
from scipy.optimize import linear_sum_assignment
# the experiments' folder, images, the model
from verify import HERE, check, load_mnist
from mesh_core import MeshCluster, unit, state_id


# FUNCTION digits: entropy of the digits among some samples, as an effective number of digits (1 = one digit, 10 = all equally)
def digits(y):
    # share of every digit
    p = np.bincount(y, minlength=10) / len(y); p = p[p > 0]; return float(np.exp(-(p * np.log(p)).sum()))


# FUNCTION measure: patterns of one network against averages of the training samples
def measure(m, S, y, k, centers):
    # active labels, samples relative to their mean, mean pattern of the samples that use each label
    g = m.assign(S, k); x = S - m.s_mean; used = np.where(g.sum(0) > 0)[0]; mu = np.stack([x[g[:, j] > 0].mean(0) for j in used])
    # pattern decoded from each label alone; similarity to the k-means centers, best one-to-one pairing
    one = m.decode(np.eye(m.NL, dtype=np.float32)[used]); C = unit(one) @ unit(centers).T; r, c = linear_sum_assignment(-C)
    # different sets in use; mean pattern of the samples of each set, pattern decoded from it, sum of its single patterns
    ids = state_id(g); first = np.unique(ids, return_index=True)[1]; size = np.bincount(ids); mean_set = np.stack([x[ids == i].mean(0) for i in range(len(first))]); d = m.decode(g[first]); add = np.stack([m.decode(np.eye(m.NL, dtype=np.float32)[np.where(q > 0)[0]]).mean(0) for q in g[first]])
    # similarity row by row
    cos = lambda a, b: float((unit(a) * unit(b)).sum(1).mean())
    # all numbers
    return dict(labels=len(used), sets=len(first), samples_per_label=float(g.sum(0)[used].mean()), samples_per_set=float(size.mean()), label_vs_kmeans=float(C[r, c].mean()), label_vs_mean_of_its_samples=cos(one, mu),
                digits_per_label=float(np.mean([digits(y[g[:, j] > 0]) for j in used])), digits_per_set=float(np.mean([digits(y[ids == i]) for i in np.where(size >= 3)[0]])) if (size >= 3).any() else None,
                set_vs_mean_of_its_samples=cos(d, mean_set), average_of_single_vs_mean=cos(add, mean_set), set_vs_average_of_single=cos(d, add),
                # how much of a sample is explained: 1 - squared error / squared size
                explained_set=float(1 - ((x - d[ids]) ** 2).sum() / (x ** 2).sum()), explained_mean=float(1 - ((x - mean_set[ids]) ** 2).sum() / (x ** 2).sum()))


# FUNCTION figure: figure 13
def figure(nets, S, y, centers):
    # helpers of the other figures; 28 x 28 picture of a pattern
    import make_figures as F
    # layout: label patterns on top, examples of sets below
    fig = F.plt.figure(figsize=(14, 17.5), layout="constrained"); top, low = fig.subfigures(2, 1, height_ratios=[1, 2.3])
    # FUNCTION show: one pattern; red = more ink than the mean image, blue = less
    def show(ax, v, title=""): s = np.abs(v).max(); ax.imshow(v.reshape(28, 28), cmap="RdBu_r", vmin=-s, vmax=s); ax.axis("off"); ax.set_title(title, fontsize=9, loc="center")
    # three groups of 30 patterns
    parts = top.subfigures(1, 3); m1, m3 = nets[1], nets[3]
    # k-means centers, labels at k = 1 and at k = 3, most used first
    for p, (name, P) in zip(parts, (("a  k-means centers", centers), ("b  One label, trained with k = 1", m1.decode(np.eye(30, dtype=np.float32)[np.argsort(-m1.assign(S, 1).sum(0))])), ("c  One label alone, trained with k = 3", m3.decode(np.eye(30, dtype=np.float32)[np.argsort(-m3.assign(S, 3).sum(0))])))):
        # title and 5 x 6 pictures
        p.suptitle(name, x=.02, ha="left", fontsize=10.5); a = p.subplots(5, 6)
        # one picture per pattern
        for q, v in zip(a.flat, P): show(q, v)
    # examples: for every digit the most frequent set of the k = 3 network in which this digit is the most common one
    g = m3.assign(S, 3); ids = state_id(g); size = np.bincount(ids); x = S - m3.s_mean; rows = {}
    # largest sets first
    for i in np.argsort(-size, kind="stable"):
        # most common digit of the set; keep only the first set of every digit
        s = np.where(ids == i)[0]; rows.setdefault(int(np.bincount(y[s]).argmax()), (s, np.where(g[s[0]] > 0)[0]))
    # rows in digit order; how often is each label used in the shown sets? one color for every label used at least twice
    rows = [rows[q] for q in sorted(rows)]; use = np.bincount(np.concatenate([l for _, l in rows]), minlength=30); PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17a2b8", "#bcbd22", "#111111", "#d62728"]; color = {j: PAL[n % 10] for n, j in enumerate(np.argsort(-use, kind="stable")[: (use > 1).sum()])}
    # one row per set
    a = low.subplots(len(rows), 9); low.suptitle("d  Sets of 3 labels, trained with k = 3. Same frame color = same label in several sets; no frame = label used only once here", x=.02, ha="left", fontsize=10.5)
    # patterns of the set
    for row, (s, lab) in enumerate(rows):
        # single patterns, their average scaled to the joint pattern, joint pattern
        one = m3.decode(np.eye(30, dtype=np.float32)[lab]); d = m3.decode(g[s[:1]])[0]; av = one.mean(0); av = av * (av @ d) / (av @ av)
        # composition of the set in words: digit x number of images
        n = np.bincount(y[s], minlength=10); who = ", ".join(f"{n[q]} × “{q}”" for q in np.argsort(-n, kind="stable") if n[q])
        # all pictures with their titles
        cells = [(one[0], f"label {lab[0]}"), (one[1], f"label {lab[1]}"), (one[2], f"label {lab[2]}"), (av, "their average"), (d, "all 3 together"), (d - av, "together − average"), (x[s].mean(0), who), (x[s[0]], "sample"), (x[s[1]] if len(s) > 1 else np.zeros(784), "sample")]
        # draw them; the general titles only in the first row
        for c, (q, (v, title)) in enumerate(zip(a[row], cells)): show(q, v, title if row == 0 or c in (0, 1, 2, 6) else "")
        # colored frame around labels that occur in several rows
        for q, j in zip(a[row], lab):
            # a visible border without ticks
            if j in color: q.axis("on"); q.set(xticks=[], yticks=[]); [e.set(visible=True, color=color[j], linewidth=3.5) for e in q.spines.values()]
    # write figure 13
    F.save(fig, "fig13_prototypes", "Figure 13. What does one label stand for? MNIST, 1,000 training images, 30 labels, candidate Input-mean, one seed. Every picture is a pattern of 28 × 28 pixels relative to the mean image: red = more ink, blue = less ink (each picture scaled to its own maximum). (a) The 30 centers of k-means. (b) Pattern decoded from each label of the network trained with k = 1, most used label first. (c) Pattern decoded from each single label of the network trained with k = 3, where labels are never active alone during training. (d) Each row is one set of 3 labels of the same network, that is, one attractor: for every digit the most frequent set in which this digit is the most common one. Columns: patterns of its three labels, each decoded alone; their average, scaled to fit the pattern of all three; the pattern decoded from the three labels together; the difference of these two; the mean of the training images that use this set, with the number of images per digit; two of these images. Frames of the same color mark the same label in different rows.")
    # keep the caption with the others
    f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); p.add_argument("--figure-only", action="store_true"); a = p.parse_args()
    # images
    train, _, _ = load_mnist(a.mnist); lab = np.fromfile(f"{a.mnist}/train-labels-idx1-ubyte", np.uint8)[8:].astype(int); out = {}
    # three seeds
    for s in range(3):
        # 1,000 images and their digits; k-means centers relative to the mean image
        i = np.random.default_rng(1000 + s).permutation(60000)[:1000]; S, y = train[i].astype(float), lab[i]; centers = KMeans(30, n_init=5, random_state=s).fit(S).cluster_centers_ - S.mean(0); nets = {}
        # train and read with the same k
        for k in (1, 2, 3):
            # model, attractor check, 60 rounds
            m = nets[k] = MeshCluster(NL=30, seed=s, rule="input-mean"); check(m, k); m.fit(S, [(k, 60)]); out.setdefault(f"k={k}", []).append(measure(m, S, y, k, centers))
        # pictures of the first seed
        if s == 0: figure(nets, S, y, centers)
        # stop here if only the figure is wanted
        if a.figure_only: raise SystemExit
    # print the means over the seeds
    for k, v in out.items(): print(k, {q: (round(float(np.mean([r[q] for r in v])), 3) if all(r[q] is not None for r in v) else None) for q in v[0]})
    # keep them
    (HERE / "results/prototypes.json").write_text(json.dumps(out))
