"""
verify.py - reruns every experiment of the summary with mesh_core.py and prints the numbers.

    python verify.py rules      k = 1 on MNIST: three learning rules and k-means
    python verify.py soft       k = 1, 2, 3 on MNIST: do shared labels reflect image similarity?
    python verify.py tree       1000 generated patterns, 10 large x 10 middle classes, read at different k
    python verify.py load       100 / 300 / 1000 / 3000 patterns from the same 5 large x 5 middle classes
    python verify.py labels     fewer classes than labels: how many labels are used?
    python verify.py smalleta   the same question for hierarchical data
    python verify.py words      171 nouns: which level is decoded at which k? do category words come out?
    python verify.py wordbase   the same word tests without a network
    python verify.py all
Options: --seeds N (default 5)   --mnist FOLDER (the unzipped idx files)
True classes are used only to score the results. Numbers are also written to results/<name>.json
"""
import argparse, json
from pathlib import Path
import numpy as np
from mesh_core import *

FIXED3 = [(3, 120)]
GROW = [(1, 40), (2, 40), (3, 40)]
TRAIN = {"fixed k=3": FIXED3, "k=1 then 2 then 3": GROW}
HERE = Path(__file__).resolve().parent
mean = lambda rows: {q: np.round(np.mean([r[q] for r in rows], axis=0), 3).tolist() for q in rows[0]}


def check(model, kmax):
    """Every experiment starts here: stop if the k-hot states are not attractors."""
    r = min(model.check_attractors(k) for k in range(1, kmax + 1))
    assert r > 0.98, f"attractors fail (recovery {r:.2f}): raise NH or lower k"


# ------------------------------------------------------------------ MNIST
def load_mnist(folder):
    f = Path(folder)
    im = lambda n: np.where(np.fromfile(f / n, np.uint8)[16:].reshape(-1, 784) > 127, 1, -1).astype(np.float32)
    lab = lambda n: np.fromfile(f / n, np.uint8)[8:].astype(int)
    return im("train-images-idx3-ubyte"), im("t10k-images-idx3-ubyte"), lab("t10k-labels-idx1-ubyte")


def purity(cluster, y):
    return sum(np.bincount(y[cluster == c]).max() for c in np.unique(cluster)) / len(y)


def hebbian_rounds(m, S, rounds, average, eta=0.01):
    """Plain Hebbian learning, k = 1. average=False: sum over samples; True: mean over the samples of each label."""
    S = S.astype(np.float64)
    m.s_mean = S.mean(axis=0)
    x = S - m.s_mean
    for _ in range(rounds):
        g = m.assign(S, 1)
        n = np.maximum(g.sum(0), 1) if average else 1
        m.Wps += eta * m.g_to_h(np.eye(m.NL, dtype=np.float32)).T @ ((g / n).T @ x)
    return m


def kmeans(S, K, seed, rounds=100):
    r = np.random.default_rng(seed)
    S = S.astype(np.float64); C = S[r.permutation(len(S))[:K]].copy()
    for _ in range(rounds):
        a = ((C ** 2).sum(1) - 2 * S @ C.T).argmin(1)
        for j in range(K):
            if (a == j).any(): C[j] = S[a == j].mean(0)
    return C


def rules(a):
    train, test, y = load_mnist(a.mnist); out = {}
    for s in range(a.seeds):
        S = train[np.random.default_rng(1000 + s).permutation(60000)[:1000]]
        new = lambda: MeshCluster(NL=30, NH=1000, seed=s)
        check(new(), 1)
        for name, m in (("Hebbian, sum over samples", hebbian_rounds(new(), S, 60, False)),
                        ("Hebbian, mean over each label", hebbian_rounds(new(), S, 60, True)),
                        ("feedback error (this model)", new().fit(S, [(1, 60)]))):
            c = m.assign(test, 1).argmax(1)
            out.setdefault(name, []).append(dict(labels_used=len(np.unique(c)), purity=purity(c, y)))
        C = kmeans(S, 30, s); c = ((C ** 2).sum(1) - 2 * test @ C.T).argmin(1)
        out.setdefault("k-means", []).append(dict(labels_used=len(np.unique(c)), purity=purity(c, y)))
    return out


def soft(a):
    train, test, y = load_mnist(a.mnist); out = {}
    for s in range(a.seeds):
        S = train[np.random.default_rng(1000 + s).permutation(60000)[:1000]]
        r = np.random.default_rng(s); i, j = r.integers(0, len(test), (2, 200000)); i, j = i[i != j], j[i != j]
        for k in (1, 2, 3):
            m = MeshCluster(NL=30, seed=s); check(m, k); m.fit(S, [(k, 60)])
            g = m.assign(test, k); x = unit(test - m.s_mean)
            sim, shared = (x[i] * x[j]).sum(1), (g[i] * g[j]).sum(1)
            D = lambda v: np.array([[v[((y[i] == p) & (y[j] == q)) | ((y[i] == q) & (y[j] == p))].mean() for q in range(10)] for p in range(10)])
            up = np.triu_indices(10, 1)
            out.setdefault(f"k={k}", []).append(dict(labels_used=int((g.sum(0) > 0).sum()), sets_used=int(state_id(g).max() + 1), purity=purity(state_id(g), y),
                image_similarity_by_shared=[float(sim[shared == q].mean()) for q in range(k + 1)], rank_corr=rank_corr(shared, sim),
                digit_pair_corr=float(np.corrcoef(D(shared)[up], D(sim)[up])[0, 1])))
    return out


# ------------------------------------------------------------------ hierarchy
def levels(m, S, classes, k):
    """classes: middle and large class of every pattern. What does the decoded pattern look like at readout k?"""
    x, g = S - m.s_mean, m.assign(S, k)
    d, st = unit(m.decode(g)), state_id(g)
    nearest = (d @ unit(x).T).argmax(1)                  # stored pattern most similar to the decoded one
    r = np.random.default_rng(0); i, j = r.integers(0, len(S), (2, 200000)); i, j = i[i != j], j[i != j]; ux = unit(x)
    return dict(attractors=int(st.max() + 1), labels_used=int((g.sum(0) > 0).sum()),
                cos=[float((d * unit(q)).sum(1).mean()) for q in [x] + [class_means(x, c) for c in classes]],
                finds=[float((nearest == np.arange(len(S))).mean())] + [float((c[nearest] == c).mean()) for c in classes],
                hom_comp=[list(homogeneity_completeness(st, c)) for c in classes],
                rank_corr_labels=rank_corr((g[i] * g[j]).sum(1), (ux[i] * ux[j]).sum(1)))


def tree(a, branches=(10, 10, 10), tag=""):
    out = {}
    for name, sched in list(TRAIN.items()) + [("not trained", [])]:
        for s in range(a.seeds):
            S, cl = tree_patterns(branches, seed=s)
            m = MeshCluster(seed=s); check(m, 5); m.fit(S, sched)
            for k in (1, 2, 3, 5):
                out.setdefault(f"{tag}{name} | read k={k}", []).append(levels(m, S, [cl[1], cl[0]], k))
    return out


def load(a):
    out = {}
    for leaves in (4, 12, 40, 120):
        out.update(tree(a, (5, 5, leaves), f"{25 * leaves} patterns | "))
    return out


# ------------------------------------------------------------------ unused labels
def labels(a):
    out = {}
    for k in (1, 3):
        for C in (3, 5, 10, 15):
            for noise, n in ((0.05, 600), (0.2, 600), (0.35, 600), (0.35, 1800)):
                for eta in (0.1, 0.01):
                    for s in range(a.seeds):
                        S, y = flat_classes(C, noise, n=n, seed=s)
                        m = MeshCluster(NH=1000, eta=eta, seed=s); check(m, k); m.fit(S, [(k, 60)])
                        g = m.assign(S, k); hc = homogeneity_completeness(state_id(g), y)
                        out.setdefault(f"k={k} classes={C} noise={noise} samples={n} eta={eta}", []).append(dict(
                            labels_used=int((g.sum(0) > 0).sum()), sets_used=int(state_id(g).max() + 1), homogeneity=hc[0], completeness=hc[1]))
    return out


def smalleta(a):
    """Hierarchical data (5 large x 5 middle x 40): does a smaller learning rate leave only the needed labels in use?"""
    out = {}
    for name, sched in {"trained with k=1": [(1, 120)], "k=1 then 2 then 3": GROW}.items():
        for eta in (0.1, 0.01, 0.003, 0.001):
            for s in range(a.seeds):
                S, cl = tree_patterns((5, 5, 40), seed=s)
                m = MeshCluster(eta=eta, seed=s); check(m, 3); m.fit(S, sched)
                for k in (1, 2, 3):
                    out.setdefault(f"{name} | eta={eta} | read k={k}", []).append(levels(m, S, [cl[1], cl[0]], k))
    return out


# ------------------------------------------------------------------ words
def words(a):
    z = np.load(HERE / "words_data.npz"); names = list(z["category_names"]); out = {}
    mid = np.array([names.index(q) for q in z["middle"]]); large = np.array([names.index(q) for q in z["large"]])
    n = len(mid); to_int = lambda v: np.unique(v, return_inverse=True)[1].ravel()
    for with_names in (False, True):
        for name, sched in TRAIN.items():
            for s in range(a.seeds):
                W, Q = word_codes(z["vec"], z["category_vec"], seed=s)
                S = np.vstack([W, Q]) if with_names else W
                m = MeshCluster(seed=s); check(m, 5); m.fit(S, sched)
                q = unit(Q - m.s_mean); vocab = np.vstack([unit(W - m.s_mean), q])
                for k in (1, 2, 3, 5):
                    row = levels(m, W, [to_int(mid), to_int(large)], k) if not with_names else {}
                    g = m.assign(W, k); d = unit(m.decode(g)); c = d @ q.T
                    row.update(own_middle_name=float((c[:, :12].argmax(1) == mid).mean()), own_large_name=float((c[:, 12:].argmax(1) + 12 == large).mean()),
                               nearest_is_a_category_word=float(((d @ vocab.T).argmax(1) >= n).mean()))
                    if with_names:                       # does the category word share the active labels of its members?
                        gq = m.assign(Q, k); same = (g @ gq.T) / k
                        row.update(shared_with_middle_name=[float(np.mean([same[i, mid[i]] for i in range(n)])), float(np.mean([same[i, [j for j in range(12) if j != mid[i]]].mean() for i in range(n)]))],
                                   shared_with_large_name=[float(np.mean([same[i, large[i]] for i in range(n)])), float(np.mean([same[i, [j for j in range(12, 15) if j != large[i]]].mean() for i in range(n)]))])
                    out.setdefault(f"category words {'also trained' if with_names else 'not trained'} | {name} | read k={k}", []).append(row)
    return out


def wordbase(a):
    """No network: how close do the category words lie to their members and to the true class means?"""
    z = np.load(HERE / "words_data.npz"); names = list(z["category_names"]); out = {"input words": []}
    mid = np.array([names.index(q) for q in z["middle"]]); large = np.array([names.index(q) for q in z["large"]]); n = len(mid)
    for s in range(a.seeds):
        W, Q = word_codes(z["vec"], z["category_vec"], seed=s); w, q = unit(W - W.mean(0)), unit(Q - W.mean(0)); c = w @ q.T
        both = np.vstack([w, q]); near = w @ both.T; near[np.arange(n), np.arange(n)] = -1
        out["input words"].append(dict(own_middle_name=float((c[:, :12].argmax(1) == mid).mean()), own_large_name=float((c[:, 12:].argmax(1) + 12 == large).mean()),
                                       nearest_is_a_category_word=float((near.argmax(1) >= n).mean())))
        if s == 0:
            for j, name in enumerate(names):
                m = unit((W[(mid if j < 12 else large) == j] - W.mean(0)).mean(0)[None])[0]; sim = both @ m
                print(f"  mean of all {name} words: rank of the word '{name}' = {int((sim > sim[n + j]).sum()) + 1} of {n + 15}; closest words: "
                      + ", ".join((list(z["words"]) + [x.upper() for x in names])[i] for i in np.argsort(-sim)[:3]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["rules", "soft", "tree", "load", "labels", "smalleta", "words", "wordbase", "all"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw"))
    a = p.parse_args(); (HERE / "results").mkdir(exist_ok=True)
    for w in (["rules", "soft", "tree", "load", "labels", "smalleta", "words", "wordbase"] if a.what == "all" else [a.what]):
        out = globals()[w](a); json.dump(out, open(HERE / "results" / f"{w}.json", "w"))
        print(f"\n===== {w}: mean over {a.seeds} seeds")
        for key, rows in out.items(): print(key, " ".join(f"{q}={v}" for q, v in mean(rows).items()), flush=True)
