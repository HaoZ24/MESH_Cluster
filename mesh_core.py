"""
mesh_core.py - MESH scaffold used for clustering. Only numpy is needed.

Layers
    s : features      (Ns)      input pattern
    h : hidden units  (NH)      values -1 / +1
    g : labels        (NL)      k-hot, exactly k labels are 1

Weights
    Wpg (NH,NL)  g -> h   random Gaussian, fixed          } the scaffold:
    Wgp (NL,NH)  h -> g   Hebbian, fixed                  } never changed by learning
    Wps (NH,Ns)  s -> h   encoder, learned
    Wsp (Ns,NH)  h -> s   decoder, learned separately, with its own random start

No class label is ever used in training.
The mean input is subtracted in one place only: the learning rule stores s - mean(s).

Two choices make a run repeatable on any computer:
  * equal label scores: the label with the lower index wins (scores are whole numbers, so exact ties do occur)
  * 64-bit numbers for learning: with 32 bits, rounding errors grow over many rounds and change some labels
"""
import numpy as np


class MeshCluster:
    def __init__(self, Ns=784, NH=2000, NL=20, eta=0.1, init_scale=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.NH, self.NL, self.eta = NH, NL, eta

        # ---- fixed scaffold ----
        self.Wpg = rng.standard_normal((NH, NL)).astype(np.float32)
        self.Wgp = np.zeros((NL, NH), np.float32)
        for j in range(NL):                              # Hebbian over the NL one-hot states
            g = np.zeros(NL, np.float32)
            g[j] = 1
            p_j = np.sign(self.Wpg @ g)                  # random code of label j
            self.Wgp += np.outer(g, p_j) / NH

        # ---- learned weights ----
        self.Wps = (init_scale * rng.standard_normal((NH, Ns))).astype(np.float32).astype(np.float64)
        self.Wsp = (init_scale * rng.standard_normal((Ns, NH))).astype(np.float32).astype(np.float64)
        self.s_mean = np.zeros(Ns)                       # mean input, used only in learning
        self.order = np.random.default_rng(seed + 77)    # order of samples within a round

    # ------------------------------------------------------------ scaffold
    def top_k(self, score, k):
        """(N,NL) scores -> (N,NL) matrix of 0/1 with the k largest of each row set to 1.
        Equal scores: the lower index wins (stable sort)."""
        g = np.zeros_like(score, dtype=np.float32)
        winners = np.argsort(-score, axis=1, kind="stable")[:, :k]
        np.put_along_axis(g, winners, 1, axis=1)
        return g

    def h_to_g(self, h, k):
        score = np.rint(h @ self.Wgp.T * self.NH)        # h . p_j, a whole number; rint removes rounding errors
        return self.top_k(score, k)

    def g_to_h(self, g):
        return np.sign(g @ self.Wpg.T)

    def check_attractors(self, k, flip=0.2, n=500, seed=1):
        """Fraction of random k-hot states recovered exactly after flipping `flip` of the hidden units."""
        rng = np.random.default_rng(seed)
        g = self.top_k(rng.random((n, self.NL)), k)
        h = self.g_to_h(g)
        h = h * np.where(rng.random(h.shape) < flip, -1, 1)
        return float((self.h_to_g(h, k) == g).all(axis=1).mean())

    # ------------------------------------------------------------ readout
    def assign(self, S, k):
        """Patterns (N,Ns) -> active labels (N,NL). The input is used as it is; no mean is subtracted here."""
        h = np.sign(S.astype(np.float64) @ self.Wps.T)
        return self.h_to_g(h, k)

    def decode(self, g):
        """Active labels -> decoded pattern, relative to the mean input."""
        return self.g_to_h(g) @ self.Wsp.T / self.NH

    # ------------------------------------------------------------ learning
    def train_round(self, S, k):
        """One round, written literally."""
        g = self.assign(S, k)                            # 1) assign ALL samples first, then keep this fixed
        H = self.g_to_h(g)                               #    scaffold state of every sample
        for i in self.order.permutation(len(S)):         # 2) learn one sample at a time
            h = H[i]
            x = S[i] - self.s_mean
            x_hat = self.Wsp @ h / self.NH               #    what the decoder gives for this state now
            e = x - x_hat                                #    reconstruction error
            self.Wsp += self.eta * np.outer(e, h)        #    decoder: error x hidden state
            self.Wps += self.eta * np.outer(h, e)        #    encoder: hidden state x error
        return g

    def train_round_fast(self, S, k, block=250):
        """Same result as train_round, about 10 times faster.
        In a block, sample i sees the updates of the samples before it:
            e_i = x_i - Wsp0 h_i / NH - eta * sum_{j<i} (h_i . h_j / NH) e_j
        This is a triangular linear system for the errors e; it is solved at once."""
        g = self.assign(S, k)
        order = self.order.permutation(len(S))
        for a in range(0, len(S), block):
            i = order[a:a + block]
            H = self.g_to_h(g[i])
            x = S[i] - self.s_mean
            earlier = np.tril(H @ H.T / self.NH, -1)     # overlap with samples learned earlier in the block
            e = np.linalg.solve(np.eye(len(i)) + self.eta * earlier, x - H @ self.Wsp.T / self.NH)
            self.Wsp += self.eta * (e.T @ H)
            self.Wps += self.eta * (H.T @ e)
        return g

    def fit(self, S, schedule, fast=True):
        """schedule: list of (k, number of rounds), e.g. [(3,120)] or [(1,40),(2,40),(3,40)]."""
        S = S.astype(np.float64)
        self.s_mean = S.mean(axis=0)
        for k, rounds in schedule:
            for _ in range(rounds):
                self.train_round_fast(S, k) if fast else self.train_round(S, k)
        return self


# ==================================================================== data
def tree_patterns(branches=(10, 10, 10), flip=0.15, Ns=784, seed=0):
    """Branching data. Start from one random -1/+1 pattern; every branch flips each feature with prob. `flip`.
    Returns the leaves (one pattern each) and, for every level, the class of each leaf (coarse to fine)."""
    rng = np.random.default_rng(300 + seed)
    nodes = np.sign(rng.standard_normal((1, Ns)))
    for b in branches:
        children = np.repeat(nodes, b, axis=0)
        nodes = children * np.where(rng.random(children.shape) < flip, -1, 1)
    n = len(nodes)
    classes, size = [], 1
    for b in branches:
        size *= b
        classes.append(np.arange(n) // (n // size))
    return nodes.astype(np.float32), classes


def flat_classes(C, noise, n=600, Ns=784, seed=0):
    """C unrelated random classes; a sample is its class prototype with a fraction `noise` of features flipped."""
    rng = np.random.default_rng(1200 + seed)
    proto = np.sign(rng.standard_normal((C, Ns)))
    y = np.arange(n) % C
    return (proto[y] * np.where(rng.random((n, Ns)) < noise, -1, 1)).astype(np.float32), y


def word_codes(vec, new_vec=None, Ns=784, seed=0):
    """Word vectors -> -1/+1 codes: normalise, subtract the mean of `vec`, random projection, sign.
    `new_vec`: further words coded in the same way, with the same mean."""
    norm = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    mean = norm(vec).mean(axis=0)
    R = np.random.default_rng(700 + seed).standard_normal((vec.shape[1], Ns))
    code = lambda v: np.sign((norm(v) - mean) @ R).astype(np.float32)
    return code(vec) if new_vec is None else (code(vec), code(new_vec))


# ==================================================================== measures
def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def state_id(g):
    """Give every distinct set of active labels (= attractor) a number."""
    return np.unique(g, axis=0, return_inverse=True)[1].ravel()


def class_means(x, y):
    """For every sample, the mean pattern of its own class."""
    return np.array([x[y == c].mean(axis=0) for c in range(y.max() + 1)])[y]


def homogeneity_completeness(cluster, y):
    """homogeneity = 1: every cluster holds one class. completeness = 1: every class sits in one cluster."""
    a = np.unique(cluster, return_inverse=True)[1].ravel()
    b = np.unique(y, return_inverse=True)[1].ravel()
    T = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(T, (a, b), 1)
    T /= T.sum()
    H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    Ha, Hb = H(T.sum(1)), H(T.sum(0))
    mi = Ha + Hb - H(T.ravel())
    return (mi / Hb if Hb > 0 else 1.0), (mi / Ha if Ha > 0 else 1.0)


def rank_corr(a, b):
    """Spearman correlation with ties."""
    def rank(v):
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2)[inv.ravel()]
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
