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

Candidate rules. They differ only in how the part shared by all inputs (the mean input) is removed;
each uses exactly one mechanism for this:
    "input-mean"   the input layer adapts: s - mean(s) replaces s everywhere
    "learn-mean"   assignment uses s; the learning rule stores s - mean(s)
    "balance"      the mean input is never computed; every hidden unit lowers its own average drive
    "none"         nothing is removed (control, not a candidate)

Two choices make a run repeatable on any computer:
  * equal label scores: the label with the lower index wins (scores are whole numbers, so exact ties do occur)
  * 64-bit numbers for learning: with 32 bits, rounding errors grow over many rounds and change some labels
"""
# numpy is the only dependency
import numpy as np


# CLASS MeshCluster: the whole model - fixed scaffold, learned weights, readout and learning
class MeshCluster:
    # FUNCTION __init__: create the scaffold and the starting weights
    #   Ns, NH, NL : number of features, hidden units, labels
    #   eta        : learning rate; init_scale: size of the random starting weights; seed: makes the run repeatable
    #   rule       : one of the candidate rules above; lam, tau: used by "balance" only
    def __init__(self, Ns=784, NH=2000, NL=20, eta=0.1, init_scale=0.1, seed=0, rule="learn-mean", lam=0.005, tau=100):
        # random generator for all weights
        rng = np.random.default_rng(seed)
        # stop at a misspelled rule name
        assert rule in ("input-mean", "learn-mean", "balance", "none")
        # store the sizes, the learning rate and the rule
        self.NH, self.NL, self.eta, self.rule = NH, NL, eta, rule
        # lam is divided by Ns because |s|^2 = Ns for -1/+1 patterns, so its effect does not depend on the pattern length
        self.lam, self.tau = lam / Ns, tau       # "balance" only: strength, and averaging time in samples
        # one running average per hidden unit, 0 before any sample is seen
        self.u_mean = np.zeros(NH)                       # "balance" only: running average of each hidden unit's drive

        # ---- fixed scaffold ----
        # label -> hidden weights: Gaussian random numbers, one column per label
        self.Wpg = rng.standard_normal((NH, NL)).astype(np.float32)
        # hidden -> label weights: start at 0, filled by the loop below
        self.Wgp = np.zeros((NL, NH), np.float32)
        # go through the labels one at a time
        for j in range(NL):                              # Hebbian over the NL one-hot states
            # state with no active label
            g = np.zeros(NL, np.float32)
            # switch on label j only
            g[j] = 1
            p_j = np.sign(self.Wpg @ g)                  # random code of label j
            # Hebbian step: label activity times hidden activity; row j of Wgp becomes p_j / NH
            self.Wgp += np.outer(g, p_j) / NH

        # ---- learned weights ----
        # encoder: small random start; 32-bit draw, then 64-bit storage (keeps older runs repeatable)
        self.Wps = (init_scale * rng.standard_normal((NH, Ns))).astype(np.float32).astype(np.float64)
        # decoder: its own, independent random start
        self.Wsp = (init_scale * rng.standard_normal((Ns, NH))).astype(np.float32).astype(np.float64)
        # filled in by fit()
        self.s_mean = np.zeros(Ns)                       # mean input; "balance" and "none" use it only for scoring
        # separate generator, so that the sample order does not depend on the weights
        self.order = np.random.default_rng(seed + 77)    # order of samples within a round

    # ------------------------------------------------------------ scaffold
    # FUNCTION top_k: keep the k largest scores of each sample
    def top_k(self, score, k):
        """(N,NL) scores -> (N,NL) matrix of 0/1 with the k largest of each row set to 1.
        Equal scores: the lower index wins (stable sort)."""
        # all labels off
        g = np.zeros_like(score, dtype=np.float32)
        # sort by decreasing score; "stable" keeps the lower index first when scores are equal; take the first k
        winners = np.argsort(-score, axis=1, kind="stable")[:, :k]
        # write a 1 at the k winners of each row
        np.put_along_axis(g, winners, 1, axis=1)
        # (N,NL) matrix of 0/1
        return g

    # FUNCTION h_to_g: hidden state (N,NH) -> active labels (N,NL)
    def h_to_g(self, h, k):
        # score of label j = overlap of the hidden state with code p_j
        score = np.rint(h @ self.Wgp.T * self.NH)        # h . p_j, a whole number; rint removes rounding errors
        # the k best labels win
        return self.top_k(score, k)

    # FUNCTION g_to_h: active labels (N,NL) -> scaffold state (N,NH) of -1/+1
    def g_to_h(self, g):
        # sum the random weights of the active labels, then take the sign
        return np.sign(g @ self.Wpg.T)

    # FUNCTION check_attractors: are the k-hot states attractors of the scaffold? 1.0 means all are recovered
    def check_attractors(self, k, flip=0.2, n=500, seed=1):
        """Fraction of random k-hot states recovered exactly after flipping `flip` of the hidden units."""
        # own generator, so that the check does not change the training
        rng = np.random.default_rng(seed)
        # n random states with exactly k active labels
        g = self.top_k(rng.random((n, self.NL)), k)
        # their clean hidden states
        h = self.g_to_h(g)
        # flip each hidden unit with probability `flip`
        h = h * np.where(rng.random(h.shape) < flip, -1, 1)
        # one pass back to the labels; a state counts only if all its labels are right
        return float((self.h_to_g(h, k) == g).all(axis=1).mean())

    # ------------------------------------------------------------ readout
    # FUNCTION assign: which k labels does each pattern activate?
    def assign(self, S, k):
        """Patterns (N,Ns) -> active labels (N,NL). Only "input-mean" changes the input."""
        # learned weights are 64-bit, so use 64-bit input
        S = S.astype(np.float64)
        # candidate "input-mean": the input layer has adapted to the mean input
        if self.rule == "input-mean":
            # this is its only mechanism; learning then uses the same subtracted input
            S = S - self.s_mean
        # hidden layer: weighted input, then sign
        h = np.sign(S @ self.Wps.T)
        # labels from the hidden state
        return self.h_to_g(h, k)

    # FUNCTION decode: what pattern is stored for a set of active labels?
    def decode(self, g):
        """Active labels -> decoded pattern, relative to the mean input.
        "balance" and "none" decode s itself, so the mean is taken off here, for scoring only."""
        # scaffold state of the labels, read out by the decoder
        x_hat = self.g_to_h(g) @ self.Wsp.T / self.NH
        # put all rules on the same footing (deviation from the mean input) before they are compared
        return x_hat - self.s_mean if self.rule in ("balance", "none") else x_hat

    # ------------------------------------------------------------ learning
    # FUNCTION target: the pattern x that learning tries to store for a sample
    def target(self, S):
        """What the decoder learns to reproduce."""
        # with the mean removed ("input-mean", "learn-mean") or the sample as it is ("balance", "none")
        return S - self.s_mean if self.rule in ("input-mean", "learn-mean") else S

    # FUNCTION train_round: one round of learning, exactly as written in the document (slow, used as the reference)
    def train_round(self, S, k):
        """One round, written literally."""
        # labels of all samples with the present weights
        g = self.assign(S, k)                            # 1) assign ALL samples first, then keep this fixed
        # these states stay fixed during the whole round
        H = self.g_to_h(g)                               #    scaffold state of every sample
        # new random order in every round
        for i in self.order.permutation(len(S)):         # 2) learn one sample at a time
            # scaffold state of this sample
            h = H[i]
            # "balance", first half: measure the drive
            if self.rule == "balance":                   #    a hidden unit needs only its own drive and its average
                # drive of every hidden unit for this sample
                u = self.Wps @ S[i]
                # running average over about tau samples
                self.u_mean += (u - self.u_mean) / self.tau
            # pattern to be stored
            x = self.target(S[i])
            x_hat = self.Wsp @ h / self.NH               #    what the decoder gives for this state now
            e = x - x_hat                                #    reconstruction error
            self.Wsp += self.eta * np.outer(e, h)        #    decoder: error x hidden state
            self.Wps += self.eta * np.outer(h, e)        #    encoder: hidden state x error
            if self.rule == "balance":                   #    encoder: average drive back towards 0
                # weight change = - lam * (average drive of the hidden unit) * (input activity)
                self.Wps -= self.lam * np.outer(self.u_mean, S[i])
        # the labels that were used in this round
        return g

    # FUNCTION train_round_fast: the same round, solved in blocks of samples (used by default)
    def train_round_fast(self, S, k, block=250):
        """Same result as train_round, about 10 times faster.
        In a block, sample i sees the updates of the samples before it:
            e_i = x_i - Wsp0 h_i / NH - eta * sum_{j<i} (h_i . h_j / NH) e_j
        This is a triangular linear system for the errors e; it is solved at once."""
        # labels of all samples with the present weights
        g = self.assign(S, k)
        # same random order as in train_round
        order = self.order.permutation(len(S))
        # go through the samples in blocks
        for a in range(0, len(S), block):
            # indices of the samples in this block
            i = order[a:a + block]
            # their scaffold states
            H = self.g_to_h(g[i])
            # the patterns to be stored
            x = self.target(S[i])
            earlier = np.tril(H @ H.T / self.NH, -1)     # overlap with samples learned earlier in the block
            # errors of all samples in the block, each one after the updates of the samples before it
            e = np.linalg.solve(np.eye(len(i)) + self.eta * earlier, x - H @ self.Wsp.T / self.NH)
            # decoder: sum of error x hidden state over the block
            self.Wsp += self.eta * (e.T @ H)
            # "balance" needs the encoder as it was before this block, so its term comes first
            if self.rule == "balance":
                # adds - lam * (average drive) x (input) for the block
                self.balance_block(S[i], H, e)
            # encoder: sum of hidden state x error over the block
            self.Wps += self.eta * (H.T @ e)
        # the labels that were used in this round
        return g

    # FUNCTION balance_block: the "balance" term for a block
    #   s: samples (n,Ns); H: their scaffold states (n,NH); e: their errors (n,Ns)
    def balance_block(self, s, H, e):
        """The "balance" term for one block, solved exactly (same as sample by sample).
        Drive of sample i:  u_i = Wps0 s_i + eta sum_{j<i} (s_i . e_j) h_j - lam sum_{j<i} (s_i . s_j) m_j
        Running average:    m = F u + (its value before the block) * decay"""
        # block length, and weight of a new sample in the running average
        n, a = len(s), 1 / self.tau
        # lag[i,j] = i - j: how many samples ago sample j was, seen from sample i
        lag = np.subtract.outer(np.arange(n), np.arange(n))
        # running average as a matrix: weight a (1-a)^lag for past samples, 0 for later ones
        F = np.where(lag >= 0, a * (1 - a) ** np.maximum(lag, 0), 0)
        # how much of the average from before the block is left at each sample
        decay = (1 - a) ** np.arange(1, n + 1)
        # drive with the start weights plus the error term of the earlier samples, still without the balance term
        u0 = s @ self.Wps.T + self.eta * np.tril(s @ e.T, -1) @ H
        # the balance term of earlier samples also lowers the drive of later ones: solve for all averages m together
        m = np.linalg.solve(np.eye(n) + self.lam * F @ np.tril(s @ s.T, -1), F @ u0 + np.outer(decay, self.u_mean))
        # apply the summed weight change
        self.Wps -= self.lam * (m.T @ s)
        # carry the last average over to the next block
        self.u_mean = m[-1]

    # FUNCTION fit: train the model; returns the model itself
    def fit(self, S, schedule, fast=True):
        """schedule: list of (k, number of rounds), e.g. [(3,120)] or [(1,40),(2,40),(3,40)]."""
        # 64-bit copy of the samples
        S = S.astype(np.float64)
        # mean input over the training samples
        self.s_mean = S.mean(axis=0)
        # k is the number of active labels used in this part of the training
        for k, rounds in schedule:
            # repeat for the requested number of rounds
            for _ in range(rounds):
                # fast block version, or the literal one if fast=False
                self.train_round_fast(S, k) if fast else self.train_round(S, k)
        # allows MeshCluster(...).fit(...)
        return self


# ==================================================================== data
# FUNCTION tree_patterns: hierarchical test data with known classes on every level
def tree_patterns(branches=(10, 10, 10), flip=0.15, Ns=784, seed=0):
    """Branching data. Start from one random -1/+1 pattern; every branch flips each feature with prob. `flip`.
    Returns the leaves (one pattern each) and, for every level, the class of each leaf (coarse to fine)."""
    # data have their own generator, separate from the weights
    rng = np.random.default_rng(300 + seed)
    # the root: one random -1/+1 pattern
    nodes = np.sign(rng.standard_normal((1, Ns)))
    # one step per level of the tree
    for b in branches:
        # copy every node b times
        children = np.repeat(nodes, b, axis=0)
        # every copy flips a random part of its features, so children resemble their parent
        nodes = children * np.where(rng.random(children.shape) < flip, -1, 1)
    # number of leaves = number of patterns
    n = len(nodes)
    # classes: one array per level; size: number of nodes at the present level
    classes, size = [], 1
    # again one step per level
    for b in branches:
        # nodes at this level
        size *= b
        # leaves of the same node are neighbours, so integer division gives the class
        classes.append(np.arange(n) // (n // size))
    # patterns and classes
    return nodes.astype(np.float32), classes


# FUNCTION flat_classes: test data without a hierarchy
def flat_classes(C, noise, n=600, Ns=784, seed=0):
    """C unrelated random classes; a sample is its class prototype with a fraction `noise` of features flipped."""
    # own generator
    rng = np.random.default_rng(1200 + seed)
    # one random prototype per class
    proto = np.sign(rng.standard_normal((C, Ns)))
    # classes in turn: 0,1,...,C-1,0,1,...
    y = np.arange(n) % C
    # copy the prototype and flip a fraction `noise` of the features
    return (proto[y] * np.where(rng.random((n, Ns)) < noise, -1, 1)).astype(np.float32), y


# FUNCTION word_codes: turn word vectors into -1/+1 patterns that the model can use
def word_codes(vec, new_vec=None, Ns=784, seed=0, center=True):
    """Word vectors -> -1/+1 codes: normalise, subtract the mean of `vec`, random projection, sign.
    `new_vec`: further words coded in the same way, with the same mean.
    center=False: the mean is not subtracted, so the codes keep a large part shared by all words."""
    # bring every vector to length 1
    norm = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    # mean vector of the words, or 0 to leave the shared part in
    mean = norm(vec).mean(axis=0) if center else 0
    # random projection to Ns features
    R = np.random.default_rng(700 + seed).standard_normal((vec.shape[1], Ns))
    # subtract, project, take the sign
    code = lambda v: np.sign((norm(v) - mean) @ R).astype(np.float32)
    # code one or two word lists
    return code(vec) if new_vec is None else (code(vec), code(new_vec))


# ==================================================================== measures
# FUNCTION unit: scale every row to length 1, so that a dot product is a cosine similarity
def unit(X):
    # the lower bound avoids division by 0
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


# FUNCTION state_id: number the attractors
def state_id(g):
    """Give every distinct set of active labels (= attractor) a number."""
    # equal rows of g get equal numbers
    return np.unique(g, axis=0, return_inverse=True)[1].ravel()


# FUNCTION class_means: class average, repeated for every sample
def class_means(x, y):
    """For every sample, the mean pattern of its own class."""
    # average pattern of each class, then look it up for each sample
    return np.array([x[y == c].mean(axis=0) for c in range(y.max() + 1)])[y]


# FUNCTION homogeneity_completeness: agreement between clusters and true classes (both 0 to 1)
def homogeneity_completeness(cluster, y):
    """homogeneity = 1: every cluster holds one class. completeness = 1: every class sits in one cluster."""
    # clusters as numbers 0, 1, ...
    a = np.unique(cluster, return_inverse=True)[1].ravel()
    # classes as numbers 0, 1, ...
    b = np.unique(y, return_inverse=True)[1].ravel()
    # table: clusters x classes
    T = np.zeros((a.max() + 1, b.max() + 1))
    # count the samples in each cell
    np.add.at(T, (a, b), 1)
    # counts -> probabilities
    T /= T.sum()
    # entropy, leaving out empty cells
    H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
    # entropy of the clusters and of the classes
    Ha, Hb = H(T.sum(1)), H(T.sum(0))
    # mutual information
    mi = Ha + Hb - H(T.ravel())
    # share of the class entropy explained, and share of the cluster entropy explained
    return (mi / Hb if Hb > 0 else 1.0), (mi / Ha if Ha > 0 else 1.0)


# FUNCTION rank_corr: does b increase with a?
def rank_corr(a, b):
    """Spearman correlation with ties."""
    # FUNCTION rank: average rank of every value
    def rank(v):
        # distinct values, position of each value, and how often it occurs
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        # equal values share their mean rank
        return (np.cumsum(cnt) - (cnt - 1) / 2)[inv.ravel()]
    # ordinary correlation of the ranks
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
