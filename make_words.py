"""
make_words.py - builds words_data.npz (word list, classes, vectors). Only numpy is needed.

    python make_words.py en_core_web_md-3.7.1-py3-none-any.whl wordnet.zip

Sources: spaCy model en_core_web_md 3.7.1 (300-dimensional word vectors) and WordNet 3.0.
Rule: a word is kept if its first noun sense lies below the class in WordNet, that sense occurs at least once in
WordNet's tagged corpus, and it has a vector; at most 25 words per class, the most frequent first.
Left out: the 15 category names, words found under two classes, words whose vector equals one already used.
"""
import io, struct, sys, zipfile
import numpy as np

MIDDLE = {"mammal": "mammal", "bird": "bird", "fish": "fish", "insect": "insect", "edible_fruit": "fruit",
          "vegetable": "vegetable", "beverage": "beverage", "baked_goods": "pastry", "motor_vehicle": "vehicle",
          "clothing": "clothing", "furniture": "furniture", "musical_instrument": "instrument"}   # WordNet class -> name used
LARGE = {"animal": ["mammal", "bird", "fish", "insect"], "food": ["fruit", "vegetable", "beverage", "pastry"],
         "artifact": ["vehicle", "clothing", "furniture", "instrument"]}


def read_key2row(b):                                     # msgpack map: 64-bit word hash -> row of the vector table
    F = {0xcc: (">B", 1), 0xcd: (">H", 2), 0xce: (">I", 4), 0xcf: (">Q", 8), 0xd0: (">b", 1), 0xd1: (">h", 2), 0xd2: (">i", 4), 0xd3: (">q", 8)}
    def one(p):
        t = b[p]
        if t < 0x80: return t, p + 1
        if t >= 0xe0: return t - 256, p + 1
        f, k = F[t]
        return struct.unpack(f, b[p + 1:p + 1 + k])[0], p + 1 + k
    n, p, out = struct.unpack(">I", b[1:5])[0], 5, {}
    for _ in range(n):
        k, p = one(p); v, p = one(p); out[k] = v
    return out


def word_hash(s, seed=1):                                # MurmurHash64A, spaCy's word hash
    d = s.encode(); M = 0xc6a4a7935bd1e995; mask = 2**64 - 1
    h = (seed ^ (len(d) * M)) & mask
    for i in range(len(d) // 8):
        k = struct.unpack("<Q", d[8 * i:8 * i + 8])[0] * M & mask
        k ^= k >> 47; k = k * M & mask; h = (h ^ k) * M & mask
    tail = d[8 * (len(d) // 8):]
    if tail: h ^= int.from_bytes(tail, "little"); h = h * M & mask
    h ^= h >> 47; h = h * M & mask
    return h ^ (h >> 47)


def main(whl, wn):
    z = zipfile.ZipFile(whl); find = lambda e: next(n for n in z.namelist() if n.endswith("/vocab/" + e))
    V, rows = np.load(io.BytesIO(z.read(find("vectors")))), read_key2row(z.read(find("key2row")))
    vec = lambda w: V[rows[word_hash(w)]] if rows.get(word_hash(w), -1) >= 0 else None
    w = zipfile.ZipFile(wn); text = lambda f: w.read("wordnet/" + f).decode("latin-1").splitlines()
    first = {}                                           # lemma -> synset of its first noun sense
    for l in text("index.noun"):
        if not l.startswith(" "): f = l.split(); first[f[0]] = f[6 + int(f[3])]
    up = {}                                              # synset -> hypernyms
    for l in text("data.noun"):
        if l.startswith(" "): continue
        f = l.split("|")[0].split(); nw = int(f[3], 16); q = 4 + 2 * nw; np_ = int(f[q])
        up[f[0]] = [f[q + 2 + 4 * i] for i in range(np_) if f[q + 1 + 4 * i] in ("@", "@i")]
    def above(s):
        seen, todo = set(), [s]
        while todo:
            t = todo.pop()
            if t not in seen: seen.add(t); todo += up.get(t, [])
        return seen
    count = {}                                           # corpus count of the first noun sense
    for l in text("cntlist.rev"):
        key, num, c = l.split()[:3]
        if "%1:" in key and num == "1": count[key.split("%")[0]] = int(c)
    names = list(MIDDLE.values()) + list(LARGE); cat = np.array([vec(n) for n in names])
    root = {first[c]: n for c, n in MIDDLE.items()}; cand = {n: [] for n in MIDDLE.values()}
    for lemma, s in first.items():
        if lemma in names or not lemma.isalpha() or count.get(lemma, 0) < 1 or vec(lemma) is None: continue
        hit = [n for r, n in root.items() if r in above(s)]
        if len(hit) == 1: cand[hit[0]].append((-count[lemma], lemma))
    used, W, M, X = [c for c in cat], [], [], []
    for n in cand:
        kept = 0
        for _, lemma in sorted(cand[n]):
            v = vec(lemma)
            if kept < 25 and not any(np.allclose(v, u) for u in used):
                used.append(v); W.append(lemma); M.append(n); X.append(v); kept += 1
    L = [next(g for g, m in LARGE.items() if n in m) for n in M]
    np.savez("words_data.npz", words=np.array(W), middle=np.array(M), large=np.array(L), vec=np.array(X), category_names=np.array(names), category_vec=cat)
    for n in cand: print(n, [a for a, b in zip(W, M) if b == n])
    print(len(W), "words")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
