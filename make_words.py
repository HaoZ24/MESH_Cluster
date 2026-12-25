"""
make_words.py - builds words_data.npz (word list, classes, vectors). Only numpy is needed.

    python make_words.py en_core_web_md-3.7.1-py3-none-any.whl wordnet.zip

Sources: spaCy model en_core_web_md 3.7.1 (300-dimensional word vectors) and WordNet 3.0.
Rule: a word is kept if its first noun sense lies below the class in WordNet, that sense occurs at least once in
WordNet's tagged corpus, and it has a vector; at most 25 words per class, the most frequent first.
Left out: the 15 category names, words found under two classes, words whose vector equals one already used.
"""
# binary data, zip files
import io, struct, sys, zipfile
# arrays
import numpy as np

# the 12 middle classes: name of the class in WordNet -> name used here
MIDDLE = {"mammal": "mammal", "bird": "bird", "fish": "fish", "insect": "insect", "edible_fruit": "fruit",
          "vegetable": "vegetable", "beverage": "beverage", "baked_goods": "pastry", "motor_vehicle": "vehicle",
          "clothing": "clothing", "furniture": "furniture", "musical_instrument": "instrument"}   # WordNet class -> name used
# large class -> its middle classes
LARGE = {"animal": ["mammal", "bird", "fish", "insect"], "food": ["fruit", "vegetable", "beverage", "pastry"],
         "artifact": ["vehicle", "clothing", "furniture", "instrument"]}


# FUNCTION read_key2row: read spaCy's table "word hash -> row"; b: raw bytes
def read_key2row(b):                                     # msgpack map: 64-bit word hash -> row of the vector table
    # number formats of msgpack: type byte -> (format, length in bytes)
    F = {0xcc: (">B", 1), 0xcd: (">H", 2), 0xce: (">I", 4), 0xcf: (">Q", 8), 0xd0: (">b", 1), 0xd1: (">h", 2), 0xd2: (">i", 4), 0xd3: (">q", 8)}
    # FUNCTION one: read one number at position p; returns the number and the next position
    def one(p):
        # type byte
        t = b[p]
        # small positive number, stored in the type byte itself
        if t < 0x80: return t, p + 1
        # small negative number, stored in the type byte itself
        if t >= 0xe0: return t - 256, p + 1
        # format and length of a longer number
        f, k = F[t]
        # convert the bytes
        return struct.unpack(f, b[p + 1:p + 1 + k])[0], p + 1 + k
    # number of entries; position after the header; result
    n, p, out = struct.unpack(">I", b[1:5])[0], 5, {}
    # go through the entries
    for _ in range(n):
        # key, then value
        k, p = one(p); v, p = one(p); out[k] = v
    # dictionary hash -> row
    return out


# FUNCTION word_hash: the 64-bit number under which spaCy stores a word
def word_hash(s, seed=1):                                # MurmurHash64A, spaCy's word hash
    # bytes of the word; constants of the hash; 64-bit limit
    d = s.encode(); M = 0xc6a4a7935bd1e995; mask = 2**64 - 1
    # start value
    h = (seed ^ (len(d) * M)) & mask
    # blocks of 8 bytes
    for i in range(len(d) // 8):
        # read the block and multiply
        k = struct.unpack("<Q", d[8 * i:8 * i + 8])[0] * M & mask
        # mix it into the hash
        k ^= k >> 47; k = k * M & mask; h = (h ^ k) * M & mask
    # remaining bytes
    tail = d[8 * (len(d) // 8):]
    # mix them in as well
    if tail: h ^= int.from_bytes(tail, "little"); h = h * M & mask
    # final mixing
    h ^= h >> 47; h = h * M & mask
    # the hash
    return h ^ (h >> 47)


# FUNCTION main: build and save the word list; whl: spaCy package, wn: WordNet archive
def main(whl, wn):
    # open the package; helper that finds a file in it
    z = zipfile.ZipFile(whl); find = lambda e: next(n for n in z.namelist() if n.endswith("/vocab/" + e))
    # vector table and hash table
    V, rows = np.load(io.BytesIO(z.read(find("vectors")))), read_key2row(z.read(find("key2row")))
    # vector of a word, or None if it has none
    vec = lambda w: V[rows[word_hash(w)]] if rows.get(word_hash(w), -1) >= 0 else None
    # open WordNet; helper that reads one of its files as lines
    w = zipfile.ZipFile(wn); text = lambda f: w.read("wordnet/" + f).decode("latin-1").splitlines()
    first = {}                                           # lemma -> synset of its first noun sense
    # index file: one line per word
    for l in text("index.noun"):
        # skip the licence text; the first listed sense is the most frequent one
        if not l.startswith(" "): f = l.split(); first[f[0]] = f[6 + int(f[3])]
    up = {}                                              # synset -> hypernyms
    # data file: one line per meaning (synset)
    for l in text("data.noun"):
        # skip the licence text
        if l.startswith(" "): continue
        # number of words in the synset, position and number of its links
        f = l.split("|")[0].split(); nw = int(f[3], 16); q = 4 + 2 * nw; np_ = int(f[q])
        # keep the links to more general meanings
        up[f[0]] = [f[q + 2 + 4 * i] for i in range(np_) if f[q + 1 + 4 * i] in ("@", "@i")]
    # FUNCTION above: all more general meanings of s, including s
    def above(s):
        # already visited; still to visit
        seen, todo = set(), [s]
        # until nothing is left
        while todo:
            # take one
            t = todo.pop()
            # remember it and continue with what lies above it
            if t not in seen: seen.add(t); todo += up.get(t, [])
        # the set of meanings
        return seen
    count = {}                                           # corpus count of the first noun sense
    # frequency file
    for l in text("cntlist.rev"):
        # sense, its number, its count
        key, num, c = l.split()[:3]
        # "%1:" marks nouns; keep the count of sense 1
        if "%1:" in key and num == "1": count[key.split("%")[0]] = int(c)
    # the 15 category names and their vectors
    names = list(MIDDLE.values()) + list(LARGE); cat = np.array([vec(n) for n in names])
    # synset of each middle class; empty candidate lists
    root = {first[c]: n for c, n in MIDDLE.items()}; cand = {n: [] for n in MIDDLE.values()}
    # go through all nouns
    for lemma, s in first.items():
        # leave out category names, non-letters, words never seen in the corpus, words without a vector
        if lemma in names or not lemma.isalpha() or count.get(lemma, 0) < 1 or vec(lemma) is None: continue
        # middle classes that lie above this word
        hit = [n for r, n in root.items() if r in above(s)]
        # keep words that belong to exactly one class, with their frequency
        if len(hit) == 1: cand[hit[0]].append((-count[lemma], lemma))
    # vectors already used; words, classes and vectors that are kept
    used, W, M, X = [c for c in cat], [], [], []
    # class by class
    for n in cand:
        # number of words kept in this class
        kept = 0
        # most frequent first
        for _, lemma in sorted(cand[n]):
            # its vector
            v = vec(lemma)
            # at most 25 words, no repeated vectors
            if kept < 25 and not any(np.allclose(v, u) for u in used):
                # keep the word
                used.append(v); W.append(lemma); M.append(n); X.append(v); kept += 1
    # large class of every word
    L = [next(g for g, m in LARGE.items() if n in m) for n in M]
    # save everything
    np.savez("words_data.npz", words=np.array(W), middle=np.array(M), large=np.array(L), vec=np.array(X), category_names=np.array(names), category_vec=cat)
    # print the words of every class
    for n in cand: print(n, [a for a, b in zip(W, M) if b == n])
    # print the total
    print(len(W), "words")


# run from the command line
if __name__ == "__main__":
    # the two file names
    main(sys.argv[1], sys.argv[2])
