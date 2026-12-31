# MESH scaffold for clustering

What can the k-hot attractors of a MESH scaffold ([Sharma, Chandra & Fiete, 2022](https://arxiv.org/abs/2202.00159)) do for clustering?
One fixed scaffold and one error-correcting rule cluster without class labels. The number of active labels, k, controls how coarse the decoded pattern is.

Results and open decisions on one page: [SUMMARY.md](SUMMARY.md).

## Model

```math
h = \mathrm{sgn}(W_{ps}s), \qquad g = \mathrm{Top}_k(W_{gp}h), \qquad h_g = \mathrm{sgn}(W_{pg}g), \qquad \hat{x} = \tfrac{1}{N_H}W_{sp}h_g
```

The encoder W_ps and the decoder W_sp learn from the same error; the scaffold weights W_pg and W_gp are fixed. In each round all samples are assigned first, then learned one by one:

```math
e = (s-\bar{s}) - \hat{x}, \qquad W_{sp} \leftarrow W_{sp} + \eta\, e\,h_g^{\top}, \qquad W_{ps} \leftarrow W_{ps} + \eta\, h_g\,e^{\top}
```

This is the default, `rule="learn-mean"`. It is one of three candidates.

## Candidate base models

The choice between them is open. They share everything except one step. With the pattern stored for label j written as M_j = W_ps^T p_j / N_H, the score of label j is

```math
M_j\cdot s = M_j\cdot(s-\bar{s}) + M_j\cdot\bar{s}
```

The second term is the same for every input, so it favours some labels for all samples. It is large when the inputs share a large part, such as the black background of MNIST. Each candidate reduces it with exactly one mechanism:

| `rule=` | Mechanism | Motivation | What remains |
|---|---|---|---|
| `"input-mean"` | the input layer sends s - mean(s), in assignment and learning | input neurons adapt to their own average activity | nothing: the second term is absent. The input itself is changed |
| `"learn-mean"` | the input is s; learning stores s - mean(s) | covariance rule: a synapse stores deviations from the average | M_j . mean(s) is reduced but not 0 |
| `"balance"` | the input is s and learning stores s; every hidden unit lowers its own average input | homeostasis of single neurons; the mean input is never computed | small, set by the balance of two weight changes |
| `"none"` | control without any mechanism | shows why one is needed | everything |

The extra term of `"balance"`, with u = W_ps s and its running average over about tau samples:

```math
\Delta W_{ps} = \eta\,h_g\,e^{\top} - \lambda\,\bar{u}\,s^{\top}, \qquad e = s-\hat{x}, \qquad \lambda = 0.005/N_s,\ \tau = 100
```

`python verify.py candidates` compares them on MNIST, hierarchical data, unrelated classes and words.

## Files

| File | Content |
|---|---|
| `mesh_core.py` | The model (scaffold, attractor check, assign, decode, learning), data generators, measures. Start here. |
| `verify.py` | All experiments, for the candidate chosen with `--rule`; prints the numbers and writes `results/<experiment>_<rule>.json` |
| `word_relations.py` | How category words such as "food" relate to the words below them, what they have beyond the average of these words, and why the network does not return them |
| `make_figures.py` | Draws the figures that compare the three candidates into `figures/` (each with and without its caption) |
| `soft_scores.py` | Scores for overlapping labels (k > 1): definitions, theory against constructed data, figure 12 |
| `prototypes.py` | What does one label stand for, at k = 1 and k = 3? Figure 13 |
| `capacity.py` | How many patterns can be recalled? Comparison with the pseudoinverse of the MESH paper, figure 14 |
| `word_levels.py` | Names of large classes at k = 1, of middle classes at k = 2, words at k = 3, with class names given in training: figure 15 |
| `level_data.py` | Every level of a hierarchy trained with its own k, without class information, and standard k-means on the same tree: figure 17 |
| `capacity_loss.py` | Critical number of hidden units, cliff test, causes of the capacity loss, training in two phases: figure 16 |
| `alternate.py` | Does training converge? Usual against alternating training, Hopfield control: figure 18; training without the pseudoinverse: figure 23 |
| `shared_features.py` | Is a shared label a shared feature? Ours, the original MESH and standard k-means on MNIST, Fashion-MNIST, Omniglot and dSprites: figures 19 to 22 |
| `soft_kmeans.py` | Published soft and overlapping versions of k-means (k-means-C', soft k-means, fuzzy c-means, OKM, NEO-K-Means) against our model: figures 24 and 25 |
| `memory_prototype.py` | Why the decoder learns slowly, and whether one network can return stored patterns and prototypes at different k: figure 26 |
| `plasticity.py` | **Main result**: which plasticity rule gives memory at k = 8 and prototypes at k = 1, scaling with N and N_H, similarity: figures 27 to 29 |
| `check_consistency.py` | Checks the model on a new computer or after a change |
| `make_words.py` | Rebuilds `words_data.npz` from spaCy vectors and WordNet; not needed otherwise |

## Run

```bash
pip install -r requirements.txt
python check_consistency.py                      # first: same result as on the reference computer?
python verify.py tree --seeds 1                  # quick look
# everything for the three candidates, 3 seeds: about 4 hours on two processor cores
for r in input-mean learn-mean balance; do
  for x in rules soft tree load labels smalleta words krange; do python verify.py $x --rule $r --seeds 3 --mnist path/to/MNIST/raw; done
done
python word_relations.py en_core_web_md-3.7.1-py3-none-any.whl wordnet.zip
python make_figures.py --mnist path/to/MNIST/raw
# separate questions, each with its own figure
python soft_scores.py
python prototypes.py --mnist path/to/MNIST/raw
python word_levels.py
for x in "curve --data random" "curve --data mnist" "labels --data random" "labels --data mnist" size large settle figure; do python capacity.py $x --mnist path/to/MNIST/raw; done   # about 2.5 hours
python level_data.py && python level_data.py figure
# about 1.5 hours; needs the results of capacity.py
for x in scaffold "loss --data random" "loss --data mnist" noise units figure; do python capacity_loss.py $x --mnist path/to/MNIST/raw; done
python alternate.py --mnist path/to/MNIST/raw && python alternate.py figure      # about 15 minutes
# the data sets are cloned from GitHub, see the head of the file; about 10 minutes
for x in run figure; do python shared_features.py $x --mnist path/to/MNIST/raw --data path/to/clones; done
python soft_kmeans.py check
for x in run figure; do python soft_kmeans.py $x --mnist path/to/MNIST/raw --data path/to/clones; done      # about 10 minutes
python memory_prototype.py run --mnist path/to/MNIST/raw && python memory_prototype.py given && python memory_prototype.py figure      # about 8 minutes
python plasticity.py check && python plasticity.py rules && python plasticity.py scaling --mnist path/to/MNIST/raw && python plasticity.py figure --mnist path/to/MNIST/raw      # about 2 hours
```

Every function and every line of code is commented; the comment stands above or beside the line it explains.
MNIST means the four unzipped idx files.

| `verify.py ...` | Question |
|---|---|
| `rules` | k = 1 on MNIST: which learning rule finds the digits best? With k-means as reference |
| `soft` | k = 1, 2, 3 on MNIST: do shared labels reflect image similarity? |
| `tree` | 1,000 hierarchical patterns: which level is decoded at which k? |
| `load` | 100 to 3,000 patterns: effect of capacity |
| `labels`, `smalleta` | Are only the needed labels used? Effect of the learning rate |
| `krange` | k from 1 to 8: does a larger range of k give more levels? Is the readout only an average? |
| `candidates` | The three candidate rules and the control on every kind of data |
| `words`, `wordbase` | Nouns from WordNet: which level, and do category words come out? |

## Scores

| Score | Meaning |
|---|---|
| AMI | adjusted mutual information between clusters and true classes: 1 = identical, 0 = chance. Splitting and merging classes both lower it |
| ARI | adjusted Rand index: the same idea, counted over pairs of samples |
| Silhouette | needs no classes: is a sample closer to its own cluster than to the next one? -1 to 1 |

For k > 1, `soft_scores.py` has versions of AMI and ARI that count shared labels, and a rank correlation with its largest possible value.
In `verify.py` a sample's cluster is its set of active labels. Using fewer labels than available is not a fault: what counts is agreement with the classes.

## Consistency

`train_round` is the written rule, sample by sample. `train_round_fast` solves the same updates in blocks and is used by default.
Two details matter for repeatable runs:

- Equal label scores occur in up to about 4% of samples; the lower index wins.
- Learning uses 64-bit numbers, because 32-bit rounding errors grow over many rounds.

`check_consistency.py` compares both versions and the stored `reference.json`; `--literal` compares the full training (slow).

## Data sources

`words_data.npz`: word vectors from the spaCy model `en_core_web_md` 3.7.1, classes from WordNet 3.0.
