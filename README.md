# MESH scaffold for clustering

What can the k-hot attractors of a MESH scaffold ([Sharma, Chandra & Fiete, 2022](https://arxiv.org/abs/2202.00159)) do for clustering?
One fixed scaffold and one error-correcting rule cluster without class labels. The number of active labels, k, controls how coarse the decoded pattern is.

## Model

```math
h = \mathrm{sgn}(W_{ps}s), \qquad g = \mathrm{Top}_k(W_{gp}h), \qquad h_g = \mathrm{sgn}(W_{pg}g), \qquad \hat{x} = \tfrac{1}{N_H}W_{sp}h_g
```

The encoder W_ps and the decoder W_sp learn from the same error; the scaffold weights W_pg and W_gp are fixed. In each round all samples are assigned first, then learned one by one:

```math
e = (s-\bar{s}) - \hat{x}, \qquad W_{sp} \leftarrow W_{sp} + \eta\, e\,h_g^{\top}, \qquad W_{ps} \leftarrow W_{ps} + \eta\, h_g\,e^{\top}
```

The input itself is not changed; the mean input is subtracted only in the learning rule.

## Files

| File | Content |
|---|---|
| `mesh_core.py` | The model (scaffold, attractor check, assign, decode, learning), data generators, measures. Start here. |
| `verify.py` | All experiments; prints the numbers and writes `results/*.json` |
| `make_figures.py` | Draws the figures into `figures/` from `results/` |
| `check_consistency.py` | Checks the model on a new computer or after a change |
| `make_words.py` | Rebuilds `words_data.npz` from spaCy vectors and WordNet; not needed otherwise |

## Run

```bash
pip install -r requirements.txt
python check_consistency.py                      # first: same result as on the reference computer?
python verify.py tree --seeds 1                  # quick look
python verify.py all --mnist path/to/MNIST/raw   # everything, 5 seeds; can take hours
python make_figures.py --mnist path/to/MNIST/raw
```

MNIST means the four unzipped idx files.

| `verify.py ...` | Question |
|---|---|
| `rules` | k = 1 on MNIST: which learning rule keeps all labels in use? |
| `soft` | k = 1, 2, 3 on MNIST: do shared labels reflect image similarity? |
| `tree` | 1,000 hierarchical patterns: which level is decoded at which k? |
| `load` | 100 to 3,000 patterns: effect of capacity |
| `labels`, `smalleta` | Are all labels used? Effect of the learning rate |
| `words`, `wordbase` | Nouns from WordNet: which level, and do category words come out? |

## Consistency

`train_round` is the written rule, sample by sample. `train_round_fast` solves the same updates in blocks and is used by default.
Two details matter for repeatable runs:

- Equal label scores occur in up to about 4% of samples; the lower index wins.
- Learning uses 64-bit numbers, because 32-bit rounding errors grow over many rounds.

`check_consistency.py` compares both versions and the stored `reference.json`; `--literal` compares the full training (slow).

## Data sources

`words_data.npz`: word vectors from the spaCy model `en_core_web_md` 3.7.1, classes from WordNet 3.0.
