# RNA folding as a binary stem-selection problem

**Read the post:** [RNA folding as a binary stem-selection problem](https://4colors-research.com/insights/binary-rna-stem-selection/?utm_source=github&utm_medium=examples&utm_campaign=binary-rna-stem-selection&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=binary-rna-stem-selection&utm_content=readme-top)

An optimal energy is not necessarily the right RNA structure. Separate the stem-selection search from the model that scores base pairs. The code here builds the stem-selection model of Fox et al. (2022) for three hand-made candidate stems, solves it with the shared-base rule as exact rows and in the authors' penalty form under both coupling conventions, and scores each answer against a reference structure.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=binary-rna-stem-selection&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]"
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Stem selection: exact rows, then the penalty form in both conventions

The post's two code blocks are fragments of one program (step 2 reuses the stems, coefficients and `coupling` from step 1), so they sit in one script, verbatim and in post order. It builds one binary variable per stem, sends the shared-base rule as exact rows and checks the answer locally with `model.feasible`, then solves the penalty form under the code and printed coupling conventions, asserts that no base is used twice, and prints each prediction's F1 against the reference pairs.

```bash
python stem_selection.py
```

Expected output:

```text
finished
[1, 2]
-28
{'m': 9, 'feasible': True, 'rows_checked': 9, 'rows_violated': 0}
True
code [1, 2] -28
0.0
printed [0] -25
1.0
```

## Run the unit tests

```bash
python -m pytest -q tests
```

`tests/test_snippets.py` runs `stem_selection.py` end to end and checks the coefficients and rows against values worked by hand, the printed lines for a valid answer, that both checks reject an answer that uses a base twice, and the no-answer branch. The tests feed fixed, hand-written answers and call nothing.

## More scripts in this folder

These scripts come from an earlier version of the post and still run; they build the model from a sequence's candidate stems, solve it, and referee the answers with an exact branch and bound.

### What you will learn

- How an RNA sequence becomes candidate stems, and stems become QUBO variables (one per stem).
- How the paper's energy (stacking reward, average stem length, a softer reward for crossing stems) becomes one
  integer matrix.
- How to replace the paper's "infinite penalty" for overlapping stems with exact rows, one per shared base, so no
  penalty weight is needed and every constrained answer is checked.
- How to referee the answers: an exact branch and bound proves the optimum on small cases, and the script says
  plainly when it gives up.

### The model

A stem m = (i, j, k) is k stacked pairs (i, j), (i+1, j−1), …, (i+k−1, j−k+1), each A-U, G-C or G-U. As in the
paper, every stem of at least 3 pairs is a candidate, sub-stems included, and a hairpin loop keeps at least 2
unpaired bases. Variable q_m is 1 when stem m is chosen. The paper's Eq 13 is

```
H(q) = sum_m [ c_L (k_m^2 - 2 k_m mu + mu^2) - c_B k_m^2 ] q_m  -  sum_{m<n} c_B k_m k_n delta_mn q_m q_n
```

with mu the length of the longest candidate stem, delta_mn = c_P when stems m and n cross (a pseudoknot) and 1
otherwise, and c_B = 1, c_L = 10, c_P = 0.5, the paper's values. The c_L term pulls the chosen stems toward the
longest possible length; the quadratic term rewards stems that can coexist, crossing ones at half weight.

The paper forbids two stems that share a base with an infinite penalty.

"Two stems overlap" means exactly "they share a base", so one row per base, Σ q_m ≤ 1 over the stems that use it,
admits exactly the same structures as one "not both" row q_m + q_n ≤ 1 per overlapping pair, with far fewer rows.
`--rows pairs` sends the literal pairwise form instead; the tests check that both admit exactly the
non-overlapping sets.

Two details keep the numbers exact. With c_P = 0.5 the energy has halves, so the model holds 2H and every
coefficient is an integer; scripts report H. And the quadratic term is written only for stems that do not overlap:
an overlapping pair can never both be chosen, so its term never counts in a feasible answer.

### Data

- The paper's worked example, GGAAGCAAACAUCCCUGU (18 nt; Fox et al. 2022).
- Seeded random sequences (`rna.random_sequence(length, seed)`) at 30, 45 and 60 nt, the size range of the hardware
  studies. Random sequences fold into nothing biological; they are test inputs for the QUBO with a known size.
- Your own: `--fasta my.fasta` or `--sequence ACGU...`. Use sequences whose terms you have checked. Nothing is
  downloaded.

### Setup

Install the client and the extra packages these scripts use, and point the client at the key:

```bash
pip install "fourcolors[optimizer]" numpy matplotlib
export FOURCOLORS_KEY_FILE=/path/to/key-file   # or FOURCOLORS_API_KEY=<your trial key>
```

### Step 1: the paper's example

```bash
python run.py --out runs/example --example --time-limit 1 --seeds 1
```

The script lists the candidate stems, computes the exact optimum, solves once through the API, and re-scores the returned answer.

### Step 2: the hardware-study sizes, refereed

```bash
python run.py --out runs/rand --lengths 30 45 60 --instances 1 2 3 4 5 --time-limit 1 --seeds 1 2 3
```

Fifteen random sequences, three solver seeds each. For each sequence the exact reference is a branch and bound over
sets of compatible stems: every quadratic term is negative or zero, which gives a simple valid lower bound, and the
search stops at `--exact-max-nodes` (2 million by default). If it stops, the row says `gave_up`, the instance gets no
gap, and the post does not call anything optimal for it.

### Step 3: plot

```bash
python plot.py runs/example runs/rand --out figures
```

### Run the unit tests

```bash
python -m pytest -q tests      # unit tests of the model code; they do not call the service
```

The tests check the stem enumerator on hand-worked hairpins (loop length and G-U pairs included), the overlap and
crossing tests, the model's energy against Eq 13 on every feasible assignment of a small case, that both row forms
admit exactly the non-overlapping stem sets, the exact branch and bound against brute force, the dot-bracket
writer with a pseudoknot, the FASTA reader, and the run and plot scripts on fixed hand-made answers.
