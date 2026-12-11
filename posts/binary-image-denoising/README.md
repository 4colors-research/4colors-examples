# When to use more than a graph cut for binary images

**Read the post:** [When to use more than a graph cut for binary images](https://4colors-research.com/insights/binary-image-denoising/?utm_source=github&utm_medium=examples&utm_campaign=binary-image-denoising&utm_content=readme-top) · **Docs:** [4colors Optimizer for QUBO](https://docs.4colors-research.com/qubo/?utm_source=github&utm_medium=examples&utm_campaign=binary-image-denoising&utm_content=readme-top)

A graph cut solves attractive binary image models exactly. Test whether your texture prior preserves that structure before choosing a QUBO solver. The scripts here count the pairs that reward disagreement in a striped image model before and after a relabeling, restore a small noisy striped image with one QUBO job, and compute the exact restoration of the smooth model with a graph cut.

## Setup

Start a free trial at [account.4colors-research.com](https://account.4colors-research.com/account/?utm_source=github&utm_medium=examples&utm_campaign=binary-image-denoising&utm_content=readme-setup) and copy your key, then:

```bash
pip install "fourcolors[optimizer]" networkx
export FOURCOLORS_API_KEY=...        # the key from your account page
```

## Run it

Outputs below are from one live run on 11 Dec 2026 with `fourcolors` 1.0.3. Answers from the service (solutions, objective values, compiled gate counts, timings) can vary from run to run; the checks the scripts print (valid, feasible, True) should not.

### 1. Check whether a relabeling removes the repulsive pairs

Rebuilds the pair signs of the 512 × 512 striped model and counts its neighbor pairs, repulsive pairs and frustrated 2 × 2 squares, before and after flipping every other column of the striped block. Plain Python; it calls nothing.

```bash
python relabel_check.py
```

Expected output:

```text
523264
(34176, 356)
(564, 356)
```

### 2. Solve the model as a QUBO

Builds a noisy 64 × 64 striped image, writes its energy as a QUBO with a stripe weight, and asks the service for a 1 s search. It prints the number of positive couplings, the energy of the restored image and the pixel error before and after.

```bash
python denoise_stripes.py
```

Expected output:

```text
992
-744
0.099609375
0.00390625
```

### 3. Check against a graph cut on the smooth model

Computes the exact minimum of the same image's smooth model (no stripe weight) with a minimum s-t cut in networkx, and checks that the decoded image has exactly that energy. Plain Python; it calls nothing.

```bash
python graph_cut_check.py
```

Expected output:

```text
19768
True
0.118408203125
```

## Run the unit tests

```bash
python -m pytest -q tests
```

The tests run each script with the service replaced by fixed, hand-written answers (the clean image, and an image with every pixel wrong) and call nothing: they check the counts the post reports, that the returned objective is the image energy, the pixel errors, the graph-cut check and the no-answer branch.
