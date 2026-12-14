# Physics-Based Machine Learning: course material

Hands-on notebooks, figures and data tools for the course **CPC 815:
Physics-based Machine Learning**, Civil Engineering Program (PEC), COPPE,
Federal University of Rio de Janeiro (UFRJ).

The repository accompanies the lecture notes

> R. M. Silva and A. L. G. A. Coutinho, *Physics-Based Machine Learning:
> Lecture Notes*. arXiv:2612.17513, 2026.
> [arxiv.org/abs/2612.17513](https://arxiv.org/abs/2612.17513)

The notes start from the weighted residual methods behind finite elements and
spectral methods, then build physics-informed neural networks (PINNs) and neural
operators (DeepONet, FNO) on that foundation. Section 7 of the notes is a set of
worked examples, and every one of them is a notebook here: the code, its saved
outputs, and the scripts that turn those outputs into the numbers, tables and
figures printed in the notes.

![The notebook-04 Helmholtz problem, never seen in training, predicted by the three operator networks of notebooks 06, 07 and 08](docs/images/operators.png)

*The 2D Helmholtz problem of notebook 04, predicted in one forward pass by a
DeepONet trained on solutions (06), a physics-informed DeepONet trained on the
equation alone (07) and a Fourier neural operator (08). Bottom row: the errors,
in the same colors and on a common scale; white is zero error.*

---

## What you will learn

The nine notebooks go from a one-dimensional curve fit to operator learning.
Each builds on the one before, so they are best worked through in order; with
little time, run 01, 02, 04 and 06.

| | Notebook | What it shows | Notes |
|---|---|---|---|
| 00 | [`jax_primer`](notebooks/00_jax_primer.ipynb) | JAX from scratch: `grad`, `vmap`, `jit`, random keys, pytrees, and the Flax + Optax training loop that every later notebook uses | 7.1 |
| 01 | [`toy_supervised`](notebooks/01_toy_supervised.ipynb) | Fitting sin(6x) from 8 samples: the loss goes to zero and the network learns the wrong function, an alias | 7.2 |
| 02 | [`toy_physics_informed`](notebooks/02_toy_physics_informed.ipynb) | The same 8 samples plus the equation: a first PINN, and how to weight the loss terms | 7.3 |
| 03 | [`toy_fourier_features`](notebooks/03_toy_fourier_features.ipynb) | A high-frequency solution: spectral bias, and Fourier features as the remedy | 7.4 |
| 04 | [`helmholtz_forward`](notebooks/04_helmholtz_forward.ipynb) | The 2D Helmholtz equation from the physics alone, and where a boundary penalty puts the error | 7.5 |
| 05 | [`helmholtz_inverse`](notebooks/05_helmholtz_inverse.ipynb) | The same problem with the wave number unknown, recovered from a fixed 8 × 8 grid of sensors; when sensors cannot identify it, and how noise is amplified | 7.6 |
| 06 | [`helmholtz_deeponet`](notebooks/06_helmholtz_deeponet.ipynb) | Learning the solution operator from solutions with a DeepONet, against a least-squares baseline and forcings outside the training family | 7.7 |
| 07 | [`helmholtz_pi_deeponet`](notebooks/07_helmholtz_pi_deeponet.ipynb) | The same operator learned from the equation alone, then refined for a single new forcing | 7.8 |
| 08 | [`helmholtz_fno`](notebooks/08_helmholtz_fno.ipynb) | A Fourier neural operator on grids, and how accurate it is on grids it was not trained on | 7.9 |

Every notebook runs on a laptop CPU. Notebooks 00 to 04 take about a minute or
less each, 05 about five minutes, 06 and 08 about ten minutes and 07 about fifteen (most of it repeating the training from two other initializations, which a flag switches off).

![Fourier features (notebook 03): plain network and Fourier features on a high-frequency solution, and the error against the feature scale](docs/images/toy_fourier.png)

![Inverse problem (notebook 05): the 8 x 8 sensor grid, the wave number recovered during training, and the error of the field](docs/images/helmholtz_inverse.png)

*Top: a plain network and Fourier features on a high-frequency solution, and the
error against the feature scale (notebook 03). Bottom: the inverse problem, with
the 8 × 8 sensor grid, the wave number recovered during training and the error
of the field (notebook 05).*

---

## Getting started

The course uses [`uv`](https://docs.astral.sh/uv/) to install Python and every
library at the exact versions used for the notes. Install `uv` once:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# or with Homebrew
brew install uv
```

(Windows and other options:
<https://docs.astral.sh/uv/getting-started/installation/>.) Then:

```bash
git clone https://github.com/romulomontalvao/pbml
cd pbml
uv sync                          # installs Python 3.12 and all libraries
uv run jupyter lab notebooks/    # opens the notebooks
```

No GPU is needed. Each notebook can also be opened on Google Colab, where its
first cell installs the libraries.

> **Why Python 3.12?** JAX needs at least 3.12, and Devito, used by the data
> toolkit below, does not yet build on newer versions. `uv` installs 3.12 for
> you.

---

## Reproducing the notes

Every number in Section 7 of the notes is generated from the saved runs, not
typed by hand:

```bash
uv run python scripts/run_all.py                         # rerun every notebook (about 20 min)
uv run python scripts/make_tables.py --out results.tex   # the numbers, as LaTeX macros
uv run python scripts/make_figures.py --out figures/     # the figures of Section 7
uv run pytest                                            # code, outputs and numbers agree
```

`run_all.py` executes each notebook in full and saves its outputs in the
`.ipynb` file and its headline numbers in
[`results/results.json`](results/results.json). The figures are drawn with
Matplotlib and [SciencePlots](https://github.com/garrettj403/SciencePlots) at
the exact text width and font of the notes, so they go in without rescaling
(`--format png` gives the copies shown on this page). A rerun on other hardware
gives slightly different numbers.

Each notebook is stored twice, kept in sync by
[jupytext](https://jupytext.readthedocs.io/): the `.py` file is the readable
source, and the `.ipynb` file holds the outputs. See
[`notebooks/README.md`](notebooks/README.md).

---

## Data toolkit for the assignments

`pbml-data` generates training data for the operator-learning assignments:
given a random input field, predict the corresponding solution field.

| Problem | Input field | Output field | Type | Solver |
|---|---|---|---|---|
| Elasticity (anti-plane shear) | Young's modulus `E(x, y)` | out-of-plane displacement `w(x, y)` | 2D, steady | Devito + conjugate gradient |
| CFD (viscous Burgers) | initial velocity `(u0, v0)(x, y)` | velocity `(u, v)(x, y, T)` | 2D + time | NumPy, explicit finite differences |

```bash
uv run pbml-generate elasticity --n-samples 500 --nx 64 --out data/elasticity_train.npz
uv run pbml-generate burgers    --n-samples 500 --nx 64 --out data/burgers_train.npz
```

![Elasticity: Young's modulus E(x, y) and displacement w(x, y) for two samples](figures/tutorial_elasticity_pairs.png)

Samplers for both kinds of network are included:

```python
import jax
from pbml_data.dataloader import load_dataset, FNOSampler, DeepONetSampler

data, meta = load_dataset("data/elasticity_train.npz")
q, u, x, y = data["q"], data["u"], data["x"], data["y"]

# FNO: random batches of whole (input, output) fields
batch = next(iter(FNOSampler(q, u, batch_size=20, rng_key=jax.random.PRNGKey(0))))

# DeepONet: random functions and random query points
batch = next(iter(DeepONetSampler(q, u, x, y, batch_size_f=64, batch_size_p=256,
                                  n_sensors=16, rng_key=jax.random.PRNGKey(0))))
```

The equations, the parameters of each generator, the file format and a complete
walkthrough (generate, plot, load, sample) are in
[`docs/tutorial.md`](docs/tutorial.md). Every parameter lives in a dataclass
(`ElasticityConfig`, `BurgersConfig`); `uv run pbml-generate <problem> --help`
lists the command-line flags.

---

## Repository layout

```
notebooks/        the nine notebooks (.py source + executed .ipynb)
results/          headline numbers and fields of the full runs
scripts/          rerun the notebooks; build the tables and figures of the notes
src/pbml_data/    data toolkit: random fields, solvers, generation, dataloaders, CLI
tests/            pytest suite: solvers, notebooks, numbers and figures
docs/             data tutorial; images for this page
figures/          example input/output pairs of the data toolkit
```

---

## Citing

If you use this material, please cite the notes:

```bibtex
@misc{silva_coutinho_pbml,
  author        = {R\^omulo M. Silva and Alvaro L. G. A. Coutinho},
  title         = {Physics-Based Machine Learning: Lecture Notes},
  year          = {2026},
  eprint        = {2612.17513},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.17513},
  url           = {https://arxiv.org/abs/2612.17513}
}
```

## Acknowledgements

The order of the JAX primer follows the JAX tutorial of the
[TRIPODS Winter School 2022](https://github.com/PredictiveIntelligenceLab/TRIPODS_Winter_School_2022);
its code is new. For a longer introduction to JAX and Flax, see Phillip Lippe's
[UvA Deep Learning Tutorials](https://uvadlc-notebooks.readthedocs.io/en/latest/).

## License

[MIT](LICENSE).
