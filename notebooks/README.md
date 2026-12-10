# Hands-on notebooks

The notebooks follow Section 7 of the companion notes. Each builds on the one
before, usually by changing one ingredient, so work through them in order;
notebooks 04 and 08 change several things at once, and say so at their start.

| Notes | Notebook | What it shows |
|---|---|---|
| 7.1 | `00_jax_primer` | JAX basics: `grad`, `vmap`, `jit`, random keys, pytrees, and the training skeleton used by all the others |
| 7.2 | `01_toy_supervised` | Fitting $\sin(6x)$ from 8 measurements: the network learns an alias |
| 7.3 | `02_toy_physics_informed` | The same measurements plus the equation: a PINN |
| 7.4 | `03_toy_fourier_features` | $\sin(30x)$: spectral bias, and Fourier features as the remedy |
| 7.5 | `04_helmholtz_forward` | 2D Helmholtz equation, forward problem, from the physics alone |
| 7.6 | `05_helmholtz_inverse` | The same, with $k^2$ unknown, from 64 fixed sensors |
| 7.7 | `06_helmholtz_deeponet` | Learning the solution operator from solutions: DeepONet |
| 7.8 | `07_helmholtz_pi_deeponet` | Learning it from the equation alone: physics-informed DeepONet |
| 7.9 | `08_helmholtz_fno` | Learning it on grids: Fourier neural operator, and other resolutions |

## Running

From the repository root:

```bash
uv sync
uv run jupyter lab notebooks/
```

Everything runs on a laptop CPU. Notebooks 00 to 04 take about a minute or less
each, 05 about five minutes, 06 and 08 about ten minutes and 07 about fifteen (most of it repeating the training from two other initializations, which a flag switches off). Each notebook can also be opened on Google Colab, where its first cell
installs the libraries.

## Files

Each notebook is stored twice, kept in sync by
[jupytext](https://jupytext.readthedocs.io/): the `.py` file is the source (easy
to read and to compare between versions), and the `.ipynb` file holds the saved
outputs of the full run. If you edit one in Jupyter, the other is updated when
you save.

`scripts/run_all.py` reruns every notebook and collects the numbers quoted in
the notes into `results/results.json`; `scripts/make_tables.py` and
`scripts/make_figures.py` turn them into the LaTeX macros and the figures of
the notes.
