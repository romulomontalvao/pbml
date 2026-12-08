"""Parametric PDE data generators for the Physics-based ML course.

Two problems, both "operator learning" tasks (random input field -> solution
field):

- :mod:`pbml_data.elasticity` : 2D heterogeneous linear elasticity (steady),
  solved with Devito. Input = Young's modulus field, output = displacement.
- :mod:`pbml_data.burgers`     : 2D viscous Burgers (time-dependent), solved
  with NumPy. Input = initial velocity, output = velocity at a later time.

Use :mod:`pbml_data.generate` to batch-generate ``.npz`` datasets and
:mod:`pbml_data.dataloader` to load and sample them in the style of the course
notebooks (JAX).
"""

from .burgers import BurgersConfig, solve_burgers
from .elasticity import ElasticityConfig, solve_elasticity
from .generate import (
    generate_burgers_dataset,
    generate_elasticity_dataset,
    save_dataset,
)

__version__ = "0.1.0"

__all__ = [
    "BurgersConfig",
    "ElasticityConfig",
    "solve_burgers",
    "solve_elasticity",
    "generate_burgers_dataset",
    "generate_elasticity_dataset",
    "save_dataset",
    "__version__",
]
