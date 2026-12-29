"""Primordial power spectrum."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@jax.tree_util.register_dataclass
@dataclass
class Primordial:
    """Power spectrum of the curvature perturbations: a power law, the index n_s of which has a running alpha_s, that has a running beta_s."""
    A_s: jax.Array
    n_s: jax.Array
    alpha_s: jax.Array
    beta_s: jax.Array
    k_pivot: jax.Array  # in 1/Mpc

    @classmethod
    def compute(cls, params):
        """Read the parameters of the primordial power spectrum in the dictionary ``params``."""
        return cls(**{name: params[name] for name in ['A_s', 'n_s', 'alpha_s', 'beta_s', 'k_pivot']})

    def pk_k(self, k):
        """Primordial power spectrum, without units, at wavenumbers ``k`` (1/Mpc)."""
        lnk = jnp.log(k / self.k_pivot)
        return self.A_s * jnp.exp((self.n_s - 1. + self.alpha_s / 2. * lnk + self.beta_s / 6. * lnk**2) * lnk)
