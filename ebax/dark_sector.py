"""Cold dark matter that interacts with dark energy, and decays of cold dark matter and massive neutrinos to dark radiation."""
import jax.numpy as jnp
import numpy as np

from . import constants
from .grid import LNA, MOMENTUM_NODES, cumulative_integral

BARN_PER_GEV = 1e-28 * constants.light**2 / (1e9 * constants.electronvolt)  # in m^2 / kg


def exchange(params, cdm, dark_energy, inertia_dark):
    """Densities of cold dark matter and dark energy (4 pi G a^2 rho) when dark energy gives ``dark_exchange`` times its density to cold dark matter, per unit of ln(a).

    cdm, dark_energy, inertia_dark : those without exchange. The densities today are the same.
    """
    decrease = jnp.exp(-params['dark_exchange'] * LNA)
    dark_energy, inertia_dark = decrease * dark_energy, decrease * inertia_dark
    gained = params['dark_exchange'] * cumulative_integral(dark_energy * np.exp(LNA))  # times a, for matter
    return cdm + (gained - gained[-1]) * np.exp(-LNA), dark_energy, inertia_dark


def interaction(params, background):
    """Columns of include/ebax/columns.h for an exchange of energy, and for the scattering of cold dark matter on dark energy with the cross section ``xi_ds`` per unit of mass, in b / GeV
    (Simpson 2010).

    The energy received by cold dark matter has no velocity relative to it. In its frame, it is the same everywhere: dark energy is as smooth as a cosmological constant.
    """
    aH, densities = background.aH, background.densities
    # from 4 pi G a^2 (rho + p) to the rate of scattering in conformal time, in 1/Mpc
    rate = params['xi_ds'] * BARN_PER_GEV * constants.critical_density * constants.megaparsec / (1.5 * (1e5 / constants.light)**2) * np.exp(-LNA)
    return {'FLUX_CDM': densities['cdm'] / aH, 'DARK_DRAG': rate * background.inertia_dark / aH, 'DARK_PUSH': rate,
            'DARK_EXCHANGE': params['dark_exchange'] * densities['dark_energy'] / densities['cdm']}, {}


def _emission_multipoles(velocity):
    """Multipoles 0 to 2 of the energy emitted by a particle that decays to massless ones, with the same probability in all directions in its frame."""
    return 1., velocity, 2.5 - 1.5 / velocity**2 + 1.5 * (1. - velocity**2)**2 * jnp.arctanh(velocity) / velocity**3


class Decays:
    """Decays to massless particles, of a fraction ``decay_fraction`` of cold dark matter at the rate ``decay_rate``, and of massive neutrinos at the rate ``decay_rate_ncdm``, in km/s/Mpc.

    omega_cdm is what the density of cold dark matter would be today without decays. Particles of momentum q decay at a rate proportional to their mass over their energy.

    params : cosmological parameters.
    cdm, density_species : 4 pi G a^2 rho of cold dark matter without decays, and of one species of massless neutrinos.
    massive_neutrinos : those without decays.
    """
    NITERATIONS = 8

    def __init__(self, params, cdm, density_species, massive_neutrinos):
        self.cdm, self.density_species, self.massive_neutrinos = cdm, density_species, massive_neutrinos
        self.rate_cdm, self.rate_neutrinos = (params[name] * 1e3 / constants.light for name in ['decay_rate', 'decay_rate_ncdm'])
        self.fraction = params['decay_fraction']

    def survival(self, aH, momentum):
        """Fraction of massive neutrinos of this momentum that did not decay, as a function of ln(a), and the derivative of its logarithm with respect to that of the momentum."""
        mass = self.massive_neutrinos.mass
        energy = jnp.sqrt(momentum**2 + mass**2)
        age, slope = (self.rate_neutrinos * cumulative_integral(np.exp(LNA) / aH * values) for values in [mass / energy, mass * momentum**2 / energy**3])
        return jnp.exp(-age), slope

    def densities(self, aH):
        """4 pi G a^2 rho of cold dark matter, and of dark radiation relative to one species of massless neutrinos; massive neutrinos."""
        decayed = self.fraction * jnp.exp(-self.rate_cdm * cumulative_integral(np.exp(LNA) / aH))
        self.emission_cdm = self.rate_cdm * np.exp(LNA) / aH * decayed * self.cdm / self.density_species
        massive = self.massive_neutrinos
        survival = self.survival(aH, MOMENTUM_NODES[:, None])[0]
        emission = self.rate_neutrinos * np.exp(LNA) / aH * massive.density_massless / self.density_species * massive.mass * (massive.average @ survival)
        return self.cdm * (1. - self.fraction + decayed), cumulative_integral(self.emission_cdm + emission), massive.replace_survival(survival)

    def columns(self, aH, dark_radiation, nodes, weights):
        """Columns of include/ebax/columns.h. nodes, weights : quadrature over the momentum for the perturbations of massive neutrinos."""
        density, mass = self.density_species, self.massive_neutrinos.mass
        columns = {'DENSITY_DARK_RADIATION': density / aH**2, 'FLUX_DARK_RADIATION': density / aH, 'DARK_RADIATION': dark_radiation, 'EMISSION_CDM': self.emission_cdm}
        for suffix, node, weight in zip(['', '_2', '_3'], nodes, weights):
            survival, slope = self.survival(aH, node)
            emission = self.rate_neutrinos * np.exp(LNA) / aH * self.massive_neutrinos.density_massless / density * weight * mass / node * survival
            columns |= {f'SURVIVAL{suffix}': survival, f'RESPONSE_MASSIVE{suffix}': 1. - slope * (1. + np.exp(-node)) / node}
            for name, multipole in zip(['', '_FLUX', '_STRESS'], _emission_multipoles(node / jnp.sqrt(node**2 + mass**2))): columns[f'EMISSION{name}{suffix}'] = emission * multipole
        return columns
