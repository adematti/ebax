"""Expansion of the universe.

Species have the names of cosmoprimo and CLASS: 'cdm' for cold dark matter, 'b' for baryons, 'g' for photons, 'ur' for massless neutrinos, 'ncdm' for massive ones, 'de' for dark energy,
'dr' for the dark radiation that decays make, and 'scf' for the scalar field of early dark energy.
"""
from dataclasses import dataclass, field, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import constants, dark_sector, growth, scalar_field, solvers
from .grid import LNA, cumulative_integral
from .interpolation import interpolate
from .models import MODELS


def momentum_quadrature(size):
    """Gauss quadrature for averages over the momentum q of neutrinos, in units of their temperature, with the weight q^2 / (exp(q) + 1)."""
    fine, weights = np.polynomial.legendre.leggauss(400)
    fine, weights = 25. * (fine + 1.), 25. * weights
    measure = weights * fine**2 / (np.exp(fine) + 1.)
    # the nodes are the eigenvalues of the matrix of the recurrence between orthogonal polynomials
    polynomials = [np.zeros_like(fine), np.ones_like(fine) / np.sqrt(measure.sum())]
    diagonal, beside = [], [0.]
    for _ in range(size):
        diagonal.append(np.sum(measure * fine * polynomials[-1]**2))
        following = (fine - diagonal[-1]) * polynomials[-1] - beside[-1] * polynomials[-2]
        beside.append(np.sqrt(np.sum(measure * following**2)))
        polynomials.append(following / beside[-1])
    nodes, vectors = np.linalg.eigh(np.diag(diagonal) + np.diag(beside[1:-1], 1) + np.diag(beside[1:-1], -1))
    return nodes, vectors[0]**2


@jax.tree_util.register_dataclass
@dataclass
class MassiveNeutrinos:
    """Massive neutrinos, as functions of ln(a) on the grid :data:`grid.LNA`."""
    nodes, weights = momentum_quadrature(16)  # their density is accurate to 3e-6 at any mass
    average = weights / np.sum(weights * nodes)

    mass: jax.Array  # times a, in units of their temperature today
    density_massless: jax.Array  # what 4 pi G a^2 rho would be without mass, in 1/Mpc^2
    relative_density: jax.Array  # rho, relative to the density without mass
    relative_pressure: jax.Array  # p, relative to the density without mass

    @classmethod
    def compute(cls, mass, density_massless, survival=1.):
        """``survival`` is the fraction that did not decay, for each momentum of ``MassiveNeutrinos.nodes``."""
        energy = jnp.sqrt(cls.nodes[:, None]**2 + mass**2)
        return cls(mass=mass, density_massless=density_massless, relative_density=cls.average @ (survival * energy),
                   relative_pressure=cls.average * cls.nodes**2 / 3. @ (survival / energy))

    @property
    def density(self):
        """4 pi G a^2 rho, in 1/Mpc^2."""
        return self.density_massless * self.relative_density

    @property
    def pressure(self):
        """4 pi G a^2 p, in 1/Mpc^2."""
        return self.density_massless * self.relative_pressure


@jax.tree_util.register_dataclass
@dataclass
class Background:
    """Expansion: attributes are functions of ln(a) on the grid :data:`grid.LNA`, and methods are functions of redshift, a number or an array. Lengths are in Mpc.

    The diagnostics depend on the model:

    - 'violation' : by how much the theory is outside the domain where its perturbations have a solution, 0 inside. Outside, the coefficients are those of another theory, inside.
    - 'quasi_static' : strength of gravity well inside the horizon, see :mod:`gravity`.
    - 'kinetic', 'sound_speed2' : for Horndeski gravity, positive for stable theories.
    - 'mass', 'scale' : those of the potential of early dark energy, see :mod:`scalar_field`.
    """
    aH: jax.Array  # conformal Hubble rate, in 1/Mpc
    tau: jax.Array  # conformal time, in Mpc
    densities: dict  # 4 pi G a^2 rho of each species, in 1/Mpc^2
    rho_plus_p: jax.Array  # 4 pi G a^2 (rho + p) of everything but dark energy, in 1/Mpc^2
    rho_plus_p_de: jax.Array  # the same for dark energy
    curvature: jax.Array  # K, in 1/Mpc^2
    model: str = field(metadata={'static': True})
    massive_neutrinos: MassiveNeutrinos = None  # None for the model 'minimal'
    coefficients: dict = field(default_factory=dict)  # those of the perturbations that are specific to the model, see include/ebax/content.h
    diagnostics: dict = field(default_factory=dict)

    @classmethod
    def compute(cls, params, model):
        """Compute the expansion.

        Parameters
        ----------
        params : dict
            All those of ``MODELS[model].params``.
        model : str
            One of :data:`models.MODELS`.
        """
        scale_factor = np.exp(LNA)
        unit = 1.5 * constants.hubble**2  # 4 pi G a^2 rho = unit * omega * a^2, for a density rho = omega * constants.critical_density
        curvature = -2. / 3. * unit * params.get('omega_k', 0.)

        # Cold dark matter, baryons, photons and neutrinos. density_species is that of one massless neutrino in N_eff.
        omega_g = 4. * constants.stefan_boltzmann * params['T_cmb']**4 / constants.light**3 / constants.critical_density
        species, density_species = params['N_eff'], unit * omega_g * 7. / 8. * (4. / 11.)**(4. / 3.) / scale_factor**2
        massive_neutrinos = None
        if 'm_ncdm' in params:
            massive_species = params['N_ncdm'] * params['T_ncdm_over_cmb']**4 / (4. / 11.)**(4. / 3.)
            species = species - massive_species
            mass = params['m_ncdm'] * constants.electronvolt / (constants.boltzmann * params['T_ncdm_over_cmb'] * params['T_cmb']) * scale_factor
            massive_neutrinos = MassiveNeutrinos.compute(mass, massive_species * density_species)
        densities = {'cdm': unit * params['omega_cdm'] / scale_factor, 'b': unit * params['omega_b'] / scale_factor, 'g': unit * omega_g / scale_factor**2, 'ur': species * density_species}
        if massive_neutrinos is not None: densities['ncdm'] = massive_neutrinos.density

        # Dark energy: density relative to today, and its derivative with respect to ln(a)
        de_ratio, de_slope = jnp.ones_like(LNA), jnp.zeros_like(LNA)
        if model != 'minimal':
            de_ratio, de_slope = jax.jvp(partial(MODELS[model].dark_energy, params), (jnp.asarray(LNA),), (jnp.ones_like(LNA),))

        def hubble_rate(densities): return jnp.sqrt(2. / 3. * sum(densities.values()) - curvature)

        def add_dark_energy(densities):
            """Densities with that of dark energy, such that h is the Hubble parameter today, and 4 pi G a^2 (rho + p) of dark energy, from the conservation of its energy."""
            today = (unit * params['h']**2 + 1.5 * curvature - sum(density[-1] for density in densities.values())) * scale_factor**2
            return densities | {'de': today * de_ratio}, -today * de_slope / 3.

        without_de = densities
        densities, rho_plus_p_de = add_dark_energy(without_de)
        aH = hubble_rate(densities)
        coefficients, diagnostics = {}, {}

        if 'dark_exchange' in params:
            # Fixed point: each species gives or receives what the other one, and the expansion, had at the previous iteration
            uncoupled = densities
            for _ in range(dark_sector.Exchange.NITERATIONS):
                cdm, coupled_ratio = dark_sector.Exchange(params, aH).densities(densities['cdm'], densities['de'], uncoupled['cdm'], uncoupled['de'])
                # cold dark matter that receives energy must have had some before: the theory is outside its domain of validity below 1% of baryons
                shortage = jnp.max(0.01 - cdm / densities['b'])
                densities = densities | {'cdm': jnp.maximum(cdm, 0.01 * densities['b']), 'de': coupled_ratio * uncoupled['de']}
                aH = hubble_rate(densities)
            rho_plus_p_de = coupled_ratio * rho_plus_p_de
            diagnostics['violation'] = jnp.maximum(shortage, 0.)

        if 'decay_rate' in params:
            # Fixed point: decays depend on the age of the universe, hence on the expansion, that they change little
            decays = dark_sector.Decays(params, densities['cdm'], density_species, massive_neutrinos)
            for _ in range(decays.NITERATIONS):
                cdm, dark_radiation, massive_neutrinos, emission_cdm = decays.densities(aH)
                densities, rho_plus_p_de = add_dark_energy(without_de | {'cdm': cdm, 'ncdm': massive_neutrinos.density, 'dr': dark_radiation * density_species})
                aH = hubble_rate(densities)
            solver = solvers.CONTENTS['decaying']
            coefficients = decays.coefficients(aH, dark_radiation, emission_cdm, solver.MOMENTUM_NODES, solver.MOMENTUM_WEIGHTS)

        rho_plus_p = densities['cdm'] + densities['b'] + 4. / 3. * sum(densities.get(name, 0.) for name in ['g', 'ur', 'dr'])
        if massive_neutrinos is not None:
            rho_plus_p = rho_plus_p + massive_neutrinos.density_massless * (massive_neutrinos.relative_density + massive_neutrinos.relative_pressure)
        if 'f_ede' in params:
            densities, rho_plus_p, rho_plus_p_de, aH, coefficients, diagnostics = scalar_field.compute(params, densities, rho_plus_p, rho_plus_p_de)

        # radiation domination before the start of the grid
        tau = 1. / aH[0] + cumulative_integral(1. / aH)
        background = cls(aH=aH, tau=tau, densities=densities, rho_plus_p=rho_plus_p, rho_plus_p_de=rho_plus_p_de, curvature=curvature, model=model, massive_neutrinos=massive_neutrinos,
                         coefficients=coefficients, diagnostics=diagnostics)
        if MODELS[model].coefficients is not None:
            coefficients, diagnostics = MODELS[model].coefficients(params, background)
            background = replace(background, coefficients=coefficients, diagnostics=background.diagnostics | diagnostics)
        return background

    @property
    def solver(self):
        """Name of the solver of the perturbations, in ``solvers.CONTENTS``."""
        return MODELS[self.model].solver

    @property
    def Omega_de(self):
        """Density of dark energy, relative to the total."""
        return self.densities['de'] / sum(self.densities.values())

    @property
    def growth_coefficients(self):
        """Functions (friction, attraction, dilution) of ln(a), of shape (3, len(LNA)), of the growth of cold dark matter and baryons, as a single fluid well inside the horizon:

        delta' = -theta - dilution delta, theta' = -friction theta - attraction mu delta, where theta is the divergence of the velocity divided by aH.

        The friction is 2 + H' / H, the attraction 3/2 of the fraction of the density that they make, and the dilution comes from the energy that they receive from dark energy. The scattering of
        cold dark matter on dark energy is added to the friction, times the fraction of cold dark matter. mu is the strength of gravity.
        """
        density_cb = self.densities['cdm'] + self.densities['b']
        fraction_cdm = self.densities['cdm'] / density_cb
        friction = 2. - (self.rho_plus_p + self.rho_plus_p_de - self.curvature) / self.aH**2 + fraction_cdm * self.coefficients.get('DARK_DRAG', 0.)
        dilution = fraction_cdm * self.coefficients.get('DARK_EXCHANGE', jnp.zeros_like(LNA))
        return jnp.stack([friction, density_cb / self.aH**2, dilution])

    def at_z(self, z, values):
        """Interpolate at redshift ``z`` a function of ln(a) on the grid."""
        return interpolate(-jnp.log1p(jnp.asarray(z, dtype='f8')), LNA, values)

    def efunc(self, z):
        """Hubble rate, relative to today."""
        return (1. + jnp.asarray(z)) * self.at_z(z, self.aH) / self.aH[-1]

    def hubble_function(self, z):
        """Hubble rate, in km/s/Mpc."""
        return 100. * self.aH[-1] / constants.hubble * self.efunc(z)

    def time(self, z):
        """Age of the universe, in Gyr."""
        return constants.megaparsec / constants.light / constants.gigayear * self.at_z(z, cumulative_integral(np.exp(LNA) / self.aH))

    def comoving_radial_distance(self, z):
        """Comoving distance along the line of sight, in Mpc."""
        return self.tau[-1] - self.at_z(z, self.tau)

    def comoving_transverse_distance(self, z):
        """Comoving size of an object, divided by the angle under which it is seen, in Mpc: the radial distance if the universe is flat."""
        return self.radius(self.comoving_radial_distance(z))

    def angular_diameter_distance(self, z):
        """Size of an object, divided by the angle under which it is seen, in Mpc."""
        return self.comoving_transverse_distance(z) / (1. + jnp.asarray(z))

    def luminosity_distance(self, z):
        """Distance, in Mpc, for which the flux of a source is its luminosity divided by 4 pi times its square."""
        return self.comoving_transverse_distance(z) * (1. + jnp.asarray(z))

    def growth_factor(self, z, k=0., mass='cb'):
        """Density contrast of cold dark matter and baryons well inside the horizon, relative to today, with the expansion, the interactions and the strength of gravity of the model.

        Parameters
        ----------
        z : float, array
            Redshift. The result is nan beyond 1000.
        k : float, array, optional
            Wavenumber, in 1/Mpc, for theories of gravity whose strength depends on it. By default, the result is the limit of small wavenumbers.
        mass : str, optional
            What attracts matter: 'cb' for cold dark matter and baryons, or 'm' to add massive neutrinos, as if they had the same density contrast.

        Returns
        -------
        growth_factor : array
            Of shape (*shape of k, *shape of z).
        """
        return jnp.exp(growth.compute(self, z, k, mass)[0])

    def growth_rate(self, z, k=0., mass='cb'):
        """Derivative of the logarithm of :meth:`growth_factor` with respect to ln(a)."""
        return growth.compute(self, z, k, mass)[1]

    @property
    def curved(self):
        """Whether the curvature is a parameter of the model."""
        return 'omega_k' in MODELS[self.model].params

    def radius(self, distance):
        """Comoving angular diameter distance at the comoving distance ``distance``, both in Mpc: sin(sqrt(K) distance) / sqrt(K), or sinh(sqrt(-K) distance) / sqrt(-K)."""
        if not self.curved: return distance
        square = self.curvature * distance**2
        # both square roots have finite gradients, also when they are not used
        closed_angle, open_angle = jnp.sqrt(jnp.where(square > 1e-3, square, 1.)), jnp.sqrt(jnp.where(square < -1e-3, -square, 1.))
        series = 1. - square / 6. + square**2 / 120. - square**3 / 5040.
        return distance * jnp.where(square > 1e-3, jnp.sin(closed_angle) / closed_angle, jnp.where(square < -1e-3, jnp.sinh(open_angle) / open_angle, series))

    # Wavenumbers are limited in a curved universe: k^2 > -K if it is open, and k^2 >= 8 K if it is closed. Perturbations that are interpolated are known on a fixed grid of
    # sqrt(k^2 - k2_min), so that this limit can depend on the cosmology.
    @property
    def _k2_min(self): return jax.lax.stop_gradient(jnp.maximum(8. * self.curvature, -self.curvature))

    def nodes_to_k(self, nodes):
        """Wavenumbers of the nodes of the interpolation. They are constant for the gradients."""
        return jnp.sqrt(nodes**2 + self._k2_min) if self.curved else nodes

    def k_to_nodes(self, k, smallest=1e-6):
        """Position of wavenumbers in the grid of the nodes: ``smallest`` if they do not exist in this universe."""
        return jnp.sqrt(jnp.maximum(k**2 - self._k2_min, smallest**2)) if self.curved else k
