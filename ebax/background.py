"""Expansion of the universe, and the contents that it can have, see :data:`CONTENTS`."""
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import constants, dark_sector, gravity, library, scalar_field
from .grid import LNA, MOMENTUM_NODES, MOMENTUM_WEIGHTS, cumulative_integral, curved_radius


def linear_equation_of_state(params, lna):
    """Density of dark energy of equation of state w0_fld + wa_fld (1 - a), relative to today."""
    w0, wa = params['w0_fld'], params['wa_fld']
    return jnp.exp(-3. * (1. + w0 + wa) * lna - 3. * wa * (1. - jnp.exp(lna)))


def thawing_equation_of_state(params, lna):
    """Density relative to today of a scalar field that starts to move late, of equation of state w = -1 + (1 + w0_fld) a^wp [(1 + wb) / (1 + wb / a^3)]^(1 - wp / 3) (Linder 2008)."""
    power, today = params['wp'] / 3., 1. + params['wb']
    return jnp.exp(-(1. + params['w0_fld']) * today / power * jnp.expm1(power * jnp.log((jnp.exp(3. * lna) + params['wb']) / today)))


@dataclass(frozen=True)
class Content:
    """What the universe contains: name of the compiled solver of the perturbations, see the end of include/ebax/columns.h, and default values of the parameters.

    columns : for theories that only change the perturbations, function of the parameters and the background that returns columns of include/ebax/columns.h, and diagnostics.
    variations : cosmologies for which the time steps are also chosen, as parameters that differ from the fiducial ones, when these steps depend a lot on the parameters.
    dark_energy : density of dark energy relative to today, function of the parameters and of ln(a).
    resolution : a redshift, and the largest time step in ln(a) after it.
    """
    solver: str
    parameters: dict
    columns: callable = None
    variations: tuple = ()
    dark_energy: callable = linear_equation_of_state
    resolution: tuple = (0., np.inf)


# N_eff includes massive neutrinos: N_ncdm species of mass m_ncdm (eV), and temperature T_ncdm_over_cmb relative to photons. A negative number of species, with the same N_eff, is the same
# as a negative mass (Elbers et al. 2024, arXiv:2407.10965). m_e is the mass of the electron before z = 50, relative to its usual value.
_MINIMAL = {'h': 0.6736, 'omega_b': 0.02237, 'omega_cdm': 0.12, 'N_eff': 3.044, 'T_cmb': 2.7255, 'YHe': 0.2454, 'tau_reio': 0.0544, 'A_s': 2.1e-9, 'n_s': 0.9649, 'alpha_s': 0.,
            'beta_s': 0., 'k_pivot': 0.05, 'm_e': 1.}
_EXTENDED = _MINIMAL | {'m_ncdm': 0.06, 'N_ncdm': 1., 'T_ncdm_over_cmb': 0.71611, 'w0_fld': -1., 'wa_fld': 0.}
_INTERACTING = {'xi_ds': 0.} | {f'dark_exchange{name}{rate}': 0. for name in ['', '_cdm', '_mixed'] for rate in ['', '_H0']}

#: Possible contents of the universe, with the additional parameters of each.
CONTENTS = {
    # cdm, baryons, photons, massless neutrinos and a cosmological constant
    'minimal': Content('minimal', _MINIMAL),
    # with massive neutrinos, and dark energy of any density: by default, that of the equation of state w0_fld + wa_fld (1 - a). All the following have them too.
    'extended': Content('extended', _EXTENDED),
    # curvature: omega_k = Omega_k h^2
    'curved': Content('curved', _EXTENDED | {'omega_k': 0.}),
    # theories of gravity, see gravity.py
    'propto_omega': Content('horndeski', _EXTENDED | {'c_K': 1., 'c_B': 0., 'c_M': 0.}, gravity.propto_omega, ({'c_B': 0.3}, {'c_B': 1., 'c_M': 0.5})),
    'hill_valley': Content('horndeski', _EXTENDED | {'alpha_K': 1., 'c_M': 0., 'tau_M': 1., 'a_t': 0.5, 'braiding_ratio': 2.}, gravity.hill_valley, ({'c_M': -0.05}, {'c_M': -0.05, 'alpha_K': 0.01})),
    'mu_sigma': Content('modified', _EXTENDED | {'mu0': 0., 'Sigma0': 0.}, gravity.mu_sigma),
    'hu_sawicki': Content('modified', _EXTENDED | {'fR0': 1e-6, 'n_fR': 1.}, gravity.hu_sawicki, ({'fR0': 1e-4}, {'fR0': 1e-5}, {'fR0': 1e-7})),
    'ndgp': Content('modified', _EXTENDED | {'omega_rc': 0.1}, gravity.ndgp),
    'bertschinger_zukin': Content('modified', _EXTENDED | {'beta_1': 1., 'lambda_1': 0., 'exp_s': 0.}, gravity.bertschinger_zukin, ({'beta_1': 1.3, 'lambda_1': 30., 'exp_s': 3.},)),
    'bertschinger_zukin_mass': Content('modified', _EXTENDED | {'mu_kinf_BZmass': 1., 'lambda_a_BZmass': 30., 'lambda_dS_BZmass': 30.}, gravity.bertschinger_zukin_mass, ({'mu_kinf_BZmass': 1.3},)),
    'growth_index': Content('modified', _EXTENDED | {'gamma_0': 6. / 11., 'gamma_a': 0., 't_k': 0.}, gravity.growth_index, ({'gamma_0': 0.7}, {'gamma_0': 0.4})),
    'binned': Content('modified', _EXTENDED | {f'{name}{number}': 1. for name in ['mu', 'Sigma'] for number in range(1, 5)} | {'z_TGR': 2., 'z_tw': 0.05}, gravity.binned, resolution=(2.3, 0.02)),
    # interaction of cold dark matter with dark energy, and decays, see dark_sector.py
    'interacting': Content('interacting', _EXTENDED | _INTERACTING, dark_sector.interaction, ({'dark_exchange': -0.5, 'omega_cdm': 0.055, 'h': 0.73},)),
    'interacting_thawing': Content('interacting', {name: value for name, value in _EXTENDED.items() if name != 'wa_fld'} | _INTERACTING | {'wp': 1., 'wb': 0.3}, dark_sector.interaction,
                                   ({'dark_exchange': -0.5, 'omega_cdm': 0.055, 'h': 0.73},), dark_energy=thawing_equation_of_state),
    'decaying': Content('decaying', _EXTENDED | {'decay_fraction': 0., 'decay_rate': 0., 'decay_rate_ncdm': 0.}, variations=({'decay_fraction': 0.1, 'decay_rate': 1000.},)),
    # early dark energy, see scalar_field.py
    'early_dark_energy': Content('oscillating', _EXTENDED | {'f_ede': 0.05, 'log10_z_c': 3.55, 'theta_i': 2.8, 'n_ede': 3.},
                                 variations=({'log10_z_c': 3.}, {'log10_z_c': 4.}, {'f_ede': 0.2}, {'theta_i': 1.})),
}


def primordial_spectrum(params, k):
    """Power spectrum of the curvature perturbations at wavenumbers k (1/Mpc), without units. The spectral index n_s has a running alpha_s, that has a running beta_s."""
    lnk = jnp.log(k / params['k_pivot'])
    return params['A_s'] * jnp.exp((params['n_s'] - 1. + params['alpha_s'] / 2. * lnk + params['beta_s'] / 6. * lnk**2) * lnk)


@jax.tree_util.register_dataclass
@dataclass
class MassiveNeutrinos:
    """Functions of ln(a) on the grid :data:`grid.LNA`. Densities and pressures are relative to the density that neutrinos would have without mass."""
    average = MOMENTUM_WEIGHTS / np.sum(MOMENTUM_WEIGHTS * MOMENTUM_NODES)

    mass: jax.Array  # times a, in units of their temperature today
    density_massless: jax.Array  # 4 pi G a^2 rho without mass, in 1/Mpc^2
    density: jax.Array
    pressure: jax.Array

    @classmethod
    def compute(cls, mass, density_massless, survival=1.):
        """survival : fraction that did not decay, for each momentum of ``grid.MOMENTUM_NODES``."""
        energy = jnp.sqrt(MOMENTUM_NODES[:, None]**2 + mass**2)
        return cls(mass=mass, density_massless=density_massless, density=cls.average @ (survival * energy), pressure=cls.average * MOMENTUM_NODES**2 / 3. @ (survival / energy))

    def replace_survival(self, survival):
        return self.compute(self.mass, self.density_massless, survival=survival)


@jax.tree_util.register_dataclass
@dataclass
class Background:
    """Functions of ln(a) on the grid :data:`grid.LNA`, in units of Mpc."""
    aH: jax.Array  # conformal Hubble rate, in 1/Mpc
    tau: jax.Array  # conformal time, in Mpc
    densities: dict  # 4 pi G a^2 rho of each species, in 1/Mpc^2
    inertia: jax.Array  # 4 pi G a^2 (rho + p) of everything but dark energy, in 1/Mpc^2
    inertia_dark: jax.Array  # the same for dark energy
    curvature: jax.Array  # K, in 1/Mpc^2
    content: str = field(metadata={'static': True})
    massive_neutrinos: MassiveNeutrinos = None  # None for the content 'minimal'
    columns: dict = field(default_factory=dict)  # those of the perturbations that are specific to the content, see include/ebax/columns.h
    # of the content: 'violation', by how much the theory is outside the domain where its perturbations have a solution (0 inside), the columns being then those of another theory, inside;
    # 'quasi_static' strength of theories of gravity, see gravity.py; 'kinetic' and 'sound_speed2' for Horndeski gravity, positive for stable theories; 'mass' and 'scale' of the potential
    # of early dark energy
    diagnostics: dict = field(default_factory=dict)

    @property
    def solver(self):
        """Name of the solver of the perturbations, in ``library.CONTENTS``."""
        return CONTENTS[self.content].solver

    @property
    def curved(self):
        """Whether the curvature is a parameter of the content."""
        return 'omega_k' in CONTENTS[self.content].parameters

    @property
    def growth_coefficients(self):
        """Functions (friction, attraction, dilution) of ln(a), of shape (3, len(LNA)), of the growth of cold dark matter and baryons, as a single fluid well inside the horizon:

        delta' = -theta - dilution delta, theta' = -friction theta - attraction mu delta, where theta is the divergence of the velocity divided by aH.

        The friction is 2 + H' / H, the attraction 3/2 of the fraction of the density that they make, and the dilution comes from the energy that they receive from dark energy. The scattering of cold dark
        matter on dark energy is added to the friction, times the fraction of cold dark matter. mu is the strength of gravity.
        """
        matter = self.densities['cdm'] + self.densities['baryon']
        fraction = self.densities['cdm'] / matter
        friction = 2. - (self.inertia + self.inertia_dark - self.curvature) / self.aH**2 + fraction * self.columns.get('DARK_DRAG', 0.)
        return jnp.stack([friction, matter / self.aH**2, fraction * self.columns.get('DARK_EXCHANGE', jnp.zeros_like(LNA))])

    def radius(self, distance):
        """Angular diameter distance at the comoving distance ``distance``, both in comoving Mpc."""
        return curved_radius(distance, self.curvature) if self.curved else distance

    # Wavenumbers are limited in a curved universe: k^2 > -K if it is open, and k^2 >= 8 K if it is closed. Perturbations that are interpolated are known on a fixed grid of
    # sqrt(k^2 - limit), so that this limit can depend on the cosmology.
    @property
    def _limit(self): return jax.lax.stop_gradient(jnp.maximum(8. * self.curvature, -self.curvature))

    def from_grid(self, nodes):
        """Wavenumbers of the nodes of the interpolation. They are constant for the gradients."""
        return jnp.sqrt(nodes**2 + self._limit) if self.curved else nodes

    def to_grid(self, k, smallest=1e-6):
        """Position of wavenumbers in the grid of the nodes: ``smallest`` if they do not exist in this universe."""
        return jnp.sqrt(jnp.maximum(k**2 - self._limit, smallest**2)) if self.curved else k

    @classmethod
    def compute(cls, params, content, dark_energy=None):
        """params : those of ``CONTENTS[content]``.

        dark_energy : function of ``params`` and ln(a), which gives the density of dark energy relative to today, for contents where it is not constant. The default is that of the content.
        """
        dark_energy = dark_energy or CONTENTS[content].dark_energy
        unit = 1.5 * (1e5 / constants.light)**2  # 4 pi G a^2 rho = unit * omega * a^2, for a density rho = omega * constants.critical_density
        scale_factor = np.exp(LNA)
        omega_photon = 4. * constants.stefan_boltzmann * params['T_cmb']**4 / constants.light**3 / constants.critical_density
        species, density_species = params['N_eff'], unit * omega_photon * 7. / 8. * (4. / 11.)**(4. / 3.) / scale_factor**2  # of one massless neutrino in N_eff
        massive_neutrinos, decays, columns, diagnostics = None, None, {}, {}
        if 'm_ncdm' in params:
            massive_species = params['N_ncdm'] * params['T_ncdm_over_cmb']**4 / (4. / 11.)**(4. / 3.)
            species = species - massive_species
            mass = params['m_ncdm'] * constants.electronvolt / (constants.boltzmann * params['T_ncdm_over_cmb'] * params['T_cmb']) * scale_factor
            massive_neutrinos = MassiveNeutrinos.compute(mass, massive_species * density_species)
        curvature = -2. / 3. * unit * params.get('omega_k', 0.)
        densities = {'cdm': unit * params['omega_cdm'] / scale_factor, 'baryon': unit * params['omega_b'] / scale_factor, 'photon': unit * omega_photon / scale_factor**2,
                     'neutrino': species * density_species}
        # dark energy, relative to today
        shape, slope = jnp.ones_like(LNA), jnp.zeros_like(LNA)
        if content != 'minimal': shape, slope = jax.jvp(partial(dark_energy, params), (jnp.asarray(LNA),), (jnp.ones_like(LNA),))

        def close(densities):
            """Densities with dark energy, 4 pi G a^2 (rho + p) of dark energy, from the conservation of its energy, and the conformal Hubble rate."""
            constant = (unit * params['h']**2 + 1.5 * curvature - sum(density[-1] for density in densities.values())) * scale_factor**2
            densities = densities | {'dark_energy': constant * shape}
            return densities, -constant * slope / 3., jnp.sqrt(2. / 3. * sum(densities.values()) - curvature)

        if 'm_ncdm' in params: densities['massive_neutrino'] = massive_neutrinos.density_massless * massive_neutrinos.density
        matter = densities
        densities, inertia_dark, aH = close(matter)
        if 'dark_exchange' in params:
            # fixed point: each species gives or receives what the other one, and the expansion, had at the previous iteration
            uncoupled = densities
            for _ in range(dark_sector.Exchange.NITERATIONS):
                cdm, evolution = dark_sector.Exchange(params, aH).densities(densities['cdm'], densities['dark_energy'], uncoupled['cdm'], uncoupled['dark_energy'])
                # cold dark matter that receives energy must have had some before: the theory is outside its domain of validity below 1% of baryons
                shortage = jnp.max(0.01 - cdm / densities['baryon'])
                densities = densities | {'cdm': jnp.maximum(cdm, 0.01 * densities['baryon']), 'dark_energy': evolution * uncoupled['dark_energy']}
                aH = jnp.sqrt(2. / 3. * sum(densities.values()) - curvature)
            inertia_dark = evolution * inertia_dark
        if 'decay_rate' in params:
            # fixed point: decays depend on the age of the universe, hence on the expansion, that they change little
            decays = dark_sector.Decays(params, matter['cdm'], density_species, massive_neutrinos)
            for _ in range(decays.NITERATIONS):
                cdm, dark_radiation, massive_neutrinos = decays.densities(aH)
                densities, inertia_dark, aH = close(matter | {'cdm': cdm, 'massive_neutrino': massive_neutrinos.density_massless * massive_neutrinos.density,
                                                              'dark_radiation': dark_radiation * density_species})
            solver = library.CONTENTS['decaying']
            columns = decays.columns(aH, dark_radiation, solver.MOMENTUM_NODES, solver.MOMENTUM_WEIGHTS)
        inertia = densities['cdm'] + densities['baryon'] + 4. / 3. * sum(densities.get(name, 0.) for name in ['photon', 'neutrino', 'dark_radiation'])
        if massive_neutrinos is not None: inertia = inertia + massive_neutrinos.density_massless * (massive_neutrinos.density + massive_neutrinos.pressure)
        if 'f_ede' in params:
            densities, inertia, inertia_dark, aH, columns, diagnostics = scalar_field.compute(params, densities, inertia, inertia_dark)
        # radiation domination before the start of the grid
        background = cls(aH=aH, tau=1. / aH[0] + cumulative_integral(1. / aH), densities=densities, inertia=inertia, inertia_dark=inertia_dark, curvature=curvature, content=content,
                         massive_neutrinos=massive_neutrinos, columns=columns, diagnostics=diagnostics)
        if CONTENTS[content].columns is not None: background.columns, background.diagnostics = CONTENTS[content].columns(params, background)
        if 'dark_exchange' in params: background.diagnostics['violation'] = jnp.maximum(shortage, 0.)
        return background
