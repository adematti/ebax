"""Dark energy, its interaction with cold dark matter, and decays of cold dark matter and massive neutrinos to dark radiation."""
import jax.numpy as jnp
import numpy as np

from . import constants
from .grid import LNA, cumulative_integral, integral_until_today

#: Largest logarithm of the factor by which the scattering on dark energy can amplify the velocity of cold dark matter, see :func:`interaction`
MAX_AMPLIFICATION = 10.


def density_w0wa(params, lna):
    """Density of dark energy, relative to today, for the equation of state w = w0_fld + wa_fld (1 - a)."""
    w0, wa = params['w0_fld'], params['wa_fld']
    return jnp.exp(-3. * (1. + w0 + wa) * lna - 3. * wa * (1. - jnp.exp(lna)))


def density_thawing(params, lna):
    """Density, relative to today, of a scalar field that starts to move late (Linder 2008).

    Its equation of state is w = -1 + (1 + w0_fld) a^wp [(1 + wb) / (1 + wb / a^3)]^(1 - wp / 3).
    """
    power, today = params['wp'] / 3., 1. + params['wb']
    return jnp.exp(-(1. + params['w0_fld']) * today / power * jnp.expm1(power * jnp.log((jnp.exp(3. * lna) + params['wb']) / today)))


class Exchange:
    """Energy that dark energy gives to cold dark matter, per unit of ln(a): it is the sum of

    - ``dark_exchange`` rho_de, ``dark_exchange_cdm`` rho_cdm and ``dark_exchange_mixed`` rho_de rho_cdm / (rho_de + rho_cdm);
    - the same with ``dark_exchange_H0``, ``dark_exchange_cdm_H0`` and ``dark_exchange_mixed_H0``, times H_0 / H: the rate per unit of time is then constant.

    Parameters
    ----------
    params : dict
        Cosmological parameters.
    aH : array
        Conformal Hubble rate, in 1/Mpc.
    """
    NITERATIONS = 12  # of the fixed point in Background.compute

    def __init__(self, params, aH):
        slowing = aH[-1] / aH * np.exp(LNA)  # H_0 / H
        self.de, self.cdm, self.mixed = (params[f'dark_exchange{name}'] + params[f'dark_exchange{name}_H0'] * slowing for name in ['', '_cdm', '_mixed'])

    def densities(self, cdm, de, cdm_uncoupled, de_uncoupled):
        """Densities with the exchange, which are the same today as without it.

        The solutions are exact for energy proportional to the density of the species that gives or receives it.

        Parameters
        ----------
        cdm, de : array
            Approximate densities of cold dark matter and dark energy with the exchange (4 pi G a^2 rho).
        cdm_uncoupled, de_uncoupled : array
            Densities without it.

        Returns
        -------
        cdm : array
            Density of cold dark matter.
        de_ratio : array
            Density of dark energy, relative to that without exchange.
        """
        def integral_from_today(values): return -integral_until_today(values)  # negative; it is much smaller than the integral from the start of the grid

        mixed = self.mixed * cdm * de / (cdm + de)
        cdm_growth = jnp.exp(integral_from_today(self.cdm))
        cdm = cdm_uncoupled * cdm_growth + np.exp(-LNA) * cdm_growth * integral_from_today((self.de * de + mixed) * np.exp(LNA) / cdm_growth)
        de_growth = jnp.exp(-integral_from_today(self.de))
        return cdm, de_growth * (1. - integral_from_today((self.cdm * cdm + mixed) / (de_growth * de_uncoupled)))

    def dilution(self, cdm, de):
        """Rate at which the energy received decreases the density contrast of cold dark matter, per unit of ln(a). Energy proportional to the density of cold dark matter does not."""
        return self.de * de / cdm + self.mixed * cdm * de / (cdm + de)**2

    def response(self, cdm, de):
        """Change of the energy received per unit of ln(a) with the density of cold dark matter: this is the rate at which dark energy supplies energy to its perturbations."""
        return self.cdm + self.mixed * (de / (cdm + de))**2


def interaction(params, background):
    """Coefficients of the perturbations for an exchange of energy, see :class:`Exchange`, and for the scattering of cold dark matter on dark energy with the cross section ``xi_ds`` per unit
    of mass, in b / GeV (Simpson 2010).

    The energy received by cold dark matter has no velocity relative to it. Dark energy is as smooth as without exchange: when the energy received follows the perturbations of cold dark matter,
    dark energy flows towards them, such that the total energy is conserved. This is an approximation for wavelengths larger than the horizon. The scattering ignores this flow, whose velocity has
    no limit in the past, when the density of dark energy vanishes.

    If rho + p of dark energy is negative, scattering amplifies the velocity of cold dark matter relative to dark energy instead of damping it. The theory is outside its domain of validity if
    this factor is larger than exp(``MAX_AMPLIFICATION``), and the cross section is then reduced to this limit. Phantom dark energy alone is far from it: the factor is exp(3) for
    ``xi_ds`` = 200 and w = -3. But if dark energy exchanges energy in proportion to the density of cold dark matter, its own density is proportional to it in the past: the amplification
    is then huge when this density is negative, or for phantom dark energy.
    """
    aH, cdm, de = background.aH, background.densities['cdm'], background.densities['de']
    barn_per_gev = 1e-28 * constants.light**2 / (1e9 * constants.electronvolt)  # in m^2 / kg
    # from 4 pi G a^2 (rho + p) to the rate of scattering in conformal time, in 1/Mpc
    scattering = params['xi_ds'] * barn_per_gev * constants.critical_density * constants.megaparsec / (1.5 * constants.hubble**2) * np.exp(-LNA)
    amplification = cumulative_integral(jnp.maximum(-scattering * background.rho_plus_p_de / aH, 0.))[-1]
    excess = jnp.maximum(amplification / MAX_AMPLIFICATION, 1.)
    scattering = scattering / excess
    exchange = Exchange(params, aH)
    coefficients = {'FLUX_CDM': cdm / aH, 'DARK_DRAG': scattering * background.rho_plus_p_de / aH, 'DARK_PUSH': scattering,
                    'DARK_EXCHANGE': exchange.dilution(cdm, de), 'DARK_SUPPLY': cdm * exchange.response(cdm, de)}
    return coefficients, {'violation': background.diagnostics['violation'] + jnp.log(excess)}


class Decays:
    """Decays to massless particles, of a fraction ``decay_fraction`` of cold dark matter at the rate ``decay_rate``, and of massive neutrinos at the rate ``decay_rate_ncdm``, in km/s/Mpc.

    omega_cdm is what the density of cold dark matter would be today without decays. Particles of momentum q decay at a rate proportional to their mass over their energy.

    Parameters
    ----------
    params : dict
        Cosmological parameters.
    cdm : array
        Density of cold dark matter without decays (4 pi G a^2 rho, in 1/Mpc^2).
    density_species : array
        Density of one species of massless neutrinos, in the same units. That of dark radiation is relative to it.
    massive_neutrinos : MassiveNeutrinos
        Without decays.
    """
    NITERATIONS = 8  # of the fixed point in Background.compute

    def __init__(self, params, cdm, density_species, massive_neutrinos):
        self.cdm, self.density_species, self.massive_neutrinos = cdm, density_species, massive_neutrinos
        self.rate_cdm, self.rate_ncdm = (params[name] * 1e3 / constants.light for name in ['decay_rate', 'decay_rate_ncdm'])  # in 1/Mpc
        self.fraction = params['decay_fraction']

    def survival(self, aH, momentum):
        """Fraction of massive neutrinos of this momentum that did not decay, as a function of ln(a), and the derivative of its logarithm with respect to that of the momentum."""
        mass = self.massive_neutrinos.mass
        energy = jnp.sqrt(momentum**2 + mass**2)
        age, slope = (self.rate_ncdm * cumulative_integral(np.exp(LNA) / aH * values) for values in [mass / energy, mass * momentum**2 / energy**3])
        return jnp.exp(-age), slope

    def densities(self, aH):
        """Densities with the decays, given the conformal Hubble rate.

        Returns
        -------
        cdm : array
            Density of cold dark matter.
        dark_radiation : array
            Density of dark radiation, relative to that of one species of massless neutrinos.
        massive_neutrinos : MassiveNeutrinos
            Those that did not decay.
        emission_cdm : array
            Increase of ``dark_radiation`` from the decays of cold dark matter, per unit of ln(a).
        """
        decayed = self.fraction * jnp.exp(-self.rate_cdm * cumulative_integral(np.exp(LNA) / aH))
        emission_cdm = self.rate_cdm * np.exp(LNA) / aH * decayed * self.cdm / self.density_species
        massive = self.massive_neutrinos
        survival = self.survival(aH, massive.nodes[:, None])[0]
        emission_ncdm = self.rate_ncdm * np.exp(LNA) / aH * massive.density_massless / self.density_species * massive.mass * (massive.average @ survival)
        cdm, dark_radiation = self.cdm * (1. - self.fraction + decayed), cumulative_integral(emission_cdm + emission_ncdm)
        return cdm, dark_radiation, massive.compute(massive.mass, massive.density_massless, survival=survival), emission_cdm

    def coefficients(self, aH, dark_radiation, emission_cdm, nodes, weights):
        """Coefficients of the perturbations.

        Parameters
        ----------
        aH : array
            Conformal Hubble rate.
        dark_radiation, emission_cdm : array
            See :meth:`densities`.
        nodes, weights : array
            Quadrature over the momentum for the perturbations of massive neutrinos.
        """
        density, mass = self.density_species, self.massive_neutrinos.mass
        coefficients = {'DENSITY_DR': density / aH**2, 'FLUX_DR': density / aH, 'DARK_RADIATION': dark_radiation, 'EMISSION_CDM': emission_cdm}
        for index, (node, weight) in enumerate(zip(nodes, weights), start=1):
            survival, slope = self.survival(aH, node)
            coefficients |= {f'SURVIVAL_{index}': survival, f'RESPONSE_NCDM_{index}': 1. - slope * (1. + np.exp(-node)) / node}
            emission = self.rate_ncdm * np.exp(LNA) / aH * self.massive_neutrinos.density_massless / density * weight * mass / node * survival
            # multipoles 0 to 2 of the energy emitted by a particle that decays to massless ones, with the same probability in all directions in its frame
            velocity = node / jnp.sqrt(node**2 + mass**2)
            quadrupole = 2.5 - 1.5 / velocity**2 + 1.5 * (1. - velocity**2)**2 * jnp.arctanh(velocity) / velocity**3
            for name, multipole in {'EMISSION': 1., 'EMISSION_FLUX': velocity, 'EMISSION_STRESS': quadrupole}.items(): coefficients[f'{name}_{index}'] = emission * multipole
        return coefficients
