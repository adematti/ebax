"""Physical constants, in SI units."""
import numpy as np

light = 2.99792458e8
gravitation = 6.67430e-11
planck = 6.62607015e-34
boltzmann = 1.380649e-23
electronvolt = 1.602176634e-19
stefan_boltzmann = 5.670374419e-8
thomson = 6.6524587321e-29
electron_mass = 9.1093837015e-31
hydrogen_mass = 1.67353284e-27
helium_to_hydrogen_mass = 3.97146570884
megaparsec = 3.0856775814913674e22
gigayear = 3.15576e16

# Density for which Omega h^2 = 1, in kg / m^3
critical_density = 3. * (1e5 / megaparsec)**2 / (8. * np.pi * gravitation)

# 100 km/s/Mpc divided by the speed of light, in 1/Mpc
hubble = 1e5 / light
