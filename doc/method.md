# Method

## Perturbations

- **Equations.** They are linear, and declared once, as terms: target, function of time, factor, source. The compiler finds which elements of the matrix are not zero, and generates the solve, the products and their
  transposes. Each hierarchy of multipoles only couples to its neighbours, and hierarchies talk to each other through a few sums, so that the number of operations is proportional to the number of variables.
- **Phases.** The set of variables changes during the integration: tight coupling, full hierarchies of photons, radiation streaming, with fewer multipoles of neutrinos well inside the horizon. The conditions are in
  `steps.PhaseSwitches`. Each of these approximations changes P(k) by less than 1e-4.
- **Neutrinos** follow a hierarchy that stops at l = 12 near the horizon and at l = 4 well inside it. A damping of the last multipoles absorbs what flows to them, as if the hierarchies were infinite. Massive neutrinos
  have one for each of 3 momenta, until today; they follow massless ones as long as they are relativistic. The fluid approximation of CLASS would save variables, but it changes P(k) by up to 0.08% for 0.06 eV, 0.3% for
  3 x 0.1 eV and 0.6% for 3 x 0.2 eV.
- **Photons** have 12 multipoles for temperature and 10 for polarization, also with an absorbing end. With the usual cut, the reflection at the last multipole changes the spectrum of the polarization of the CMB before
  lensing by 4% at l = 6500, and by 0.2% after lensing.
- **Dark energy** follows the parameterized post-Friedmann prescription, as in CLASS with `use_ppf`.
- **Theories of gravity.** The scalar field of Horndeski gravity follows its full equation, with implicit steps that do not resolve its fast oscillations when they do not matter. The strengths of gravity of the other
  theories are applied to the comoving density contrast, in the synchronous gauge, such that energy and momentum are conserved.
- **Curvature.** Multipoles are divided by factors that remove all square roots from the hierarchies.

## Time steps

- The steps are chosen once with error control, for a fiducial cosmology and, when they depend a lot on the parameters, for variations around it: at each time, the shortest step is kept. They are stored as fractions of
  each phase. The tolerance is 150 times smaller when the wavenumber enters the horizon, where almost all the error on P(k) is made.
- With the default tolerance, the error on P(k) is 1e-4 at the fiducial cosmology, and up to 3e-4 for others in a wide prior. It is larger for two models: up to 1e-3 beyond 1 /Mpc for f(R) with `fR0` = 1e-4 (6e-4 for
  1e-5), and 1.5e-3 at 10 /Mpc for early dark energy (3e-4 up to 3 /Mpc).
- For lensed spectra of the CMB, the error is at most 5e-4, except for the polarization below l = 30, where it is very small: up to 4e-3 near l = 14.

## Precision

- Single precision is enough, except in tight coupling, recombination and lensing, and for the scalar field of Horndeski gravity once radiation is dropped, which run in double precision.
- The exponentials, logarithms and square roots of recombination are in single precision, which is several times faster on a GPU.
- Matrix products ask for single precision explicitly: on some GPUs, the default of JAX has only 10 bits of precision (TF32), which adds 0.1 to 0.6% of noise to the polarization beyond l = 5000.

## Thermodynamics

Recombination is that of RECFAST with corrections fitted to CosmoRec. The heating of baryons by reionization is neglected.

## Spectra of the CMB

- **Wavenumbers.** The CMB needs about 150 of them: transfer functions are integrals over the line of sight of sources that are smooth in k, and that are interpolated by Chebyshev polynomials, after division by an
  approximate damping. The matter power spectrum of the same engine is interpolated from these wavenumbers too, with the same accuracy as its direct integration.
- **Bessel functions** are tabulated once, on a grid of distances and wavenumbers that is stretched with the distance to the CMB, which leaves their argument k chi unchanged. Large multipoles only use distances around
  recombination. The gradient follows this stretching: with a fixed grid, it would be the sum of large terms that almost cancel out.
- **Integral over k.** Its step resolves the oscillations of the squared transfer functions: with larger steps, some k always has an integer number of oscillations per step, since their frequency grows from 0 at
  k chi = l.
- **Curvature.** Transfer functions are those of a flat universe with a rescaled distance and wavenumber, chosen to match the frequency of the exact radial functions at the distance of the CMB.
- **Lensing potential.** Its spectrum is an exact integral below L = 15, and the Limber approximation above, which is then accurate to 0.25% at worst, and to 0.01% beyond L = 30. Beyond the last wavenumber (2 /Mpc, or
  more if the matter power spectrum needs it), k^2 times the potential is a linear function of ln(k).
- **Lensing** goes through correlation functions on the sphere, in double precision, for the difference with the spectra before lensing only. Sums over multipoles are over about 300 of them: all but the Wigner functions
  is a spline through its values there.

## Derivatives

They are those of the operations of the integration. The positions of the steps and of the switches between sets of variables are constant for them: they only change the result by the error of the integration.

- **In reverse mode** (`jax.grad`, `jax.jacrev`), operations are taken backwards. The cost does not depend on the number of parameters, but is proportional to the number of outputs: this is for a likelihood.
- **In forward mode** (`jax.jvp`, `jax.jacfwd`), the derivative in one direction is integrated with the perturbations, with the same factorized matrices. This is for the derivatives of
  whole spectra, e.g. for a Fisher matrix. On a CPU, each parameter takes 2.4 times longer than P(k), or 1.4 times longer than the spectra of the CMB. On a GPU, they are a batch: 7 parameters take 4 to 5 times
  longer than the spectra (91 ms for P(k), 103 ms for the CMB up to l = 2000).

Second derivatives (`jax.hessian`) are not available.
