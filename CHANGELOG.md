# Changelog

## 2027-01-01

### Fixed

- **Nyquist derivatives.** On each even mesh axis, the derivative normal to its Nyquist plane vanishes while tangential derivatives retain the physical wavevector in the Poisson denominator. Exchanging axes preserves the displacement field.
- **Quadratic 2LPT source.** Each mesh level evaluates products with temporary 3/2 padding and retains the strict interior of the original Fourier band. This prevents short waves from folding into resolved displacements and velocities while keeping the full linear input spectrum. The trace identity limits the calculation to two simultaneous real work fields.

### Changed

- **Saved results.** [Validation](validation/README.md#solver-revisions-and-saved-runs) and [benchmark](performance/README.md) guidance distinguishes the paper's native-mesh results from the padded calculation. Reuse of a 2LPT snapshot or a simulation evolved from it requires checking the solver revision.
- **Interpolation guidance.** The example and parameter descriptions account for TSC smoothing even when particles coincide with mesh sites.
