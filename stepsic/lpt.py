#*******************************************************************************#
#  stepsic - An initial condition generator for                                 #
#           STEreographically Projected cosmological Simulations                #
#    Copyright (C) 2017-2026 Balazs Pal, Gabor Racz                             #
#                                                                               #
#    This program is free software; you can redistribute it and/or modify       #
#    it under the terms of the GNU General Public License as published by       #
#    the Free Software Foundation; either version 2 of the License, or          #
#    (at your option) any later version.                                        #
#                                                                               #
#    This program is distributed in the hope that it will be useful,            #
#    but WITHOUT ANY WARRANTY; without even the implied warranty of             #
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the              #
#    GNU General Public License for more details.                               #
#*******************************************************************************#

from __future__ import annotations

import logging
import time

import scipy
import scipy.fft
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from stepsic import geometry
from stepsic._typing import ComplexField, IntVec3, RealField
from stepsic.field import (
    _DEGREES_PER_BLOCK,
    _NODES_PER_BATCH,
    _POINTS_PER_PERIOD,
    _truncated_kernel,
    _x_slabs,
    DODECAHEDRAL_SPLIT_SCALE_PER_R,
    DODECAHEDRAL_TRUNCATION_PER_SPLIT,
    domain_nodes,
    fourier_vectors,
    InvariantHarmonics,
    node_noise,
    node_positions,
    ShortSplit,
    split_coefficients,
    taper_wavenumber,
    target_coefficients,
)
from stepsic.interpolation import (
    KERNELS,
    GridGeometry,
    _interpolate_field_chunks,
    compensation_factors,
)

log = logging.getLogger(__name__)

# Number of particle rows used per displacement and velocity statistics batch.
_STATISTICS_PARTICLES_PER_CHUNK = 1_000_000


def _poisson_solve(
    source_k: ComplexField,
    wavevectors: tuple[RealField, RealField, RealField],
    dtype: np.dtype,
    *,
    out: ComplexField | None = None,
) -> ComplexField:
    """Return ``-source_k / |k|^2`` using bounded real scratch slabs."""
    if out is None:
        out = np.empty(source_k.shape, dtype=np.result_type(source_k.dtype, dtype))
    kx, ky, kz = wavevectors
    for sl in _x_slabs(source_k.shape, dtype):
        k2 = (
            kx[sl, None, None]**2
            + ky[None, :, None]**2
            + kz[None, None, :]**2
        )
        if sl.start == 0:
            k2[0, 0, 0] = np.inf
        np.divide(source_k[sl], k2, out=out[sl])
        np.negative(out[sl], out=out[sl])
        del k2
    return out


def _apply_compensation(
    field_k: ComplexField,
    factors: tuple[RealField, RealField, RealField] | None,
) -> None:
    if factors is None:
        return
    wx, wy, wz = factors
    field_k *= wx[:, None, None]
    field_k *= wy[None, :, None]
    field_k *= wz[None, None, :]


def _real_gradient(
    potential_k: ComplexField,
    wavevector: RealField,
    multiplier: complex,
    scratch_k: ComplexField,
    nvox: tuple[int, int, int],
    factors: tuple[RealField, RealField, RealField] | None,
) -> RealField:
    np.multiply(potential_k, multiplier * wavevector, out=scratch_k)
    _apply_compensation(scratch_k, factors)
    return scipy.fft.irfftn(
        scratch_k, s=nvox, axes=(0, 1, 2), workers=-1,
    )


def log_lpt(
    x: RealField,
    xpert: RealField,
    vpert: RealField,
    *,
    title: str | None = None
) -> None:
    """Log per-axis displacement and velocity statistics for an LPT step.

    Parameters
    ----------
    x : ndarray of shape (N, 3)
        Unperturbed particle positions [Mpc/h].
    xpert : ndarray of shape (N, 3)
        Perturbed particle positions [Mpc/h].
    vpert : ndarray of shape (N, 3)
        Velocity values as supplied; raw LPT values precede the driver
        conversion to km/s and the snapshot convention.
    title : str, optional
        Label prefix for log messages (e.g. ``'1LPT'``).
    """
    if x.shape[0] == 0:
        raise ValueError('cannot log LPT statistics for an empty particle set')
    xmax = np.zeros(3, dtype=np.float64)
    xsum = np.zeros(3, dtype=np.float64)
    vmax = np.zeros(3, dtype=np.float64)
    vsum = np.zeros(3, dtype=np.float64)
    for start in range(0, x.shape[0], _STATISTICS_PARTICLES_PER_CHUNK):
        stop = min(start + _STATISTICS_PARTICLES_PER_CHUNK, x.shape[0])
        for axis in range(3):
            values = np.subtract(xpert[start:stop, axis], x[start:stop, axis])
            np.abs(values, out=values)
            xmax[axis] = np.maximum(xmax[axis], np.max(values))
            xsum[axis] += np.sum(values, dtype=np.float64)
            values = np.abs(vpert[start:stop, axis])
            vmax[axis] = np.maximum(vmax[axis], np.max(values))
            vsum[axis] += np.sum(values, dtype=np.float64)
    xavg = xsum / x.shape[0]
    vavg = vsum / x.shape[0]
    for i, xi in enumerate(('x', 'y', 'z')):
        log.info(
            f"{title} '{xi}' displacements: "
            f"d_max = {xmax[i]*1e3:.3f} kpc/h; d_avg = {xavg[i]*1e3:.3f} kpc/h ")
        log.info(
            f"{title} 'v{xi}' velocities:   "
            f"v_max = {vmax[i]:.3f} km/s; v_avg = {vavg[i]:.3f} km/s")
    return


def lpt1(
    x: RealField,
    delta_k: ComplexField,
    nvox: IntVec3,
    dk: float,
    g1: float,
    aHf1: float,
    compensate: bool = False,
    method: str = 'cic',
    dtype: np.dtype = np.float64,
) -> tuple[RealField, RealField]:
    r"""
    Apply the Zel'dovich approximation (1LPT) to displace particles.

    Computes first-order displacements and velocities from the Fourier-space
    overdensity field via the gravitational potential, as given by
    Bernardeau et al. (2002):

    .. math::
        \mathbf{\Psi}^{(1)}(\mathbf{k}) =
            i \frac{\mathbf{k}}{|\mathbf{k}|^2} \delta(\mathbf{k}),
        \qquad
        \mathbf{x} = \mathbf{q} + D_1 \mathbf{\Psi}^{(1)},
        \qquad
        \mathbf{v} = D_1 a H f \, \mathbf{\Psi}^{(1)}.

    Parameters
    ----------
    x : ndarray of shape (N, 3)
        Unperturbed (Lagrangian) particle positions [Mpc/h].
    delta_k : ndarray of shape (Nx, Ny, Nz//2+1)
        Fourier-space overdensity field (half-complex).
    nvox : (int, int, int)
        Grid dimensions ``(Nx, Ny, Nz)``.
    dk : float
        Physical cell spacing [Mpc/h].
    g1 : float
        First-order growth coefficient (usually 1).
    aHf1 : float
        Velocity prefactor :math:`a H(a) f(a)` [km/s/Mpc].
    compensate : bool
        Apply MAS deconvolution before interpolation. Required for
        off-grid particle loads (e.g. glass); must be False for
        regular lattices where particles sit on grid nodes.
    method : {'ngp', 'cic', 'tsc'}
        Interpolation kernel (default: ``'cic'``).
    dtype : np.dtype
        Numerical precision for Fourier-space calculations (default: ``np.float64``).

    Returns
    -------
    xpert : ndarray of shape (N, 3)
        Perturbed positions [Mpc/h].
    vpert : ndarray of shape (N, 3)
        Raw velocities: displacement [Mpc/h] times the velocity prefactor.
        The driver divides by ``h`` for km/s and by ``sqrt(a)`` for
        the Gadget snapshot convention.
    """
    dtype = np.dtype(dtype)
    nvox = tuple(map(int, nvox))
    wavevectors = fourier_vectors(nvox, dk, hermitian=True, dtype=dtype)
    K = (
        wavevectors[0][:, None, None],
        wavevectors[1][None, :, None],
        wavevectors[2][None, None, :],
    )
    boxsize = np.asarray(nvox, dtype=dtype) * dk
    factors = (
        compensation_factors(nvox, dk, boxsize, method=method, dtype=dtype)
        if compensate else None
    )

    phi_k = _poisson_solve(delta_k, wavevectors, dtype)
    scratch_k = np.empty_like(phi_k)
    xpert = np.array(x, dtype=np.result_type(x.dtype, dtype), copy=True)
    vpert = np.zeros(x.shape, dtype=dtype)
    for axis in range(3):
        displacement = _real_gradient(
            phi_k, K[axis], -1j, scratch_k, nvox, factors,
        )
        for sl, values in _interpolate_field_chunks(
            x, (displacement,), boxsize, origin=-boxsize / 2,
            method=method, vox_offset=0.5, periodic=True, dtype=dtype,
        ):
            component = values[:, 0]
            xpert[sl, axis] += g1 * component
            vpert[sl, axis] = g1 * aHf1 * component
        del displacement
    return xpert, vpert


def lpt2(
    x: RealField,
    delta_k: ComplexField,
    nvox: IntVec3,
    dk: float,
    g1: float,
    g2: float,
    aHf1: float,
    aHf2: float,
    compensate: bool = False,
    method: str = 'cic',
    dtype: np.dtype = np.float64
) -> tuple[RealField, RealField]:
    r"""
    Apply second-order LPT (2LPT) to displace particles.

    Extends the Zel'dovich approximation with the second-order correction
    as given by Bernardeau et al. (2002):

    .. math::
        \mathbf{x} = \mathbf{q}
            + D_1 \mathbf{\Psi}^{(1)}
            + D_2 \mathbf{\Psi}^{(2)},

    where :math:`\mathbf{\Psi}^{(2)} = \nabla\phi^{(2)}` is sourced by
    the quadratic invariant of the 1LPT deformation tensor:

    .. math::
        S(\mathbf{x}) = \sum_{i<j} \left(
            \Psi^{(1)}_{i,i}\,\Psi^{(1)}_{j,j}
            - \bigl(\Psi^{(1)}_{i,j}\bigr)^2
        \right),
        \qquad
        \phi^{(2)}(\mathbf{k}) = -\frac{S(\mathbf{k})}{|\mathbf{k}|^2}.

    Parameters
    ----------
    x : ndarray of shape (N, 3)
        Unperturbed (Lagrangian) particle positions [Mpc/h].
    delta_k : ndarray of shape (Nx, Ny, Nz//2+1)
        Fourier-space overdensity field (half-complex).
    nvox : (int, int, int)
        Grid dimensions ``(Nx, Ny, Nz)``.
    dk : float
        Physical cell spacing [Mpc/h].
    g1 : float
        First-order growth coefficient (usually 1).
    g2 : float
        Second-order growth coefficient
        (typically :math:`-\tfrac{3}{7}\,\Omega_m^{-1/143}`).
    aHf1 : float
        First-order velocity prefactor :math:`a H f_1` [km/s/Mpc].
    aHf2 : float
        Second-order velocity prefactor :math:`a H f_2` [km/s/Mpc].
    compensate : bool
        Apply MAS deconvolution before interpolation (see `lpt1`).
    method : {'ngp', 'cic', 'tsc'}
        Interpolation kernel (default: ``'cic'``).
    dtype : np.dtype
        Numerical precision for Fourier-space calculations (default: ``np.float64``).

    Returns
    -------
    xpert : ndarray of shape (N, 3)
        Perturbed positions [Mpc/h].
    vpert : ndarray of shape (N, 3)
        Raw velocities: displacement [Mpc/h] times the velocity prefactor.
        The driver divides by ``h`` for km/s and by ``sqrt(a)`` for
        the Gadget snapshot convention.

    See Also
    --------
    lpt1 : First-order (Zel'dovich) displacement only.
    """
    dtype = np.dtype(dtype)
    nvox = tuple(map(int, nvox))
    wavevectors = fourier_vectors(nvox, dk, hermitian=True, dtype=dtype)
    K = (
        wavevectors[0][:, None, None],
        wavevectors[1][None, :, None],
        wavevectors[2][None, None, :],
    )
    boxsize = np.asarray(nvox, dtype=dtype) * dk
    factors = (
        compensation_factors(nvox, dk, boxsize, method=method, dtype=dtype)
        if compensate else None
    )

    phi1_k = _poisson_solve(delta_k, wavevectors, dtype)
    scratch_k = np.empty_like(phi1_k)

    def deformation(i, j):
        np.multiply(phi1_k, K[i], out=scratch_k)
        np.multiply(scratch_k, K[j], out=scratch_k)
        return scipy.fft.irfftn(
            scratch_k, s=nvox, axes=(0, 1, 2), workers=-1,
        )

    dPxx = deformation(0, 0)
    dPyy = deformation(1, 1)
    # The diagonal contribution is dPxx*dPyy + dPzz*(dPxx + dPyy).
    source = np.multiply(dPxx, dPyy)
    np.add(dPxx, dPyy, out=dPxx)
    del dPyy
    dPzz = deformation(2, 2)
    np.multiply(dPxx, dPzz, out=dPxx)
    np.add(source, dPxx, out=source)
    del dPxx, dPzz

    for i, j in ((0, 1), (0, 2), (1, 2)):
        dPij = deformation(i, j)
        np.square(dPij, out=dPij)
        np.subtract(source, dPij, out=source)
        del dPij

    phi2_k = scipy.fft.rfftn(source, workers=-1, overwrite_x=True)
    del source
    _poisson_solve(phi2_k, wavevectors, dtype, out=phi2_k)

    xpert = np.array(x, dtype=np.result_type(x.dtype, dtype), copy=True)
    vpert = np.zeros(x.shape, dtype=dtype)
    for axis in range(3):
        displacement1 = _real_gradient(
            phi1_k, K[axis], -1j, scratch_k, nvox, factors,
        )
        displacement2 = _real_gradient(
            phi2_k, K[axis], 1j, scratch_k, nvox, factors,
        )
        for sl, values in _interpolate_field_chunks(
            x, (displacement1, displacement2), boxsize,
            origin=-boxsize / 2, method=method, vox_offset=0.5,
            periodic=True, dtype=dtype,
        ):
            first = values[:, 0]
            second = values[:, 1]
            xpert[sl, axis] += g1 * first
            xpert[sl, axis] += g2 * second
            vpert[sl, axis] = g1 * aHf1 * first
            vpert[sl, axis] += g2 * aHf2 * second
        del displacement1, displacement2
    return xpert, vpert

# --- Dodecahedral displacement field: chart convolution and LPT -------------
#
# The short part of the dodecahedral potential is convolved on a cubic mesh
# in the chart and the long part synthesized on the invariant harmonics;
# stepsic/field.py holds the spectral budget, the noise and the harmonics.

# Rank of the factorization of the chart kernel in s = sqrt(Omega).
_RANK = 3

# Mass-assignment kernel for the noise's I* images, which fall between mesh
# nodes.
_IMAGE_DEPOSIT = 'tsc'

# Cells between the farthest source the kernel reaches and the edge of the
# chart mesh, for the stencil of the image deposit.
_EDGE_CELLS = 2

# Samples of the kernel's Fourier transform per pi / (chord of r_t).
_TRANSFORM_SAMPLES = 16

# Oversampling of the Euler grid of the invariant harmonics.
_EULER_OVERSAMPLE = 4


def dodecahedral_mesh(R_curv: float, nmesh: int) -> tuple[int, float]:
    r"""
    Cells per side and spacing h of the cubic chart mesh of the short part.

    ``nmesh`` cells span the domain's chart width 2w, so h = 2w/nmesh.
    Geodesic balls are Euclidean balls in the chart. The point within
    geodesic distance r_t of the domain that lies farthest along a chart axis
    is beyond the edge midpoint on that axis, at
    :math:`E = R \tan((\chi^* + r_t/R)/2)`, where :math:`\chi^*` is the angle
    of the midpoint. The cube spans [-L/2, L/2] with L/2 at least E plus
    ``_EDGE_CELLS`` cells. It therefore holds every source the kernel reaches
    from the domain, and no periodic copy of a source reaches the domain. The
    cell count is even and FFT-friendly.
    """
    half_width = geometry.chart_half_width(R_curv)
    spacing = 2.0 * half_width / nmesh
    n = scipy.fft.next_fast_len(
        int(np.ceil(2.0 * (_axis_reach(R_curv) / spacing + _EDGE_CELLS))), real=True)
    while n % 2:
        n = scipy.fft.next_fast_len(n + 1, real=True)
    return n, spacing


def _axis_reach(R_curv: float) -> float:
    """Largest chart coordinate within geodesic distance r_t of the domain."""
    chi_star = 2.0 * np.arctan(geometry.chart_half_width(R_curv) / R_curv)
    chi_t = DODECAHEDRAL_TRUNCATION_PER_SPLIT * DODECAHEDRAL_SPLIT_SCALE_PER_R
    return R_curv * np.tan(0.5 * (chi_star + chi_t))


def _radial_reach(R_curv: float) -> float:
    """Largest chart radius within geodesic distance r_t of the domain."""
    chi_t = DODECAHEDRAL_TRUNCATION_PER_SPLIT * DODECAHEDRAL_SPLIT_SCALE_PER_R
    return R_curv * np.tan(0.5 * (geometry.vertex_angle() + chi_t))


def _scale_nodes(R_curv: float) -> NDArray:
    """Chebyshev nodes in s = sqrt(Omega) from the radial reach to the center."""
    lo = np.sqrt(geometry.conformal_factor(np.array([_radial_reach(R_curv), 0.0, 0.0]), R_curv))
    hi = np.sqrt(2.0)
    order = np.arange(_RANK)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos((2 * order + 1) * np.pi / (2 * _RANK))


def _lagrange(nodes: NDArray, s: NDArray) -> tuple[NDArray, NDArray]:
    """Lagrange basis polynomials on the nodes and their derivatives at s; (p, ...)."""
    s = np.asarray(s, dtype=np.float64)
    p = len(nodes)
    value = np.ones((p,) + s.shape)
    slope = np.zeros((p,) + s.shape)
    for i in range(p):
        for m in range(p):
            if m == i:
                continue
            value[i] *= (s - nodes[m]) / (nodes[i] - nodes[m])
            term = np.full(s.shape, 1.0 / (nodes[i] - nodes[m]))
            for j in range(p):
                if j not in (i, m):
                    term *= (s - nodes[j]) / (nodes[i] - nodes[j])
            slope[i] += term
    return value, slope


def _images(nodes: NDArray, n: int, spacing: float, R_curv: float):
    """
    Chart positions of the I* images of domain nodes within reach of the domain.

    Yields batches of image positions with the indices of their sources in
    ``nodes``.

    An image g q lies within the vertex angle chi_v of g, and the kernel
    reaches chi_v + r_t/R from the domain center, so only elements g within
    2 chi_v + r_t/R = 53.7 degrees of the identity contribute: the 12 at 36
    degrees. The next elements are 60 degrees away.
    """
    radial, axial = _radial_reach(R_curv), _axis_reach(R_curv)
    for g in geometry.istar_neighbors():
        for start in range(0, len(nodes), _NODES_PER_BATCH):
            block = nodes[start:start + _NODES_PER_BATCH]
            q = geometry.inverse_stereo(node_positions(block, n, spacing), R_curv)
            x = geometry.stereo_project(geometry.quat_mult(g, q), R_curv)
            keep = (np.einsum('ij,ij->i', x, x) <= radial**2) & np.all(np.abs(x) <= axial, axis=1)
            yield x[keep], start + np.flatnonzero(keep)


def _deposit(grids: NDArray, x: NDArray, values: NDArray, grid: GridGeometry) -> None:
    """Add values (m, p) at chart positions x to the flat grids (p, n^3)."""
    kernel = KERNELS[_IMAGE_DEPOSIT]()
    n = int(grid.nvox[0])
    g = grid.pos_to_grid(x) + kernel.floor_shift
    base = np.floor(g).astype(np.int64)
    weights = [np.vstack(kernel.weights(g[:, a] - base[:, a])) for a in range(3)]
    base += kernel.base_offset
    for dx in range(kernel.support):
        ix = (base[:, 0] + dx) % n
        for dy in range(kernel.support):
            ixy = ix * n + (base[:, 1] + dy) % n
            wxy = weights[0][dx] * weights[1][dy]
            for dz in range(kernel.support):
                index = ixy * n + (base[:, 2] + dz) % n
                w = wxy * weights[2][dz]
                for j in range(grids.shape[0]):
                    np.add.at(grids[j], index, w * values[:, j])


def _source_transforms(nodes: NDArray, noise: NDArray, n: int, spacing: float,
                       R_curv: float, sigma: NDArray, dtype: np.dtype) -> list[NDArray]:
    r"""
    Fourier transforms S_j of the noise weighted by l_j(s), with its images.

    The noise sits on mesh nodes and enters as point values. Its images fall
    between nodes; they are deposited with ``_IMAGE_DEPOSIT`` and the
    window of that deposit is divided out in Fourier space.
    """
    shape = (n, n, n)
    box = n * spacing
    grid = GridGeometry(nvox=shape, boxsize=box, vox_offset=0.5, origin=-box / 2,
                        periodic=True)
    images = np.zeros((len(sigma), n**3), dtype=dtype)
    for x, source in _images(nodes, n, spacing, R_curv):
        ell = _lagrange(sigma, np.sqrt(geometry.conformal_factor(x, R_curv)))[0]
        _deposit(images, x, (ell * noise[source]).T, grid)
    window = compensation_factors(shape, spacing, box, method=_IMAGE_DEPOSIT, dtype=dtype)
    ell = _lagrange(sigma, np.sqrt(geometry.conformal_factor(
        node_positions(nodes, n, spacing), R_curv)))[0]
    transforms = []
    for j in range(len(sigma)):
        image_k = scipy.fft.rfftn(images[j].reshape(shape), workers=-1)
        image_k *= window[0][:, None, None]
        image_k *= window[1][None, :, None]
        image_k *= window[2][None, None, :]
        points = np.zeros(n**3, dtype=dtype)
        points[nodes] = ell[j] * noise
        image_k += scipy.fft.rfftn(points.reshape(shape), workers=-1)
        transforms.append(image_k)
    return transforms


def _kernel_transform(split: ShortSplit, R_curv: float, spacing: float,
                      sigma: NDArray) -> CubicSpline:
    r"""
    3D Fourier transform of the short kernel as a function of chord length.

    By the chord identity :math:`|Q - Q'| = |x - x'| s(x) s(x')`, the kernel
    between chart points is f(|x - x'| s s'), with
    :math:`f(u) = K_S(2R \arcsin(u/2R))`. The transform of
    :math:`f(c|x|)` is :math:`\hat f(k/c)/c^3`, with
    :math:`\hat f(\kappa) = 4\pi \int_0^{u_t} f(u) u^2 \,
    \mathrm{sinc}(\kappa u) \, du`. It is tabulated up to the largest
    \kappa = |k|/c on the mesh.
    """
    chord_t = 2.0 * R_curv * np.sin(split.truncation / (2.0 * R_curv))
    kappa_max = np.sqrt(3.0) * np.pi / spacing / np.min(sigma)**2
    band = len(split.lam_spectral) / R_curv
    n_u = max(2001, int(np.ceil(_POINTS_PER_PERIOD * (kappa_max + band) * chord_t / (2.0 * np.pi))) + 1)
    u = np.linspace(0.0, chord_t, n_u)
    f = _truncated_kernel(split.lam_spectral, 2.0 * np.arcsin(u / (2.0 * R_curv)), R_curv,
                          split.truncation)
    weight = np.full(n_u, u[1] - u[0])
    weight[[0, -1]] *= 0.5
    integrand = 4.0 * np.pi * f * u**2 * weight
    kappa = np.linspace(0.0, kappa_max, int(np.ceil(_TRANSFORM_SAMPLES * kappa_max * chord_t / np.pi)) + 2)
    transform = np.empty(len(kappa))
    for start in range(0, len(kappa), _DEGREES_PER_BLOCK):
        block = slice(start, start + _DEGREES_PER_BLOCK)
        transform[block] = np.sinc(np.outer(kappa[block], u) / np.pi) @ integrand
    return CubicSpline(kappa, transform)


def _convolve(transforms: list[NDArray], table: CubicSpline, sigma: NDArray, i: int,
              wavevectors: tuple[NDArray, NDArray, NDArray], spacing: float,
              dtype: np.dtype) -> NDArray:
    r"""
    Mesh potential phi_i = sum_j K_ij(k) S_j(k), one x-slab at a time.

    :math:`K_{ij}(k) = \hat f(|k|/c)/(c^3 h^3)` with :math:`c = \sigma_i\sigma_j`;
    the factor :math:`1/h^3` turns the continuous transform into the
    discrete transform of the sampled kernel.
    """
    kx, ky, kz = wavevectors
    out = np.zeros_like(transforms[0])
    for sl in _x_slabs(out.shape, dtype):
        kmod = np.sqrt(kx[sl, None, None]**2 + ky[None, :, None]**2 + kz[None, None, :]**2)
        for j, transform in enumerate(transforms):
            c = sigma[i] * sigma[j]
            out[sl] += (table(kmod / c) / (c * spacing)**3).astype(dtype) * transform[sl]
    return out


def short_part(points: NDArray, nodes: NDArray, noise: NDArray, n: int, spacing: float,
               R_curv: float, split: ShortSplit, *, method: str = 'cic',
               compensate: bool = False, dtype: np.dtype = np.float64) -> tuple[NDArray, NDArray]:
    r"""
    Short-range potential phi_S and its chart gradient at the given chart points.

    The geodesic convolution of the noise and its images with K_S is
    computed on the chart mesh. Through the chord identity the kernel
    between chart points x and x' is f(|x - x'| s(x) s(x')), and Lagrange
    interpolation of order ``_RANK`` in s factorizes it:
    :math:`\phi_S(x) = \sum_i \ell_i(s(x)) \phi_i(x)`, with
    :math:`\phi_i = \sum_j f(|\cdot| \sigma_i\sigma_j) * (\ell_j(s) W)`.
    The chart gradient adds :math:`\ell_i'(s) \phi_i \nabla s`. The mesh
    fields are interpolated to the points with ``method``. ``compensate``
    divides that interpolation's window out first, for points off the mesh
    nodes.
    """
    dtype = np.dtype(dtype)
    shape = (n, n, n)
    box = n * spacing
    sigma = _scale_nodes(R_curv)
    transforms = _source_transforms(nodes, noise, n, spacing, R_curv, sigma, dtype)
    table = _kernel_transform(split, R_curv, spacing, sigma)
    wavevectors = fourier_vectors(shape, spacing, hermitian=True, dtype=dtype)
    factors = (compensation_factors(shape, spacing, box, method=method, dtype=dtype)
               if compensate else None)
    multipliers = (None,) + tuple(
        1j * k for k in (wavevectors[0][:, None, None], wavevectors[1][None, :, None],
                         wavevectors[2][None, None, :]))
    phi = np.zeros(len(points))
    grad = np.zeros((len(points), 3))
    scratch = np.empty_like(transforms[0])
    for i in range(len(sigma)):
        potential = _convolve(transforms, table, sigma, i, wavevectors, spacing, dtype)
        if factors is not None:
            potential *= factors[0][:, None, None]
            potential *= factors[1][None, :, None]
            potential *= factors[2][None, None, :]
        for component, multiplier in enumerate(multipliers):
            if multiplier is None:
                field = scipy.fft.irfftn(potential, s=shape, workers=-1)
            else:
                np.multiply(potential, multiplier, out=scratch)
                field = scipy.fft.irfftn(scratch, s=shape, workers=-1)
            for sl, values in _interpolate_field_chunks(
                points, (field,), box, periodic=True, method=method, vox_offset=0.5,
                origin=-box / 2, dtype=dtype,
            ):
                x = points[sl]
                s = np.sqrt(geometry.conformal_factor(x, R_curv))
                ell, slope = _lagrange(sigma, s)
                value = values[:, 0]
                if component == 0:
                    phi[sl] += ell[i] * value
                    grad_s = -s[:, None]**3 * x / (2.0 * R_curv**2)
                    grad[sl] += (slope[i] * value)[:, None] * grad_s
                else:
                    grad[sl, component - 1] += ell[i] * value
            del field
    return phi, grad


def _chart_gradient(x: NDArray, gradient: NDArray, R_curv: float) -> NDArray:
    r"""
    Chart gradient d phi/dx_i from the gradient on the unit S^3 (R^4 tangent vectors).

    :math:`\partial_i \phi = \sum_\mu g_\mu \, \partial q_\mu / \partial x_i` for the inverse
    projection :math:`q = (R^2 - r^2, 2R x)/(R^2 + r^2)`.
    """
    denom = R_curv**2 + np.einsum('ij,ij->i', x, x)
    g0, gv = gradient[:, 0], gradient[:, 1:]
    xg = np.einsum('ij,ij->i', x, gv)
    return ((2.0 * R_curv / denom)[:, None] * gv
            - (4.0 * (R_curv**2 * g0 + R_curv * xg) / denom**2)[:, None] * x)


def long_part(points: NDArray, nodes_x: NDArray, noise: NDArray, R_curv: float,
              split: ShortSplit) -> tuple[NDArray, NDArray]:
    r"""
    Long-range potential phi_L and its chart gradient at the given chart points.

    The noise at the domain nodes is projected on the orthonormal invariant
    harmonics of degree n <= ``split.n_long`` (the analysis transform, the
    transpose of the synthesis), each coefficient is multiplied by
    lambda_L,n, and the field and its gradient are synthesized at the points.
    The same noise drives the short part, so the two parts add up to the
    kernel lambda_n.
    """
    harmonics = InvariantHarmonics(split.n_long, R_curv, oversample=_EULER_OVERSAMPLE)
    coefficients = harmonics.analysis(geometry.inverse_stereo(nodes_x, R_curv), noise)
    coefficients = {n: split.lam_long[n] * b for n, b in coefficients.items()}
    q = geometry.inverse_stereo(points, R_curv)
    phi = harmonics.synthesis(coefficients, q)
    grad = _chart_gradient(points, harmonics.gradient(coefficients, q), R_curv)
    return phi, grad


def displacement_potential(points: NDArray, kh: NDArray, pk: NDArray, R_curv: float, nmesh: int,
                           seed: int, *, paired: bool = False, method: str = 'cic',
                           compensate: bool = False,
                           dtype: np.dtype = np.float64) -> tuple[NDArray, NDArray]:
    r"""
    Displacement potential phi and its chart gradient at chart points in the domain.

    ``nmesh`` cells of the chart mesh span the domain's chart width. The
    spectrum (kh, pk) and all lengths are in the internal units of the run.
    ``paired`` flips the sign of the noise. ``method`` and ``compensate``
    choose how the short part's mesh fields reach the points.
    """
    start = time.time()
    n, spacing = dodecahedral_mesh(R_curv, nmesh)
    k_taper = taper_wavenumber(spacing)
    split = split_coefficients(target_coefficients(kh, pk, R_curv, k_taper), R_curv, k_taper)
    nodes = domain_nodes(n, spacing, R_curv)
    noise = node_noise(nodes, n, spacing, R_curv, seed)
    if paired:
        np.negative(noise, out=noise)
    log.info(
        f'Dodecahedral field: chart mesh {n}^3 of spacing {spacing:.4f}, {len(nodes)} noise '
        f'nodes in the domain; split scale {split.split_scale:.4f}, truncation '
        f'{split.truncation:.4f}, long part to degree {split.n_long}, taper at k = {k_taper:.4e}')
    phi_short, grad_short = short_part(points, nodes, noise, n, spacing, R_curv, split,
                                       method=method, compensate=compensate, dtype=dtype)
    log.info(f'Dodecahedral field: short part done ({time.time() - start:.1f} s)')
    phi_long, grad_long = long_part(points, node_positions(nodes, n, spacing), noise, R_curv, split)
    log.info(f'Dodecahedral field: long part done ({time.time() - start:.1f} s)')
    return phi_short + phi_long, grad_short + grad_long


def dodecahedral_lpt1(x: NDArray, kh: NDArray, pk: NDArray, R_curv: float, nmesh: int,
                      seed: int, *, g1: float, aHf1: float, paired: bool = False,
                      method: str = 'cic', compensate: bool = False,
                      dtype: np.dtype = np.float64) -> tuple[NDArray, NDArray]:
    r"""
    Zel'dovich positions and velocities of particles at chart positions x.

    The physical displacement is :math:`-\nabla\phi`; in the chart it is
    :math:`\Delta x = -\nabla_x \phi / \Omega^2`.

    Parameters
    ----------
    x : ndarray of shape (N, 3)
        Unperturbed chart positions inside the domain, in internal units.
    kh, pk : ndarray
        Tabulated linear power spectrum at the target redshift.
    R_curv : float
        Curvature radius of S^3, in the units of x.
    nmesh : int
        Cells of the chart mesh across the domain's chart width.
    seed : int
        Seed of the node noise.
    g1 : float
        First-order growth coefficient.
    aHf1 : float
        Velocity prefactor :math:`a H(a) f(a)`.
    paired : bool
        Flip the sign of the noise.
    method : {'ngp', 'cic', 'tsc'}
        Interpolation of the short part's mesh fields to the particles.
    compensate : bool
        Divide that interpolation's window out first, for particles off the
        mesh nodes.
    dtype : np.dtype
        Precision of the mesh fields and of the returned velocities.

    Returns
    -------
    xpert : ndarray of shape (N, 3)
        Chart positions :math:`x + g_1 \Delta x`.
    vpert : ndarray of shape (N, 3)
        Chart velocities :math:`g_1 aHf_1 \Delta x`, which the driver
        converts to the snapshot convention.
    """
    dtype = np.dtype(dtype)
    _, grad = displacement_potential(x, kh, pk, R_curv, nmesh, seed, paired=paired, method=method,
                                     compensate=compensate, dtype=dtype)
    displacement = -grad / geometry.conformal_factor(x, R_curv)[:, None]**2
    xpert = np.array(x, dtype=np.result_type(x.dtype, dtype), copy=True)
    xpert += g1 * displacement
    vpert = (g1 * aHf1 * displacement).astype(dtype)
    return xpert, vpert
