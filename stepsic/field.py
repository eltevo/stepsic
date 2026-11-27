#*****************************************************************************#
#  stepsic - An initial condition generator for                               #
#           STEreographically Projected cosmological Simulations              #
#    Copyright (C) 2017-2026 Balazs Pal, Gabor Racz                           #
#                                                                             #
#    This program is free software; you can redistribute it and/or modify     #
#    it under the terms of the GNU General Public License as published by     #
#    the Free Software Foundation; either version 2 of the License, or        #
#    (at your option) any later version.                                      #
#                                                                             #
#    This program is distributed in the hope that it will be useful,          #
#    but WITHOUT ANY WARRANTY; without even the implied warranty of           #
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the            #
#    GNU General Public License for more details.                             #
#*****************************************************************************#

from __future__ import annotations
from stepsic._typing import ComplexField, FloatVec3, IntVec3, RealField, Seed

import functools
import logging
from typing import NamedTuple

import scipy
import scipy.fft
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from stepsic import geometry
from stepsic.rng import philox_complex_gaussian

log = logging.getLogger(__name__)

# Target byte size for real-valued x-slabs used in spectral calculations.
_SPECTRAL_SLAB_BUDGET_BYTES = 64_000_000


def _x_slabs(shape, dtype):
    """Yield x-axis slices within the spectral scratch-memory budget."""
    plane_values = int(np.prod(shape[1:], dtype=np.int64))
    plane_bytes = max(1, plane_values * np.dtype(dtype).itemsize)
    depth = max(1, _SPECTRAL_SLAB_BUDGET_BYTES // plane_bytes)
    for start in range(0, int(shape[0]), depth):
        yield slice(start, min(start + depth, int(shape[0])))


def wrap(x: RealField, boxsize: FloatVec3) -> RealField:
    """
    Shift centered coordinates by half a box and wrap to ``[0, L)``.

    Parameters
    ----------
    x : ndarray of shape (N, M)
        The coordinates to wrap.
    boxsize : ndarray of shape (M,)
        The size of the periodic box in each dimension.

    Returns
    -------
    wrapped : ndarray
        The wrapped coordinates.
    """
    return np.mod(x+boxsize/2, boxsize)


def cubic_voxels(nmesh: int, boxsize: FloatVec3) -> tuple[IntVec3, float]:
    """
    Choose even mesh dimensions with cubic cells.

    The shortest box dimension sets the cell spacing; other dimensions
    are rounded up to an even number of cells.

    Parameters
    ----------
    nmesh : int
        Number of voxels in the shortest dimension.
    boxsize : float or tuple of float
        Box dimensions as an array ``(Lx, Ly, Lz)`` in a common length unit.

    Returns
    -------
    nvox : ndarray of shape (3,)
        The number of voxels in each dimension of the grid `(Nx, Ny, Nz)`.
    dk : float
        Physical cell spacing in the same length unit as the box.
    """
    nmesh = nmesh + nmesh % 2
    # The tolerance keeps a whole number of cells, such as 1500/200 * 12 = 90,
    # from rounding up when the division leaves 90.000...01.
    cells = np.asarray(boxsize, dtype=np.float64) / np.min(boxsize) * nmesh
    nvox = np.ceil(cells * (1 - 1e-9)).astype(int)
    nvox = (nvox + nvox % 2).astype(int)  # Ensure even number of voxels
    dk = np.min(boxsize) / np.min(nvox)
    return nvox, dk


def fourier_vectors(
        nvox: IntVec3,
        dk: float,
        hermitian: bool = False,
        dtype: np.dtype = np.float64
) -> tuple[RealField, RealField, RealField]:
    r"""
    Construct the 1D per-axis wavevectors of a Fourier-space grid.

    Parameters
    ----------
    nvox : tuple of int
        The number of voxels in each dimension of the grid `(Nx, Ny, Nz)`.
    dk : float
        Physical cell spacing in the same length unit as the box.
    hermitian : bool
        If `True`, use the reduced ``rfftfreq`` frequencies along the last
        axis (length `Nz//2+1`); otherwise the full ``fftfreq`` set.
    dtype : np.dtype
        The data type of the returned vectors (e.g. `np.float32` or
        `np.float64`).

    Returns
    -------
    kx, ky, kz : ndarray
        1D wavevector components of length `Nx`, `Ny`, and
        `Nz//2+1` (if ``hermitian``) or `Nz`, respectively.
    """
    kx = (scipy.fft.fftfreq(nvox[0]) * 2 * np.pi / dk).astype(dtype)
    ky = (scipy.fft.fftfreq(nvox[1]) * 2 * np.pi / dk).astype(dtype)
    if hermitian:
        kz = (scipy.fft.rfftfreq(nvox[2]) * 2 * np.pi / dk).astype(dtype)
    else:
        kz = (scipy.fft.fftfreq(nvox[2]) * 2 * np.pi / dk).astype(dtype)
    return kx, ky, kz


def fourier_kmod(
        nvox: IntVec3,
        dk: float,
        hermitian: bool = False,
        dtype: np.dtype = np.float64
) -> RealField:
    r"""
    Compute only the wavevector magnitude :math:`|\mathbf{k}|`.

    Parameters
    ----------
    nvox : tuple of int
        The number of voxels in each dimension of the grid `(Nx, Ny, Nz)`.
    dk : float
        Physical cell spacing in the same length unit as the box.
    hermitian : bool
        If `True`, assume Hermitian symmetry (reduced last axis).
    dtype : np.dtype
        The data type of the returned magnitude array.

    Returns
    -------
    kmod : ndarray
        The wavevector magnitude at each grid point,
        :math:`\sqrt{k_x^2 + k_y^2 + k_z^2}`.
    """
    kx, ky, kz = fourier_vectors(nvox, dk, hermitian=hermitian, dtype=dtype)
    kmod = np.sqrt(
        kx[:, None, None]**2 + ky[None, :, None]**2 + kz[None, None, :]**2)
    return kmod.astype(dtype, copy=False)


def white_noise(nvox: IntVec3, seed: Seed = None, dtype: np.dtype = np.float64) -> ComplexField:
    r"""
    Return a complex Gaussian array W(k) on the rfftn grid
    (Nx, Ny, Nz//2+1), obeying Hermitian constraints that guarantee
    irfftn(W) is real.

    Modes are drawn directly in Fourier space with Philox4x64-10. The
    counter is the grid-independent signed integer mode triple
    (ix, iy, iz), stored as uint64 two's-complement words, with counter
    word 3 reserved at zero. The Philox key is (seed, 0). If seed is
    None, a random uint64 seed is drawn and logged.

    The returned field is W(k) = sqrt(prod(nvox)) * a(k), where a(k) is
    a unit complex Gaussian. Thus W(k) / sqrt(prod(nvox)) is identical
    for every shared integer mode across resolutions with the same seed.
    Each grid's own Nyquist planes and DC mode are set exactly to zero.

    Parameters
    ----------
    nvox : tuple of int
        Number of voxels in each dimension (Nx, Ny, Nz).
    seed : int or None, optional
        Random seed for reproducibility. If None, a random uint64 seed is
        logged and used for this field.
    dtype : dtype
        Real precision controlling the returned complex dtype. float32
        returns complex64; float64 returns complex128.

    Returns
    -------
    w_k : ndarray
        Complex white-noise values on the rfftn grid.
    """
    nvox = np.asarray(nvox, dtype=np.int64)
    if nvox.shape != (3,):
        raise ValueError('nvox must contain exactly three axes')
    assert np.all(nvox % 2 == 0), 'white_noise requires even nvox'
    nx, ny, nz = map(int, nvox)

    if seed is None:
        seed = np.random.default_rng().integers(
            0, np.iinfo(np.uint64).max, dtype=np.uint64
        )
        log.info('white_noise seed: %d', int(seed))
    key = np.array((np.uint64(seed), np.uint64(0)), dtype=np.uint64)

    ix = np.rint(scipy.fft.fftfreq(nx) * nx).astype(np.int64)
    iy = np.rint(scipy.fft.fftfreq(ny) * ny).astype(np.int64)
    iz = np.rint(scipy.fft.rfftfreq(nz) * nz).astype(np.int64)
    nz_half = nz // 2 + 1

    w_k = np.empty((nx, ny, nz_half), dtype=np.result_type(dtype, np.complex64))
    norm = float(np.sqrt(np.prod(nvox, dtype=np.float64)))

    iy_grid, iz_grid = np.meshgrid(iy, iz, indexing='ij')
    ncounter = ny * nz_half
    counters = np.empty((ncounter, 4), dtype=np.uint64)
    counters[:, 1] = iy_grid.ravel().astype(np.uint64)
    counters[:, 2] = iz_grid.ravel().astype(np.uint64)
    counters[:, 3] = 0

    for i, ix_mode in enumerate(ix):
        counters[:, 0] = np.array(ix_mode, dtype=np.int64).astype(np.uint64)
        w_k[i] = (philox_complex_gaussian(counters, key) * norm).reshape(
            ny, nz_half
        )

    w_k[nx // 2, :, :] = 0.0
    w_k[:, ny // 2, :] = 0.0
    w_k[:, :, nz // 2] = 0.0

    ix_signed = ix[:, None]
    iy_signed = iy[None, :]
    canonical = (ix_signed > 0) | ((ix_signed == 0) & (iy_signed > 0))
    flip_i = (-np.arange(nx)) % nx
    flip_j = (-np.arange(ny)) % ny
    plane = w_k[:, :, 0]
    mirrored = np.conj(plane[flip_i[:, None], flip_j[None, :]])
    w_k[:, :, 0] = np.where(canonical, plane, mirrored)
    w_k[0, 0, 0] = 0.0
    return w_k


def _target_amplitude(sl, kx, ky, kz, spline, dk):
    """Target mode amplitude sqrt(P(|k|) / dk^3) on the x-slab ``sl``, zero at DC."""
    amplitude = np.sqrt(
        kx[sl, None, None]**2
        + ky[None, :, None]**2
        + kz[None, None, :]**2
    )
    nonzero_k = amplitude > 0.0
    np.log(amplitude, out=amplitude, where=nonzero_k)
    spectrum = np.exp(spline(amplitude))
    amplitude[...] = spectrum
    amplitude[~nonzero_k] = 0.0
    np.divide(amplitude, dk**3, out=amplitude)
    np.sqrt(amplitude, out=amplitude)
    return amplitude


def _shell_index(sl, nvox):
    r"""
    Shell index :math:`\lfloor |\mathbf{k}| / k_f + 1/2 \rfloor` of the modes on an x-slab.

    The fundamental mode is :math:`k_f = 2\pi / (\max(N_i)\,\Delta)` for the
    cell size :math:`\Delta`. A mode with integer index :math:`i` along an
    axis of :math:`N` voxels has :math:`|k| / k_f = |i| \max(N_i) / N` there.
    Forming it from the integers keeps it exact wherever it is representable,
    so modes on a shell boundary have the same shell for every mesh dtype.

    Parameters
    ----------
    sl : slice
        The x-slab of the ``(Nx, Ny, Nz//2+1)`` rfftn grid.
    nvox : tuple of int
        The number of voxels in each dimension of the grid `(Nx, Ny, Nz)`.

    Returns
    -------
    shell : ndarray of intp
        The shell of each mode in the slab.
    """
    nx, ny, nz = (int(n) for n in nvox)
    nmax = int(np.max(nvox))
    kx2 = (np.rint(scipy.fft.fftfreq(nx)[sl] * nx) * nmax / nx)**2
    ky2 = (np.rint(scipy.fft.fftfreq(ny) * ny) * nmax / ny)**2
    kz2 = (np.rint(scipy.fft.rfftfreq(nz) * nz) * nmax / nz)**2
    shell = kx2[:, None, None] + (ky2[:, None] + kz2[None, :])
    np.sqrt(shell, out=shell)
    shell += 0.5
    np.floor(shell, out=shell)
    return shell.astype(np.intp)


def complementary_shell_factors(
        kh,
        pk,
        nvox: IntVec3,
        dk: float,
        field: ComplexField,
        dtype: np.dtype = np.float64
) -> RealField:
    r"""
    Per-shell amplitude factors that turn a field into its complement.

    Rácz, Kiessling, Csabai & Szapudi (2022, arXiv:2210.15077) pair a
    simulation with a complement whose shell power makes the pair average
    to the target spectrum. A shell holds the modes with equal
    :math:`\lfloor |\mathbf{k}| / k_f + 1/2 \rfloor`, where
    :math:`k_f = 2\pi / (\max(N_i)\,\Delta)` for the cell size
    :math:`\Delta`. The original field is :math:`\delta_O = W A`, the white
    noise ``field`` times the target amplitude :math:`A` that
    :func:`generate_delta_k` uses, and :math:`r = P_O / P_t` is the shell's
    mean mode power over the target mean mode power. The complement scales
    the amplitudes of the shell by

    .. math::

        \sqrt{2 / r - 1} \quad (r < 2), \qquad 1 / r \quad (r \ge 2).

    For :math:`r < 2` the pair then averages to the target,
    :math:`P_O + P_C = 2 P_t` (eqs. 9 and 11). A shell with :math:`r \ge 2`
    cannot be compensated, because eq. 9 would need a negative power, and
    gets :math:`P_C = P_t^2 / P_O` (eq. 12). Eq. 10 of the paper prints the
    condition as :math:`2 P_O < P_t`; the positivity of eq. 9 and the square
    root of eq. 11 require :math:`r < 2`.

    The shell sums run over the full Fourier sphere: the stored modes with
    ``0 < iz < Nz/2`` count twice, those on the ``iz = 0`` plane once. The
    DC mode and the Nyquist planes of the mesh, which :func:`white_noise`
    leaves empty, belong to neither sum.

    Parameters
    ----------
    kh : ndarray
        Positive wavenumbers in h/Mpc, in strictly increasing order.
    pk : ndarray
        Positive power spectrum values in (Mpc/h)^3 at the target redshift.
    nvox : tuple of int
        The number of voxels in each dimension of the grid `(Nx, Ny, Nz)`.
    dk : float
        Physical cell spacing in Mpc/h.
    field : ndarray
        Complex white-noise modes with the normalization returned by
        :func:`white_noise`, of shape ``(Nx, Ny, Nz//2+1)``.
    dtype : np.dtype
        Real precision of the target amplitudes, as for
        :func:`generate_delta_k`.

    Returns
    -------
    factors : ndarray of float64
        The amplitude factor of each shell, indexed by :math:`s`. Shells
        without a target power get the factor 1.
    """
    dtype = np.dtype(dtype)
    nvox = np.asarray(nvox, dtype=np.int64)
    shape = (int(nvox[0]), int(nvox[1]), int(nvox[2] // 2 + 1))
    kx, ky, kz = fourier_vectors(nvox, dk, hermitian=True, dtype=dtype)
    spline = CubicSpline(np.log(kh), np.log(pk), extrapolate=True)

    field = np.asarray(field)
    if field.shape != shape:
        raise ValueError(f'field must have shape {shape}')

    # Mode weights per axis: zero on the Nyquist planes, and 2 for the stored
    # half-space of the last axis, whose conjugates are not stored.
    weight_x = np.ones(shape[0])
    weight_x[shape[0] // 2] = 0.0
    weight_y = np.ones(shape[1])
    weight_y[shape[1] // 2] = 0.0
    weight_z = np.full(shape[2], 2.0)
    weight_z[0] = 1.0
    weight_z[-1] = 0.0

    nshell = int(np.sqrt(3.0) * np.max(nvox) / 2) + 2
    measured = np.zeros(nshell)
    target = np.zeros(nshell)
    for sl in _x_slabs(shape, np.float64):
        # The target amplitude vanishes at DC, so DC enters neither sum.
        power = np.square(_target_amplitude(sl, kx, ky, kz, spline, dk),
                          dtype=np.float64)
        power *= (weight_x[sl, None, None] * weight_y[None, :, None]
                  * weight_z[None, None, :])
        shell = _shell_index(sl, nvox).ravel()
        target += np.bincount(shell, weights=power.ravel(), minlength=nshell)
        power *= np.square(np.abs(field[sl]), dtype=np.float64)
        measured += np.bincount(shell, weights=power.ravel(), minlength=nshell)
        del power, shell

    # E|W|^2 = prod(nvox), so r = measured / (prod(nvox) * target).
    factors = np.ones(nshell)
    populated = target > 0.0
    r = measured[populated] / (np.prod(nvox, dtype=np.float64) * target[populated])
    factor = 1.0 / r
    compensated = r < 2.0
    factor[compensated] = np.sqrt(2.0 * factor[compensated] - 1.0)
    factors[populated] = factor
    return factors


def generate_delta_k(
        kh,
        pk,
        nvox: IntVec3,
        dk: float,
        *,
        field: ComplexField | None = None,
        seed: Seed = None,
        fixed: bool = False,
        paired: bool = False,
        shell_factors: RealField | None = None,
        dtype: np.dtype = np.float64
) -> ComplexField:
    r"""
    Generate Fourier-space overdensity modes from a power spectrum.

    Parameters
    ----------
    kh : ndarray
        Positive wavenumbers in h/Mpc, in strictly increasing order.
    pk : ndarray
        Positive power spectrum values in (Mpc/h)^3 at the target redshift.
    nvox : tuple of int
        The number of voxels in each dimension of the grid `(Nx, Ny, Nz)`.
    dk : float
        Physical cell spacing in Mpc/h.
    field : ndarray
        Complex white-noise modes with the normalization returned by
        :func:`white_noise`, of shape ``(Nx, Ny, Nz//2+1)``. If omitted,
        generate them with ``seed``.
    seed : int
        The seed for the random number generator.
    fixed : bool
        If `True`, replace the random Rayleigh-distributed amplitudes of
        the density modes by the target amplitudes implied by the power
        spectrum, preserving only the phases.
    paired : bool
        If `True`, generates a paired field by applying a global sign
        flip to the Fourier-space density field.
    shell_factors : ndarray, optional
        Amplitude factor of each shell, as returned by
        :func:`complementary_shell_factors`. If given, the target amplitude
        of every mode is multiplied by the factor of its shell, which
        generates the complementary field; the phases are unchanged.
    dtype : np.dtype
        Real precision used for the spectrum grid and generated white noise.

    Returns
    -------
    delta_k : ndarray
        A 3D complex-valued array of shape `(Nx, Ny, Nz//2+1)` representing
        the Fourier modes of the overdensity field.
    """
    dtype = np.dtype(dtype)
    nvox = np.asarray(nvox, dtype=np.int64)
    shape = (int(nvox[0]), int(nvox[1]), int(nvox[2] // 2 + 1))
    kx, ky, kz = fourier_vectors(nvox, dk, hermitian=True, dtype=dtype)
    spline = CubicSpline(np.log(kh), np.log(pk), extrapolate=True)

    if field is None:
        field = white_noise(nvox=nvox, seed=seed, dtype=dtype)
    field = np.asarray(field)
    if field.shape != shape:
        raise ValueError(f'field must have shape {shape}')

    complex_dtype = np.result_type(field.dtype, dtype)
    delta_k = np.empty(shape, dtype=complex_dtype)
    norm = np.sqrt(np.prod(nvox))

    if shell_factors is not None:
        shell_factors = np.asarray(shell_factors, dtype=dtype)

    for sl in _x_slabs(shape, dtype):
        amplitude = _target_amplitude(sl, kx, ky, kz, spline, dk)
        if shell_factors is not None:
            amplitude *= shell_factors[_shell_index(sl, nvox)]

        if fixed:
            field_amplitude = np.abs(field[sl])
            nonzero_field = field_amplitude > 0.0
            delta_k[sl].fill(0.0)
            np.divide(
                field[sl], field_amplitude, out=delta_k[sl],
                where=nonzero_field,
            )
            np.multiply(delta_k[sl], norm * amplitude, out=delta_k[sl])
            del field_amplitude, nonzero_field
        else:
            np.multiply(field[sl], amplitude, out=delta_k[sl])
        del amplitude

    delta_k[0, 0, 0] = 0.0  # set DC=0 (mean density) as we only need fluctuations

    if paired:
        np.negative(delta_k, out=delta_k)
    return delta_k

# --- Invariant harmonics of the dodecahedral space -------------------------
#
# The Laplacian on the unit S^3 has eigenvalues -n(n+2), and its degree-n
# eigenspace has dimension (n+1)^2. On S^3/I* only the modes invariant under
# I* remain: none for 0 < n < 12, and their counts are given by
# invariant_multiplicity. The harmonics are written in Wigner functions on
# SU(2) = S^3 and evaluated through an Euler-angle grid.

def invariant_multiplicity(n: int) -> int:
    r"""
    Number of I*-invariant modes in each row of the degree-n eigenspace.

    The count is the character average
    :math:`(1/120) \sum_g \sin((n+1)\psi_g) / \sin\psi_g` with
    :math:`\cos\psi_g = g_0`: one at n = 0, 12, 20, 24, 30, 32, 36, ... and
    zero for the other n < 40.
    """
    g = geometry.istar()
    q0 = np.clip(g[:, 0], -1.0, 1.0)
    psi = np.arccos(q0)
    s = np.sin(psi)
    chi = np.empty(len(psi))
    near = np.abs(s) < 1e-9  # g = +-1
    chi[~near] = np.sin((n + 1) * psi[~near]) / s[~near]
    chi[near] = (n + 1) * np.where(q0[near] > 0, 1.0, (-1.0) ** n)
    return int(round(chi.sum() / len(g)))


def invariant_n_list(n_max: int) -> list[int]:
    """Degrees n <= n_max that carry I*-invariant modes."""
    return [n for n in range(0, n_max + 1) if invariant_multiplicity(n) > 0]


# Degrees per block in the kernel sums, which bounds the (degrees, angles)
# temporaries.
_DEGREES_PER_BLOCK = 256


def zonal_kernel(coefficients: NDArray, chi: NDArray, R_curv: float) -> NDArray:
    r"""
    Kernel of geodesic angle with the Funk-Hecke coefficients ``coefficients``.

    Convolution on the S^3 of radius R with a kernel of the geodesic angle
    chi alone multiplies the degree-n eigenspace by its Funk-Hecke
    coefficient lambda_n. For lambda_n = ``coefficients[n]``, n = 0, 1, ...,

    .. math::
        K(\chi) = \frac{1}{2\pi^2 R^3} \sum_n \lambda_n (n+1)
                  \frac{\sin((n+1)\chi)}{\sin\chi},

    for chi in [0, pi), with the limit
    :math:`\sum_n \lambda_n (n+1)^2 / (2\pi^2 R^3)` at chi = 0.
    :func:`funk_hecke` is its inverse.
    """
    coefficients = np.asarray(coefficients, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    sin_chi = np.sin(chi)
    pole = chi < 1e-12
    out = np.zeros(chi.shape)
    for start in range(0, len(coefficients), _DEGREES_PER_BLOCK):
        degree = np.arange(start, min(start + _DEGREES_PER_BLOCK, len(coefficients)))
        weight = coefficients[degree] * (degree + 1.0)
        out[~pole] += weight @ np.sin(np.outer(degree + 1.0, chi[~pole]))
        out[pole] += np.sum(weight * (degree + 1.0))
    out[~pole] /= sin_chi[~pole]
    return out / (2.0 * np.pi**2 * R_curv**3)


def funk_hecke(kernel: NDArray, chi: NDArray, degrees: NDArray, R_curv: float) -> NDArray:
    r"""
    Funk-Hecke coefficients lambda_n of a kernel tabulated on a uniform chi grid.

    .. math::
        \lambda_n = \frac{4\pi R^3}{n+1}
                    \int_0^{\chi_{\max}} K(\chi) \sin((n+1)\chi) \sin\chi \, d\chi,

    by the trapezoid rule on ``chi`` = [0, chi_max]. The kernel must vanish
    smoothly at chi_max, or chi_max must be pi; the integrand is then even
    about 0 and flat at chi_max, and the rule converges faster than any
    power of the step.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    degrees = np.asarray(degrees)
    weight = np.full(chi.shape, chi[1] - chi[0])
    weight[0] *= 0.5
    weight[-1] *= 0.5
    integrand = kernel * np.sin(chi) * weight
    out = np.empty(len(degrees))
    for start in range(0, len(degrees), _DEGREES_PER_BLOCK):
        block = slice(start, start + _DEGREES_PER_BLOCK)
        out[block] = np.sin(np.outer(degrees[block] + 1.0, chi)) @ integrand
    return 4.0 * np.pi * R_curv**3 / (degrees + 1.0) * out


# Euler-grid nodes in beta beyond the outermost points. The truncated
# B-spline prefilter's error falls by 0.268 per node, so it is below 1e-7
# where the points sit.
_BETA_PAD = 13


def angular_momentum(j: int) -> tuple[NDArray, NDArray, NDArray]:
    """J_x, J_y, J_z of spin j in the basis |j m>, m = j, j-1, ..., -j."""
    m = np.arange(j, -j - 1, -1)
    raising = np.zeros((2 * j + 1, 2 * j + 1), dtype=complex)
    for k in range(1, 2 * j + 1):
        raising[k - 1, k] = np.sqrt(j * (j + 1) - m[k] * (m[k] + 1))
    return ((raising + raising.conj().T) / 2, (raising - raising.conj().T) / 2j,
            np.diag(m).astype(complex))


def _rotation(j: int, q: NDArray) -> NDArray:
    """Wigner matrix D^j(q) = exp(-i omega n.J) of q = cos(omega/2) + sin(omega/2) n."""
    vector = q[1:]
    s = np.linalg.norm(vector)
    if s < 1e-15:
        return np.eye(2 * j + 1, dtype=complex) * (1.0 if q[0] > 0 else (-1.0)**(2 * j))
    jx, jy, jz = angular_momentum(j)
    value, vec = np.linalg.eigh((vector[0] * jx + vector[1] * jy + vector[2] * jz) / s)
    return (vec * np.exp(-2j * np.arctan2(s, q[0]) * value)) @ vec.conj().T


@functools.lru_cache(maxsize=None)
def invariant_vectors(j: int) -> NDArray:
    """
    Orthonormal basis of the vectors fixed by D^j(g)^T for all g in I*.

    Fixing the generators s and t fixes the whole group, so the rows span
    the null space of [D(s)^T - 1; D(t)^T - 1]. Shape (mu, 2j+1) with
    mu = invariant_multiplicity(2j); cached and read-only.
    """
    mu = invariant_multiplicity(2 * j)
    if mu == 0:
        vectors = np.zeros((0, 2 * j + 1), dtype=complex)
    else:
        generators = geometry._GENERATORS[[0, 2]]
        stack = np.vstack([_rotation(j, g).T - np.eye(2 * j + 1) for g in generators])
        _, singular, vh = np.linalg.svd(stack)
        if singular[-mu] > 1e-8:
            raise RuntimeError(f'j = {j}: no {mu}-dimensional fixed space (singular value {singular[-mu]:.1e})')
        vectors = vh[-mu:].conj()
    vectors.setflags(write=False)
    return vectors


@functools.lru_cache(maxsize=None)
def _jy_eigenvectors(j: int) -> NDArray:
    """Eigenvectors of J_y as columns, for eigenvalues -j, ..., j; cached and read-only."""
    vectors = np.linalg.eigh(angular_momentum(j)[1])[1]
    vectors.setflags(write=False)
    return vectors


def euler_angles(q: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Euler angles (alpha, beta, gamma) with q = q_z(alpha) q_y(beta) q_z(gamma)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    s, d = np.arctan2(z, w), np.arctan2(x, y)
    return s - d, 2.0 * np.arctan2(np.hypot(x, y), np.hypot(w, z)), s + d


def _bspline_prefilter(grid: NDArray) -> None:
    """
    Cubic B-spline coefficients of the grid along axis 0, in place.

    Solves tridiag(1, 4, 1)/6 c = grid by the Thomas algorithm, with zero
    coefficients beyond the ends; the error this makes falls by a factor
    0.268 per node from each end.
    """
    n = grid.shape[0]
    scale = np.empty(n)
    scale[0] = 1.0 / 4.0
    for i in range(1, n):
        scale[i] = 1.0 / (4.0 - scale[i - 1])
    grid[0] *= 6.0 * scale[0]
    for i in range(1, n):
        grid[i] *= 6.0
        grid[i] -= grid[i - 1]
        grid[i] *= scale[i]
    for i in range(n - 2, -1, -1):
        grid[i] -= scale[i] * grid[i + 1]


def _bspline_weights(t: NDArray) -> NDArray:
    """Cubic B-spline weights of nodes floor-1 ... floor+2 at fraction t; shape (4, ...)."""
    return np.stack([(1 - t)**3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1,
                     t**3]) / 6.0


class InvariantHarmonics:
    r"""
    I*-invariant harmonics of degree n <= n_max on the dodecahedral domain.

    The basis is orthonormal over the domain of the S^3 of radius R,

    .. math::
        Y_{i m'} = \sqrt{120} \sqrt{\frac{2j+1}{2\pi^2 R^3}}
                   \sum_m v_i[m] D^j_{m m'}(q h),

    with v_i from :func:`invariant_vectors` and coefficients b_n of shape
    (mu_n, n+1). The right translation by h = exp(pi/4 e_2) moves the domain
    to beta near pi/2, where Euler angles are regular; it commutes with the
    left action of I*, so Y stays an invariant orthonormal basis.

    Values at points come from a grid in (beta, alpha, gamma): FFTs in alpha
    and gamma, and in beta one matrix product through the J_y eigenvectors.
    They are interpolated with cubic B-splines, exactly prefiltered in alpha
    and gamma and by a banded solve in beta. :meth:`analysis` is the exact
    transpose of :meth:`synthesis`.
    """

    def __init__(self, n_max: int, R_curv: float, oversample: int = 3):
        self.R_curv = R_curv
        self.degrees = [n for n in invariant_n_list(n_max)]
        self.J = max(self.degrees) // 2
        self.vectors = {n: invariant_vectors(n // 2) for n in self.degrees}
        self.eigen = {n: _jy_eigenvectors(n // 2) for n in self.degrees}
        self.norm = {n: np.sqrt(120.0 * (n + 1) / (2.0 * np.pi**2 * R_curv**3)) for n in self.degrees}
        self.M = scipy.fft.next_fast_len(oversample * (2 * self.J + 1))
        self.step = 2.0 * np.pi / self.M
        half = 2.0 * geometry.vertex_angle()
        n_beta = int(np.ceil(2 * half / self.step)) + 2 * _BETA_PAD + 1
        self.beta0 = 0.5 * np.pi - half - _BETA_PAD * self.step
        self.betas = self.beta0 + self.step * np.arange(n_beta)
        k = np.arange(-self.J, self.J + 1)
        self.phase = np.exp(-1j * np.outer(self.betas, k))                # (n_beta, 2J+1)
        m = np.arange(self.J, -self.J - 1, -1)
        self.columns = m % self.M
        self.symbol = (4.0 + 2.0 * np.cos(self.step * m)) / 6.0
        self.h = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
        e = np.eye(4)
        self.rotation = np.array([
            geometry.quat_mult(geometry.quat_mult(geometry.quat_conj(self.h), e[a + 1]),
                                   self.h)[1:] for a in range(3)])

    # Transforms between Wigner coefficients and the Euler grid
    def _block(self, n: int) -> slice:
        return slice(self.J - n // 2, self.J + n // 2 + 1)

    def _grid_coordinates(self, q: NDArray):
        alpha, beta, gamma = euler_angles(geometry.quat_mult(q, self.h))
        coords = []
        for value, periodic in ((beta - self.beta0, False), (np.mod(alpha, 2 * np.pi), True),
                                (np.mod(gamma, 2 * np.pi), True)):
            u = value / self.step
            base = np.floor(u).astype(np.int64)
            coords.append((base - 1, _bspline_weights(u - base), periodic))
        lo = coords[0][0]
        if lo.min() < 0 or lo.max() + 3 >= len(self.betas):
            raise ValueError('points lie outside the beta band of the Euler grid')
        return coords

    def _stencil(self, coords):
        """Flat grid indices and weights of the 64 B-spline stencil nodes."""
        (b0, wb, _), (a0, wa, _), (g0, wg, _) = coords
        M, n_beta = self.M, len(self.betas)
        for db in range(4):
            for da in range(4):
                ia = (a0 + da) % M
                for dg in range(4):
                    yield ((b0 + db) * M + ia) * M + (g0 + dg) % M, wb[db] * wa[da] * wg[dg]

    def _synthesize_grid(self, C: dict[int, NDArray]) -> NDArray:
        """B-spline coefficient grid (n_beta, M, M) of Re sum_j C^j D^j."""
        size = 2 * self.J + 1
        Y = np.zeros((size, size, size), dtype=complex)            # [k, m, m']
        for n, Cn in C.items():
            U = self.eigen[n]
            b = self._block(n)
            Y[b, b, b] += np.einsum('mk,nk,mn->kmn', U, U.conj(), Cn)
        X = (self.phase @ Y.reshape(size, -1)).reshape(-1, size, size)
        X /= self.symbol[None, :, None] * self.symbol[None, None, :]
        grid = np.empty((len(self.betas), self.M, self.M))
        for l in range(len(self.betas)):
            G = np.zeros((self.M, self.M), dtype=complex)
            G[np.ix_(self.columns, self.columns)] = X[l]
            grid[l] = scipy.fft.fft2(G, workers=-1).real
        _bspline_prefilter(grid)
        return grid

    def _gather(self, grid: NDArray, q: NDArray) -> NDArray:
        flat = grid.reshape(-1)
        out = np.zeros(len(q))
        for index, weight in self._stencil(self._grid_coordinates(q)):
            out += weight * flat[index]
        return out

    def _analyse_grid(self, q: NDArray, values: NDArray) -> dict[int, NDArray]:
        """Sums A^j_{mm'} = sum_c values_c conj(D^j_{mm'}(q_c)), by the transposed synthesis."""
        grid = np.zeros(len(self.betas) * self.M * self.M)
        for index, weight in self._stencil(self._grid_coordinates(q)):
            np.add.at(grid, index, weight * values)
        grid = grid.reshape(len(self.betas), self.M, self.M)
        _bspline_prefilter(grid)
        size = 2 * self.J + 1
        Z = np.empty((len(self.betas), size, size), dtype=complex)
        for l in range(len(self.betas)):
            Z[l] = (scipy.fft.ifft2(grid[l], workers=-1) * self.M**2)[np.ix_(self.columns, self.columns)]
        Z /= self.symbol[None, :, None] * self.symbol[None, None, :]
        Zk = (self.phase.T @ Z.reshape(len(self.betas), -1)).reshape(size, size, size)
        A = {}
        for n in self.degrees:
            U = self.eigen[n]
            b = self._block(n)
            A[n] = np.einsum('mk,nk,kmn->mn', U, U.conj(), Zk[b, b, b])
        return A

    # The orthonormal invariant basis
    def _wigner_coefficients(self, b: dict[int, NDArray]) -> dict[int, NDArray]:
        return {n: self.norm[n] * self.vectors[n].T @ bn for n, bn in b.items()}

    def analysis(self, q: NDArray, values: NDArray) -> dict[int, NDArray]:
        """Projections b_n[i, m'] = sum_c values_c conj(Y_{i m'}(q_c)) of point values."""
        A = self._analyse_grid(q, np.asarray(values, dtype=np.float64))
        return {n: self.norm[n] * self.vectors[n].conj() @ A[n] for n in self.degrees}

    def synthesis(self, b: dict[int, NDArray], q: NDArray) -> NDArray:
        """Field values Re sum_n sum_{i m'} b_n[i, m'] Y_{i m'}(q) at points q."""
        return self._gather(self._synthesize_grid(self._wigner_coefficients(b)), q)

    def gradient(self, b: dict[int, NDArray], q: NDArray) -> NDArray:
        r"""
        Gradient of the synthesized field on the unit S^3, as R^4 tangent vectors (N, 4).

        The derivative of D(p) along the left-invariant field p e_b is
        D(p)(-2i J_b), so the coefficients C (-2i J_b)^T synthesize it. A
        derivative along q e_a is one along p e'_a with
        e'_a = h^{-1} e_a h, since p = q h.
        """
        C = self._wigner_coefficients(b)
        along = np.empty((len(q), 3))
        for axis in range(3):
            Cb = {n: Cn @ (-2j * angular_momentum(n // 2)[axis]).T for n, Cn in C.items()}
            along[:, axis] = self._gather(self._synthesize_grid(Cb), q)
        along = along @ self.rotation.T
        e = np.eye(4)
        return sum(along[:, a, None] * geometry.quat_mult(q, e[a + 1][None, :]) for a in range(3))


# --- Dodecahedral displacement field: spectral budget and noise -------------
#
# The potential is white noise on the fundamental domain, repeated on its 120
# I* images and convolved with a kernel of geodesic distance. The repeated
# noise has no projection on modes that are not I*-invariant, and the kernel
# multiplies degree n by its Funk-Hecke coefficient lambda_n. With
# lambda_n = sqrt(P(k_n)) / k_n^2 and k_n = sqrt(n(n+2)) / R, the potential is
# a Gaussian field on the invariant modes with power P(k_n), continuous
# across the identified faces. The kernel is split as in Ewald summation,
# with the same noise driving a short part convolved on a chart mesh
# (stepsic/lpt.py) and a long part on the invariant harmonics. Lengths are
# in the internal units of the run, like R_curv and the tabulated spectrum.

# Split scale a of the Ewald split, per R_CURV (50 Mpc at R_CURV = 3100 Mpc).
DODECAHEDRAL_SPLIT_SCALE_PER_R = 1.0 / 62.0

# Truncation radius r_t of the short-range kernel, per split scale.
DODECAHEDRAL_TRUNCATION_PER_SPLIT = 10.0

# The long part carries every invariant degree where |lambda_L| is at least
# this fraction of lambda, among the degrees whose displacement amplitude
# lambda k is at least this fraction of the largest.
DODECAHEDRAL_LONG_TOLERANCE = 1e-3

# The target spectrum is tapered by exp(-(k/k_T)^12), with k_T this fraction
# of the physical Nyquist wavenumber of the chart mesh at the domain center.
DODECAHEDRAL_TAPER_FRACTION = 0.9

_TAPER_POWER = 12

# The taper reaches 1e-16 at 1.35 k_T; no degree above that is tabulated.
_TAPER_END = 1.35

# Quadrature points per period of the fastest integrand on the kernel table.
_POINTS_PER_PERIOD = 32

# Mesh nodes per batch when drawing noise and making images.
_NODES_PER_BATCH = 262_144


class ShortSplit(NamedTuple):
    """
    Ewald split of a set of Funk-Hecke coefficients.

    Attributes
    ----------
    lam_spectral : ndarray
        lambda_n (1 - exp(-k_n^2 a^2)), the short part before truncation.
    lam_short : ndarray
        lambda_S,n, the Funk-Hecke coefficients of the truncated short kernel.
    lam_long : ndarray
        lambda_L,n = lambda_n - lambda_S,n.
    n_long : int
        Largest degree the long part carries.
    split_scale : float
        Split scale a.
    truncation : float
        Truncation radius r_t.
    """
    lam_spectral: NDArray
    lam_short: NDArray
    lam_long: NDArray
    n_long: int
    split_scale: float
    truncation: float


def taper_wavenumber(spacing: float) -> float:
    """
    Taper wavenumber k_T of a chart mesh of spacing h.

    The conformal factor is 2 at the domain center and smaller elsewhere, so
    the physical spacing 2h at the center is the coarsest in the domain.
    """
    return DODECAHEDRAL_TAPER_FRACTION * np.pi / (2.0 * spacing)


def target_coefficients(kh: NDArray, pk: NDArray, R_curv: float, k_taper: float) -> NDArray:
    r"""
    Funk-Hecke coefficients lambda_n of the displacement potential.

    :math:`\lambda_n = \sqrt{P(k_n)}/k_n^2 \cdot \exp(-(k_n/k_T)^{12})` for
    n = 0, 1, ... up to the degree where the taper reaches 1e-16, with
    lambda_0 = 0. The spectrum is interpolated in log-log space and
    extrapolated as in :func:`generate_delta_k`.
    """
    n_max = int(np.ceil(_TAPER_END * k_taper * R_curv))
    degree = np.arange(n_max + 1)
    k = np.sqrt(degree * (degree + 2.0)) / R_curv
    spline = CubicSpline(np.log(kh), np.log(pk), extrapolate=True)
    lam = np.zeros(n_max + 1)
    lam[1:] = (np.exp(0.5 * spline(np.log(k[1:]))) / k[1:]**2
               * np.exp(-(k[1:] / k_taper)**_TAPER_POWER))
    return lam


def _smooth_step(t: NDArray) -> NDArray:
    """Smooth (C-infinity) step, 0 for t <= 0 and 1 for t >= 1."""
    t = np.clip(t, 0.0, 1.0)
    rise = np.where(t > 0.0, np.exp(-1.0 / np.where(t > 0.0, t, 1.0)), 0.0)
    fall = np.where(t < 1.0, np.exp(-1.0 / np.where(t < 1.0, 1.0 - t, 1.0)), 0.0)
    return rise / (rise + fall)


def split_coefficients(lam: NDArray, R_curv: float, k_resolved: float,
                       oversample: int = 1) -> ShortSplit:
    r"""
    Ewald split of lambda_n into a truncated short part and a long part.

    The short part has the spectral coefficients
    :math:`\lambda_n (1 - e^{-k_n^2 a^2})`. Its real-space kernel is
    multiplied by a C-infinity step falling from 1 at r_t/2 to 0 at r_t, and
    :math:`\lambda_{S,n}` are the Funk-Hecke coefficients of that truncated
    kernel. The long part is :math:`\lambda_n - \lambda_{S,n}`, so the two
    parts driven by the same noise add up to lambda exactly.

    ``n_long`` is the largest invariant degree with
    :math:`|\lambda_{L,n}| \geq` ``DODECAHEDRAL_LONG_TOLERANCE`` :math:`\lambda_n` among
    those that carry displacement: :math:`k_n \leq` ``k_resolved`` (above it
    the target is tapered away), and a displacement amplitude
    :math:`\lambda_n k_n` of at least ``DODECAHEDRAL_LONG_TOLERANCE`` of the largest.
    ``oversample`` refines the quadrature grid of the kernel table.
    """
    lam = np.asarray(lam, dtype=np.float64)
    degree = np.arange(len(lam))
    k = np.sqrt(degree * (degree + 2.0)) / R_curv
    split_scale = DODECAHEDRAL_SPLIT_SCALE_PER_R * R_curv
    truncation = DODECAHEDRAL_TRUNCATION_PER_SPLIT * split_scale
    lam_spectral = lam * (1.0 - np.exp(-(k * split_scale)**2))

    chi_t = truncation / R_curv
    periods = 2.0 * len(lam) * chi_t / (2.0 * np.pi)
    n_chi = max(4001, int(np.ceil(_POINTS_PER_PERIOD * periods)) + 1) * oversample
    chi = np.linspace(0.0, chi_t, n_chi)
    kernel = _truncated_kernel(lam_spectral, chi, R_curv, truncation)
    lam_short = funk_hecke(kernel, chi, degree, R_curv)
    lam_long = lam - lam_short

    amplitude = lam * k
    checked = degree[(degree > 0) & (k <= k_resolved)
                     & (amplitude >= DODECAHEDRAL_LONG_TOLERANCE * amplitude.max())]
    checked = checked[[invariant_multiplicity(int(n)) > 0 for n in checked]]
    above = checked[np.abs(lam_long[checked]) >= DODECAHEDRAL_LONG_TOLERANCE * lam[checked]]
    n_long = int(above.max()) if len(above) else 0
    return ShortSplit(lam_spectral, lam_short, lam_long, n_long, split_scale, truncation)


def _truncated_kernel(lam_spectral: NDArray, chi: NDArray, R_curv: float,
                      truncation: float) -> NDArray:
    """Kernel of lam_spectral times the smooth step falling from r_t/2 to r_t."""
    r = R_curv * np.asarray(chi)
    return (zonal_kernel(lam_spectral, chi, R_curv)
            * _smooth_step((truncation - r) / (0.5 * truncation)))


def node_positions(nodes: NDArray, n: int, spacing: float) -> NDArray:
    """Chart positions ((i, j, k) + 1/2 - n/2) h of mesh nodes given by flat index."""
    index = np.stack(np.unravel_index(nodes, (n, n, n)), axis=-1)
    return (index + (0.5 - n / 2)) * spacing


def domain_nodes(n: int, spacing: float, R_curv: float) -> NDArray:
    """
    Flat indices, in increasing order, of the mesh nodes inside the domain.

    Only nodes in the domain's bounding cube are tested, one x-plane at a
    time.
    """
    coord = (np.arange(n) + (0.5 - n / 2)) * spacing
    span = np.flatnonzero(np.abs(coord) <= geometry.chart_half_width(R_curv) + spacing)
    y, z = np.meshgrid(coord[span], coord[span], indexing='ij')
    plane = (span[:, None] * n + span[None, :]).ravel()
    found = []
    for i in span:
        x = np.stack([np.full(y.size, coord[i]), y.ravel(), z.ravel()], axis=1)
        inside = geometry.in_dodecahedral_domain(geometry.inverse_stereo(x, R_curv))
        found.append(i * n * n + plane[inside])
    return np.concatenate(found)


def node_noise(nodes: NDArray, n: int, spacing: float, R_curv: float, seed: int) -> NDArray:
    r"""
    White noise of unit intensity per physical volume at the domain nodes.

    Node c carries a Gaussian of variance :math:`\Omega(x_c)^3 h^3`, its
    physical cell volume. The standard normal at node (i, j, k) comes from
    Philox4x64-10 with key (seed, 0) and counter
    (i - n/2, j - n/2, k - n/2, 1): the signed node indices about the domain
    center, stored as uint64 two's complement. Counter word 3 = 1 keeps these
    draws apart from the Fourier modes of :func:`white_noise`.
    """
    key = np.array((np.uint64(seed), np.uint64(0)), dtype=np.uint64)
    noise = np.empty(len(nodes))
    for start in range(0, len(nodes), _NODES_PER_BATCH):
        block = nodes[start:start + _NODES_PER_BATCH]
        counters = np.empty((len(block), 4), dtype=np.uint64)
        index = np.stack(np.unravel_index(block, (n, n, n)), axis=-1) - n // 2
        counters[:, :3] = index.astype(np.int64).astype(np.uint64)
        counters[:, 3] = 1
        volume = geometry.conformal_factor(node_positions(block, n, spacing), R_curv)**3 * spacing**3
        noise[start:start + len(block)] = (
            np.sqrt(2.0) * philox_complex_gaussian(counters, key).real * np.sqrt(volume))
    return noise


# --- Dodecahedral chart mesh, images and kernel tables -----------------------
#
# The short part of the dodecahedral potential is convolved on a cubic mesh
# in the chart (DodecahedralPotential in stepsic/lpt.py). The mesh, the I*
# images of the domain nodes, the scale nodes of the kernel's factorization
# and the kernel's Fourier transform are set here.

# Rank of the factorization of the chart kernel in s = sqrt(Omega).
_RANK = 3

# Cells between the farthest source the kernel reaches and the edge of the
# chart mesh, for the stencil of the image deposit.
_EDGE_CELLS = 2

# Samples of the kernel's Fourier transform per pi / (chord of r_t).
_TRANSFORM_SAMPLES = 16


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


def scale_nodes(R_curv: float) -> NDArray:
    """Chebyshev nodes in s = sqrt(Omega) from the radial reach to the center."""
    lo = np.sqrt(geometry.conformal_factor(np.array([_radial_reach(R_curv), 0.0, 0.0]), R_curv))
    hi = np.sqrt(2.0)
    order = np.arange(_RANK)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos((2 * order + 1) * np.pi / (2 * _RANK))


def node_images(nodes: NDArray, n: int, spacing: float, R_curv: float):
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


def kernel_transform(split: ShortSplit, R_curv: float, spacing: float,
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
