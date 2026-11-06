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

import logging

import scipy
import numpy as np
from scipy.interpolate import CubicSpline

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
