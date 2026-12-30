from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
import scipy.fft
from scipy.signal import convolve

from stepsic.field import generate_delta_k, white_noise
from stepsic.lpt import lpt1, lpt2
from stepsic.particles import create_grid

N = 16
BOX = 16.0
CELL = BOX / N
K_FUND = 2.0 * np.pi / BOX
G2 = -3.0 / 7.0


def _lattice() -> np.ndarray:
    return create_grid((N, N, N), CELL, return_coords=False)


def _density_mode(positions: np.ndarray, modes, weights=None) -> np.ndarray:
    """Fourier modes (1/N) sum_j w_j exp(-i k.x_j) of a particle set or sampled field.

    With unit weights this is the Eulerian density contrast carried by
    equal-mass particles at every k != 0 of a regular lattice.
    """
    k = K_FUND * np.asarray(modes, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(positions))
    return np.concatenate([
        weights @ np.exp(-1j * (positions @ kb.T)) / len(positions)
        for kb in np.array_split(k, max(1, len(k) // 128))
    ])


def test_lpt1__particle_density_reproduces_input_modes(tiny_chunks) -> None:
    """The displaced lattice carries the requested linear density field.

    Continuity gives delta = -div(Psi) at first order, so the Eulerian
    density of the Zel'dovich particles must equal the input delta mode
    by mode, up to terms of relative size delta_rms ~ 1e-4. Sign, gradient
    axis, Poisson normalisation, or an error in where the particles are
    read on the FFT mesh all break this identity at O(1).
    """
    kh = np.geomspace(1e-3, 1e2, 64)
    delta_k = generate_delta_k(kh, 1e-8 / kh, (N, N, N), CELL, seed=42)
    delta = scipy.fft.irfftn(delta_k, s=(N, N, N)).ravel()
    q = _lattice()
    x, _ = lpt1(q, delta_k, (N, N, N), CELL, 1.0, 0.0, method="cic")

    # Every non-DC mode of the half space below the Nyquist index.
    grid = np.arange(-(N // 2) + 1, N // 2)
    modes = np.array(
        [(i, j, l) for i in grid for j in grid for l in range(N // 2) if l > 0 or (i, j) > (0, 0)]
    )
    wanted = _density_mode(q, modes, weights=delta)
    got = _density_mode(x, modes)
    scale = np.sqrt(np.mean(np.abs(wanted) ** 2))
    # Second-order terms are ~delta_rms (1e-4) of the first-order mode.
    assert np.max(np.abs(got - wanted)) <= 1e-3 * scale


def test_lpt2__second_order_density_matches_perturbation_theory_kernel(tiny_chunks) -> None:
    """2LPT reproduces the second-order Eulerian density kernel F2.

    For two orthogonal waves of equal |k|, standard perturbation theory
    gives F2(k1, k2) = 5/7 (Bernardeau et al. 2002, eq. 45 at mu = 0),
    while Zel'dovich alone gives 1/2 and a reversed second-order term
    gives 2/7. With D2 = -(3/7) D1^2 (Einstein-de Sitter) the (k1 + k2)
    mode of the particle density is 2 F2 delta(k1) delta(k2), independent
    of the sign conventions used inside lpt2.
    """
    eps = 1e-2
    q = _lattice()
    delta = eps * (np.cos(K_FUND * q[:, 0]) + np.cos(K_FUND * q[:, 1]))
    delta_k = scipy.fft.rfftn(delta.reshape(N, N, N))
    x, _ = lpt2(q, delta_k, (N, N, N), CELL, 1.0, -3.0 / 7.0, 0.0, 0.0, method="cic")

    d1x, d1y = _density_mode(q, [(1, 0, 0), (0, 1, 0)], weights=delta)
    d2 = _density_mode(x, [(1, 1, 0)])[0]
    F2 = d2 / (2.0 * d1x * d1y)
    # Fourth-order corrections are eps^2 = 1e-4 of the second-order mode.
    np.testing.assert_allclose(F2, 5.0 / 7.0, rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("compensate", [False, True])
@pytest.mark.parametrize(("method", "order"), [("ngp", 1), ("cic", 2), ("tsc", 3)])
def test_lpt1__off_grid_particles_receive_their_own_displacement(
    method, order, compensate
) -> None:
    """Particles between mesh nodes get the displacement of their own position.

    The mesh value i describes the field at the voxel centre, where the
    lattice particles sit. Interpolating a plane wave to arbitrary positions
    must therefore reproduce Psi(x) without a phase shift, attenuated only by
    the kernel window sinc(k dx / 2)^p (Hockney & Eastwood 1988, sec. 5-3),
    and with unit amplitude once `compensate` divides that window out. A
    kernel centred off the node hands every particle the displacement of a
    point displaced by a fraction of this mesh's cell; meshes of different
    cell size then disagree, and the origin shift no longer gives the
    multiresolution levels a common origin.
    """
    amplitude = 0.1
    q = _lattice()
    delta = -amplitude * np.cos(K_FUND * q[:, 0])
    delta_k = scipy.fft.rfftn(delta.reshape(N, N, N))
    samples = 256 * N
    x = np.zeros((samples, 3))
    x[:, 0] = -BOX / 2 + (np.arange(samples) + 0.5) * BOX / samples
    xpert, _ = lpt1(
        x, delta_k, (N, N, N), CELL, 1.0, 0.0, method=method, compensate=compensate
    )
    psi = xpert[:, 0] - x[:, 0]

    # Analytic solution Psi_x = (A / k) sin(k x); project the measured field on it.
    in_phase = 2.0 * np.mean(psi * np.sin(K_FUND * x[:, 0])) * K_FUND / amplitude
    quadrature = 2.0 * np.mean(psi * np.cos(K_FUND * x[:, 0])) * K_FUND / amplitude
    shift_in_cells = np.arctan2(-quadrature, in_phase) / K_FUND / CELL
    transfer = np.hypot(in_phase, quadrature)
    window = 1.0 if compensate else np.sinc(K_FUND * CELL / (2.0 * np.pi)) ** order
    # 256 samples per cell integrate the piecewise-polynomial field to ~1e-5.
    assert abs(shift_in_cells) <= 1e-3
    np.testing.assert_allclose(transfer, window, rtol=1e-4, atol=0.0)


def test_lpt1__nyquist_axis_exchange_and_reflection_preserve_tangential_motion(
    tiny_chunks,
) -> None:
    """A Nyquist standing wave has only tangential motion at the nodes.

    The normal derivative vanishes under reflection, but the normal
    wavenumber still enters the Poisson denominator. Exchanging x and z
    puts the same standing wave on the compressed FFT axis.
    """
    nvox = (6, 8, 10)
    dk = 1.25
    ix, iy, iz = np.indices(nvox)
    angle = 2 * np.pi * (iy / nvox[1] + iz / nvox[2]) + 0.7
    delta = (-1.0) ** ix * np.cos(angle)
    k = 2 * np.pi * np.array([3, 1, 1]) / (np.array(nvox) * dk)
    tangent = np.array([0, k[1], k[2]])
    sine = (-1.0) ** ix * np.sin(angle)
    expected = -sine[..., None] * tangent / (k @ k)

    def motion(field):
        q = create_grid(field.shape, dk, return_coords=False)
        delta_k = scipy.fft.rfftn(field)
        _, v = lpt1(q, delta_k, field.shape, dk, 1.0, 1.0)
        return v.reshape(*field.shape, 3)

    # Allow for double-precision transforms of a wave of unit amplitude.
    atol = 1e-14
    psi = motion(delta)
    np.testing.assert_allclose(psi, expected, rtol=0, atol=atol)
    for axis in (1, 2):
        swapped = motion(delta.swapaxes(0, axis))
        perm = [0, 1, 2]
        perm[0], perm[axis] = axis, 0
        restored = swapped.swapaxes(0, axis)[..., perm]
        np.testing.assert_allclose(restored, psi, rtol=0, atol=atol)
    for axis in (0, 2):
        reflected = motion(np.flip(delta, axis))
        target = np.flip(psi, axis).copy()
        target[..., axis] *= -1
        np.testing.assert_allclose(reflected, target, rtol=0, atol=atol)


def _isolated_lpt2(delta_k, nvox, dk):
    """Second-order displacement from positions and raw velocities."""
    q = create_grid(nvox, dk, return_coords=False)
    x, v = lpt2(q, delta_k, nvox, dk, g1=0, g2=G2, aHf1=0, aHf2=1)
    return (x - q).reshape(*nvox, 3), v.reshape(*nvox, 3)


def test_lpt2__nonparallel_high_k_waves_do_not_fold_into_interior(
    tiny_chunks,
) -> None:
    """Two high-frequency waves couple at their resolved difference.

    Their sum (12, 0, 0) would fold to (-4, 0, 0) on the native mesh.
    Cutting the inputs would also erase the difference (0, 4, 0).
    """
    amp = 0.01
    ix, iy, _ = np.indices((N, N, N))
    delta = amp * (
        np.cos(K_FUND * (6 * ix + 2 * iy)) + np.cos(K_FUND * (6 * ix - 2 * iy))
    )
    delta_k = scipy.fft.rfftn(delta)
    _, psi = _isolated_lpt2(delta_k, delta.shape, CELL)
    modes = np.fft.fftn(psi, axes=(0, 1, 2), norm="forward")

    # The two orderings of the pair give (1 - mu^2) delta_p delta_q.
    mu = (6**2 - 2**2) / (6**2 + 2**2)
    source = (1 - mu**2) * (amp / 2) ** 2
    expected = -1j * G2 * source / (4 * K_FUND)
    # Roundoff in the two transforms is about 1e-14 of the signal.
    atol = 1e-12 * abs(expected)
    np.testing.assert_allclose(modes[0, 4, 0, 1], expected, rtol=0, atol=atol)
    np.testing.assert_allclose(modes[-4, 0, 0], 0, rtol=0, atol=atol)
    target = np.zeros_like(psi)
    target[..., 1] = -2 * expected.imag * np.sin(4 * K_FUND * iy)
    np.testing.assert_allclose(psi, target, rtol=0, atol=2 * atol)


def _reference_displacement(source_k, dk):
    """Displacement from normalized full-complex source modes."""
    axes = [2 * np.pi * np.fft.fftfreq(n, dk) for n in source_k.shape]
    k = np.ix_(*axes)
    k2 = sum(v**2 for v in k)
    k2[0, 0, 0] = np.inf
    phi = -source_k / k2
    components = [np.fft.ifftn(1j * v * phi, norm="forward").real for v in k]
    return G2 * np.stack(components, axis=-1)


def test_lpt2__rectangular_padded_mesh_matches_doubled_reference(
    tiny_chunks,
) -> None:
    """Rectangular 2LPT agrees with products on a doubled mesh.

    Fast work lengths round each axis by a different ratio. The full
    complex reference halves the cell spacing uniformly and evaluates
    the three principal minors of the deformation tensor.
    """
    nvox = (14, 18, 22)
    dk = 1.25
    delta_k = white_noise(nvox, seed=137)
    disp, velocity = _isolated_lpt2(delta_k, nvox, dk)

    doubled = tuple(2 * n for n in nvox)
    interior = np.ix_(*(np.arange(1 - n // 2, n // 2) for n in nvox))
    delta = scipy.fft.irfftn(delta_k, s=nvox)
    density = np.zeros(doubled, dtype=complex)
    density[interior] = np.fft.fftn(delta, norm="forward")[interior]
    axes = [2 * np.pi * np.fft.fftfreq(m, dk / 2) for m in doubled]
    k = np.ix_(*axes)
    k2 = sum(v**2 for v in k)
    k2[0, 0, 0] = np.inf
    phi = -density / k2

    def h(i, j):
        return np.fft.ifftn(k[i] * k[j] * phi, norm="forward").real

    diagonal = [h(i, i) for i in range(3)]
    source = sum(
        diagonal[i] * diagonal[j] - h(i, j) ** 2
        for i, j in combinations(range(3), 2)
    )
    source_k = np.zeros(nvox, dtype=complex)
    source_k[interior] = np.fft.fftn(source, norm="forward")[interior]
    expected = _reference_displacement(source_k, dk)

    assert np.max(np.abs(expected)) > 0.1
    # Allow for FFT roundoff and subtracting the lattice positions.
    atol = 1e-12 * np.max(np.abs(expected))
    np.testing.assert_allclose(velocity, expected, rtol=0, atol=atol)
    np.testing.assert_allclose(disp, expected, rtol=0, atol=atol)


def test_lpt2__caller_supplied_nyquist_matches_direct_convolution(
    tiny_chunks,
) -> None:
    """Direct pair sums retain even and tangential Nyquist derivatives.

    A nonzero mean and populated faces, edges and corners expose DC
    leakage, missing endpoint weights and incorrect mixed derivatives.
    Each full convolution sums signed pairs without cyclic wrapping.
    """
    nvox = (4, 6, 8)
    dk = 1.5
    delta = np.random.default_rng(7).normal(loc=1.5, size=nvox)
    delta_k = scipy.fft.rfftn(delta)
    _, psi = _isolated_lpt2(delta_k, nvox, dk)

    modes = np.ix_(*(np.arange(-(n // 2), n // 2 + 1) for n in nvox))
    density = np.fft.fftn(delta, norm="forward")[modes]
    boundary = [2 * np.abs(p) == n for p, n in zip(modes, nvox)]
    for plane in boundary:
        density *= np.where(plane, 0.5, 1.0)
    k = [2 * np.pi * p / (n * dk) for p, n in zip(modes, nvox)]
    k2 = sum(v**2 for v in k)
    k2[tuple(n // 2 for n in nvox)] = np.inf
    phi = -density / k2

    def pairs(a, b):
        return convolve(a, b, mode="full", method="direct")

    source = 0
    for i, j in combinations(range(3), 2):
        mixed = np.where(boundary[i] | boundary[j], 0, k[i] * k[j] * phi)
        source += pairs(k[i] ** 2 * phi, k[j] ** 2 * phi)
        source -= pairs(mixed, mixed)

    # The full convolution spans -n through +n along each axis.
    interior = np.ix_(*(np.arange(1 - n // 2, n // 2) for n in nvox))
    shifted = tuple(p + n for p, n in zip(interior, nvox))
    source_k = np.zeros(nvox, dtype=complex)
    source_k[interior] = source[shifted]
    expected = _reference_displacement(source_k, dk)

    assert np.max(np.abs(expected)) > 1e-2
    # Compare every component to the FFT roundoff scale of the peak.
    atol = 1e-12 * np.max(np.abs(expected))
    np.testing.assert_allclose(psi, expected, rtol=0, atol=atol)
