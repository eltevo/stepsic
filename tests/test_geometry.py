from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from stepsic import geometry
from stepsic.geometry import CylindricalConstantVolume, SphericalBinner, SphericalConstantVolume


@pytest.mark.parametrize(
    ("binner", "compact_measure"),
    [
        # Volume of an S^3 cap of angle omega is proportional to 2 omega - sin(2 omega).
        (SphericalConstantVolume(10.0, 8, 30.0), lambda w: 2.0 * w - np.sin(2.0 * w)),
        # Area of an S^2 cap of angle omega is proportional to 1 - cos(omega).
        (CylindricalConstantVolume(10.0, 8, 30.0), lambda w: 1.0 - np.cos(w)),
    ],
    ids=["spherical", "cylindrical"],
)
def test_constant_volume_binners__enclose_equal_compact_volume(binner, compact_measure) -> None:
    """Constant-volume shells hold equal volumes of the compact space.

    The stereographic projection maps radius r to the compact angle
    omega = 2 arctan(r / D_s) with D_s = 2 R_4D = 20 (Racz 2018, eqs. 4-5).
    """
    omega = 2.0 * np.arctan(np.array([binner.r_limit(i) for i in range(9)]) / 20.0)
    increments = np.diff(compact_measure(omega))
    # Root inversion and trigonometric round trips accumulate float64 error.
    np.testing.assert_allclose(increments, increments[0], rtol=2e-8, atol=2e-10)


@pytest.mark.parametrize("y", [0.0, 1e-6, 1.0, np.pi, 2.0 * np.pi - 1e-6, 2.0 * np.pi])
def test_invert_x_minus_sin_x__converges_up_to_2pi(y) -> None:
    """The outermost constant-volume shell needs the inverse right up to 2 pi.

    scipy's bracketed brentq is the independent root oracle; near both ends
    the derivative of x - sin(x) vanishes and a naive starter stalls.
    """
    actual = float(SphericalBinner.invert_x_minus_sin_x(y, tol=1e-10)[0])
    expected = brentq(lambda x: x - np.sin(x) - y, 0.0, 2.0 * np.pi, xtol=1e-14)
    # hybr stops on the residual, brentq on the bracket width.
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-8)


def test_istar__is_the_binary_icosahedral_group() -> None:
    """I* holds 120 distinct unit quaternions, closed under products, with +1 and -1.

    The binary icosahedral group is the set of the 120 vertices of the
    600-cell (Coxeter, Regular Polytopes), a group under quaternion
    multiplication that contains +1 and -1. The fundamental domain and the
    wrap are defined by this set, so a missing or wrong element misplaces the
    identified faces. A unit quaternion p belongs to the set exactly when its
    largest dot product with the elements is 1.
    """
    g = geometry.istar()
    assert g.shape == (120, 4)
    # The BFS normalizes every product: float64 roundoff only.
    np.testing.assert_allclose(np.linalg.norm(g, axis=1), 1.0, rtol=0.0, atol=1e-12)
    dots = g @ g.T
    np.fill_diagonal(dots, -np.inf)
    assert dots.max() < np.cos(np.radians(36.0)) + 1e-12, 'elements must be distinct'

    products = geometry.quat_mult(g[:, None, :], g[None, :, :]).reshape(-1, 4)
    np.testing.assert_allclose((products @ g.T).max(axis=1), 1.0, rtol=0.0, atol=1e-12)
    for unit in (geometry.E0, -geometry.E0):
        assert np.isclose((g @ unit).max(), 1.0, rtol=0.0, atol=1e-12)


def test_istar__twelve_nearest_elements_at_36_degrees() -> None:
    """The domain center e0 has exactly 12 nearest elements, 36 degrees away.

    In the 120-cell every dodecahedral cell has 12 face neighbors whose
    centers lie pi/5 from its own center; these 12 elements identify the
    opposite faces of the domain. A wrong count or angle changes which faces
    are identified and where the domain ends.
    """
    g = geometry.istar()
    angles = np.degrees(np.arccos(np.clip(g @ geometry.E0, -1.0, 1.0)))
    nonzero = np.sort(angles[angles > 1e-6])
    # arccos of a float64 cosine: roundoff below 1e-6 degrees.
    np.testing.assert_allclose(nonzero[:12], 36.0, rtol=0.0, atol=1e-6)
    assert nonzero[12] > 36.0 + 1.0


def test_in_dodecahedral_domain__boundary_at_18_degrees_toward_a_face(tiny_chunks) -> None:
    """Toward each of the 12 neighbors, the domain ends at 18 degrees.

    The fundamental domain is the Voronoi cell of e0, bounded by the
    perpendicular bisectors with its 12 neighbors at 36 degrees, so its
    inradius is pi/10. Points on the geodesic from e0 toward a neighbor are
    inside up to 18 degrees and outside beyond it. A misplaced face moves this
    boundary and with it the particle load and the wrap.
    """
    g = geometry.istar()
    neighbors = g[np.isclose(g @ geometry.E0, np.cos(np.radians(36.0)))]
    assert len(neighbors) == 12
    directions = neighbors[:, 1:] / np.linalg.norm(neighbors[:, 1:], axis=1, keepdims=True)
    for angle, expected in ((5.0, True), (17.9, True), (18.1, False), (30.0, False)):
        c = np.radians(angle)
        q = np.column_stack([np.full(12, np.cos(c)), np.sin(c) * directions])
        np.testing.assert_array_equal(geometry.in_dodecahedral_domain(q), expected, err_msg=f'{angle} degrees')


def test_conformal_factor__integrates_to_volume_of_s3() -> None:
    """The chart's volume factor Omega^3 integrates over R^3 to Vol(S^3) = 2 pi^2 R^3.

    Omega = 2R^2/(R^2 + r^2) maps a chart length to a physical length, so
    Omega^3 d^3x is the physical volume element. The field's white noise at
    each chart mesh node has variance Omega^3 h^3, the node's physical
    volume; a wrong factor would make the field's variance change across
    the domain.
    """
    R = 3100.0
    integral, _ = quad(
        lambda r: geometry.conformal_factor(np.array([r, 0.0, 0.0]), R)**3 * 4.0 * np.pi * r**2,
        0.0, np.inf)
    # quad's default relative tolerance is 1.5e-8.
    np.testing.assert_allclose(integral, 2.0 * np.pi**2 * R**3, rtol=1e-7, atol=0.0)


def test_stereo_vel_transform__keeps_the_physical_speed(tiny_chunks) -> None:
    """A wrapped particle keeps its physical speed Omega |v|.

    The wrap maps a particle by left multiplication with an element of I*,
    an isometry of S^3, and the chart metric is Omega^2 dx^2, so the physical
    speed is unchanged. Particles here start outside the domain, beyond its
    largest chart radius, so every one is mapped by a nontrivial element. A
    Jacobian that drops its lift, transport or projection step changes the
    speed.
    """
    R = 3100.0
    rng = np.random.default_rng(4)
    x_in = rng.uniform(550.0, 800.0, size=(200, 3)) * rng.choice([-1.0, 1.0], size=(200, 3))
    q_in = geometry.inverse_stereo(x_in, R)
    assert not geometry.in_dodecahedral_domain(q_in).any()
    q_out = geometry.wrap_dodecahedral(q_in)
    x_out = geometry.stereo_project(q_out, R)
    v_in = rng.normal(size=(200, 3)) * 100.0
    v_out = geometry.stereo_vel_transform(q_in, q_out, x_in, x_out, v_in, R)
    speed_in = geometry.conformal_factor(x_in, R) * np.linalg.norm(v_in, axis=1)
    speed_out = geometry.conformal_factor(x_out, R) * np.linalg.norm(v_out, axis=1)
    # A few dozen float64 operations: roundoff only.
    np.testing.assert_allclose(speed_out, speed_in, rtol=1e-12, atol=0.0)
