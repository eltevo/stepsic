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

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import root

from stepsic.config import NUMERICS


class SphericalBinner(ABC):
    r"""
    Base class for radial binning strategies in the non-compact
    (:math:`\mathbb{R}^3`) space of a spherical StePS simulation.

    Subclasses implement :meth:`r_limit` to define the radial bin edges.
    """

    @abstractmethod
    def r_limit(self, i: int) -> float:
        """Return the outer edge of the i-th radial bin."""
        ...


    def shell_volume(self, i: int) -> float:
        r"""Volume of the i-th spherical shell.

        .. math::
            V_i = \frac{4\pi}{3}\left(r_{i+1}^3 - r_i^3\right)
        """
        r0, r1 = self.r_limit(i), self.r_limit(i + 1)
        return 4.0 / 3.0 * np.pi * (r1**3 - r0**3)


    @staticmethod
    def invert_x_minus_sin_x(
        y: float | NDArray[np.floating],
        *,
        method: str = 'hybr',
        tol: float = 1e-06,
    ) -> NDArray[np.floating]:
        r"""
        Solve :math:`x - \sin(x) = y` for :math:`x \in [0, 2\pi]`.

        The function :math:`f(x) = x - \sin(x)` is monotonically
        increasing on :math:`[0, 2\pi]` with :math:`f(0) = 0` and
        :math:`f(2\pi) = 2\pi`.  This solver handles the full range
        needed by constant-volume binning, where the doubled-angle form
        :math:`2\omega - \sin(2\omega)` can reach :math:`2\pi` when the
        simulation radius is large relative to :math:`R_{4D}`.

        Uses ``scipy.optimize.root`` with an initial guess of
        :math:`x_0 = y + \sin(y)` (first-order Kepler-equation trick).

        Parameters
        ----------
        y : float or ndarray
            Target value(s); must satisfy :math:`0 \le y \le 2\pi`.
        method : str, optional
            Root-finding algorithm (default ``'hybr'``).
        tol : float, optional
            Absolute tolerance for the solver.

        Returns
        -------
        x : ndarray
            Solution(s) in :math:`[0, 2\pi]`.
        """
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if not np.all((y >= 0.0) & (y <= 2 * np.pi + 1e-10)):
            raise ValueError(f'y must be in [0, 2π], got y={y}')

        # Kepler-equation starter in the interior. Near either endpoint the
        # derivative vanishes, so use x - sin(x) ~ x^3/6 (and its reflection)
        # to keep the solver away from the flat endpoint.
        x0 = y + np.sin(y)
        near_lower = y < 0.1
        near_upper = y > 2 * np.pi - 0.1
        x0 = np.where(near_lower, np.cbrt(6.0 * y), x0)
        x0 = np.where(
            near_upper,
            2 * np.pi - np.cbrt(6.0 * (2 * np.pi - y)),
            x0,
        )
        x0 = np.clip(x0, 0.0, 2 * np.pi)

        sol = root(lambda x: x - np.sin(x) - y,
                   x0=x0, method=method, tol=tol)
        if not sol.success:
            raise RuntimeError(f'Root finding failed: {sol.message}')
        return sol.x


class SphericalLinear(SphericalBinner):
    r"""
    Equal angular-step binning in the non-compact :math:`\mathbb{R}^3`
    space.

    The angular step is :math:`\Delta\alpha`, and the radial limit
    of the *i*-th bin is:

    .. math::
        r_i = R_{4D} \, \tan(i \, \Delta\alpha)

    where :math:`R_{4D} = D_{4D}/2`. The angular coordinate here is
    defined by :math:`\alpha = \arctan(r/R_{4D})`.

    Parameters
    ----------
    r_4d : float
        Radius of the compactification sphere (:math:`D_{4D}/2`).
    n_bins : int
        Number of radial bins.
    last_cell_size : float
        Fractional size of the outermost cell relative to the
        uniform angular step.
    """

    def __init__(self, r_4d: float, n_bins: int, last_cell_size: float):
        self.r_4d = r_4d
        self.n_bins = n_bins
        self.last_cell_size = last_cell_size
        self.d_omega = np.pi / (2 * (self.n_bins + self.last_cell_size))

    def r_limit(self, i: int) -> float:
        omega = i * self.d_omega
        return self.r_4d * np.tan(omega)


class SphericalConstantVolume(SphericalBinner):
    r"""
    Constant-volume binning on the compact 3-sphere.

    Each bin encloses the same volume on :math:`S^3`, which translates
    to unequal radial steps in the non-compact :math:`\mathbb{R}^3`
    space.  The bin boundaries are found by inverting the relation
    :math:`x - \sin(x) = y`.

    The stereographic projection is:

    .. math::
        r = D_s \, \tan\!\left(\frac{\omega}{2}\right), \qquad
        \omega = 2 \arctan\!\left(\frac{r}{D_s}\right),

    where :math:`D_s = 2\,R_{4D}` is the diameter of the compactification
    sphere and :math:`\omega \in [0, \pi)` is the hyperspherical arc
    angle measured from the tangent point.

    Parameters
    ----------
    r_4d : float
        Radius of the compactification sphere (:math:`R_{4D} = D_{4D}/2`).
    n_bins : int
        Number of radial bins.
    r_3d : float
        Maximum simulation radius in the non-compact space.
    """

    def __init__(self, r_4d: float, n_bins: int, r_3d: float):
        self.r_4d = r_4d
        self.n_bins = n_bins
        self.omega_max = 2 * np.arctan(r_3d / (2 * r_4d))
        self.unit_bin = (
            2 * self.omega_max - np.sin(2 * self.omega_max)
        ) / n_bins

    def r_limit(self, i: int) -> float:
        # unit_bin is in terms of 2ω − sin(2ω), so after inverting
        # f(x) = x − sin(x) we obtain 2ω; divide by 2 to get ω.
        result = self.invert_x_minus_sin_x(i * self.unit_bin)
        omega = float(np.squeeze(result)) / 2
        return 2.0 * self.r_4d * np.tan(omega / 2)


class CylindricalBinner(ABC):
    r"""
    Base class for radial binning strategies in the non-compact
    :math:`\mathbb{R}^2` plane of a cylindrical
    (:math:`S^1 \times \mathbb{R}^2`) StePS simulation.
    """

    @abstractmethod
    def r_limit(self, i: int) -> float:
        """Return the outer edge of the *i*-th radial bin."""
        ...


    def shell_volume(self, i: int, Lz: float) -> float:
        r"""Volume of the i-th cylindrical annulus.

        .. math::
            V_i = \pi\,(r_{i+1}^2 - r_i^2) \, L_z

        Parameters
        ----------
        Lz : float
            Height of the cylinder (periodic direction).
        """
        r0, r1 = self.r_limit(i), self.r_limit(i + 1)
        return np.pi * (r1**2 - r0**2) * Lz


class CylindricalLinear(CylindricalBinner):
    r"""
    Equal angular-step binning for a cylindrical simulation.

    Uses the same internal half-angle parametrization as
    :class:`SphericalLinear`, applied to the 2D non-compact plane.
    The radial limit of the *i*-th bin is:

    .. math::
        r_i = R_{4D} \, \tan(i \, \Delta\alpha)

    where :math:`\alpha = \arctan(r/R_{4D})`
    (see :class:`SphericalLinear` for details).

    Parameters
    ----------
    r_4d : float
        Radius of the compactification sphere (:math:`D_{4D}/2`).
    n_bins : int
        Number of radial bins.
    last_cell_size : float
        Fractional size of the outermost cell relative to the
        uniform angular step.
    """

    def __init__(self, r_4d: float, n_bins: int, last_cell_size: float):
        self.r_4d = r_4d
        self.n_bins = n_bins
        self.last_cell_size = last_cell_size
        self.d_omega = np.pi / (2 * (self.n_bins + self.last_cell_size))

    def r_limit(self, i: int) -> float:
        omega = i * self.d_omega
        return self.r_4d * np.tan(omega)


class CylindricalConstantVolume(CylindricalBinner):
    r"""
    Constant-volume binning for a cylindrical simulation.

    Each annulus encloses the same area on the compact 2-sphere
    :math:`S^2`.  The cap area between angles :math:`0` and
    :math:`\omega` is :math:`2\pi(1 - \cos\omega)`, so equal-area bins
    satisfy :math:`1 - \cos\omega_i = i \cdot \Delta`, with closed-form

    .. math::
        \tan^2(\omega/2) = \frac{1 - \cos\omega}{1 + \cos\omega}
                         = \frac{u}{2 - u}, \qquad u = 1 - \cos\omega.

    The stereographic projection follows Racz (2018), Eq. (4-5):

    .. math::
        r = D_s \, \tan\!\left(\frac{\omega}{2}\right), \qquad
        \omega = 2 \arctan\!\left(\frac{r}{D_s}\right),

    where :math:`D_s = 2\,R_{4D}`.

    Parameters
    ----------
    r_4d : float
        Radius of the compactification sphere (:math:`D_{4D}/2`).
    n_bins : int
        Number of radial bins.
    r_3d : float
        Maximum simulation radius in the non-compact space.
    """

    def __init__(self, r_4d: float, n_bins: int, r_3d: float):
        self.r_4d = r_4d
        self.n_bins = n_bins
        self.omega_max = 2 * np.arctan(r_3d / (2 * r_4d))
        self.unit_bin = (1 - np.cos(self.omega_max)) / n_bins

    def r_limit(self, i: int) -> float:
        u = i * self.unit_bin
        return 2.0 * self.r_4d * np.sqrt(u / (2 - u))


def create_binner(params: dict) -> SphericalBinner | CylindricalBinner:
    r"""
    Create the appropriate radial binner from a parameter dictionary.

    Parameters
    ----------
    params : dict
        Must contain at minimum ``'GEOMETRY'``, ``'BIN_MODE'``,
        ``'D_4D'``, ``'NRBINS'``, and ``'R_3D'``.

    Returns
    -------
    SphericalBinner or CylindricalBinner
        The constructed binner instance.
    """
    geometry = params['GEOMETRY']
    bin_mode = params['BIN_MODE']
    r_4d = params['D_4D'] / 2.0
    n_bins = params['NRBINS']
    r_3d = params['R_3D']

    if geometry == 'spherical':
        if bin_mode == 'omega':
            # Linear binner uses internal half-angle alpha = arctan(r/r_4d),
            # NOT the paper omega = 2*arctan(r/D_s). The half-angle at the
            # simulation edge is alpha_max = arctan(r_3d / r_4d), and d_alpha
            # is chosen so that (n_bins + last_cell_size) * d_alpha = pi/2.
            last_cell_size = (
                n_bins * np.pi / (2 * np.arctan(r_3d / r_4d)) - n_bins
            )
            return SphericalLinear(r_4d, n_bins, last_cell_size)
        elif bin_mode == 'volume':
            return SphericalConstantVolume(r_4d, n_bins, r_3d)
        else:
            raise ValueError(f"Unknown BIN_MODE '{bin_mode}' for spherical geometry.")

    elif geometry == 'cylindrical':
        if bin_mode == 'omega':
            # Same half-angle convention as spherical linear; see above.
            last_cell_size = (
                n_bins * np.pi / (2 * np.arctan(r_3d / r_4d)) - n_bins
            )
            return CylindricalLinear(r_4d, n_bins, last_cell_size)
        elif bin_mode == 'volume':
            return CylindricalConstantVolume(r_4d, n_bins, r_3d)
        else:
            raise ValueError(f"Unknown BIN_MODE '{bin_mode}' for cylindrical geometry.")

    elif geometry == 'cubical':
        raise ValueError(
            "Cubical geometry does not use radial binning. "
            "Use TYPE='grid' or TYPE='random' instead of TYPE='shell'."
        )
    else:
        raise ValueError(f"Unknown GEOMETRY '{geometry}'.")


# --- Dodecahedral geometry ---------------------------------------------------
#
# The Poincare dodecahedral space S^3/I*, where I* is the binary icosahedral
# group of 120 unit quaternions acting by left multiplication. Points are unit
# quaternions q = (q0, q1, q2, q3) on the unit S^3, and the fundamental
# domain is the Voronoi cell of e0 = (1, 0, 0, 0). The conventions follow
# StePS/src/pds_group.h, because StePS reads the quaternions and positions
# that stepsic writes. Functions take quaternions of shape (..., 4).

TAU = (1.0 + np.sqrt(5.0)) / 2.0     # golden ratio
N_ISTAR = 120                        # order of I*
QUAT_EPS = 1e-9                      # componentwise tolerance for equal quaternions (StePS PDS_QUAT_EPS)
E0 = np.array([1.0, 0.0, 0.0, 0.0])  # identity, the center of the fundamental domain

_GENERATORS = np.array([             # s, s^-1, t, t^-1; s^3 = t^5 = (st)^2 = -1 (StePS PDS_GEN)
    [0.5, 0.5, 0.5, 0.5],
    [0.5, -0.5, -0.5, -0.5],
    [TAU / 2.0, 1.0 / (2.0 * TAU), 0.5, 0.0],
    [TAU / 2.0, -1.0 / (2.0 * TAU), -0.5, 0.0],
])
_ISTAR_CACHE: NDArray | None = None  # I*, built by the first istar() call


def quat_mult(p: NDArray, q: NDArray) -> NDArray:
    """Hamilton product p q of quaternion arrays, broadcast over (..., 4)."""
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    r = np.empty(np.broadcast_shapes(p.shape, q.shape))
    r[..., 0] = p[..., 0]*q[..., 0] - p[..., 1]*q[..., 1] - p[..., 2]*q[..., 2] - p[..., 3]*q[..., 3]
    r[..., 1] = p[..., 0]*q[..., 1] + p[..., 1]*q[..., 0] + p[..., 2]*q[..., 3] - p[..., 3]*q[..., 2]
    r[..., 2] = p[..., 0]*q[..., 2] - p[..., 1]*q[..., 3] + p[..., 2]*q[..., 0] + p[..., 3]*q[..., 1]
    r[..., 3] = p[..., 0]*q[..., 3] + p[..., 1]*q[..., 2] - p[..., 2]*q[..., 1] + p[..., 3]*q[..., 0]
    return r


def quat_conj(q: NDArray) -> NDArray:
    """Quaternion conjugate, the inverse of a unit quaternion."""
    q = np.asarray(q, dtype=np.float64)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def normalize_quaternions(q: NDArray) -> NDArray:
    """Quaternions scaled to unit norm."""
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def istar() -> NDArray:
    """
    The 120 elements of I*, shape (120, 4), with the identity first.

    The group is closed breadth-first from the generators on the first call
    and cached read-only.
    """
    global _ISTAR_CACHE
    if _ISTAR_CACHE is not None:
        return _ISTAR_CACHE

    elements = [np.array([1.0, 0.0, 0.0, 0.0])]
    queue = [np.array([1.0, 0.0, 0.0, 0.0])]
    while queue:
        cur = queue.pop(0)
        for gen in _GENERATORS:
            new = normalize_quaternions(quat_mult(cur, gen))
            if not any(np.all(np.abs(new - e) < QUAT_EPS) for e in elements):
                elements.append(new)
                queue.append(new)
    if len(elements) != N_ISTAR:
        raise RuntimeError(
            f'I* BFS generation produced {len(elements)} elements, expected {N_ISTAR}'
        )
    _ISTAR_CACHE = np.array(elements)
    _ISTAR_CACHE.setflags(write=False)
    return _ISTAR_CACHE


def in_dodecahedral_domain(q: NDArray, eps: float = QUAT_EPS) -> NDArray:
    """
    Mask of the unit quaternions inside the fundamental domain.

    q is inside when it is at least as close to e0 as to any element of
    I*, i.e. q0 >= q . g - eps for every g.
    """
    q = np.asarray(q, dtype=np.float64)
    rows = q.reshape(-1, 4)
    group = istar()
    inside = np.empty(rows.shape[0], dtype=bool)
    per_chunk = NUMERICS['memory']['quaternions_per_chunk']
    for start in range(0, rows.shape[0], per_chunk):
        block = rows[start:start + per_chunk]
        dots = np.tensordot(block, group, axes=([-1], [1]))  # (block, 120)
        inside[start:start + block.shape[0]] = np.all(
            dots <= block[:, 0][:, None] + eps, axis=-1)
    return inside.reshape(q.shape[:-1])


def wrap_dodecahedral(q: NDArray) -> NDArray:
    """
    Unit quaternions moved into the fundamental domain.

    Each q is mapped to conj(g) q, where g is the element of I* nearest
    to q.
    """
    q = np.asarray(q, dtype=np.float64)
    rows = q.reshape(-1, 4)
    group = istar()
    wrapped = np.empty_like(rows)
    per_chunk = NUMERICS['memory']['quaternions_per_chunk']
    for start in range(0, rows.shape[0], per_chunk):
        block = rows[start:start + per_chunk]
        dots = np.tensordot(block, group, axes=([-1], [1]))  # (block, 120)
        best = np.argmax(dots, axis=-1)                      # (block,)
        gconj = quat_conj(group[best])                       # (block, 4)
        wrapped[start:start + block.shape[0]] = normalize_quaternions(quat_mult(gconj, block))
    return wrapped.reshape(q.shape)


# Stereographic chart x_i = R q_i / (1 + q0), centered on e0 (StePS
# convention). R is R_CURV in the internal length unit.

def chart_half_width(R_curv: float) -> float:
    r"""
    Largest chart coordinate :math:`\max |x_i|` over the fundamental domain.

    :math:`\pm i, \pm j, \pm k \in I^*`, so each chart axis is a twofold
    symmetry axis of the domain and meets its boundary at the midpoint of
    an edge. Along :math:`x_1`, :math:`q = (\cos\chi, \sin\chi, 0, 0)` leaves
    the domain where :math:`q_0 = q \cdot g` first holds, at
    :math:`\tan\chi^* = \min_{g_1 > 0} (1 - g_0)/g_1` (:math:`\chi^* =
    20.905°`). The chart coordinate there is
    :math:`R \tan(\chi^*/2) = 0.18448\,R`.
    """
    group = istar()
    group = group[group[:, 1] > 0.0]
    chi = np.min(np.arctan2(1.0 - group[:, 0], group[:, 1]))
    return R_curv * np.tan(chi / 2.0)


def istar_neighbors() -> NDArray:
    """
    The 12 elements of I* nearest the identity, shape (12, 4).

    They lie 36 degrees from e0, and their cells share a face with the
    fundamental domain.
    """
    group = istar()
    return group[np.isclose(group[:, 0], np.cos(np.pi / 5.0))]


def vertex_angle() -> float:
    r"""
    Geodesic angle from e0 to a vertex of the domain, 22.239 degrees.

    A vertex is equidistant from e0 and from three mutually adjacent
    neighbors :math:`g_1, g_2, g_3`, so it spans the null space of the rows
    :math:`g_k - e_0`.
    """
    nbr = istar_neighbors()
    g1, others = nbr[0], nbr[1:]
    adjacent = others[np.isclose(others @ g1, np.max(others @ g1))]
    g2 = adjacent[0]
    g3 = adjacent[1 + np.argmax(adjacent[1:] @ g2)]
    vertex = np.linalg.svd(np.stack([g1 - E0, g2 - E0, g3 - E0]))[2][-1]
    return float(np.arccos(abs(vertex[0])))


def stereo_project(q: NDArray, R_curv: float) -> NDArray:
    """Chart positions x = R q[1:] / (1 + q0) of unit quaternions."""
    q = np.asarray(q, dtype=np.float64)
    return R_curv * q[..., 1:] / (1.0 + q[..., 0])[..., None]


def inverse_stereo(x: NDArray, R_curv: float) -> NDArray:
    """Unit quaternions ((R^2 - r^2), 2Rx) / (R^2 + r^2) of chart positions."""
    x = np.asarray(x, dtype=np.float64)
    r2 = np.sum(x * x, axis=-1)
    denom = R_curv * R_curv + r2
    q = np.empty(x.shape[:-1] + (4,))
    q[..., 0] = (R_curv * R_curv - r2) / denom
    q[..., 1:] = 2.0 * R_curv * x / denom[..., None]
    return q


def conformal_factor(x: NDArray, R_curv: float) -> NDArray:
    r"""
    Conformal factor :math:`\Omega = 2R^2 / (R^2 + r^2)` of the chart.

    A chart length dx is a physical length :math:`\Omega\,dx` on the sphere
    of radius R, and a chart volume :math:`d^3x` is :math:`\Omega^3 d^3x`.
    """
    x = np.asarray(x, dtype=np.float64)
    r2 = np.sum(x * x, axis=-1)
    return 2.0 * R_curv * R_curv / (R_curv * R_curv + r2)


def chart_gradient(x: NDArray, gradient: NDArray, R_curv: float) -> NDArray:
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


def stereo_vel_transform(q_in: NDArray, q_out: NDArray,
                         x_in: NDArray, x_out: NDArray,
                         v: NDArray, R_curv: float) -> NDArray:
    r"""
    Chart velocities carried along by the move from q_in to q_out.

    The move is the isometry :math:`\bar g = q_{out}\,\bar q_{in}` of
    :func:`wrap_dodecahedral`; the velocity is lifted to the tangent space of
    :math:`S^3` at q_in, rotated by :math:`\bar g` and projected back to the
    chart at q_out. Matches ``pds_stereo_vel_transform`` in StePS.
    """
    q_in, q_out = np.asarray(q_in, dtype=np.float64), np.asarray(q_out, dtype=np.float64)
    x_in, x_out = np.asarray(x_in, dtype=np.float64), np.asarray(x_out, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    # Jacobian of the inverse projection at x_in
    r2 = np.sum(x_in * x_in, axis=-1)
    D = R_curv * R_curv + r2
    D2 = D * D
    xv = np.sum(x_in * v, axis=-1)
    u = np.empty(np.broadcast_shapes(x_in.shape[:-1], v.shape[:-1]) + (4,))
    u[..., 0] = -4.0 * R_curv * R_curv * xv / D2
    u[..., 1:] = (2.0 * R_curv * (D[..., None] * v - 2.0 * x_in * xv[..., None])
                  / D2[..., None])

    gbar = quat_mult(q_out, quat_conj(q_in))
    w = quat_mult(gbar, u)

    # Jacobian of the projection at q_out
    s = 1.0 / (1.0 + q_out[..., 0])
    return s[..., None] * (R_curv * w[..., 1:] - x_out * w[..., 0][..., None])
