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

import copy
import logging
from pathlib import Path

import numpy as np

from stepsic.io import CosmoIO
from stepsic.units import UNIT_L, UNIT_M, UNIT_V

log = logging.getLogger(__name__)


class CosmoData:
    """Store particle arrays and box metadata for a cosmological snapshot.

    Parameters
    ----------
    id : ndarray of shape (N,), optional
        Particle IDs. Defaults to sequential uint64 values starting at zero.
    pos : ndarray of shape (N, 3)
        Particle positions; required.
    vel : ndarray of shape (N, 3), optional
        Particle velocities. Defaults to float32 zeros.
    mass : ndarray of shape (N,), optional
        Particle masses. Defaults to float32 ones.
    Lbox : float, optional
        Box length along the z axis, in the same units as ``pos``.
    R_sim : float, optional
        Radius of the simulation volume, in the same units as ``pos``.
    quat : ndarray of shape (N, 4), optional
        Unit quaternions on S^3 (dodecahedral geometry only).
    R_curv : float, optional
        Curvature radius of S^3, in the same units as ``pos`` (dodecahedral geometry only).

    Notes
    -----
    Arrays are stored by reference. Unit conversions modify them in place.
    """
    def __init__(self, id=None, pos=None, vel=None, mass=None, Lbox=None, R_sim=None, quat=None, R_curv=None):
        if pos is None:
            raise ValueError('Particle positions must be provided!')
        if id is None:
            id = np.arange(pos.shape[0], dtype=np.uint64)
        if vel is None:
            vel = np.zeros(pos.shape, dtype=np.float32)
        if mass is None:
            mass = np.ones(pos.shape[0], dtype=np.float32)
        self.id = id      # Particle IDs
        self.pos = pos    # Particle positions
        self.vel = vel    # Particle velocities
        self.mass = mass  # Particle masses
        self.Lbox = Lbox  # Linear size of the simulation volume (in z direction)
        self.R_sim = R_sim  # Radius of the simulation volume
        self.quat = quat  # Unit quaternions of the positions (dodecahedral only)
        self.R_curv = R_curv  # Curvature radius of S^3 (dodecahedral only)

        # Calculated values
        self.N_part = self.id.size  # Number of particles
        self.mass_list = None       # List of unique particle masses
        self.M_box = None           # Total mass in the box (in Msol)

    def __copy__(self):
        cls = self.__class__
        result = cls.__new__(cls)
        result.__dict__.update(self.__dict__)
        return result

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, copy.deepcopy(v, memo))
        return result
    
    def to_internal_units(self, params):
        """Convert positions, velocities, and masses from configured input units to internal units.

        Parameters
        ----------
        params : dict
            Unit scales ``UNIT_L_IN_CM``, ``UNIT_V_IN_KMPS``, and ``UNIT_M_IN_G``.
            The particle arrays are scaled in place; ``Lbox``, ``R_sim`` and
            ``R_curv`` follow the positions.
        """
        length = params['UNIT_L_IN_CM'] / UNIT_L
        self.pos *= length
        if self.Lbox is not None:
            self.Lbox *= length
        if self.R_sim is not None:
            self.R_sim *= length
        if self.R_curv is not None:
            self.R_curv *= length
        self.vel *= params['UNIT_V_IN_KMPS'] / UNIT_V
        self.mass *= params['UNIT_M_IN_G'] / UNIT_M

    def from_internal_units(self, params):
        """Convert positions, velocities, and masses from internal units to configured output units.

        Parameters
        ----------
        params : dict
            Unit scales ``UNIT_L_IN_CM``, ``UNIT_V_IN_KMPS``, and ``UNIT_M_IN_G``.
            The particle arrays are scaled in place; ``Lbox``, ``R_sim`` and
            ``R_curv`` follow the positions.
        """
        length = params['UNIT_L_IN_CM'] / UNIT_L
        self.pos /= length
        if self.Lbox is not None:
            self.Lbox /= length
        if self.R_sim is not None:
            self.R_sim /= length
        if self.R_curv is not None:
            self.R_curv /= length
        self.vel /= params['UNIT_V_IN_KMPS'] / UNIT_V
        self.mass /= params['UNIT_M_IN_G'] / UNIT_M

    @classmethod
    def load_snapshot(cls, path: Path, **io_kwargs):
        """Load snapshot data from a file."""
        ids, pos, vel, mass = CosmoIO.load_snapshot(path, **io_kwargs)
        Lbox = CosmoIO.get_box_size(path)
        if Lbox is None:
            # Fallback: infer box size from the particle extent along the
            # shortest axis (consistent with how StePS glasses are built)
            Lbox = float(np.max(pos[:, 2]) - np.min(pos[:, 2]))
            log.warning(
                f'BoxSize not found or invalid in snapshot header. '
                f'Inferred Lbox={Lbox:.6f} from particle positions.'
            )
        log.info(f'Loaded snapshot from {path} with box size {Lbox} (internal units).')
        R_sim = CosmoIO.get_simulation_radius(path)
        R_curv = CosmoIO.get_curvature_radius(path)
        instance = cls(id=ids, pos=pos, vel=vel, mass=mass, Lbox=Lbox, R_sim=R_sim,
                       R_curv=R_curv)
        return instance
    def save_snapshot(self, path: Path, **io_kwargs):
        """Save the snapshot data to a file."""
        CosmoIO.save_snapshot(path, self, **io_kwargs)
        log.info(f'Snapshot saved to {path}.')

    def rescale_snapshot_size(self, params):
        """
        Rescale the particle positions to fit the input box size.

        Cubical loads are stretched until ``Lbox`` equals ``LBOX[2]``,
        spherical and cylindrical loads until ``R_sim`` equals ``R_3D``,
        dodecahedral loads until ``R_curv`` equals ``R_CURV``. The
        stretched period of a cylindrical load must equal ``LBOX[2]``. The
        stretch is uniform about the origin, where a spherical load is
        centred and through which a cylindrical load's axis runs.

        Parameters
        ----------
        params : dict
            Dictionary containing the cosmological parameters.
        """
        if self.Lbox is None or not np.isfinite(self.Lbox) or self.Lbox <= 0:
            raise ValueError(
                f'Cannot rescale snapshot: invalid Lbox={self.Lbox}. '
                f'Check the input snapshot header.'
            )
        if params['GEOMETRY'] == 'cubical':
            log.info('Rescaling the snapshot size to fit the desired box size...')
            log.info(f'Target box size (along the z axis): {params["LBOX"][2]} (internal units), loaded box size: {self.Lbox} (internal units).')
            self.pos *= params['LBOX'][2] / self.Lbox
            self.Lbox = params['LBOX'][2]
            return
        elif params['GEOMETRY'] == 'cylindrical' or params['GEOMETRY'] == 'spherical':
            if self.R_sim is None:
                raise ValueError(
                    'Cannot rescale snapshot: the input glass header has no '
                    'SimulationRadius to stretch to R_3D from.'
                )
            scale = params['R_3D'] / self.R_sim
            if params['GEOMETRY'] == 'cylindrical':
                # The stretched period must close the periodic box; the
                # tolerance admits decimal rounding of LBOX[2] in the config.
                Lz = self.Lbox * scale
                if not np.isclose(Lz, params['LBOX'][2], rtol=1e-6, atol=0.0):
                    to_config = 1.0 if params['HINDEPENDENT'] else params['H']
                    raise ValueError(
                        f'LBOX[2] = {params["LBOX"][2] / to_config:.10g} does not fit the '
                        f'input glass: stretched to R_3D, its period is '
                        f'{Lz / to_config:.10g}. Set LBOX[2] to that value.'
                    )
            log.info('Rescaling the snapshot size to fit the desired simulation radius...')
            log.info(f'Target radius: {params["R_3D"]} (internal units), loaded radius: {self.R_sim} (internal units).')
            self.pos *= scale
            self.Lbox *= scale
            self.R_sim = params['R_3D']
            return
        elif params['GEOMETRY'] == 'dodecahedral':
            if self.R_curv is None:
                raise ValueError(
                    'Cannot rescale snapshot: the input glass header has no '
                    'R_curvature_Mpc to stretch to R_CURV from.'
                )
            # The chart scales with R (x = R q / (1 + q0)), so stretching the
            # positions keeps every quaternion.
            R_curv = float(np.asarray(params['R_CURV']))
            scale = R_curv / self.R_curv
            log.info('Rescaling the snapshot size to fit the desired curvature radius...')
            to_config = 1.0 if params['HINDEPENDENT'] else params['H']
            unit = 'Mpc/h' if params['HINDEPENDENT'] else 'Mpc'
            log.info(f'Target curvature radius: {R_curv / to_config:.10g} {unit}, loaded curvature radius: {self.R_curv:.10g} {unit}.')
            self.pos *= scale
            self.Lbox *= scale
            if self.R_sim is not None:
                self.R_sim *= scale
            self.R_curv = R_curv
            return
        else:
            # this should never happen 
            raise ValueError(f'Unknown geometry type: {params["GEOMETRY"]}')

    def rescale_snapshot_mass(self, params):
        """
        Rescale the particle masses to fit the cosmological parameters.
        
        Parameters
        ----------
        params : dict
            Dictionary containing the cosmological parameters.
        """
        M_tot = np.sum(self.mass, dtype=np.float64)
        if params['GEOMETRY'] == 'spherical':
            V_sim = 4/3 * params['R_3D']**3 * np.pi
        elif params['GEOMETRY'] == 'cylindrical':
            V_sim = params['R_3D']**2 * params['LBOX'][2] * np.pi
        elif params['GEOMETRY'] == 'cubical':
            V_sim = np.prod(params['LBOX'])
        elif params['GEOMETRY'] == 'dodecahedral':
            # Physical volume of the domain, Vol(S^3) / 120 = 2 pi^2 R^3 / 120
            V_sim = np.pi**2 * float(np.asarray(params['R_CURV']))**3 / 60.0
        omega_m_box = (M_tot / V_sim) / params['RHO_CRIT']
        if np.isclose(omega_m_box, params['OMEGA_M'], rtol=1e-9):
            log.info(f'Omega_m calculated from particle masses: {omega_m_box = :.6f}')
        else:
            self.mass *= params['OMEGA_M'] / omega_m_box
            log.info(f'Particle masses were rescaled to fit Omega_m = {params["OMEGA_M"]}')
        log.info(f'Minimal particle mass: {np.min(self.mass)*1e11:.6e} Msol')
        log.info(f'Maximal particle mass: {np.max(self.mass)*1e11:.6e} Msol')
        log.info(f'Total mass in the box: {np.sum(self.mass, dtype=np.float64)*1e11:.6e} Msol')
        # Calculate mass statistics after rescaling
        self.mass_list = np.unique(self.mass)
        log.info(f'Number of different masses: {self.mass_list.size}')
        if params['GEOMETRY'] != 'dodecahedral':
            # Mass per FFT box of the multiresolution IC, which dodecahedral
            # ICs do not use
            self.M_box = params['RHO_MEAN'] * np.prod(params['LBOX'])

    def center_snapshot(self, params):
        """
        Shift data to a Center-of-Interest (COI). First, normalize
        particles to the interval :math:`[-L/2, L/2]`, if they are in
        :math:`[0, L]`. Otherwise, assume they are already in this
        interval.

        Parameters
        ----------
        params : dict
            Dictionary containing the cosmological parameters.
        """
        if params['GEOMETRY'] == 'dodecahedral':
            # the dodecahedral particle load is generated centred on the domain centre;
            # a Center-of-Interest shift would break the quaternion mapping
            return
        log.info('Centering the particles around the Center-of-Interest...')
        # move the particles to the center of the box
        Lbox_half = np.multiply(params['LBOX'], 0.5)
        mask = self.pos.max(axis=0) > Lbox_half  # `>` filters grid ICs too
        for axis in np.flatnonzero(mask):
            self.pos[:, axis] -= Lbox_half[axis]
        # center the particles around a Center-of-Interest
        self.pos -= params['COI']

    def periodic_shift(self, params, periodic=None):
        """
        Periodically shift the input glass to the desired box size and
        center it in the box. 
        
        Parameters
        ----------
        params : dict
            Dictionary containing the cosmological parameters.
        periodic: ndarray, optional
            Boolean array indicating whether the periodic boundary
            conditions are applied in each dimension.
        """
        log.info('Periodically shifting the input glass...')
        if periodic is None:
            periodic = params['PERIODIC']
        for axis in np.flatnonzero(periodic):
            coordinate = self.pos[:, axis]
            np.add(coordinate, params['LBOX'][axis] / 2, out=coordinate)
            np.remainder(coordinate, params['LBOX'][axis], out=coordinate)
