#!/usr/bin/env python3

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
import sys
import time
from pathlib import Path

import h5py
import scipy
import numpy as np

import stepsic
from stepsic.io import ensure_run_dir
from stepsic.cosmology import (
    CAMBCosmology,
    ColossusCosmology,
    F2_omega,
    F_omega,
    G2_omega,
    hubble_a,
)
from stepsic.data import CosmoData
from stepsic.field import (
    complementary_shell_factors,
    cubic_voxels,
    dodecahedral_mesh,
    generate_delta_k,
    white_noise,
)
from stepsic.particles import (
    create_grid,
    create_particles,
    create_dodecahedral_random_particles,
    create_shell_particles,
)
from stepsic.lpt import (
    displacement_potential,
    dodecahedral_lpt1,
    log_lpt,
    lpt1,
    lpt2,
)
from stepsic import geometry
from stepsic.config import NUMERICS
from stepsic.parameters import CosmoParameters
from stepsic.multiresolution import create_nres_mass_map, density_samples, multiresolution_lpt
from stepsic.units import UNIT_L

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def finalize_dodecahedral_ic(ic, params):
    """
    Dodecahedral IC wrapped into the fundamental domain, with quaternions.

    Particles displaced out of the domain are moved back by the nearest
    element of I*, and their velocities follow by the exact Jacobian of that
    move. ``ic.quat`` receives the unit quaternions of all positions, which
    the HDF5 writer stores for StePS. Positions and R_CURV are both in
    internal units here; the quaternions depend only on x / R_CURV, and the
    velocity transform is linear, so the later unit conversions leave both
    consistent. Modifies ``ic`` in place.
    """
    R = float(np.asarray(params['R_CURV']))
    # Map the particles block by block, so only one block of float64
    # temporaries is alive next to the quaternion array.
    chunk = NUMERICS['memory']['quaternions_per_chunk']
    quat = np.empty((ic.N_part, 4))
    inside = np.empty(ic.N_part, dtype=bool)
    for start in range(0, ic.N_part, chunk):
        block = slice(start, start + chunk)
        quat[block] = geometry.inverse_stereo(ic.pos[block], R)
        inside[block] = geometry.in_dodecahedral_domain(quat[block])
    n_out = int(np.sum(~inside))
    if n_out > 0:
        log.info(
            f'Dodecahedral: wrapping {n_out} particle(s) displaced outside the '
            f'fundamental domain (of {ic.N_part}).'
        )
        q_in = quat[~inside]
        q_wrapped = geometry.wrap_dodecahedral(q_in)
        x_wrapped = geometry.stereo_project(q_wrapped, R)
        ic.vel[~inside] = geometry.stereo_vel_transform(
            q_in, q_wrapped, ic.pos[~inside], x_wrapped,
            ic.vel[~inside], R).astype(ic.vel.dtype)
        ic.pos[~inside] = x_wrapped.astype(ic.pos.dtype)
        quat[~inside] = q_wrapped
    ic.quat = quat


def main():
    start = time.time()
    print(stepsic.__header__)

    # Reading in input parameter file
    if len(sys.argv) != 2:
        raise ValueError(
            f"Error: missing toml file!\nUsage: "
            f"./{stepsic.__programname__} <input toml file>\nExiting."
        )
    params = CosmoParameters(path=Path(sys.argv[1])).get_parameters()

    # Construct the initial particle load
    log.info('Constructing the initial particle load...')
    if params['TYPE'] == 'glass':
        ic_orig = CosmoData.load_snapshot(Path(params['INPUT_GLASS']))
        ic_orig.to_internal_units(params)
        ic_orig.rescale_snapshot_size(params)
        #converting the glass to 32bit or 64bit floats, depending on the DTYPE parameter
        ic_orig.pos = ic_orig.pos.astype(params['DTYPE'])
        ic_orig.vel = ic_orig.vel.astype(params['DTYPE'])
        ic_orig.mass = ic_orig.mass.astype(params['DTYPE'])
    elif params['TYPE'] == 'shell':
        # Shell-based particle generation for StePS geometries
        pos, mass = create_shell_particles(params)
        ic_orig = CosmoData(
            pos=pos.astype(params['DTYPE']),
            mass=mass.astype(params['DTYPE']),
        )
    elif params['TYPE'] == 'grid':
        nvox, dk = cubic_voxels(params['NGRID'], params['LBOX'])
        pos = create_grid(nvox, dk, dtype=params['DTYPE'], return_coords=False)
        ic_orig = CosmoData(pos=pos)
        del pos
    elif params['TYPE'] == 'random':
        if params['GEOMETRY'] == 'dodecahedral':
            # Equal-mass Poisson load, the starting point for StePS glass making
            pos, mass = create_dodecahedral_random_particles(params)
            ic_orig = CosmoData(
                pos=pos.astype(params['DTYPE']),
                mass=mass.astype(params['DTYPE']),
            )
            del mass
        else:
            pos = create_particles(
                npart=params['NPART'], boxsize=params['LBOX'], seed=params['SEED'])
            ic_orig = CosmoData(pos=pos.astype(params['DTYPE']))
    ic_orig.rescale_snapshot_mass(params)
    ic_orig.center_snapshot(params)
    # The unperturbed path shifts the original arrays in place. LPT paths bind
    # fresh position and velocity arrays and can share the remaining metadata.
    if params['LPTORDER'] == 0:
        ic = copy.deepcopy(ic_orig)
    else:
        ic = copy.copy(ic_orig)

    if params['LPTORDER'] == 0:
        # No perturbations applied. The unperturbed particle load is
        # written directly, ready for reverse-gravity relaxation into
        # a glass. Velocities remain zero.
        log.info(
            'LPTORDER=0: skipping perturbation theory. '
            'Writing unperturbed particle load for glass-making.'
        )
        ic.periodic_shift(params)

    else:
        # Initialize cosmology models and calculate growth parameters
        cosmo_colossus = ColossusCosmology(
            H0=params['H0'], Om0=params['OMEGA_M'], Ob0=params['OMEGA_B'],
            Ol0=params['OMEGA_L'], sigma8=params['SIGMA8'], ns=params['NS'],
            Neff=params['NNU'], w0=params['W0'], wa=params['WA'], Tcmb0=1e-6)
        g1 = 1
        D1 = g1 * cosmo_colossus.Dzplus0(params['REDSHIFT'])
        g2 = G2_omega(params['SCALE'], params['OMEGA_M'], params['OMEGA_L'])
        D2 = g2 * D1**2  # Bernardeau et al. 2002, eq. 97
        log.info(f"D1(z={params['REDSHIFT']}) = {D1:.6f}")
        log.info(f"D2(z={params['REDSHIFT']}) = {D2:.6f}")

        # Bernardeau et al. 2002, eq. 99
        # Velocity prefactors (a*H*f) are in internal units
        Hz = hubble_a(params['SCALE'], params['H0_INTERNAL'], params['OMEGA_M'], params['OMEGA_L'])
        log.info(f'Initial Hubble parameter: {Hz} (internal units)')
        aHf1 = params['SCALE'] * Hz * F_omega(params['SCALE'], params['OMEGA_M'], params['OMEGA_L'])
        aHf2 = params['SCALE'] * Hz * F2_omega(params['SCALE'], params['OMEGA_M'], params['OMEGA_L'])
        log.info(f"1st vel. prefac(z={params['REDSHIFT']}) = {aHf1:.6f}")
        log.info(f"2nd vel. prefac(z={params['REDSHIFT']}) = {aHf2:.6f}")

        # Meshes from coarse to fine: one per sampled particle mass for the
        # multiresolution IC (NMESH = 0), otherwise the single NMESH mesh.
        if params['NMESH'] == 0:
            nres_tab, mass_tab = create_nres_mass_map(
                params['NMESHSAMPLES'], ic_orig.mass_list, ic_orig.M_box, params['LBOX'])
            hierarchy = [cubic_voxels(res, params['LBOX']) for res in nres_tab]
        elif params['GEOMETRY'] == 'dodecahedral':
            hierarchy = [dodecahedral_mesh(float(np.asarray(params['R_CURV'])), params['NMESH'])]
        else:
            hierarchy = [cubic_voxels(params['NMESH'], params['LBOX'])]

        # Construct the linear power spectrum and backscale it to `z`
        if params['SPECTRUM'] == 'camb':
            cosmo_camb = CAMBCosmology(
                H0=params['H0'], ombh2=params['OMBH2'], omch2=params['OMCH2'],
                omk=params.get('OMK', 0.0), mnu=params['MNU'], nnu=params['NNU'],
                YHe=params['YHE'], TCMB=params['TCMB'], zrei=params['ZREI'],
                w0=params['W0'], wa=params['WA'], nonlinear=False)
            # From half the box fundamental mode to 4x the Nyquist frequency
            # of the finest mesh, beyond its corner mode sqrt(3) pi / dk, so
            # no mesh mode falls outside the tabulated range. On S^3 the
            # lowest mode is k_1 = sqrt(3) / R_CURV.
            if params['GEOMETRY'] == 'dodecahedral':
                kmin = np.sqrt(3.0) / (2.0 * float(np.asarray(params['R_CURV'])))
            else:
                kmin = np.pi / np.max(params['LBOX'])
            kmax = 4 * np.pi / hierarchy[-1][1]
            log.info(f'Tabulating the CAMB spectrum for k = {kmin:.4e} - {kmax:.4e} h/Mpc')
            kh, pk, pk3 = cosmo_camb.get_spectrum(
                z=0, As=params['AS'], ns=params['NS'],
                sigma8_init=params['SIGMA8'] if params['RESCALE_SIGMA8'] else None,
                kmin=kmin, kmax=kmax, npoints=2048)
            pk = pk[0]*D1**2  # Backscale P(k,z=0) with D1^2 to desired `z`
        elif params['SPECTRUM'] == 'input':
            # Should contain 2 rows or columns: log(k) and a scaled log(P^3(k))
            kh_log, pk3_log = np.genfromtxt(params['INPUT_SPECTRUM'])
            # k is tabulated per INPUT_SPECTRUM_UNIT_L_IN_CM; P^3(k) is dimensionless
            kh = np.exp(kh_log) * UNIT_L / params['INPUT_SPECTRUM_UNIT_L_IN_CM']
            pk3 = np.exp(pk3_log)
            pk = pk3 / (kh**3/(2*np.pi**2))

        log.info('Calculating the displacement and velocity field...')
        if params['NMESH'] == 0:
            # If the number of mesh points is not specified, the script
            # will generate NMESHSAMPLES number of ICs with different
            # resolutions. This is the standard method to generate a
            # variable resolution IC for StePS simulations.
            # 
            # Then it calculates the displacement and velocity fields for
            # each grid, which are then interpolated on top of each other to
            # create the final IC.
            displacement, velocity = multiresolution_lpt(
                ic_orig.pos, ic_orig.mass, mass_tab, hierarchy,
                density_samples(kh, pk, hierarchy, params),
                order=params['LPTORDER'], g1=g1, g2=g2,
                aHf1=aHf1, aHf2=aHf2,
                method=params['INTERPOLATION'], compensate=params['COMPENSATE'])
            np.add(displacement, ic_orig.pos, out=displacement)
            ic.pos = displacement
            ic.vel = velocity
            del ic_orig
            if params['SAVE_WHITE_NOISE']:
                # Only the final mass sample is exported.
                nvox, dk = hierarchy[-1]
                field = white_noise(nvox=nvox, seed=params['SEED'], dtype=params['DTYPE'])
                shell_factors = None
                if params['COMPLEMENTARY']:
                    shell_factors = complementary_shell_factors(
                        kh, pk, nvox, dk, field, params['DTYPE'])
                delta_k = generate_delta_k(
                    kh, pk, nvox, dk, field=field,
                    paired=params['PAIRED'], fixed=params['FIXED'],
                    shell_factors=shell_factors, dtype=params['DTYPE'])

        elif params['GEOMETRY'] == 'dodecahedral':
            potential = displacement_potential(
                kh, pk, float(np.asarray(params['R_CURV'])), params['NMESH'],
                params['SEED'], paired=params['PAIRED'], dtype=params['DTYPE'])
            xpert, vpert = dodecahedral_lpt1(
                ic_orig.pos, potential, g1=g1, aHf1=aHf1,
                method=params['INTERPOLATION'],
                compensate=params['COMPENSATE'], dtype=params['DTYPE'])
            del potential
            log_lpt(x=ic_orig.pos, xpert=xpert, vpert=vpert, title='1LPT')
            ic.pos = xpert
            ic.vel = vpert
            del ic_orig
        else:
            # If the number of mesh points is specified, the script will
            # generate a single IC with a grid of the specified resolution.
            # This is useful for testing purposes or for generating ICs with
            # a specific resolution.
            nvox, dk = hierarchy[0]
            # White noise field for complete reproducibility
            field = white_noise(nvox=nvox, seed=params['SEED'], dtype=params['DTYPE'])
            shell_factors = None
            if params['COMPLEMENTARY']:
                shell_factors = complementary_shell_factors(
                    kh, pk, nvox, dk, field, params['DTYPE'])
            delta_k = generate_delta_k(kh, pk, nvox, dk, field=field, paired=params['PAIRED'], fixed=params['FIXED'], shell_factors=shell_factors, dtype=params['DTYPE'])
            if not params['SAVE_WHITE_NOISE']:
                del field  # only read again when saving the white noise

            lpt_kwargs = dict(
                delta_k=delta_k, nvox=nvox, dk=dk, g1=g1, aHf1=aHf1,
                method=params['INTERPOLATION'], compensate=params['COMPENSATE'], dtype=params['DTYPE']
            )
            if params['LPTORDER'] == 1:
                # Use 1st order Lagrangian PT (Zel'dovich approximation)
                xpert, vpert = lpt1(x=ic_orig.pos, **lpt_kwargs)
                log_lpt(x=ic_orig.pos, xpert=xpert, vpert=vpert, title='1LPT')
            elif params['LPTORDER'] == 2:
                # Use 2nd order Lagrangian PT
                lpt_kwargs.update(dict(g2=g2, aHf2=aHf2))
                xpert, vpert = lpt2(x=ic_orig.pos, **lpt_kwargs)
                log_lpt(x=ic_orig.pos, xpert=xpert, vpert=vpert, title='2LPT')
            ic.pos = xpert
            ic.vel = vpert
            # LPT is done, so drop the unperturbed load and the Fourier-space
            # inputs (lpt_kwargs pins delta_k) unless they are saved below.
            del ic_orig, lpt_kwargs
            if not params['SAVE_WHITE_NOISE']:
                del delta_k

        ic.periodic_shift(params)

    if params['GEOMETRY'] == 'dodecahedral':
        finalize_dodecahedral_ic(ic, params)

    # Convert the IC from internal units to the output conventions and units
    if params['GEOMETRY'] == 'spherical':
        log.info('Restoring the sphere to its center of interest...')
        ic.pos += params['COI']

    if params['LPTORDER'] > 0:
        if params['COMOVING']:
            ic.vel /= np.sqrt(params['SCALE'])  # Gadget/StePS convention
        else:
            log.info('Converting the IC to proper coordinates...')
            ic.pos *= params['SCALE']
            ic.vel += ic.pos * Hz

    if not params['HINDEPENDENT']:
        log.info('Converting the IC to H0 dependent units...')
        ic.pos /= params['H']
        ic.mass /= params['H']
        if params['GEOMETRY'] == 'dodecahedral':
            params['R_CURV'] = np.asarray(params['R_CURV']) / params['H']
        else:
            params['LBOX'] /= params['H']
        params['COI'] /= params['H']
        params['R_3D'] /= params['H']
        params['D_4D'] /= params['H']

    # The header describes the configured volume, in the units of the particles
    if params['GEOMETRY'] == 'dodecahedral':
        # Box size: the domain's chart width; radius: its geodesic inradius
        ic.R_curv = float(np.asarray(params['R_CURV']))
        ic.Lbox = 2.0 * geometry.chart_half_width(ic.R_curv)
        ic.R_sim = ic.R_curv * np.pi / 10.0
    else:
        ic.Lbox, ic.R_sim = params['LBOX'][2], params['R_3D']
    ic.from_internal_units(params)

    # Save the generated files
    run_dir = ensure_run_dir(params)
    header = {
        'BoxSize': ic.Lbox,
        'Redshift': params['REDSHIFT'],
        'Omega0': params['OMEGA_M'],
        'OmegaLambda': params['OMEGA_L'],
        'HubbleParam': params['H'],
        'dtype': params['DTYPE'],
        'SimulationRadius': ic.R_sim,
    }
    if params['GEOMETRY'] == 'dodecahedral':
        header['R_curvature_Mpc'] = ic.R_curv
    ic.save_snapshot(path=run_dir / 'ic.hdf5', fmt=params['IC_FORMAT'], **header)
    if params['LPTORDER'] > 0 and params['SAVE_WHITE_NOISE']:
        with h5py.File(run_dir / 'ic_white_noise.hdf5', 'w') as f:
            f.create_dataset('ic_white_noise', data=scipy.fft.irfftn(field, workers=-1))
        with h5py.File(run_dir / 'ic_delta_k.hdf5', 'w') as f:
            f.create_dataset('ic_delta_k', data=delta_k)
    if params['LPTORDER'] > 0 and params['SAVE_SPECTRUM']:
        np.savetxt(run_dir / 'ic_target_pk.txt', np.column_stack((kh, pk)),
                   header=f"k [h/Mpc], P(k) [(Mpc/h)^3] at z = {params['REDSHIFT']}")

    log.info(f'The IC building took {(time.time() - start):.4f} s.')

if __name__ == "__main__":
    main()
