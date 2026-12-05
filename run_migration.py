#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 12:24:54 2026

@author: ameliagandhi
"""

# boilerplate 
import numpy as np 
import rebound
import pandas as pd 
import reboundx
import os

# get the run id for the output file name
run_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 1))

# RUN REBOUND SIMULATION WITH MIGRATING PLANETS
# use reboundx

### initiate simulation and settings 
# ----------------------------------
sim = rebound.Simulation()  # Initiate rebound simulation
sim.integrator = "whfast" # what the paper used 
sim.units = ('yr', 'AU', 'Msun')

### add planets 
# -------------
sim.add(m=1)
planet_names = ['Jupiter', 'Saturn', 'Uranus', 'Neptune']

planets_info = {
    'Jupiter': (9.5479e-4,  5.20288700, 0.04838624, 1.30439695, 100.47390909,  14.72847983,   34.39644051),
    'Saturn':  (2.8589e-4,  9.53667594, 0.05386179, 2.48599187, 113.66242448,  92.59887831,   49.95424423),
    'Uranus':  (4.3662e-5, 19.18916464, 0.04725744, 0.77263783,  74.01692503, 170.95427630,  313.23810451),
    'Neptune': (5.1514e-5, 30.06992276, 0.00859048, 1.77004347, 131.78422574,  44.96476227,  -55.12002969)}

deg = np.pi / 180

for name, (m, a, e, inc, Om, varpi, L) in planets_info.items():
    sim.add(m=m, a=a, e=e, inc=inc*deg, Omega=Om*deg, pomega=varpi*deg, l=L*deg, primary=sim.particles[0])

# store the original masses of the planets -- this will be used for the linear mass growth 
m_final = np.array([sim.particles[i].m for i in range(1, 5)])

# initialize the masses of the planets at 0 for the beginning of the simulation
for i in range(1, 5):
    sim.particles[i].m = 0.0

T_ramp = 5e6 # define the time that the mass ramps up over

### add asteroids as test particles 
# ---------------------------------
N_test = 100 # number of particles (5760 in the paper but we dont have time for that...)

# give asteroids semimajor axes and inclinations within a uniform distribution
rng = np.random.default_rng(1) 
a = rng.uniform(2, 3.75, N_test)  

# Main-belt-like e and i (Rayleigh, truncated)
e = np.clip(rng.rayleigh(0.06, N_test), 0, 0.35) 
inc = np.clip(rng.rayleigh(np.radians(5.0), N_test), 0, np.radians(30))

omega = rng.uniform(0, 2*np.pi, N_test)
Omega = rng.uniform(0, 2*np.pi, N_test)
M = rng.uniform(0, 2*np.pi, N_test)

# add the particles to the simulation 
for i in range(N_test):
    sim.add(m=0, a=a[i], e=e[i], inc=inc[i], omega=omega[i], Omega=Omega[i], M=M[i], primary=sim.particles[0])

### adjust simulation 
# -------------------
sim.move_to_com()

### add in planetary migration 
# ----------------------------
rebx = reboundx.Extras(sim) # Initiate reboundx
mod_effect = rebx.load_force("exponential_migration")  # Add the migration force
rebx.add_force(mod_effect)  # Add the migration force

# define parameters for planetary migration 
init_a_list = np.array([sim.particles[i].orbit(primary=sim.particles[0]).a for i in range(1, 5)])
del_a_list = np.array([0.2, -0.8, -3.0, -7.0])
fin_a_list = init_a_list + del_a_list
tau = 0.5e6 # .5Myr

# define the parameters for reboundx
for i in range(1, 5): 
    sim.particles[i].params["em_aini"] = init_a_list[i-1]
    sim.particles[i].params["em_afin"] = fin_a_list[i-1]
    sim.particles[i].params["em_tau_a"] = tau

# create a times array and empty bins to store everything

# create a times array and empty bins to store everything
times_array = np.arange(0, 1e3, 100) 
N = sim.N
sim.dt = 0.1
sim.N_active = 5 
xyz = np.zeros((N, 3))
times, xy = [], []
a_asteroids, m_planets, a_planets = [], [], []

# run the simulation 
for k, t in enumerate(times_array):
    
    # linear mass ramp
    frac = min(t / T_ramp, 1.0) # find the fraction of time that we are at (this is 1 if we go past T_ramp)
    
    # update the masses of the planets 
    for i in range(1, 5):
        sim.particles[i].m = frac * m_final[i-1] 
    
    # integrate!
    sim.integrate(t)
    
    # store the masses and semimajor axes too
    times.append(sim.t)
    a_asteroids.append([sim.particles[i].orbit(primary=sim.particles[0]).a for i in range(5, N)])
    m_planets.append([sim.particles[i].m for i in range(1, 5)])
    a_planets.append([sim.particles[i].orbit(primary=sim.particles[0]).a for i in range(1, 5)])

    if k % 1000 == 0: 
        print(t)
        
# turn times and xy values into an array 
times = np.array(times).ravel()
a_asteroids = np.array(a_asteroids)
m_planets = np.array(m_planets) 
a_planets = np.array(a_planets)

# convert to dataframes 
a_asteroids_converttodf = np.column_stack([times, a_asteroids])
m_planets_converttodf = np.column_stack([times, m_planets])
a_planets_converttodf = np.column_stack([times, a_planets])
col_names = ['time'] + list(range(1, N_test +1))
col_m_names = ['time', 'Jupiter', 'Saturn', 'Uranus', 'Neptune'] 

# make dataframes 
a_asteroids_df = pd.DataFrame(a_asteroids_converttodf, columns=col_names)
m_planets_df = pd.DataFrame(m_planets_converttodf, columns=col_m_names)
a_planets_df = pd.DataFrame(a_planets_converttodf, columns=col_m_names)
a_asteroids_df.to_csv(f"/scratch/alpine/amga1936/a_asteroids_migration_{run_id}.csv", index=False)
m_planets_df.to_csv(f"/scratch/alpine/amga1936/m_planets_migration{run_id}.csv", index=False)
a_planets_df.to_csv(f"/scratch/alpine/amga1936/a_planets_migration{run_id}.csv", index=False)
