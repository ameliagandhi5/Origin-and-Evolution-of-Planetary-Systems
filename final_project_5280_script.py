#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 13:48:20 2026

@author: ameliagandhi
"""

# boilerplate 
import numpy as np 
import scipy 
import matplotlib.pyplot as plt 
from astrotools.nbody.integrators import * 
from astrotools.nbody.drag import * 
import astrotools.constants as c
import sys 
import rebound
import pandas as pd 
import reboundx
import matplotlib.animation as ani

#%%

### PLOT CURRENT DISTRIBUTION OF THE ASTEROIDS 

sbdb_data = pd.read_csv('/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/sbdb_query_results.csv')

sbdb_a_main_belt = sbdb_data['a'][(sbdb_data['a'] > 2) & (sbdb_data['a'] < 3.75)]

bins = np.arange(2, 3.75, .05)

# make figure 
fig, ax = plt.subplots(1,1, figsize=(8, 4))

# plot asteroids 
ax.hist(sbdb_a_main_belt, bins=bins, color='k', histtype='step', linewidth=2)

# plot resonances 
resonance_labels = ['4:1', '3:1', '5:2', '7:3', '2:1']
resonance_dist = [2.06, 2.5, 2.82, 2.96, 3.28]
for l, d in zip(resonance_labels, resonance_dist): 
    ax.axvline(d, linestyle='dashed', c='k', alpha=.7) 
    ax.text(d, 62, l, clip_on=False, ha='center')

# prettify 
ax.set_ylim(0, 60)
ax.set_xlabel('Semimajor Axis (AU)')
ax.set_ylabel('N')


#%%
# plot how the mass changes over time 

# for i in range(len(planet_names)):
#     plt.plot(times, m_planets[:, i], label=planet_names[i], c=colors[i])
# plt.legend() 

#%%

### LOAD IN AND PLOT HISTOGRAM OF * NO * MIGRATION RESULTS 
data_list = np.arange(1, 11)

no_migration_filepath = '/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/no migration results/'

# read in all the dataframes 
a_asteroids_migration_dfs = [pd.read_csv(no_migration_filepath + f'a_asteroids_nomigration_{i}.csv') for i in data_list]

# get the times of the dataframes 
times = a_asteroids_migration_dfs[0]['time']

# get rid of the times columns in all the dataframes 
a_asteroids_only_dfs = [a_asteroids_migration_dfs[i].iloc[:, 1:] for i in range(len(data_list))]


# add all the dataframes together
a_asteroids_combined = pd.concat(a_asteroids_only_dfs, axis=1)


### PLOT HISTOGRAM 
# make figure
# create a movie writer object
FFMpegWriter = ani.writers['ffmpeg']
writer = FFMpegWriter(fps=50)

# # create a figure, hocus pocus with figure, dpi 
# figure, ax = plt.subplots(1, 1)


fig, ax = plt.subplots(1,1, figsize=(8, 4))
fig.patch.set_alpha(1.0)
dpi = 150 

with writer.saving(fig, f"/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/asteroid_a_evolution_NOmigration.mp4", dpi): 
    for t_i in range(len(times)): 
        
        ax.clear() 
        
        # plot asteroids 
        ax.hist(sbdb_a_main_belt, bins=bins, color='k', histtype='step', linewidth=2, density=True)
        
        # plot resonances 
        resonance_labels = ['4:1', '3:1', '5:2', '7:3', '2:1']
        resonance_dist = [2.06, 2.5, 2.82, 2.96, 3.28]
        for l, d in zip(resonance_labels, resonance_dist): 
            ax.axvline(d, linestyle='dashed', c='k', alpha=.7) 
            ax.text(d, 2.27, l, clip_on=False, ha='center')
        
        # plot the modeled results 
        ax.hist(a_asteroids_combined.iloc[t_i], bins=bins, color='gray', density=True)
        
        # prettify 
        ax.set_ylim(0, 2.25)
        ax.set_xlim(2, 3.75)
        ax.set_xlabel('Semimajor Axis (AU)')
        ax.set_ylabel('Density')
        ax.set_title(rf'{times[t_i]/1e6:.0f} Myr', pad=25)
        
        # write that frame out to the movie file
        writer.grab_frame()
        
        
#%%

## CHI SQUARE OF NO MIGRATION RESULTS 
data_list = np.arange(1, 11)

no_migration_filepath = '/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/no migration results/'

# read in all the dataframes 
a_asteroids_migration_dfs = [pd.read_csv(no_migration_filepath + f'a_asteroids_nomigration_{i}.csv') for i in data_list]

# get the times of the dataframes 
times = a_asteroids_migration_dfs[0]['time']

# get rid of the times columns in all the dataframes 
a_asteroids_only_dfs = [a_asteroids_migration_dfs[i].iloc[:, 1:] for i in range(len(data_list))]


# add all the dataframes together
a_asteroids_combined = pd.concat(a_asteroids_only_dfs, axis=1)

# observed asteroid histogram
counts_obs, bin_edges_obs = np.histogram(sbdb_a_main_belt, bins=bins, density=True)


# make a figure 
fig, ax = plt.subplots(1,3, figsize=(18, 6))


### CHI SQUARE OVER TIME

chi2_vals = [] 
for t_i in range(len(times)): 
        
    # observed asteroid histogram
    counts, bin_edges = np.histogram(a_asteroids_combined.iloc[t_i], bins=bins, density=True)
    
    mask = counts > 0
    chi2 = np.sum((counts[mask] - counts_obs[mask])**2 / counts[mask])
    chi2_vals.append(chi2)

# plot chi square over time
ax[0].plot(times/1e6, chi2_vals, c='k', alpha=0.1)
smoothed_chi2 = scipy.ndimage.uniform_filter1d(chi2_vals, 10)
ax[0].plot(times/1e6, smoothed_chi2, c='k')

# figure out the percent error at each resonance 
resonance_labels = ['3:1', '5:2', '7:3', '2:1']
resonance_dist = [2.5, 2.82, 2.96, 3.28]
colors = ['blue', 'green', 'red', 'orange']

for l, d, c in zip(resonance_labels, resonance_dist, colors): 
    
    print(l)
    perr_list = [] 
    for t_i in range(len(times)): 
        # find the bin associated with the resonance bins
        i = np.searchsorted(bin_edges, d, side='right') - 1
        
        # observed asteroid histogram
        counts, bin_edges = np.histogram(a_asteroids_combined.iloc[t_i], bins=bins, density=True)
        
        # calculate the percent error 
        perr = counts[i] - counts_obs[i]
        perr_list.append(perr)
    
    ax[1].plot(times/1e6, perr_list, label=l, alpha=0.1, c=c)
    smoothed_perr = scipy.ndimage.uniform_filter1d(perr_list, 10, axis=0)
    ax[1].plot(times/1e6, smoothed_perr, c=c, label=l)

# plot percent error at each resonance 
ax[1].legend(frameon=False, ncols=2) 

### plot the number of asteroids remaining in the asteroid belt 
num_asteroids = [] 
for t_i in range(len(times)): 
    # observed asteroid histogram
    counts, bin_edges = np.histogram(a_asteroids_combined.iloc[t_i], bins=bins)
    num_asteroids.append(np.sum(counts)) 
    
ax[2].plot(times/1e6, num_asteroids, c='k')
    
# prettify 
ax[0].set_xlabel('Time (Myr)')
ax[1].set_xlabel('Time (Myr)')
ax[2].set_xlabel('Time (Myr)')

ax[0].set_ylabel(r'$\chi^2$')
ax[1].set_ylabel(r'Number Density Difference')
ax[2].set_ylabel(r'Number of Asteroids in the Asteroid Belt')

#%%

### LOAD IN AND PLOT HISTOGRAM OF MIGRATION RESULTS 
data_list = np.arange(1, 11)

migration_filepath = '/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/migration results/'

# read in all the dataframes 
a_asteroids_migration_dfs = [pd.read_csv(migration_filepath + f'a_asteroids_migration_{i}.csv') for i in data_list]

# get the times of the dataframes 
times = a_asteroids_migration_dfs[0]['time']

# get rid of the times columns in all the dataframes 
a_asteroids_only_dfs = [a_asteroids_migration_dfs[i].iloc[:, 1:] for i in range(len(data_list))]


# add all the dataframes together
a_asteroids_combined = pd.concat(a_asteroids_only_dfs, axis=1)


### PLOT HISTOGRAM 
# make figure
# create a movie writer object
FFMpegWriter = ani.writers['ffmpeg']
writer = FFMpegWriter(fps=50)

# # create a figure, hocus pocus with figure, dpi 
# figure, ax = plt.subplots(1, 1)


fig, ax = plt.subplots(1,1, figsize=(8, 4))
fig.patch.set_alpha(1.0)
dpi = 150 

with writer.saving(fig, f"/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/asteroid_a_evolution_migration.mp4", dpi): 
    for t_i in range(len(times)): 
        
        ax.clear() 
        
        # plot asteroids 
        ax.hist(sbdb_a_main_belt, bins=bins, color='k', histtype='step', linewidth=2, density=True)
        
        # plot resonances 
        resonance_labels = ['4:1', '3:1', '5:2', '7:3', '2:1']
        resonance_dist = [2.06, 2.5, 2.82, 2.96, 3.28]
        for l, d in zip(resonance_labels, resonance_dist): 
            ax.axvline(d, linestyle='dashed', c='k', alpha=.7) 
            ax.text(d, 3.52, l, clip_on=False, ha='center')
        
        # plot the modeled results 
        ax.hist(a_asteroids_combined.iloc[t_i], bins=bins, color='gray', density=True)
        
        # prettify 
        ax.set_ylim(0, 3.5)
        ax.set_xlim(2, 3.75)
        ax.set_xlabel('Semimajor Axis (AU)')
        ax.set_ylabel('Density')
        ax.set_title(rf'{times[t_i]/1e6:.0f} Myr', pad=25)
        
        # write that frame out to the movie file
        writer.grab_frame()

#%%

## CHI SQUARE OF * MIGRATION * RESULTS 
data_list = np.arange(1, 11)

migration_filepath = '/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/migration results/'

# read in all the dataframes 
a_asteroids_migration_dfs = [pd.read_csv(migration_filepath + f'a_asteroids_migration_{i}.csv') for i in data_list]

# get the times of the dataframes 
times = a_asteroids_migration_dfs[0]['time']

# get rid of the times columns in all the dataframes 
a_asteroids_only_dfs = [a_asteroids_migration_dfs[i].iloc[:, 1:] for i in range(len(data_list))]


# add all the dataframes together
a_asteroids_combined = pd.concat(a_asteroids_only_dfs, axis=1)

# observed asteroid histogram
counts_obs, bin_edges_obs = np.histogram(sbdb_a_main_belt, bins=bins, density=True)


# make a figure 
fig, ax = plt.subplots(1,3, figsize=(18, 6))


### CHI SQUARE OVER TIME

chi2_vals = [] 
for t_i in range(len(times)): 
        
    # observed asteroid histogram
    counts, bin_edges = np.histogram(a_asteroids_combined.iloc[t_i], bins=bins, density=True)
    
    mask = counts > 0
    chi2 = np.sum((counts[mask] - counts_obs[mask])**2 / counts[mask])
    chi2_vals.append(chi2)

# plot chi square over time
ax[0].plot(times/1e6, chi2_vals, alpha=.1, c='k')
smoothed_chi2 = scipy.ndimage.uniform_filter1d(chi2_vals, 10, axis=0)
ax[0].plot(times/1e6, smoothed_chi2, c='k')

# figure out the percent error at each resonance 
resonance_labels = ['3:1', '5:2', '7:3', '2:1']
resonance_dist = [2.5, 2.82, 2.96, 3.28]
colors = ['blue', 'green', 'red', 'orange']
for l, d, c in zip(resonance_labels, resonance_dist, colors): 
    
    print(l)
    perr_list = [] 
    for t_i in range(len(times)): 
        # find the bin associated with the resonance bins
        i = np.searchsorted(bin_edges, d, side='right') - 1
        
        # observed asteroid histogram
        counts, bin_edges = np.histogram(a_asteroids_combined.iloc[t_i], bins=bins, density=True)
        
        # calculate the percent error 
        perr = counts[i] - counts_obs[i]
        perr_list.append(perr)
    
    
    ax[1].plot(times/1e6, perr_list, alpha=0.1, c=c)
    smoothed_perr = scipy.ndimage.uniform_filter1d(perr_list, 10, axis=0)
    ax[1].plot(times/1e6, smoothed_perr, c=c, label=l)
    
### plot the number of asteroids remaining in the asteroid belt 
num_asteroids = [] 
for t_i in range(len(times)): 
    # observed asteroid histogram
    counts, bin_edges = np.histogram(a_asteroids_combined.iloc[t_i], bins=bins)
    num_asteroids.append(np.sum(counts)) 
    
ax[2].plot(times/1e6, num_asteroids, c='k')
    
# plot percent error at each resonance 
ax[1].legend(frameon=False, ncols=2) 

# prettify 
ax[0].set_xlabel('Time (Myr)')
ax[1].set_xlabel('Time (Myr)')
ax[2].set_xlabel('Time (Myr)')

ax[0].set_ylabel(r'$\chi^2$')
ax[1].set_ylabel(r'Number Density Difference')
ax[2].set_ylabel(r'Number of Asteroids in the Asteroid Belt')
        
#%%

### PLOT THE PLANETS' SEMIMAJOR AXIS AND MASS OVER TIME FOR MIGRATING AND NO MIGRATING PLANETS (AND COMPARE ACROSS SIMULATIONS)

data_list = np.arange(1, 11)

# read in all the files 

migration_filepath = '/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/migration results/'
no_migration_filepath = '/Users/ameliagandhi/Library/CloudStorage/OneDrive-Personal/Documents/Grad School/Classes/Electives/Origin Evolution of Planetary Systems/Final Project/no migration results/'

# read in all the dataframes 
a_planets_migration_dfs = [pd.read_csv(migration_filepath + f'a_planets_migration{i}.csv') for i in data_list]
m_planets_migration_dfs = [pd.read_csv(migration_filepath + f'm_planets_migration{i}.csv') for i in data_list]
m_planets_NO_migration_dfs = [pd.read_csv(no_migration_filepath + f'm_planets_nomigration{i}.csv') for i in data_list]

# plot how the semimajor axis changes over time 

fig, ax = plt.subplots(1, 4, figsize=(14, 4))
ax_flat = ax.ravel()

# loop through all the planets 
for a, p, c in zip(ax_flat, ['Jupiter', 'Saturn', 'Uranus', 'Neptune'], ['orange', 'gold', 'turquoise', 'navy']): 
    
    for i in range(len(data_list)): 
        time = a_planets_migration_dfs[i]['time']
        a_p = a_planets_migration_dfs[i][p]
        a.plot(time/1e6, a_p, c=c)
        a.set_title(f'Migration of {p}')
        a.set_xlabel('Myr')
    
    # if a == ax_flat[0]:
        a.set_ylabel('Semimajor Axis (AU)')
        
# plot how the mass changes over time    
fig, ax = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
ax_flat = ax.ravel()

# loop through all the planets (MIGRATING)
for a, p, c in zip(ax_flat, ['Jupiter', 'Saturn', 'Uranus', 'Neptune'], ['orange', 'gold', 'turquoise', 'navy']): 
    
    for i in range(len(data_list)): 
        time = m_planets_migration_dfs[i]['time']
        m_p = m_planets_migration_dfs[i][p]
        a.plot(time/1e6, m_p, c=c)
        a.set_title(f'Migration of {p}')
        a.set_xlabel('Myr')
        a.axvline(5, linestyle='dashed', c='k', zorder=-1)
    
    if a == ax_flat[0]:
        a.set_ylabel(r'Mass ($M_{Sun}$)')
        
        
# loop through all the planets (NOT MIGRATING)

fig, ax = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
ax_flat = ax.ravel()

for a, p, c in zip(ax_flat, ['Jupiter', 'Saturn', 'Uranus', 'Neptune'], ['orange', 'gold', 'turquoise', 'navy']): 
    
    for i in range(len(data_list)): 
        time = m_planets_migration_dfs[i]['time']
        m_p = m_planets_migration_dfs[i][p]
        a.plot(time/1e6, m_p, c=c)
        a.set_title(f'Migration of {p}')
        a.set_xlabel('Myr')
        a.axvline(5, linestyle='dashed', c='k', zorder=-1)
    
    if a == ax_flat[0]:
        a.set_ylabel(r'Mass ($M_{Sun}$)')

