#!/usr/bin/env python3

import os
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

np.set_printoptions(precision=3, linewidth=500, suppress=True)

parser = argparse.ArgumentParser("Quantum unfolding plotter")
parser.add_argument('-o', '--observable', default='peak')
parser.add_argument('-e', '--encoding', default=4)
args = parser.parse_args()

nbits = int(args.encoding)
obs = args.observable
n_bins = 5

csv_file = f"data/results_syst.obs_{obs}.qpu_lonoise.reg_0.gamma_0.{nbits}bits.csv"
if not os.path.exists(csv_file):
    csv_file = f"csv/results_syst.obs_{obs}.qpu_lonoise.reg_0.gamma_0.{nbits}bits.csv"
print("INFO: reading input file", csv_file)

unfolded_data = np.genfromtxt(csv_file, delimiter=',')

n_entries = unfolded_data.shape[0]
print("INFO: number of entries:", n_entries)

sigma = unfolded_data[:, n_bins:]
n_syst = sigma.shape[1]

srange = [-3, 3]
bins = np.arange(-3.0, 3.5, 0.5)

if n_syst >= 2:
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=False, tight_layout=True)
    axs[0].hist(sigma[:, 0], range=srange, bins=bins)
    axs[1].hist(sigma[:, 1], range=srange, bins=bins)
    axs[2].hist2d(sigma[:, 0], sigma[:, 1],
                  range=(srange, srange),
                  bins=(9, 9),
                  cmap=plt.get_cmap('Greys'))
else:
    fig, ax = plt.subplots(1, 1, figsize=(5, 4), tight_layout=True)
    ax.hist(sigma[:, 0], range=srange, bins=bins)

fig.savefig(f"systematics_{obs}_{nbits}bits.pdf")
plt.show()
