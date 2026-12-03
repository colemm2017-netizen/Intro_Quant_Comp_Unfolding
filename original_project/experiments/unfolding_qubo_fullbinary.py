#!/usr/bin/env python3

import os
import sys
import argparse
import matplotlib.pyplot as plt
import numpy as np
import dimod
from scipy import optimize

from original_project.quantum_unfolding import compact_vector, d2b, discretize_matrix, discretize_vector, laplacian

np.set_printoptions(precision=1, linewidth=200, suppress=True)

parser = argparse.ArgumentParser("Quantum unfolding")
parser.add_argument('-l', '--lmbd', default=0.00)
args = parser.parse_args()

# truth-level:
x = [5, 10, 3]

# response matrix:
R = [[3, 1, 0], [1, 3, 1], [0, 1, 2]]

# pseudo-data:
d = [32, 40, 15]

# convert to numpy arrays
x = np.array(x, dtype='uint8')
R = np.array(R, dtype='uint8')
b = np.array(d, dtype='uint8')

# closure test
b = np.dot(R, x)

n = 4
N = x.shape[0]

print("INFO: N bins:", N)
print("INFO: n-bits encoding:", n)

lmbd = float(args.lmbd)  # regularization strength
D = laplacian(N)

# convert to bits
x_b = discretize_vector(x, n)
b_b = discretize_vector(b, n)
R_b = d2b(R, n)
D_b = d2b(D, n)
R_m = discretize_matrix(R, n)
D_m = discretize_matrix(D, n)

print("INFO: Truth-level x:")
print(x, x_b)
print("INFO: pseudo-data b:")
print(b, b_b)
print("INFO: Response matrix:")
print(R)
print(R_b)
print("INFO: Laplacian operator:")
print(D)
print(D_b)
print("INFO: regularization strength:", lmbd)

# Create QUBO operator

# linear constraints
h = {}
for j in range(n * N):
    h[j] = 0.0
    for i in range(N):
        h[j] += float(R_m[i][j] * R_m[i][j] - 2 * R_m[i][j] * b[i] +
                      lmbd * D_m[i][j] * D_m[i][j])

# quadratic constraints
J = {}
for j in range(n * N):
    for k in range(j + 1, n * N):
        val = 0.0
        for i in range(N):
            val += 2.0 * float(R_m[i][j] * R_m[i][k] + lmbd * D_m[i][j] * D_m[i][k])
        if val != 0.0:
            J[(j, k)] = val

print("h:")
print(h)
print("J:")
print(J)

# QUBO
bqm = dimod.BinaryQuadraticModel(h, J, 0.0, dimod.BINARY)
print("INFO: solving the QUBO model...")
result = dimod.ExactSolver().sample(bqm)
print("INFO: ...done.")

best = result.first
energy_min = best.energy
q = np.array([best.sample[i] for i in range(n * N)])
y = compact_vector(q, n)
print("INFO: best-fit:   ", q, "::", y, ":: E =", energy_min)
print("INFO: truth value:", x_b, "::", x)
