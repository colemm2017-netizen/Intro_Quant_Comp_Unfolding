#!/usr/bin/env python3
import numpy as np
from scipy import optimize
import matplotlib.pyplot as plt
# from quantum_unfolding import binary_matmul, d2b

def compact_vector(q, n=8):
    N = q.shape[0] // n
    x = np.zeros(N, dtype='uint8')
    for i in range(N):
        for j in range(n):
            p = np.power(2, n - j - 1)
            x[i] += p * q[(n * i + j)]
    return x

def discretize_vector(x,n=8):
    N = len(x)
    q = np.zeros(N * n)
    for i in range(N - 1, -1, -1):
        x_d = int(x[i])
        j = n - 1
        while x_d > 0:
            k = i * n + j
            q[k] = x_d % 2
            x_d = x_d // 2
            j -= 1
    return np.uint8(q)

def binary_matmul(A, x):

    n = x.shape[0]
    y = np.zeros(n, dtype='uint8')

    for i in range(n - 1, -1, -1):
        c = 0
        for j in range(n - 1, -1, -1):
            p = A[i][j] & x[j]
            c = y[i] & p  # carry bit if y=01+01=10=2
            y[i] ^= p
            y[i - 1] ^= c
    return y

def d2b(a, n_bits=8):
    '''Convert a list or a list of lists to binary representation
    '''
    A = np.array(a, dtype='uint8')

    n_cols = A.shape[0]

    n_vectors = n_cols * n_bits

    R_b = np.zeros([n_vectors, n_vectors], dtype='uint8')

    # the complete space is spanned by (n_cols X n_bits) standard basis vectors v, i.e.:
    # ( 0, 0, ..., 1 )
    # ( 0, 1, ..., 0 )
    # ( 1, 0, ..., 0 )

    # Multiplying Rv "extracts" the column corresponding the non-zero element
    # By iteration, we can convert R from decimal to binary

    for i in range(n_vectors):
        v_bin = np.zeros(n_vectors, dtype='uint8')
        v_bin[i] = 1
        # print(v_bin)

        #v_dec = np.packbits(v_bin)
        v_dec = compact_vector(v_bin, n_bits)
        # print(x_dec)

        u_dec = np.dot(A, v_dec)
        #u_bin = np.unpackbits(u_dec)
        u_bin = discretize_vector(u_dec, n_bits)

        R_b[:, i] = u_bin

    return R_b

np.set_printoptions(precision=1, linewidth=200, suppress=True)


def log_gauss(x, *params):

    d_b = params[0]
    R_b = params[1]
    n_bits_total = d_b.shape[0]
    n_bins = n_bits_total // 8

    x = np.uint8([max(0, min(255, int(round(val)))) for val in x])
    x_b = np.unpackbits(x)

    # apply response to obtain reco-level prediction
    y_b = binary_matmul(R_b, x_b)
    d_d = compact_vector(d_b)
    y_d = compact_vector(y_b)

    z = 0.
    for k in range(n_bins):
        s = int(d_d[k]) - int(y_d[k])
        z += abs(s)

    # regularization parameter (Tikhonov 2nd derivative)
    rho = 0.
    for k in range(1, n_bins - 1):
        rho += abs(int(y_d[k - 1]) - int(y_d[k + 1]))

    # strength of regularization
    lmbd = 0
    z += lmbd * rho

    return z

# All numbers are 8 bits long.
# Smaller Numpy dtype is uint8, i.e. [0-255]

######################
# Set the inputs here
######################

# binning:
xmin = 0
xmax = 6
n_bins = 3
n_bits = 8
xedges = np.linspace(xmin, xmax, n_bins + 1)  # for uniform binning

# truth-level:
x = [5, 10, 3]

# response matrix:
R = [[5, 1, 0], [1, 3, 1], [0, 1, 2]]

# pseudo-data:
#d = [32, 40, 15]
d = np.dot(R, x)

# convert inputs to appropriate format

print("INFO: bin edges (%i):" % n_bins)
print(xedges)

x_b = discretize_vector(x, n_bits)
print("INFO: truth level:")
print(x)
print(x_b)

d_b = discretize_vector(d, n_bits)
print("INFO: pseudo-data:")
print(d)
print(d_b)

# Response matrix

R_b = d2b(R)
print("INFO: Response matrix:")
print(R)
print("INFO: R binary representation:", R_b.shape)
print(R_b)

params = (d_b, R_b)
int_max = 2 ** n_bits - 1
# initial guess
x_0 = np.random.randint(0, int_max, size=(n_bins), dtype='uint8')
res = optimize.minimize(log_gauss, x_0, args=params, method='Powell')

print(res)

x_star = np.array([max(0, min(255, int(round(val)))) for val in res.x], dtype='uint8')
x_star_b = np.unpackbits(x_star)
print("INFO: bestfit:")
print(x_star)
print(x_star_b)
print("INFO: truth level:")
print(x_b)
print(x)
