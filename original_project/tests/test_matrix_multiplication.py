#!/usr/bin/env python3

import numpy as np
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

# All numbers are 4 bits long, i.e. between 0 (0b0000) and 15 (0b1111)

xmin = 0
xmax = 6
Nbins = 2
xedges = np.linspace(xmin, xmax, Nbins + 1)

print("INFO: bin edges (%i):" % Nbins)
print(xedges)

# Set here the truth-level distribution
# smaller dtype is uint8, i.e. [0-255]
x = [5, 10]
x = np.array(x, dtype='uint8')  # (3)
print("INFO: x decimal representation:", x.shape)
print(x)

# convert to bit representation
x_b = np.unpackbits(x)  # (4)*8 = (24)
print("INFO: x binary representation:", x_b.shape)
print(x_b)

# Response matrix
R = [[3, 1], [1, 2]]
R = np.array(R, dtype='uint8')  # (3,3)
print("INFO: Response matrix:", R.shape)
print(R)

R_b = d2b(R)
print("INFO: R binary representation:", R_b.shape)
print(R_b)

y = np.dot(R, x)
#y = np.array(y, dtype='uint8')
print("INFO: y=R*x decimal representation:", y.shape)
print(y)

# convert to bit representation
y_b = np.unpackbits(y)  # (32)
print("INFO: y=R*x binary representation:", y_b.shape)
print(y_b)

z_b = binary_matmul(R_b, x_b)
print("INFO: z_b=R_b*x_b binary representation:", z_b.shape)
print(z_b)

z = np.packbits(z_b)
print("INFO: z=Rx decimal representation:", z.shape)
print(z)
