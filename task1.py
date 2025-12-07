import numpy as np

def custom_svd(A):
    ATA = A.T @ A

    eigenvalues, eigenvectors = np.linalg.eig(ATA)
    eigenvalues = np.real(eigenvalues)

    sorted = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted]
    eigenvectors = eigenvectors[:, sorted]

    sigma = np.sqrt(np.abs(eigenvalues))

    singular_values = np.sqrt(np.abs(eigenvalues))

    err = 1e-10
    non_zero = singular_values > err
    sigma = singular_values[non_zero]

    U_list = []
    for i in range(len(sigma)):
        v_i = eigenvectors[:, i]
        sigma_i = sigma[i]
        
        u_i = (A @ v_i) / sigma_i
        U_list.append(u_i)
    
    U = np.array(U_list).T

    Vt = eigenvectors.T[:len(sigma), :]

    Sigma_matrix = np.diag(sigma)

    return U, Sigma_matrix, Vt


A = np.array([
    [3, 1, 1],
    [-1, 3, 1]
])

print("Original Matrix A:\n", A)

U, S, Vt = custom_svd(A)

print("\nCalculated U:\n", U)
print("\nCalculated Sigma:\n", S)
print("\nCalculated Vt:\n", Vt)

A_reconstructed = U @ S @ Vt
print("\nReconstructed Matrix (U * S * Vt):\n", A_reconstructed)

if np.allclose(A, A_reconstructed):
    print("Success!")
else:
    print("Error")

u_np, s_np, vt_np = np.linalg.svd(A, full_matrices=False)
print("\nNumPy singular values for comparison:", s_np)