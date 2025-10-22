import numpy as np

# calculate upto 6 decimal precision only, not more


def power_method(matrix, start_vector, iterations):
    x_m = start_vector
    for m in range(1, iterations + 1):
        y_m = matrix @ x_m
        p_m = np.argmax(np.abs(y_m))
        mu_m = y_m[p_m]
        x_m = y_m / mu_m
        
        print(f"Iteration m = {m}:")
        print(f"  y^({m}) = {y_m}")
        print(f"  p_{m} = {p_m + 1} (using 1-based index)")
        print(f"  μ^({m}) = {mu_m:.6f}")
        print(f"  x^({m}) = {x_m}\n")
        
    return mu_m, x_m

A = np.array([
    [-4, 14, 0],
    [-5, 13, 0],
    [-1,  0, 2]
])

x_0 = np.array([1.0, 1.0, 1.0])

num_iterations = 10

final_mu, final_x = power_method(A, x_0, num_iterations)

print(f"Approximated Dominant Eigenvalue (μ): {final_mu:.6f}")

eigenvalues, _ = np.linalg.eig(A)
print(f"Actual Eigenvalues: {eigenvalues}")
print(f"Actual Dominant Eigenvalue: {np.max(np.abs(eigenvalues))}")