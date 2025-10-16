import numpy as np

def power_method_iterations(matrix, start_vector, iterations):
    np.set_printoptions(precision=6, suppress=True)
    
    x = start_vector.astype(float)
    
    print(f"Initial vector x(0):\n{x}\n")
    
    for i in range(iterations):
        y = matrix @ x
        mu = y[np.argmax(np.abs(y))]
        x = y / mu
        
        print(f"--- Iteration {i+1} ---")
        print(f"y({i+1}) = Bx({i}) =\n{y}")
        print(f"Eigenvalue approx (mu_{i+1}): {mu:.6f}")
        print(f"Updated vector x({i+1}):\n{x}\n")
        
    return mu, x

B = np.array([
    [1, 3, 4],
    [0, 2, 1],
    [0, 0, -2]
])

x0 = np.array([1, 1, 1])

num_iterations = 7

power_method_iterations(B, x0, num_iterations)

eigenvalues, eigenvectors = np.linalg.eig(B)
print(f"Actual Eigenvalues: {eigenvalues}")