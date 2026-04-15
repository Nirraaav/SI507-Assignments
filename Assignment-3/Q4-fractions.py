import numpy as np
from fractions import Fraction

# Set the print options to display fractions
np.set_printoptions(formatter={'all':lambda x: str(x)})

def power_method_fraction(matrix, start_vector, iterations):
    """
    Calculates the dominant eigenvalue and eigenvector of a matrix using the power method
    with fractional arithmetic.
    """
    x_m_minus_1 = start_vector
    p = np.argmax(np.abs(x_m_minus_1.astype(float)))
    for m in range(1, iterations + 1):
        y_m = matrix @ x_m_minus_1
        
        # Find the index of the element with the largest absolute value
        # We need to convert fractions to float for np.abs and np.argmax
        # p_m = np.argmax(np.abs(y_m.astype(float)))
        
        mu_m = y_m[p]
        
        # Avoid division by zero
        if mu_m == 0:
            print("Eigenvalue is 0, stopping iteration.")
            return mu_m, x_m_minus_1

        p = np.argmax(np.abs(y_m.astype(float)))
        x_m_minus_1 = y_m / y_m[p]
        
        print(f"Iteration m = {m}:")
        print(f"  y^({m}) = {y_m}")
        print(f"  p_{m} = {p + 1} (using 1-based index)")
        print(f"  μ^({m}) = {mu_m}")
        print(f"  x^({m}) = {x_m_minus_1}\n")
        
    return mu_m, x_m_minus_1

# Define the matrix A with Fraction objects
A = np.array([
    [Fraction(-4), Fraction(14), Fraction(0)],
    [Fraction(-5), Fraction(13), Fraction(0)],
    [Fraction(-1), Fraction(0),  Fraction(2)]
], dtype=object)

# Define the initial vector x_0 with Fraction objects
x_0 = np.array([Fraction(1), Fraction(0), Fraction(0)], dtype=object)

# Number of iterations
num_iterations = 10

# Perform the power method
final_mu, final_x = power_method_fraction(A, x_0, num_iterations)

print(f"Approximated Dominant Eigenvalue (μ): {final_mu} (or {float(final_mu):.6f})")

# For comparison, calculate eigenvalues using numpy with floating-point numbers
A_float = A.astype(float)
eigenvalues, _ = np.linalg.eig(A_float)
print(f"\nActual Eigenvalues (from decimal calculation): {eigenvalues}")
print(f"Actual Dominant Eigenvalue (from decimal calculation): {np.max(np.abs(eigenvalues))}")