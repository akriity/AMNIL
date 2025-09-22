import numpy as np

# Given matrices
A = np.array([[1, 2, 3], 
              [4, 5, 6], 
              [7, 8, 9]])

B = np.array([[2, 0, 1], 
              [1, 3, 2], 
              [0, 1, 4]])

print("Given Matrices:")
print("Matrix A:")
print(A)
print("\nMatrix B:")
print(B)
print("="*50)

# Question 1: Perform element-wise multiplication of A and B
print("1. Element-wise multiplication of A and B:")
element_wise_mult = np.multiply(A, B)
print("A * B (element-wise):")
print(element_wise_mult)
print("="*50)

# Question 2: Calculate the dot product of A and B
print("2. Dot product of A and B:")
dot_product = np.dot(A, B)  
print("A · B (dot product):")
print(dot_product)
print("="*50)

# Question 3: Find the transpose of the result from step 2
print("3. Transpose of the dot product:")
transpose_result = dot_product.T 
print("(A · B)ᵀ:")
print(transpose_result)
print("="*50)

# Question 4: Create a 3x3 identity matrix and subtract it from A
print("4. Create 3x3 identity matrix and subtract from A:")
identity_matrix = np.identity(3)
print("Identity matrix I:")
print(identity_matrix)
print()

result_subtraction = A - identity_matrix
print("A - I:")
print(result_subtraction)
print("="*50)

# Summary of all results
print("SUMMARY OF RESULTS:")
print("1. Element-wise multiplication (A * B):")
print(element_wise_mult)
print()
print("2. Dot product (A · B):")
print(dot_product)
print()
print("3. Transpose of dot product ((A · B)ᵀ):")
print(transpose_result)
print()
print("4. A minus identity matrix (A - I):")
print(result_subtraction)