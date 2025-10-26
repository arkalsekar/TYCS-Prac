import numpy as np 
from scipy.signal import convolve2d 
# Define two 2D matrices (you can change these) 
A = np.array([[1, 2], 
              [3, 4]]) 
B = np.array([[0, 1], 
              [2, 3]]) 
 
print("Matrix A:\n", A) 
print("Matrix B:\n", B) 
linear_conv = convolve2d(A, B, mode='full') 
print("\n===== 2D Linear Convolution Result =====") 
print(linear_conv) 
# Ensure A and B are the same size for circular convolution 
# If they are not, pad the smaller one 
max_rows = max(A.shape[0], B.shape[0]) 
max_cols = max(A.shape[1], B.shape[1]) 
A_padded = np.pad(A, ((0, max_rows - A.shape[0]), (0, max_cols - A.shape[1])), 'constant') 
B_padded = np.pad(B, ((0, max_rows - B.shape[0]), (0, max_cols - B.shape[1])), 'constant') 


# Perform FFT 
FA = np.fft.fft2(A_padded) 
FB = np.fft.fft2(B_padded) 
# Multiply in frequency domain 
FC = FA * FB 
# Inverse FFT to get circular convolution 
circular_conv = np.fft.ifft2(FC).real 
print("\n===== 2D Circular Convolution Result =====") 
print(np.round(circular_conv, 2)) 

 
 
 
 
 
 
 
 
 
 
 
