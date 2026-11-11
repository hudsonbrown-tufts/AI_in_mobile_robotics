import numpy as np

# 1. The data, hard-coded (x and output 1 from annacode-v.tsv, 120 points)
X_raw = np.array([
    38.3526, 63.3512, 23.1006, 89.5298, 98.6453, 92.3246, 67.3418, 76.6532, 24.5823, 88.6453,
    34.2207, 40.0518, 38.7103, 77.4503, 65.7998, 38.4224, 35.0144, 60.8838, 31.9475, 49.2958,
    51.5074, 45.0091, 20.4474, 50.3455, 99.7613, 37.5767, 57.3555, 56.6629, 40.4368, 85.7565,
    28.8732, 90.8168, 79.4013, 95.3826, 50.5367, 89.3447, 51.0566, 78.6378, 97.8733, 54.1845,
    87.5789, 71.8181, 54.971, 78.3459, 28.4426, 72.1906, 30.7544, 78.5155, 46.8317, 44.1903,
    35.3894, 51.7539, 32.2445, 81.296, 49.1336, 81.9261, 38.2182, 97.5081, 91.8875, 49.8666,
    48.9504, 61.7832, 72.0865, 20.3873, 41.8843, 41.703, 81.4957, 82.9095, 87.7412, 26.0014,
    98.5997, 74.6911, 29.0247, 37.465, 92.308, 27.4486, 84.4997, 60.1961, 75.9126, 78.6461,
    25.4667, 40.1269, 79.0078, 29.5885, 36.8372, 99.1923, 56.6414, 45.2416, 72.7982, 33.193,
    23.4315, 63.9676, 44.1969, 21.6952, 32.5519, 87.9868, 76.5491, 24.0843, 72.5363, 69.4123,
    85.5499, 23.3095, 82.2409, 39.6739, 48.8482, 32.0124, 84.7966, 85.4249, 68.505, 24.9692,
    89.9917, 82.9437, 58.229, 38.2717, 99.9922, 84.7979, 70.433, 70.6682, 77.2355, 64.4419,
])

Y = np.array([
    42.1967, 5.80332, 75.7042, 58.3791, 77.6943, 65.9583, 13.7967, 30.0387, 71.0487, 54.1629,
    51.9057, 40.2478, 42.5928, 33.598, 8.86606, 41.7895, 49.0708, -1.64807, 57.6241, 23.5829,
    15.993, 28.6434, 76.7582, 21.4391, 77.1705, 42.8604, 5.83816, 5.11545, 38.0336, 53.8327,
    58.855, 58.0383, 41.4462, 73.4229, 17.0276, 59.8854, 14.8355, 34.1565, 76.3614, 8.39786,
    54.4683, 23.7763, 10.0609, 37.7533, 63.4683, 22.725, 56.6402, 38.3295, 29.8569, 31.1137,
    50.1811, 18.4683, 55.5594, 43.6415, 22.0919, 46.9594, 44.7604, 77.118, 63.6069, 22.4054,
    23.1107, 4.44181, 21.6474, 81.8953, 38.5949, 33.7163, 45.8366, 46.4371, 52.3806, 69.0053,
    77.8953, 28.6986, 61.9994, 45.9526, 64.484, 62.5181, 49.7484, 1.25692, 31.3518, 36.3502,
    70.9303, 37.8459, 37.1655, 60.1858, 48.5977, 76.3033, 7.57425, 29.3634, 27.2372, 52.4637,
    71.7354, 8.32907, 31.6506, 72.8422, 58.6984, 55.5983, 36.7544, 71.9323, 27.0591, 19.3175,
    53.1308, 74.0866, 42.1727, 41.2451, 18.5206, 56.0019, 49.6831, 52.9883, 16.734, 70.9507,
    56.7679, 45.9849, 5.77457, 44.544, 80.9854, 50.6504, 19.1406, 20.3243, 31.4578, 8.88831,
])

# Scale X so it is centered on 0 with a spread of 1.
# Raw x runs from about 20 to 100, which makes gradient descent either
# blow up (big learning rate) or crawl (tiny one). Scaling fixes that.
x_mean = X_raw.mean()
x_std = X_raw.std()
X = (X_raw - x_mean) / x_std

# 2. Set hyperparameters
learning_rate = 0.1
epochs = 1000

# 3. Initialize parameters (weights)
m = 0.0  # Slope (on the scaled x)
b = 0.0  # Intercept (on the scaled x)

# 4. Gradient Descent Loop (unchanged from the original, plus recording the loss)
losses = []
for epoch in range(epochs):
    # Step A: Forward pass (Calculate predicted y)
    y = m * X + b
    losses.append(np.mean((Y - y) ** 2))  # mean squared error at this epoch

    # Step B: Calculate Gradients (The partial derivatives of loss)
    dm = np.mean((Y - y) * (-X))
    db = np.mean((Y - y) * (-1))

    # Step C: Update parameters by stepping down the gradient
    m -= learning_rate * dm
    b -= learning_rate * db

# 5. Convert m and b back to the original (unscaled) x
m_orig = m / x_std
b_orig = b - m * x_mean / x_std

print(f"Final Equation: y = {b_orig:.4f} + {m_orig:.4f}x")
print(f"Final loss (MSE): {losses[-1]:.4f}")

# 6. Plots: the data with the fitted line, and the loss over the epochs
import matplotlib.pyplot as plt

fig, (ax_fit, ax_loss) = plt.subplots(1, 2, figsize=(12, 5))

x_line = np.linspace(X_raw.min(), X_raw.max(), 100)
ax_fit.scatter(X_raw, Y, s=15, alpha=0.7, label="data")
ax_fit.plot(x_line, m_orig * x_line + b_orig, color="red", lw=2,
            label=f"fit: y = {b_orig:.2f} + {m_orig:.3f}x")
ax_fit.set_xlabel("x")
ax_fit.set_ylabel("y")
ax_fit.set_title("Data and linear fit")
ax_fit.legend()
ax_fit.grid(alpha=0.3)

ax_loss.plot(range(1, epochs + 1), losses, color="tab:blue")
ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("loss (mean squared error)")
ax_loss.set_title("Loss vs. epoch")
ax_loss.set_yscale("log")
ax_loss.grid(alpha=0.3)

fig.tight_layout()
plt.show()