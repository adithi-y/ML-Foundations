import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.model_selection import train_test_split

# Generate non-linear data
np.random.seed(42)
X_nl = 2 * np.random.rand(100, 1) - 1  # X in range [-1, 1]
y_nl = np.cos(2 * np.pi * X_nl).ravel() + 0.1 * np.random.randn(100)  # y = cos(2πx) + noise

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_nl, y_nl, test_size=0.2, random_state=42)

# TODO: Choose and apply an appropriate kernel transformation
# Hint: Consider polynomial features or an alternative kernel-based regression method.

# Define your model here (e.g., Polynomial Regression, SVR with RBF kernel, etc.)
#model = make_pipeline(PolynomialFeatures(degree=5), LinearRegression())
model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
model.fit(X_train, y_train)

# Fit the model to the training data

# Generate predictions
X_plot = np.linspace(-1, 1, 100).reshape(100, 1)
y_pred = model.predict(X_plot)

# Plot the results
plt.scatter(X_train, y_train, color="blue", label="Training Data")
plt.scatter(X_test, y_test, color="green", label="Test Data")
# plt.plot(X_plot, y_pred, color="red", linewidth=2, label="Your Model Fit")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Non-Linear Regression - Apply a Kernel Transform")
plt.legend()
plt.show()

# Evaluate model performance
mse = mean_squared_error(y_test, model.predict(X_test))
print(f"Mean Squared Error: {mse:.4f}")