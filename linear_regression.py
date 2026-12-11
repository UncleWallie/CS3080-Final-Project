
import numpy as np
import matplotlib.pyplot as plt


class LinearRegression:

    # Initialize the regression model
    def __init__(self):
        self.slope = 0
        self.intercept = 0

    # Calculate the line of best fit
    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("Data must be one-dimensional.")

        if len(x) != len(y) or len(x) < 2:
            raise ValueError("Invalid training data.")

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must be finite.")

        x_mean = np.mean(x)
        y_mean = np.mean(y)

        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)

        if denominator == 0:
            raise ValueError("At least two distinct x values are required.")

        self.slope = numerator / denominator
        self.intercept = y_mean - self.slope * x_mean

    # Predict y using the fitted model
    def predict(self, x):
        return self.slope * np.asarray(x) + self.intercept

    # Evaluate how well the model fits the training data
    def r_squared(self, x, y):
        y = np.asarray(y)
        predictions = self.predict(x)

        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            return float("nan")

        return 1 - (ss_res / ss_tot)

    # Display training data, regression line, and predictions
    def plot(self, x, y, predictions=None,
             xlabel="Input", ylabel="Output",
             title="Linear Regression Model",
             filename=None):

        plt.figure(figsize=(8, 5))

        line_x = np.linspace(min(x), max(x), 100)

        plt.scatter(x, y, color="blue", label="Training Data")

        plt.plot(line_x, self.predict(line_x),
                 color="red", label="Regression Line")

        if predictions is not None:
            plt.scatter(predictions, self.predict(predictions),
                        color="green", s=100,
                        label="User Predictions")

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(alpha=0.2)
        plt.legend()
        plt.tight_layout()

        if filename:
            plt.savefig(filename, dpi=150)

        plt.show()
