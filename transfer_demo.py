
import numpy as np
from linear_regression import LinearRegression


def main():

    # Synthetic training data
    sizes = np.array([25, 50, 100, 150, 200])
    times = np.array([7.4, 11.4, 22.2, 32.1, 42.0])

    # Train the same regression model used by the exam predictor
    model = LinearRegression()
    model.fit(sizes, times)

    print("\n--- File Transfer Time Predictor ---")
    print("Data: Synthetic sample data")
    print(f"Slope: {model.slope:.4f} seconds per MB")
    print(f"Estimated overhead: {model.intercept:.2f} seconds")
    print(f"R-squared: {model.r_squared(sizes, times):.4f}")

    print("\nThis model assumes relatively stable network throughput.")
    print("Congestion and changing network conditions may affect accuracy.")

    predictions = []

    # Accept multiple file sizes
    while True:
        raw = input("\nEnter file size (25-200 MB), or q to finish: ")

        if raw.strip().lower() == "q":
            break

        try:
            size = float(raw)

            if not np.isfinite(size) or not 25 <= size <= 200:
                raise ValueError()

            estimate = model.predict(size)
            predictions.append(size)

            print(f"Estimated transfer time: {estimate:.2f} seconds")

        except ValueError:
            print("Please enter a number between 25 and 200 MB.")

    print(f"\nTotal predictions: {len(predictions)}")

    # Display and save the graph
    model.plot(
        sizes,
        times,
        predictions,
        xlabel="File Size (MB)",
        ylabel="Transfer Time (seconds)",
        title="File Transfer Time Prediction (Synthetic Data)",
        filename="transfer_demo_graph.png"
    )


if __name__ == "__main__":
    main()
