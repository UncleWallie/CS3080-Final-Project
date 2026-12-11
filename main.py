
import numpy as np
from linear_regression import LinearRegression


def main():

    # Sample training data
    hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    scores = np.array([54, 65, 61, 74, 72, 83, 80, 91, 89, 98])

    # Create and train the model
    model = LinearRegression()
    model.fit(hours, scores)

    print("\n--- Exam Score Predictor ---")
    print("Slope:", round(model.slope, 4))
    print("Intercept:", round(model.intercept, 4))
    print("R-squared:", round(model.r_squared(hours, scores), 4))

    print("\nThis model uses sample training data.")
    print("Actual exam scores depend on more than study time.")

    # Store multiple user inputs
    predictions = []

    while True:
        raw = input("\nEnter hours studied (1-10), or q to finish: ")

        if raw.strip().lower() == "q":
            break

        try:
            study_hours = float(raw)

            if not np.isfinite(study_hours) or not 1 <= study_hours <= 10:
                raise ValueError()

            prediction = model.predict(study_hours)
            predictions.append(study_hours)

            print(f"Predicted score: {prediction:.2f}%")

        except ValueError:
            print("Please enter a number between 1 and 10.")

    print(f"\nTotal predictions: {len(predictions)}")

    # Display and save the graph
    model.plot(
        hours,
        scores,
        predictions,
        xlabel="Hours Studied",
        ylabel="Exam Score (%)",
        title="Exam Score Prediction",
        filename="exam_score_graph.png"
    )


if __name__ == "__main__":
    main()
