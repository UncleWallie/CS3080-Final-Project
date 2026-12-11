# Practical Applications of Linear Regression

**Author:** Walker Day
**Course:** CS 3080 - Python Programming
**University:** University of Colorado Colorado Springs
**Semester:** Fall 2026

## Project Overview

This project implements a simple linear regression model in
Python using NumPy and Matplotlib. The model calculates a
line of best fit using the least squares method without
relying on a machine learning framework.

The project demonstrates how a reusable regression model
can be applied to two different prediction problems.

## Applications

### 1. Exam Score Prediction

The original application estimates exam scores based on
the number of hours studied using sample training data.

Features:
- Multiple predictions during a single execution
- Input validation
- Calculation of slope, intercept, and R-squared
- Graphical visualization of predictions
- Automatic graph export

Training R-squared: 0.9356

![Exam Score Graph](exam_score_graph.png)

### 2. File Transfer Time Prediction

The second application estimates file transfer times based
on file size using synthetic training data.

Under relatively stable network conditions, transfer time
can be approximated as a linear function of file size.

The slope represents seconds per megabyte, while the
intercept represents estimated fixed transfer overhead.

Training R-squared: 0.9993

![File Transfer Graph](transfer_demo_graph.png)

## Python Concepts Demonstrated

- Object-oriented programming
- Classes and methods
- Modules and reusable code
- NumPy arrays and numerical operations
- Exception handling
- Loops and conditional statements
- Lists
- Data visualization with Matplotlib

## Installation

Python 3 is required.

Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Running the Programs

Exam score predictor:

```bash
python3 main.py
```

File transfer predictor:

```bash
python3 transfer_demo.py
```

Enter multiple values to generate predictions.
Enter q to finish and display the graph.

## Project Structure

- linear_regression.py: Reusable regression model
- main.py: Exam score prediction application
- transfer_demo.py: File transfer prediction application
- exam_score_graph.png: Exam score visualization
- transfer_demo_graph.png: Transfer time visualization
- requirements.txt: Required Python libraries

## Limitations

Linear regression assumes an approximately linear
relationship between the independent and dependent variables.

Study time alone cannot reliably predict exam performance.
Other factors include prior knowledge, study quality,
sleep, and exam difficulty.

File transfer times can also be affected by network
congestion, changing bandwidth, and hardware limitations.

Both applications use illustrative training data rather
than independently collected real-world measurements.
R-squared measures the fit to the training data and does
not establish real-world predictive accuracy.

Predictions are restricted to the training data range
to avoid unsupported extrapolation.

## Improvements Following Presentation

Following feedback during my project presentation,
I expanded the original exam score predictor to demonstrate
how the same regression algorithm can be applied to
different problems.

Both applications now share a reusable regression class.
I also added multiple predictions, improved input
validation, automatic graph exports, and clearer
explanations of the assumptions and limitations.

## Future Improvements

- Import training data from CSV files
- Collect real-world file transfer measurements
- Evaluate predictions using separate testing data
- Compare linear and nonlinear regression models
