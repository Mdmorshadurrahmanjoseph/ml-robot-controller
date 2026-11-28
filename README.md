
# ML Robot Controller

A beginner-friendly machine learning project for robotic
obstacle-avoidance decisions.

## Goal

Train a machine learning model to imitate a rule-based
controller using simulated distance sensor measurements.

## Technologies

- Python
- NumPy
- Scikit-learn
- Decision Trees

## Input

Three distance measurements:

- Front
- Left
- Right

## Output

One of four actions:

- FORWARD
- LEFT
- RIGHT
- STOP

## Run the experiment

Install dependencies:

    python -m pip install -r requirements.txt

Run:

    python train_model.py

## Evaluation

The model is evaluated on held-out simulated observations
using accuracy, precision, recall and F1-score.

## Limitations

This is a supervised imitation of a simple rule-based
controller, not a physical robot or validated collision
avoidance system.

## Future improvements

- Decision tree visualization
- Neural network controller
- Sensor noise and robustness experiments
- Robot simulation
- ROS 2 integration
