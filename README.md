# ML Robot Controller

A beginner-friendly machine learning project for robotic obstacle-avoidance decisions.

## Project Goal

This project trains a machine learning model to imitate a rule-based robot controller using simulated distance sensor measurements.

The robot receives three sensor inputs:

- Front distance
- Left distance
- Right distance

Based on these inputs, it predicts one of four actions:

- FORWARD
- LEFT
- RIGHT
- STOP

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Matplotlib
- Git & GitHub

## Controller Logic

The original rule-based controller is:

- If front >= 40 → FORWARD
- Else if left < 30 and right < 30 → STOP
- Else if left > right → LEFT
- Else → RIGHT

## Machine Learning Model

A `DecisionTreeClassifier` was trained on simulated sensor data generated from the original controller.

## Dataset

- Total samples: 3000
- Training samples: 2400
- Testing samples: 600

## Results

- Accuracy: **0.995**

### Classification Report

- FORWARD: precision 1.00, recall 1.00, f1-score 1.00
- LEFT: precision 1.00, recall 0.97, f1-score 0.98
- RIGHT: precision 0.97, recall 1.00, f1-score 0.99
- STOP: precision 1.00, recall 1.00, f1-score 1.00

## Decision Tree Visualization

![Decision Tree](results/decision_tree.png)

## Boundary Case Testing

The trained model was tested on several custom sensor cases and matched the expert controller correctly in all tested examples.

Examples:

- `[40, 20, 20]` → FORWARD
- `[39, 20, 20]` → STOP
- `[20, 80, 35]` → LEFT
- `[20, 35, 80]` → RIGHT
- `[15, 15, 15]` → STOP

## Future Improvements

- Add noisy sensor experiments
- Compare Decision Tree with a Neural Network
- Build a small robot simulation
- Integrate with ROS 2
- Extend toward SLAM and robot learning projects


## PyTorch Neural Network Experiment

A fully connected neural network was implemented using PyTorch to learn robot actions from simulated distance sensor measurements.

### Model Architecture

- Input: 3 distance sensors (front, left, right)
- Hidden layer 1: 16 neurons with ReLU
- Hidden layer 2: 16 neurons with ReLU
- Output: 4 robot actions (FORWARD, LEFT, RIGHT, STOP)

Architecture: `3 -> 16 -> 16 -> 4`

### Training Configuration

- Training samples: 2,400
- Testing samples: 600
- Optimizer: Adam
- Learning rate: 0.01
- Loss function: CrossEntropyLoss
- Training epochs: 250
- Input normalization: Divide sensor readings by 100

### Experimental Results

| Model | Test Accuracy |
|---|---|
| Decision Tree | 99.50% |
| PyTorch Neural Network | 99.33% |

The neural network correctly classified 596 of 600 held-out observations.

### Neural Network Training Loss

| Epoch | Loss |
|---|---|
| 50 | 0.4883 |
| 100 | 0.1708 |
| 150 | 0.0887 |
| 200 | 0.0507 |
| 250 | 0.0376 |

The decreasing training loss indicates that the network successfully learned to imitate the rule-based controller.

### Running the Neural Network

Install the existing project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install CPU-only PyTorch:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Run the experiment:

```powershell
python train_neural_network.py
```

### Future Work

- Compare neural network and Decision Tree robustness under sensor noise.
- Analyze prediction errors and confusion matrices.
- Visualize the neural network learning process.
- Implement a 2D robot navigation simulator.
- Explore ROS 2 integration.
