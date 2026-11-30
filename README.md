# ML Robot Controller

A machine learning project exploring **robotic obstacle avoidance, supervised learning, neural networks, and robustness to sensor uncertainty**.

The project demonstrates the progressive development of intelligent robot control systems, from traditional rule-based decisions to data-driven learning approaches using Scikit-learn and PyTorch.

## Project Overview

Autonomous robots must make navigation decisions based on information collected from their sensors. However, sensor measurements can be inaccurate due to environmental conditions, measurement noise, and hardware limitations.

This project investigates how machine learning models can learn robotic control decisions from simulated distance sensor measurements and how reliably these models perform under uncertain conditions.

The implementation includes:

- A rule-based robot controller
- A Decision Tree classifier
- A PyTorch neural network
- Sensor noise simulation
- Comparative robustness evaluation
- Noise-augmented neural network training

## Project Objectives

- Develop a baseline robot obstacle-avoidance controller.
- Generate synthetic datasets representing robotic sensor observations.
- Train and evaluate supervised machine learning models.
- Implement a neural network using PyTorch.
- Investigate the effects of measurement uncertainty.
- Compare learning-based controllers with traditional rule-based approaches.
- Explore techniques for improving model robustness.
- Establish a foundation for autonomous navigation, ROS 2, and robot learning.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Dataset generation and numerical computation |
| Scikit-learn | Decision Tree training and model evaluation |
| PyTorch | Neural network development and training |
| Matplotlib | Data visualization and experimental analysis |
| Git & GitHub | Version control and project documentation |

## Robot Control System

The simulated robot receives three distance sensor measurements:

- **Front:** Distance to an obstacle ahead
- **Left:** Distance to an obstacle on the left
- **Right:** Distance to an obstacle on the right

Based on these observations, the controller selects one of four actions:

- `FORWARD`
- `LEFT`
- `RIGHT`
- `STOP`

### Rule-Based Controller

The initial controller uses predefined decision rules:

```python
def robot_controller(front, left, right):
    if front >= 40:
        return "FORWARD"
    elif left < 30 and right < 30:
        return "STOP"
    elif left > right:
        return "LEFT"
    else:
        return "RIGHT"
```

This controller serves as the expert policy for generating supervised training labels and as a baseline for evaluating machine learning models.

## Dataset Generation

A synthetic dataset is generated using NumPy.

Each observation contains three distance sensor values:

```python
[front_distance, left_distance, right_distance]
```

Sensor distances are sampled between 5 cm and 100 cm.

The corresponding action labels are generated using the rule-based controller.

The initial supervised learning experiments use:

- Total observations: 3,000
- Training observations: 2,400
- Testing observations: 600

For the noise-augmentation experiment, a separate validation set is introduced:

- Training: 1,800 observations
- Validation: 600 observations
- Testing: 600 observations

All experiments use reproducible random seeds and stratified data splitting.

## Machine Learning Models

### 1. Decision Tree Classifier

A `DecisionTreeClassifier` is trained to approximate the expert controller's decisions.

**Configuration:**

- Algorithm: Decision Tree
- Maximum depth: 6
- Training observations: 2,400
- Testing observations: 600

**Test accuracy: 99.50%**

The model successfully learns most of the controller's decision rules, with minor classification errors near certain decision boundaries.

### Decision Tree Visualization

![Decision Tree Visualization](results/decision_tree.png)

### Boundary Condition Testing

The model was additionally evaluated using manually selected sensor observations.

| Sensor Inputs | Expected Action | Predicted Action |
|---|---|---|
| `[40, 20, 20]` | FORWARD | FORWARD |
| `[39, 20, 20]` | STOP | STOP |
| `[20, 80, 35]` | LEFT | LEFT |
| `[20, 35, 80]` | RIGHT | RIGHT |
| `[15, 15, 15]` | STOP | STOP |

All five selected test cases were classified correctly.

### 2. PyTorch Neural Network

A fully connected neural network is implemented to learn robotic control decisions directly from sensor observations.

**Architecture:**

```text
Input Layer:       3 features
Hidden Layer 1:   16 neurons + ReLU
Hidden Layer 2:   16 neurons + ReLU
Output Layer:      4 action classes
```

**Training configuration:**

- Framework: PyTorch
- Optimizer: Adam
- Learning rate: 0.01
- Loss function: CrossEntropyLoss
- Training epochs: 250
- Input normalization: Sensor distances divided by 100

**Test accuracy: 99.33%**

The network correctly classified 596 of 600 held-out observations.

### Neural Network Training Performance

| Epoch | Training Loss |
|---|---|
| 50 | 0.4883 |
| 100 | 0.1708 |
| 150 | 0.0887 |
| 200 | 0.0507 |
| 250 | 0.0376 |

The decreasing training loss demonstrates that the model progressively learns to approximate the expert controller.

## Sensor Noise and Robustness Analysis

Real robotic systems operate with uncertain sensor measurements. To investigate this challenge, Gaussian noise is introduced into simulated distance observations.

Noise levels are evaluated using standard deviations of:

- 0 cm
- 2 cm
- 5 cm
- 10 cm
- 20 cm

The models are evaluated against the reference actions generated from the original clean observations.

### Decision Tree vs Neural Network vs Rule-Based Controller

All three controllers are evaluated using identical noisy sensor observations.

Results are averaged over 10 noise repetitions.

| Noise Standard Deviation | Decision Tree | Neural Network | Rule-Based |
|---|---|---|---|
| 0 cm | 99.50% | 99.33% | 100.00% |
| 2 cm | 97.15% | 97.35% | 97.28% |
| 5 cm | 94.53% | 94.52% | 94.50% |
| 10 cm | 87.30% | 87.75% | 87.50% |
| 20 cm | 77.98% | 77.93% | 77.87% |

### Robustness Comparison

![Model Robustness Comparison](results/model_comparison.png)

**Key observations:**

- All controllers experience reduced accuracy as sensor noise increases.
- The neural network performs slightly better at some noise levels.
- Differences between the learning-based and rule-based approaches remain small.
- A more complex learning algorithm does not automatically provide better robustness.

## Noise-Augmented Neural Network Training

To investigate whether robustness can be improved, an additional neural network is trained using Gaussian noise augmentation.

Two configurations are compared:

**Clean-trained model**

Trained using original sensor measurements without additional noise.

**Noise-trained model**

Trained using fresh Gaussian sensor noise with a standard deviation of 5 cm during each training epoch.

Both models share the same neural network architecture and initial parameter values.

### Experimental Results

| Sensor Noise | Clean-Trained | Noise-Trained |
|---|---|---|
| 0 cm | 99.33% | 99.00% |
| 2 cm | 98.05% | 97.78% |
| 5 cm | 93.63% | 93.72% |
| 10 cm | 88.27% | 88.40% |
| 20 cm | 77.42% | 77.35% |

### Noise Augmentation Results

![Noise Augmentation Results](results/day7_noise_augmentation.png)

### Findings

Noise augmentation produces small improvements at certain noise levels but does not consistently outperform training with clean sensor observations.

Validation results also do not demonstrate a clear advantage for the augmented model.

These findings highlight the difficulty of recovering intended robot actions from uncertain sensor measurements and the importance of systematic model evaluation.

## Project Structure

```text
ml-robot-controller/
│
├── controller.py
├── train_model.py
├── noise_experiment.py
├── train_neural_network.py
├── compare_models.py
├── train_noise_augmented.py
│
├── results/
│   ├── decision_tree.png
│   ├── noise_robustness.png
│   ├── model_comparison.png
│   └── day7_noise_augmentation.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Mdmorshadurrahmanjoseph/ml-robot-controller.git
cd ml-robot-controller
```

### 2. Create a Virtual Environment

Using Python 3.12:

```bash
python -m venv .venv
```

On Windows PowerShell, install dependencies using the virtual environment's Python executable:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install PyTorch (CPU)

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 4. Run the Experiments

**Decision Tree training:**

```powershell
.\.venv\Scripts\python.exe train_model.py
```

**Sensor noise analysis:**

```powershell
.\.venv\Scripts\python.exe noise_experiment.py
```

**PyTorch neural network training:**

```powershell
.\.venv\Scripts\python.exe train_neural_network.py
```

**Model robustness comparison:**

```powershell
.\.venv\Scripts\python.exe compare_models.py
```

**Noise-augmented neural network training:**

```powershell
.\.venv\Scripts\python.exe train_noise_augmented.py
```

## Limitations

This project currently uses simulated distance measurements and labels generated by a predefined expert controller.

Consequently:

- High classification accuracy does not establish real-world robot navigation performance.
- The learned models imitate an existing policy rather than discovering an optimal navigation strategy.
- Robustness experiments evaluate agreement with clean-reference decisions rather than physical collision avoidance.
- The models do not currently use temporal observations, robot dynamics, or physical sensor feedback.
- Improvements observed in individual experiments require further validation across different conditions and random seeds.

## Future Development

The project will be progressively extended toward more advanced robotics and machine learning applications.

**Robot Simulation and Navigation**

- Develop an interactive 2D mobile robot environment.
- Implement simulated proximity sensors and obstacle detection.
- Evaluate navigation trajectories and collision avoidance.
- Compare learned controllers in sequential decision-making tasks.

**Robust Machine Learning**

- Investigate sensor filtering and temporal observations.
- Explore different noise augmentation strategies.
- Evaluate model uncertainty and reliability.
- Compare neural networks with additional learning algorithms.

**ROS 2 and Autonomous Robotics**

- Integrate controller logic into ROS 2 nodes.
- Work with simulated mobile robot platforms.
- Explore localization, mapping, and navigation.
- Extend the project toward SLAM and sensor fusion.

**Reinforcement Learning and Vision-Language-Action**

- Explore reinforcement learning for navigation policies.
- Incorporate computer vision and visual perception.
- Study imitation learning from robotic demonstrations.
- Investigate multimodal robot learning and Vision-Language-Action architectures.

## Project Motivation

This project is part of an ongoing practical learning and research portfolio focused on **machine learning, deep learning, autonomous robotics, and intelligent control systems**.

The long-term objective is to develop the foundations necessary for research involving robotic perception, autonomous navigation, reinforcement learning, and embodied AI.
