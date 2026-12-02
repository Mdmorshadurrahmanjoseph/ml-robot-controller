# ML Robot Controller 🤖

**From obstacle avoidance to autonomous pick-and-place using machine learning and imitation learning.**

A hands-on robotics project combining **Python, scikit-learn, PyTorch, A* path planning, and 2D simulation**. It starts with simple sensor-based decisions and progresses to a robot that learns waypoint-following actions from expert demonstrations.

[**Quick start**](#quick-start) · [**Try the simulator**](#try-the-simulator) · [**Results**](#experimental-results) · [**How it works**](#how-it-works) · [**Next steps**](#next-steps)

## Project at a glance

| Capability | Implementation |
|---|---|
| Obstacle-avoidance baseline | Rule-based controller using front/left/right distance sensors |
| Supervised machine learning | Decision Tree and PyTorch neural network |
| Robustness evaluation | Gaussian sensor noise and noise-augmented training |
| Autonomous task execution | 2D pick-and-place, A* routing, collision checks, gradual turning |
| Imitation learning | Behavioral cloning of expert waypoint-following actions |
| Closed-loop testing | Expert and learned controllers evaluated on matched random scenarios |

## Try the simulator

The robot starts at a randomized safe position, navigates around obstacles, **picks up an object**, and carries it to a drop zone. The object pickup is simulated with a virtual gripper; no physical arm is modeled yet.

```powershell
# Working A* expert simulator
.\.venv\Scripts\python.exe pick_and_place_simulator.py

# Simulator with expert / learned controller modes
.\.venv\Scripts\python.exe learned_pick_and_place_simulator.py
```

**Interactive controls (learned simulator):** `L` learned mode · `E` expert mode · `R` new scenario · `Space` pause/resume.

**Batch evaluation** (same seed = same starting scenarios):

```powershell
.\.venv\Scripts\python.exe learned_pick_and_place_simulator.py --episodes 100 --controller expert --seed 2027
.\.venv\Scripts\python.exe learned_pick_and_place_simulator.py --episodes 100 --controller learned --seed 2027
```

## Experimental results

| Experiment | Recorded result |
|---|---:|
| Decision Tree, clean test data | **99.50% accuracy** (600 samples) |
| PyTorch distance-sensor classifier, clean test data | **99.33% accuracy** (600 samples) |
| Behavioral cloning, held-out **CSV rows** | **100% accuracy** (1,245 rows) |
| Targeted imitation tests near turning thresholds | **12/14 correct** |
| Expert pick-and-place, 100 randomized episodes | **100/100 successful** |
| Learned pick-and-place, same 100 episodes | **100/100 successful** |
| Learned-controller inferences / disagreements with expert | **35,506 / 0** |

The learned controller matched the expert on the states encountered in these 100 simulated episodes. **This does not establish perfect generalization:** the behavior-cloning dataset contains correlated trajectory rows, and targeted tests exposed errors near ±2.1° heading error.

<details>
<summary><strong>See noise robustness experiments</strong></summary>

**Accuracy against clean-reference actions**, averaged over 10 noisy test repetitions:

| Noise std. dev. | Decision Tree | Neural network | Rule-based |
|---|---:|---:|---:|
| 0 cm | 99.50% | 99.33% | 100.00% |
| 2 cm | 97.15% | 97.35% | 97.28% |
| 5 cm | 94.53% | 94.52% | 94.50% |
| 10 cm | 87.30% | 87.75% | 87.50% |
| 20 cm | 77.98% | 77.93% | 77.87% |

Training a second network with 5 cm Gaussian input noise produced **no consistent validation improvement** over clean training.

![Noise robustness comparison](results/model_comparison.png)

![Noise augmentation comparison](results/noise_augmentation.png)

</details>

<details>
<summary><strong>See Decision Tree visualization</strong></summary>

![Learned Decision Tree](results/decision_tree.png)

</details>

## How it works

```mermaid
flowchart TD
    A[Rule-based sensor controller] --> B[Generate labeled sensor data]
    B --> C[Train Decision Tree and PyTorch baseline]
    C --> D[Evaluate sensor-noise robustness]
    E[A* path planner + expert waypoint controller] --> F[Collect navigation demonstrations]
    F --> G[Train imitation-learning network]
    G --> H[Closed-loop pick-and-place simulation]
    E --> H
    H --> I[Compare task success and actions]
```

**Two learning problems:**

- **Obstacle avoidance:** input = front, left, right distances; output = `FORWARD`, `LEFT`, `RIGHT`, or `STOP`.
- **Imitation learning:** input = heading error and waypoint distance; output = `TURN_LEFT`, `TURN_RIGHT`, or `FORWARD`. A* still supplies the route, while an FSM handles pickup and delivery.

**Closed-loop** means each predicted action changes the robot's pose, affecting its next observation and decision. This tests complete task behavior rather than only classifying stored examples.

## Quick start

**Requirements:** Windows PowerShell, Python 3.12, Git. All models can run on a CPU; a dedicated GPU is not required.

```powershell
git clone https://github.com/Mdmorshadurrahmanjoseph/ml-robot-controller.git
cd ml-robot-controller
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

<details>
<summary><strong>Run individual training experiments</strong></summary>

```powershell
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe noise_experiment.py
.\.venv\Scripts\python.exe train_neural_network.py
.\.venv\Scripts\python.exe compare_models.py
.\.venv\Scripts\python.exe train_noise_augmented.py

# After collecting demonstrations:
.\.venv\Scripts\python.exe train_imitation_model.py
.\.venv\Scripts\python.exe test_imitation_controller.py
```

Training the imitation controller writes `models/imitation_controller.pt`; the learned simulator loads this checkpoint.

</details>

## Key files

| File or directory | Purpose |
|---|---|
| `controller.py` | Original obstacle-avoidance policy |
| `train_model.py`, `train_neural_network.py` | Supervised baseline models |
| `compare_models.py`, `train_noise_augmented.py` | Noise robustness experiments |
| `pick_and_place_simulator.py` | A* expert pick-and-place simulator |
| `train_imitation_model.py` | Behavioral cloning from expert demonstrations |
| `test_imitation_controller.py` | Targeted action-boundary tests |
| `learned_pick_and_place_simulator.py` | Expert vs learned closed-loop evaluation |
| `data/`, `models/`, `results/` | Demonstrations, checkpoints, and plots |

## Limitations

The robot, sensors, obstacles, and gripper are simulated. The navigation map and object coordinates are known to the planner; object detection is **not yet vision-based**. The learned policy imitates waypoint control rather than learning A* planning or grasping. Simulated task success should not be interpreted as physical robot safety.

## Next steps

- **Computer vision:** generate a top-down camera image and use OpenCV to locate the object.
- **Perception-to-planning:** convert detected image coordinates into world coordinates for A*.
- **Stronger evaluation:** hold out entire episodes, perturb observations, and test unseen layouts.
- **Longer-term:** ROS 2, localization/SLAM, learned manipulation, and vision-language-action systems.

---

*An evolving research-oriented portfolio project focused on robot learning, computer vision, and embodied AI.*
