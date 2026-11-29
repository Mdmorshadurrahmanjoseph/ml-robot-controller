
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from controller import robot_controller


# STEP 1: Generate the original dataset
rng = np.random.default_rng(42)

X = rng.integers(5, 101, size=(3000, 3))

y = np.array([
    robot_controller(front, left, right)
    for front, left, right in X
])


# STEP 2: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# STEP 3: Train the same Decision Tree
model = DecisionTreeClassifier(
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)


# STEP 4: Add different levels of sensor noise
noise_levels = [0, 2, 5, 10, 20]

ml_accuracies = []
rule_accuracies = []

noise_rng = np.random.default_rng(123)

print("Noise | ML Accuracy | Rule Accuracy")
print("-----------------------------------")

for sigma in noise_levels:

    # Gaussian sensor error
    noise = noise_rng.normal(
        loc=0,
        scale=sigma,
        size=X_test.shape
    )

    # Add noise and keep readings in valid range
    X_noisy = np.clip(
        X_test.astype(float) + noise,
        5, 100
    )

    # ML predictions with noisy measurements
    ml_predictions = model.predict(X_noisy)

    # Original controller with noisy measurements
    rule_predictions = np.array([
        robot_controller(front, left, right)
        for front, left, right in X_noisy
    ])

    # Compare against clean-reference actions
    ml_acc = accuracy_score(y_test, ml_predictions)
    rule_acc = accuracy_score(y_test, rule_predictions)

    ml_accuracies.append(ml_acc)
    rule_accuracies.append(rule_acc)

    print(
        f"{sigma:5} | {ml_acc:.4f}      | {rule_acc:.4f}"
    )


# STEP 5: Visualize robustness
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

plt.figure(figsize=(8, 5))

plt.plot(
    noise_levels,
    ml_accuracies,
    marker="o",
    label="Decision Tree"
)

plt.plot(
    noise_levels,
    rule_accuracies,
    marker="s",
    label="Rule-Based Controller"
)

plt.xlabel("Sensor Noise Standard Deviation (cm)")
plt.ylabel("Accuracy against Clean Reference")
plt.title("Robot Controller Robustness to Sensor Noise")
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    results_dir / "noise_robustness.png",
    dpi=150
)

plt.show()
