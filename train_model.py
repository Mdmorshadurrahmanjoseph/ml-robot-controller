
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from controller import robot_controller


# Generate observations
rng = np.random.default_rng(42)
X = rng.integers(5, 101, size=(3000, 3))

# Generate expert actions
y = np.array([
    robot_controller(front, left, right)
    for front, left, right in X
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = DecisionTreeClassifier(
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Predict actions for new observations
new_sensors = np.array([
    [20, 80, 35],
    [70, 40, 50],
    [10, 15, 20]
])

print("Predicted actions:")
print(model.predict(new_sensors))


# Create a folder for experimental results
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

# Draw the first 3 levels of the trained tree
fig, ax = plt.subplots(figsize=(16, 9))

plot_tree(
    model,
    feature_names=["front", "left", "right"],
    class_names=model.classes_.tolist(),
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9,
    ax=ax
)

ax.set_title("Learned Robot Controller - Decision Tree")

# Save the visualization
output_file = results_dir / "decision_tree.png"
fig.savefig(output_file, dpi=160, bbox_inches="tight")
plt.close(fig)

print("Decision tree saved to:", output_file)


# Compare the learned model against the original controller

test_cases = np.array([
    [40, 20, 20],  # Exactly at the forward threshold
    [39, 20, 20],  # Just below the threshold
    [20, 80, 35],  # More space to the left
    [20, 35, 80],  # More space to the right
    [15, 15, 15]   # Very little space on either side
])

for sensors in test_cases:
    front, left, right = sensors

    expert = robot_controller(front, left, right)
    learned = model.predict([sensors])[0]

    print(
        f"Sensors: {sensors} | "
        f"Expert: {expert} | "
        f"AI: {learned} | "
        f"Match: {expert == learned}"
    )
