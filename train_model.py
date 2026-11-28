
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
