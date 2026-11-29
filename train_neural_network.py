
import numpy as np
import torch

from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from controller import robot_controller


# STEP 1: Reproducibility
torch.manual_seed(42)
rng = np.random.default_rng(42)


# STEP 2: Generate simulated sensor data
X = rng.integers(5, 101, size=(3000, 3))

y = np.array([
    robot_controller(front, left, right)
    for front, left, right in X
])


# STEP 3: Convert action names into numbers
actions = ["FORWARD", "LEFT", "RIGHT", "STOP"]

action_to_id = {
    action: index
    for index, action in enumerate(actions)
}

y_numeric = np.array([
    action_to_id[action] for action in y
])


# STEP 4: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y_numeric,
    test_size=0.2,
    random_state=42,
    stratify=y_numeric
)


# STEP 5: Normalize input features
X_train = torch.tensor(
    X_train / 100.0,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test / 100.0,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train,
    dtype=torch.long
)


# STEP 6: Build neural network
model = nn.Sequential(
    nn.Linear(3, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 4)
)


# STEP 7: Loss function and optimizer
loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# STEP 8: Train
for epoch in range(250):

    model.train()

    optimizer.zero_grad()

    outputs = model(X_train)

    loss = loss_function(outputs, y_train)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch + 1}/250 | "
            f"Loss: {loss.item():.4f}"
        )


# STEP 9: Evaluate
model.eval()

with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1)

accuracy = accuracy_score(
    y_test,
    predictions.numpy()
)

print("\nNeural Network Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions.numpy(),
    labels=list(range(len(actions))),
    target_names=actions,
    zero_division=0
))


# STEP 10: Predict new robot actions
new_sensors = torch.tensor(
    [
        [20, 80, 35],
        [70, 40, 50],
        [10, 15, 20]
    ],
    dtype=torch.float32
) / 100.0

with torch.no_grad():
    outputs = model(new_sensors)
    predicted_ids = torch.argmax(outputs, dim=1)

print("\nPredicted actions:")

for prediction in predicted_ids:
    print(actions[prediction.item()])
