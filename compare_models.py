
import numpy as np
import torch
import matplotlib.pyplot as plt

from torch import nn
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from controller import robot_controller


# 1. Reproducible dataset
torch.manual_seed(42)
rng = np.random.default_rng(42)

X = rng.integers(5, 101, size=(3000, 3))

actions = ["FORWARD", "LEFT", "RIGHT", "STOP"]
action_to_id = {a: i for i, a in enumerate(actions)}

y = np.array([
    action_to_id[robot_controller(front, left, right)]
    for front, left, right in X
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 2. Train Decision Tree
tree = DecisionTreeClassifier(
    max_depth=6,
    random_state=42
)
tree.fit(X_train, y_train)


# 3. Train PyTorch neural network
model = nn.Sequential(
    nn.Linear(3, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 4)
)

X_tensor = torch.tensor(
    X_train / 100.0,
    dtype=torch.float32
)
y_tensor = torch.tensor(y_train, dtype=torch.long)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

for epoch in range(250):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)
    loss.backward()
    optimizer.step()

model.eval()


# 4. Evaluate both models with identical noise
noise_levels = [0, 2, 5, 10, 20]
repeats = 10

results = {
    "Decision Tree": [],
    "Neural Network": [],
    "Rule-Based": []
}

noise_rng = np.random.default_rng(123)

print("Noise | Tree   | Neural Net | Rule-Based")
print("---------------------------------------")

for sigma in noise_levels:

    scores = {name: [] for name in results}

    for repeat in range(repeats):
        noise = noise_rng.normal(
            0, sigma, size=X_test.shape
        )

        X_noisy = np.clip(
            X_test.astype(float) + noise,
            5, 100
        )

        # Decision Tree
        tree_pred = tree.predict(X_noisy)

        # Neural Network
        nn_input = torch.tensor(
            X_noisy / 100.0,
            dtype=torch.float32
        )

        with torch.no_grad():
            logits = model(nn_input)
            nn_pred = torch.argmax(
                logits, dim=1
            ).numpy()

        # Rule-based baseline
        rule_pred = np.array([
            action_to_id[
                robot_controller(front, left, right)
            ]
            for front, left, right in X_noisy
        ])

        scores["Decision Tree"].append(
            accuracy_score(y_test, tree_pred)
        )
        scores["Neural Network"].append(
            accuracy_score(y_test, nn_pred)
        )
        scores["Rule-Based"].append(
            accuracy_score(y_test, rule_pred)
        )

    for name in results:
        results[name].append(
            np.mean(scores[name])
        )

    print(
        f"{sigma:5} | "
        f"{results['Decision Tree'][-1]:.4f} | "
        f"{results['Neural Network'][-1]:.4f}     | "
        f"{results['Rule-Based'][-1]:.4f}"
    )


# 5. Plot comparison
Path("results").mkdir(exist_ok=True)

plt.figure(figsize=(9, 6))

for name, accuracies in results.items():
    plt.plot(
        noise_levels,
        accuracies,
        marker="o",
        label=name
    )

plt.xlabel("Sensor Noise Standard Deviation (cm)")
plt.ylabel("Accuracy against Clean Reference")
plt.title("Robot Controller: Noise Robustness Comparison")
plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=150
)

plt.show()
