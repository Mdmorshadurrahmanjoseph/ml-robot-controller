
import copy
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from controller import robot_controller


# ==========================================
# STEP 1: CREATE THE DATASET
# ==========================================

rng = np.random.default_rng(42)

X = rng.integers(
    5, 101, size=(3000, 3)
).astype(np.float32)

actions = ["FORWARD", "LEFT", "RIGHT", "STOP"]

action_to_id = {
    action: i for i, action in enumerate(actions)
}

y = np.array([
    action_to_id[robot_controller(f, l, r)]
    for f, l, r in X
])


# ==========================================
# STEP 2: TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ==========================================
# STEP 3: CREATE IDENTICAL NETWORKS
# ==========================================

def create_model():
    return nn.Sequential(
        nn.Linear(3, 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 4)
    )


torch.manual_seed(42)

clean_model = create_model()

# Start with exactly the same weights
aug_model = copy.deepcopy(clean_model)


# ==========================================
# STEP 4: TRAINING FUNCTION
# ==========================================

def train(model, noise_std, seed=7):

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.01
    )

    criterion = nn.CrossEntropyLoss()

    y_tensor = torch.tensor(
        y_train, dtype=torch.long
    )

    noise_rng = np.random.default_rng(seed)

    losses = []

    for epoch in range(250):

        # Start from clean training readings
        x_epoch = X_train.copy()

        # Add fresh noise during each epoch
        if noise_std > 0:
            noise = noise_rng.normal(
                0,
                noise_std,
                size=x_epoch.shape
            )

            x_epoch = np.clip(
                x_epoch + noise,
                5,
                100
            )

        # Normalize and convert to tensor
        x_tensor = torch.tensor(
            x_epoch / 100.0,
            dtype=torch.float32
        )

        model.train()
        optimizer.zero_grad()

        predictions = model(x_tensor)

        # Original clean-reference labels
        loss = criterion(predictions, y_tensor)

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 50 == 0:
            print(
                f"Noise={noise_std} cm | "
                f"Epoch {epoch+1}/250 | "
                f"Loss: {loss.item():.4f}"
            )

    return losses


# ==========================================
# STEP 5: TRAIN BOTH MODELS
# ==========================================

print("\nTraining clean model...")
clean_losses = train(
    clean_model,
    noise_std=0
)

print("\nTraining noise-augmented model...")
aug_losses = train(
    aug_model,
    noise_std=5
)


# ==========================================
# STEP 6: PREDICTION FUNCTION
# ==========================================

def predict(model, inputs):

    model.eval()

    with torch.no_grad():

        x = torch.tensor(
            inputs / 100.0,
            dtype=torch.float32
        )

        outputs = model(x)

        predictions = torch.argmax(
            outputs, dim=1
        )

    return predictions.numpy()


# ==========================================
# STEP 7: FAIR ROBUSTNESS EVALUATION
# ==========================================

def compare(X_eval, y_eval, noise_levels, repeats=10):

    results = {
        "Clean-trained": [],
        "Noise-trained": []
    }

    for sigma in noise_levels:

        noise_rng = np.random.default_rng(
            1000 + int(sigma)
        )

        clean_scores = []
        aug_scores = []

        for repeat in range(repeats):

            # Both models receive identical noise
            noise = noise_rng.normal(
                0, sigma,
                size=X_eval.shape
            )

            X_noisy = np.clip(
                X_eval + noise,
                5, 100
            )

            pred_clean = predict(
                clean_model, X_noisy
            )

            pred_aug = predict(
                aug_model, X_noisy
            )

            clean_scores.append(
                accuracy_score(y_eval, pred_clean)
            )

            aug_scores.append(
                accuracy_score(y_eval, pred_aug)
            )

        results["Clean-trained"].append(
            np.mean(clean_scores)
        )

        results["Noise-trained"].append(
            np.mean(aug_scores)
        )

    return results


# ==========================================
# STEP 8: VALIDATION
# ==========================================

validation_levels = [0, 10]

validation = compare(
    X_val, y_val, validation_levels
)

print("\nValidation results")
print("Noise | Clean-trained | Noise-trained")

for i, sigma in enumerate(validation_levels):
    print(
        f"{sigma:5} | "
        f"{validation['Clean-trained'][i]:.4f} | "
        f"{validation['Noise-trained'][i]:.4f}"
    )


# ==========================================
# STEP 9: FINAL TEST COMPARISON
# ==========================================

noise_levels = [0, 2, 5, 10, 20]

test_results = compare(
    X_test, y_test, noise_levels
)

print("\nFinal test results")
print("Noise | Clean-trained | Noise-trained")

for i, sigma in enumerate(noise_levels):

    print(
        f"{sigma:5} | "
        f"{test_results['Clean-trained'][i]:.4f} | "
        f"{test_results['Noise-trained'][i]:.4f}"
    )


# ==========================================
# STEP 10: SAVE THE GRAPH
# ==========================================

Path("results").mkdir(exist_ok=True)

plt.figure(figsize=(9, 6))

for name, accuracies in test_results.items():

    plt.plot(
        noise_levels,
        accuracies,
        marker="o",
        label=name
    )

plt.xlabel("Sensor Noise Std. Deviation (cm)")
plt.ylabel("Accuracy against Clean Reference")

plt.title("Clean vs Noise-Augmented Neural Network")

plt.ylim(0, 1.05)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/day7_noise_augmentation.png",
    dpi=150
)

plt.show()
