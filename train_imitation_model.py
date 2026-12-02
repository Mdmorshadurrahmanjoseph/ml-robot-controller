"""Train a behavioral-cloning waypoint controller from expert demonstrations.

Expected CSV: data/expert_demonstrations.csv
Columns: heading_error,waypoint_distance,action
Actions: TURN_LEFT, TURN_RIGHT, FORWARD

This first experiment randomly splits CSV rows. Because rows from one robot
trajectory are correlated, the resulting scores are only preliminary. For a
strong evaluation, record episode IDs and split entire episodes later.
"""

import copy
import csv
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

DATA_PATH = Path("data/expert_demonstrations.csv")
MODEL_PATH = Path("models/imitation_controller.pt")
PLOT_PATH = Path("results/imitation_training_loss.png")
ACTIONS = ["TURN_LEFT", "TURN_RIGHT", "FORWARD"]
ACTION_TO_ID = {action: i for i, action in enumerate(ACTIONS)}
EPOCHS = 250
SEED = 42


def load_demonstrations(path: Path):
    if not path.exists():
        raise SystemExit(
            f"Dataset not found: {path}\n"
            "Run the pick-and-place simulator and save successful expert demonstrations first."
        )

    observations, labels = [], []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"heading_error", "waypoint_distance", "action"}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(f"CSV must have columns: {', '.join(sorted(required))}")

        for row_number, row in enumerate(reader, start=2):
            action = row["action"].strip()
            if action not in ACTION_TO_ID:
                raise SystemExit(f"Unknown action '{action}' on CSV row {row_number}")
            try:
                heading_error = float(row["heading_error"])
                waypoint_distance = float(row["waypoint_distance"])
            except (TypeError, ValueError):
                raise SystemExit(f"Invalid numeric value on CSV row {row_number}")
            observations.append([heading_error, waypoint_distance])
            labels.append(ACTION_TO_ID[action])

    X = np.asarray(observations, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    print(f"\nLoaded {len(y)} recorded decisions from {path}")
    counts = Counter(ACTIONS[i] for i in y)
    for action in ACTIONS:
        print(f"  {action:>10}: {counts[action]}")

    if len(y) < 100 or any(counts[a] < 20 for a in ACTIONS):
        raise SystemExit(
            "\nNot enough varied examples for a meaningful first split. "
            "Collect more successful random episodes (aim for at least 100 rows "
            "total and 20 or more examples of EACH action), then rerun."
        )
    return X, y


def normalize(X):
    """Convert heading radians and waypoint centimeters to moderate scales."""
    scaled = X.copy()
    scaled[:, 0] /= math.pi
    scaled[:, 1] /= 100.0
    return scaled


def build_model():
    return nn.Sequential(
        nn.Linear(2, 32),
        nn.ReLU(),
        nn.Linear(32, 32),
        nn.ReLU(),
        nn.Linear(32, len(ACTIONS)),
    )


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X, y = load_demonstrations(DATA_PATH)

    # 60% train, 20% validation, 20% test (stratified random row split).
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp
    )
    print(f"\nTrain: {len(X_train)} | Validation: {len(X_val)} | Test: {len(X_test)}")

    x_train = torch.tensor(normalize(X_train), dtype=torch.float32)
    x_val = torch.tensor(normalize(X_val), dtype=torch.float32)
    x_test = torch.tensor(normalize(X_test), dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    best_state, best_val_loss, best_epoch = None, float("inf"), 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_train)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_loss = criterion(val_logits, y_val_t)
            val_accuracy = accuracy_score(y_val, val_logits.argmax(dim=1).numpy())

        train_losses.append(loss.item())
        val_losses.append(val_loss.item())

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 50 == 0:
            print(
                f"Epoch {epoch:3d}/{EPOCHS} | "
                f"train loss {loss.item():.4f} | "
                f"val loss {val_loss.item():.4f} | "
                f"val accuracy {val_accuracy:.3f}"
            )

    # Use the checkpoint selected via validation, not via the test set.
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predictions = model(x_test).argmax(dim=1).numpy()

    print(f"\nBest validation epoch: {best_epoch}")
    print(f"Held-out row-level test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report (test):")
    print(classification_report(
        y_test, predictions,
        labels=list(range(len(ACTIONS))),
        target_names=ACTIONS,
        zero_division=0,
    ))
    print("Confusion matrix (rows=true, columns=predicted):")
    print("Action order:", ACTIONS)
    print(confusion_matrix(y_test, predictions, labels=list(range(len(ACTIONS)))))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "actions": ACTIONS,
        "input_scales": [math.pi, 100.0],
        "hidden_units": 32,
    }, MODEL_PATH)
    print(f"\nSaved model: {MODEL_PATH}")

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training loss")
    plt.plot(val_losses, label="Validation loss")
    plt.axvline(best_epoch - 1, linestyle="--", alpha=0.6, label="Best validation epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Imitation Learning: Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Saved plot: {PLOT_PATH}")
    print("\nNote: rows from the same trajectory are correlated. "
          "These are preliminary scores; the next step is testing on new episodes.")


if __name__ == "__main__":
    main()
