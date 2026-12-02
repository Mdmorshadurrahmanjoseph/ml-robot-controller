
import math
import torch

from train_imitation_model import build_model


# Load the trained model
checkpoint = torch.load(
    "models/imitation_controller.pt",
    map_location="cpu",
    weights_only=True
)

model = build_model()
model.load_state_dict(
    checkpoint["model_state_dict"]
)
model.eval()

actions = checkpoint["actions"]
scales = checkpoint["input_scales"]


# Expert controller used during demonstrations
HEADING_TOLERANCE = math.radians(2)


def expert_action(angle):
    if angle > HEADING_TOLERANCE:
        return "TURN_LEFT"
    elif angle < -HEADING_TOLERANCE:
        return "TURN_RIGHT"
    return "FORWARD"


def predict_action(angle_degrees, distance):

    angle = math.radians(angle_degrees)

    # Normalize exactly as during training
    inputs = torch.tensor(
        [[
            angle / scales[0],
            distance / scales[1]
        ]],
        dtype=torch.float32
    )

    with torch.no_grad():
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)

        prediction_id = torch.argmax(
            probabilities, dim=1
        ).item()

    return actions[prediction_id]


# Test different heading errors and distances
test_cases = [
    (-90, 10),
    (-45, 10),
    (-6, 10),
    (-2.1, 10),
    (-1.9, 10),
    (0, 10),
    (1.9, 10),
    (2.1, 10),
    (6, 10),
    (45, 10),
    (90, 10),
    (-3, 30),
    (0, 30),
    (3, 30)
]

correct = 0

print("Angle | Distance | Expert | AI | Match")
print("-" * 60)

for degrees, distance in test_cases:

    expected = expert_action(
        math.radians(degrees)
    )

    predicted = predict_action(
        degrees, distance
    )

    match = expected == predicted

    correct += int(match)

    print(
        f"{degrees:6.1f} | "
        f"{distance:8.1f} | "
        f"{expected:10} | "
        f"{predicted:10} | "
        f"{match}"
    )

print(
    f"\nCorrect: {correct}/{len(test_cases)}"
)
