"""Compare a learned imitation policy with a rule-based waypoint expert.

Uses the same 2-D world, A* planning, virtual gripper, and robot kinematics
as the pick-and-place project. The neural network controls TURN_LEFT,
TURN_RIGHT, or FORWARD; A* still supplies the waypoints.

GUI: python learned_pick_and_place_simulator.py
Keys: E=expert, L=learned, R=new scenario, Space=pause
Headless: python learned_pick_and_place_simulator.py --episodes 20 --controller learned
Compare expert and learned fairly using the same --seed and --episodes.
"""

import argparse
import heapq
import math
import random
from pathlib import Path

import torch
from torch import nn

WIDTH, HEIGHT = 600, 400
GRID = 10
ROBOT_RADIUS = 12
MOVE_STEP = 5.0
TURN_STEP = math.radians(12)
HEADING_TOLERANCE = math.radians(2)
WAYPOINT_TOLERANCE = 2.5
DROP_ZONE = (540, 340)
OBSTACLES = [(210, 205, 45), (350, 105, 40), (445, 285, 55)]
MODEL_PATH = Path(__file__).resolve().parent / "models" / "imitation_controller.pt"
MAX_FRAMES = 5000


def wrap_angle(angle):
    """Normalize an angular difference to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def is_safe(x, y, extra=0):
    clearance = ROBOT_RADIUS + extra
    if not (clearance <= x <= WIDTH - clearance and
            clearance <= y <= HEIGHT - clearance):
        return False
    return all(
        math.hypot(x - cx, y - cy) >= radius + clearance
        for cx, cy, radius in OBSTACLES
    )


def find_path(start, goal):
    """Find a collision-free sequence of grid waypoints with A*."""
    first = (round(start[0] / GRID), round(start[1] / GRID))
    last = (round(goal[0] / GRID), round(goal[1] / GRID))
    frontier = [(0, first)]
    costs = {first: 0}
    previous = {first: None}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == last:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (current[0] + dx, current[1] + dy)
            nx, ny = neighbor[0] * GRID, neighbor[1] * GRID
            if not is_safe(nx, ny, extra=GRID):
                continue
            new_cost = costs[current] + 1
            if neighbor not in costs or new_cost < costs[neighbor]:
                costs[neighbor] = new_cost
                previous[neighbor] = current
                remaining = abs(neighbor[0] - last[0]) + abs(neighbor[1] - last[1])
                heapq.heappush(frontier, (new_cost + remaining, neighbor))

    if last not in previous:
        raise ValueError(f"No safe path from {start} to {goal}")
    cells = []
    cursor = last
    while cursor is not None:
        cells.append(cursor)
        cursor = previous[cursor]
    return [(cx * GRID, cy * GRID) for cx, cy in reversed(cells)]


# Grid positions are reproducible and keep the robot clear of obstacles.
VALID_POSITIONS = [
    (x, y)
    for x in range(3 * GRID, WIDTH - 3 * GRID, GRID)
    for y in range(3 * GRID, HEIGHT - 3 * GRID, GRID)
    if is_safe(x, y, extra=GRID)
]


def random_scenario(rng):
    for _ in range(200):
        start = rng.choice(VALID_POSITIONS)
        obj = rng.choice(VALID_POSITIONS)
        if math.dist(start, obj) < 150 or math.dist(obj, DROP_ZONE) < 80:
            continue
        try:
            find_path(start, obj)
            find_path(obj, DROP_ZONE)
        except ValueError:
            continue
        return start, obj
    raise RuntimeError("Could not find a reachable random scenario")


def build_model(hidden_units=32):
    return nn.Sequential(
        nn.Linear(2, hidden_units), nn.ReLU(),
        nn.Linear(hidden_units, hidden_units), nn.ReLU(),
        nn.Linear(hidden_units, 3),
    )


def load_policy():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Saved neural network missing: {MODEL_PATH}\n"
            "First run train_imitation_model.py to produce the checkpoint."
        )
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = build_model(checkpoint.get("hidden_units", 32))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["actions"], checkpoint["input_scales"]


class Controller:
    def __init__(self):
        self.model, self.actions, self.scales = load_policy()
        self.learned_calls = 0
        self.action_mismatches = 0

    def predict(self, angle_error, waypoint_distance, mode):
        if mode == "expert":
            if angle_error > HEADING_TOLERANCE:
                return "TURN_LEFT"
            if angle_error < -HEADING_TOLERANCE:
                return "TURN_RIGHT"
            return "FORWARD"

        x = torch.tensor([[
            angle_error / self.scales[0],
            waypoint_distance / self.scales[1],
        ]], dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(x)
            class_id = logits.argmax(dim=1).item()
        prediction = self.actions[class_id]

        expert = (
            "TURN_LEFT"
            if angle_error > HEADING_TOLERANCE
            else "TURN_RIGHT"
            if angle_error < -HEADING_TOLERANCE
            else "FORWARD"
        )

        self.learned_calls += 1

        if prediction != expert:
            self.action_mismatches += 1

        return prediction


def create_state(start, obj):
    return {
        "x": float(start[0]), "y": float(start[1]),
        "heading": 0.0, "phase": "GO_TO_OBJECT", "carrying": False,
        "paused": False, "path": find_path(start, obj), "waypoint": 1,
        "frames": 0, "moves": 0, "turns": 0, "distance": 0.0,
        "blocked": 0, "action": "READY",
        "trail_x": [float(start[0])], "trail_y": [float(start[1])],
    }


def step_simulation(state, controller, mode):
    """One frame of policy-controlled movement and task-state updates."""
    state["frames"] += 1
    phase = state["phase"]

    if phase in ("GO_TO_OBJECT", "GO_TO_DROP"):
        if state["waypoint"] >= len(state["path"]):
            state["phase"] = "PICK_OBJECT" if phase == "GO_TO_OBJECT" else "DROP_OBJECT"
            return

        tx, ty = state["path"][state["waypoint"]]
        dx, dy = tx - state["x"], ty - state["y"]
        distance = math.hypot(dx, dy)
        if distance <= WAYPOINT_TOLERANCE:
            state["waypoint"] += 1
            return

        desired_heading = math.atan2(dy, dx)
        angle_error = wrap_angle(desired_heading - state["heading"])
        action = controller.predict(angle_error, distance, mode)
        state["action"] = action

        if action in ("TURN_LEFT", "TURN_RIGHT"):
            sign = 1 if action == "TURN_LEFT" else -1
            rotation = min(TURN_STEP, abs(angle_error))
            state["heading"] = wrap_angle(state["heading"] + sign * rotation)
            state["turns"] += 1
            return

        if action != "FORWARD":
            raise RuntimeError(f"Unexpected learned action: {action}")

        # IMPORTANT: Move along the CURRENT heading, not directly toward a
        # waypoint. Otherwise the learned steering decision wouldn't matter.
        step = min(MOVE_STEP, distance)
        nx = state["x"] + step * math.cos(state["heading"])
        ny = state["y"] + step * math.sin(state["heading"])
        if not is_safe(nx, ny):
            state["phase"] = "BLOCKED"
            state["blocked"] += 1
            return

        state["x"], state["y"] = nx, ny
        state["moves"] += 1
        state["distance"] += step
        state["trail_x"].append(nx)
        state["trail_y"].append(ny)
        if math.hypot(tx - nx, ty - ny) <= WAYPOINT_TOLERANCE:
            state["waypoint"] += 1

    elif phase == "PICK_OBJECT":
        state["carrying"] = True
        state["phase"] = "GO_TO_DROP"
        state["path"] = find_path((state["x"], state["y"]), DROP_ZONE)
        state["waypoint"] = 1
        state["action"] = "PICK"

    elif phase == "DROP_OBJECT":
        state["carrying"] = False
        state["phase"] = "DONE"
        state["action"] = "DROP"


def run_episode(start, obj, controller, mode):
    state = create_state(start, obj)
    while state["phase"] not in ("DONE", "BLOCKED") and state["frames"] < MAX_FRAMES:
        step_simulation(state, controller, mode)
    if state["frames"] >= MAX_FRAMES and state["phase"] not in ("DONE", "BLOCKED"):
        state["phase"] = "TIMEOUT"
    return state


def run_batch(episodes, seed, mode, controller):
    rng = random.Random(seed)
    successes, blocked, timed_out = 0, 0, 0
    for number in range(1, episodes + 1):
        start, obj = random_scenario(rng)
        outcome = run_episode(start, obj, controller, mode)
        successes += outcome["phase"] == "DONE"
        blocked += outcome["phase"] == "BLOCKED"
        timed_out += outcome["phase"] == "TIMEOUT"
        print(
            f"Episode {number:2d} | {outcome['phase']:7} | "
            f"frames={outcome['frames']:4d} | moves={outcome['moves']:4d} | "
            f"turns={outcome['turns']:4d} | distance={outcome['distance']:.0f} cm"
        )
    print(
        f"\nController: {mode.upper()} | Success: {successes}/{episodes} "
        f"({100 * successes / episodes:.1f}%) | Blocked: {blocked} | Timeouts: {timed_out}"
    )
    if mode == "learned":
        print("Neural-network inference calls:", controller.learned_calls)
        print("Expert-action disagreements:", controller.action_mismatches)


def run_gui(seed, initial_mode, controller):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle, Rectangle

    rng = random.Random(seed)
    start, obj = random_scenario(rng)
    current = {"start": start, "object": obj, "mode": initial_mode}
    state = create_state(start, obj)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT), xlabel="X (cm)", ylabel="Y (cm)")
    ax.set_aspect("equal")
    ax.set_title("Pick-and-Place: Expert vs Imitation Controller")
    ax.grid(alpha=0.15)
    for cx, cy, radius in OBSTACLES:
        ax.add_patch(Circle((cx, cy), radius, color="gray", alpha=0.7))
    ax.add_patch(Rectangle((DROP_ZONE[0] - 18, DROP_ZONE[1] - 18), 36, 36,
                           fill=False, edgecolor="green", linewidth=2))
    ax.text(*DROP_ZONE, "DROP", color="green", fontsize=9, ha="center")

    robot_marker = Circle(start, ROBOT_RADIUS, color="royalblue")
    object_marker = Circle(obj, 7, color="darkorange")
    ax.add_patch(robot_marker)
    ax.add_patch(object_marker)
    heading_line, = ax.plot([], [], color="navy", linewidth=2)
    trail_line, = ax.plot([], [], color="teal", linewidth=1.5)
    path_line, = ax.plot([], [], "k--", linewidth=1, alpha=0.4)
    status = ax.text(0.02, 1.02, "", transform=ax.transAxes)
    fig.subplots_adjust(top=0.87, bottom=0.12)
    fig.text(0.5, 0.04, "E: Expert  |  L: Learned  |  R: New random scenario  |  SPACE: Pause",
             ha="center", fontsize=10)

    def reset(new_scenario=False, new_mode=None):
        nonlocal state
        if new_scenario:
            current["start"], current["object"] = random_scenario(rng)
        if new_mode is not None:
            current["mode"] = new_mode
        state = create_state(current["start"], current["object"])
        print(f"Starting scenario: {current['start']} -> {current['object']} "
              f"| Controller: {current['mode'].upper()}")

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "e":
            reset(new_mode="expert")
        elif event.key == "l":
            reset(new_mode="learned")
        elif event.key == "r":
            reset(new_scenario=True)

    def update(_frame):
        if not state["paused"] and state["phase"] not in ("DONE", "BLOCKED", "TIMEOUT"):
            if state["frames"] < MAX_FRAMES:
                step_simulation(state, controller, current["mode"])
            else:
                state["phase"] = "TIMEOUT"
            if state["phase"] in ("DONE", "BLOCKED", "TIMEOUT"):
                print(f"{current['mode'].upper()} {state['phase']} | "
                      f"frames={state['frames']} | moves={state['moves']} | "
                      f"turns={state['turns']} | distance={state['distance']:.0f} cm")

        x, y = state["x"], state["y"]
        robot_marker.center = x, y
        heading_line.set_data([x, x + 19 * math.cos(state["heading"])],
                              [y, y + 19 * math.sin(state["heading"])])
        object_marker.center = ((x, y + 17) if state["carrying"] else
                                (DROP_ZONE if state["phase"] == "DONE" else current["object"]))
        trail_line.set_data(state["trail_x"], state["trail_y"])
        xs, ys = zip(*state["path"])
        path_line.set_data(xs, ys)
        status.set_text(
            f"{current['mode'].upper()} | {state['phase']} | "
            f"Action: {state['action']} | Frame: {state['frames']} | "
            f"Moves: {state['moves']} | Turns: {state['turns']}"
        )

    fig.canvas.mpl_connect("key_press_event", on_key)
    reset()
    animation = FuncAnimation(fig, update, interval=60, cache_frame_data=False)
    plt.show()
    return animation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("learned", "expert"), default="learned")
    parser.add_argument("--episodes", type=int, default=0,
                        help="Run this many randomized episodes without GUI")
    parser.add_argument("--seed", type=int, default=42,
                        help="Use identical seed to compare policies fairly")
    args = parser.parse_args()
    if args.episodes < 0:
        parser.error("--episodes must be nonnegative")
    controller = Controller()
    if args.episodes:
        run_batch(args.episodes, args.seed, args.controller, controller)
    else:
        run_gui(args.seed, args.controller, controller)


if __name__ == "__main__":
    main()
