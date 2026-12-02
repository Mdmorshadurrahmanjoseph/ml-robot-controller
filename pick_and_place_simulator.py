"""Beginner-friendly 2D mobile robot pick-and-place simulator.

Uses a known map and A* grid planning to navigate to an object, attach it,
carry it to a drop zone, and release it. This is a virtual gripper, not
physical robotic-arm manipulation or a learned control policy.

Run: python pick_and_place_simulator.py
Keys: Space to pause/resume, R to reset.
"""
import csv
from pathlib import Path

import heapq
import math
import random

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Rectangle


# 1. World and robot settings (all distances in centimeters)
WIDTH, HEIGHT = 600, 400
GRID = 10
ROBOT_RADIUS = 12
MOVE_STEP = 5
TURN_STEP = math.radians(12)
HEADING_TOLERANCE = math.radians(2)
START = (60, 220)
OBJECT = (320, 260)
DROP_ZONE = (540, 340)
OBSTACLES = [(210, 205, 45), (350, 105, 40), (445, 285, 55)]


def is_safe(x, y, extra=0):
    """Return whether the entire circular robot fits at (x, y)."""
    clearance = ROBOT_RADIUS + extra
    inside_world = (
        clearance <= x <= WIDTH - clearance
        and clearance <= y <= HEIGHT - clearance
    )
    if not inside_world:
        return False
    return all(
        math.hypot(x - cx, y - cy) >= radius + clearance
        for cx, cy, radius in OBSTACLES
    )


def find_path(start, goal):
    """A* on a four-neighbor grid, with obstacles expanded for clearance."""
    first = (round(start[0] / GRID), round(start[1] / GRID))
    last = (round(goal[0] / GRID), round(goal[1] / GRID))

    frontier = [(0, first)]
    costs = {first: 0}
    previous = {first: None}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == last:
            break

        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            nx, ny = neighbor[0] * GRID, neighbor[1] * GRID
            if not is_safe(nx, ny, extra=GRID):
                continue

            new_cost = costs[current] + 1
            if neighbor not in costs or new_cost < costs[neighbor]:
                costs[neighbor] = new_cost
                previous[neighbor] = current
                remaining = abs(neighbor[0] - last[0]) + \
                    abs(neighbor[1] - last[1])
                heapq.heappush(frontier, (new_cost + remaining, neighbor))

    if last not in previous:
        raise RuntimeError(
            "No safe path found. Try moving an obstacle or target.")

    cells = []
    current = last
    while current is not None:
        cells.append(current)
        current = previous[current]

    return [(cx * GRID, cy * GRID) for cx, cy in reversed(cells)]


def choose_random_positions():

    # Find all safe grid positions
    valid_positions = [
        (x, y)
        for x in range(30, WIDTH - 30, GRID)
        for y in range(30, HEIGHT - 30, GRID)
        if is_safe(x, y, extra=GRID)
    ]

    # Choose a random robot starting position
    start = random.choice(valid_positions)

    # Keep the object at least 150 cm away
    possible_objects = [
        pos for pos in valid_positions
        if math.dist(start, pos) >= 150
    ]

    # Choose a random object position
    obj = random.choice(possible_objects)

    return start, obj


START, OBJECT = choose_random_positions()

print("Robot starting position:", START)
print("Object position:", OBJECT)


def create_robot():
    return {
        "x": float(START[0]),
        "y": float(START[1]),
        "heading": 0.0,
        "phase": "GO_TO_OBJECT",
        "carrying": False,
        "paused": False,
        "path": find_path(START, OBJECT),
        "waypoint": 1,
        "steps": 0,
        "distance": 0.0,
    }


robot = create_robot()
trail_x = [robot["x"]]
trail_y = [robot["y"]]
demonstrations = []


def step_simulation():
    """Advance the task state machine by one animation frame."""
    phase = robot["phase"]

    if phase in ("GO_TO_OBJECT", "GO_TO_DROP"):
        if robot["waypoint"] >= len(robot["path"]):
            robot["phase"] = "PICK_OBJECT" if phase == "GO_TO_OBJECT" else "DROP_OBJECT"
            return

        tx, ty = robot["path"][robot["waypoint"]]
        dx, dy = tx - robot["x"], ty - robot["y"]
        distance = math.hypot(dx, dy)
        if distance < 1e-8:
            robot["waypoint"] += 1
            return

        # Calculate the direction toward the next waypoint
        desired_heading = math.atan2(dy, dx)

        # Calculate the shortest signed angular difference
        angle_error = (
            desired_heading - robot["heading"] + math.pi
        ) % (2 * math.pi) - math.pi


        # Determine the action the expert is about to execute
        if angle_error > HEADING_TOLERANCE:
            expert_action = "TURN_LEFT"

        elif angle_error < -HEADING_TOLERANCE:
            expert_action = "TURN_RIGHT"

        else:
            expert_action = "FORWARD"

        # Store the observation and correct action
        demonstrations.append({
            "heading_error": angle_error,
            "waypoint_distance": distance,
            "action": expert_action
        })


        # Rotate before moving toward the waypoint
        if abs(angle_error) > HEADING_TOLERANCE:

            rotation = max(
                -TURN_STEP,
                min(TURN_STEP, angle_error)
            )

            robot["heading"] += rotation

            # Normalize heading to [-pi, pi]
            robot["heading"] = (
                robot["heading"] + math.pi
            ) % (2 * math.pi) - math.pi

            # Do not translate while turning
            return

        # Small final alignment adjustment
        robot["heading"] = desired_heading

        step = min(MOVE_STEP, distance)
        nx = robot["x"] + step * dx / distance
        ny = robot["y"] + step * dy / distance

        if not is_safe(nx, ny):
            robot["phase"] = "BLOCKED"
            return

        robot["x"], robot["y"] = nx, ny
        robot["steps"] += 1
        robot["distance"] += step
        trail_x.append(nx)
        trail_y.append(ny)

        if step >= distance - 1e-8:
            robot["waypoint"] += 1

    elif phase == "PICK_OBJECT":
        robot["carrying"] = True  # Virtual attachment; no physical gripper
        robot["phase"] = "GO_TO_DROP"
        robot["path"] = find_path((robot["x"], robot["y"]), DROP_ZONE)
        robot["waypoint"] = 1
        print("Object picked up. Transporting to the drop zone...")

    elif phase == "DROP_OBJECT":
        robot["carrying"] = False
        robot["phase"] = "DONE"
        print(
            f"TASK COMPLETED | Moves: {robot['steps']} | "
            f"Distance: {robot['distance']:.0f} cm"
        )
        save_demonstrations()

def save_demonstrations():

    if not demonstrations:
        return

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    filename = data_dir / "expert_demonstrations.csv"

    # Append successful demonstrations to the dataset
    file_exists = filename.exists()

    with open(filename, "a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "heading_error",
                "waypoint_distance",
                "action"
            ]
        )

        if not file_exists or filename.stat().st_size == 0:
            writer.writeheader()

        writer.writerows(demonstrations)

    print(
        f"Saved {len(demonstrations)} "
        f"demonstrations to {filename}"
    )

    demonstrations.clear()


# 2. Matplotlib view
fig, ax = plt.subplots(figsize=(11, 7))
ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT), xlabel="X (cm)", ylabel="Y (cm)")
ax.set_aspect("equal")
ax.set_title("2D Mobile Robot — Pick and Place")
ax.grid(alpha=0.15)

for cx, cy, radius in OBSTACLES:
    ax.add_patch(Circle((cx, cy), radius, color="gray", alpha=0.7))

ax.add_patch(Rectangle((DROP_ZONE[0] - 18, DROP_ZONE[1] - 18), 36, 36,
                       fill=False, edgecolor="green", linewidth=2))
ax.text(DROP_ZONE[0], DROP_ZONE[1] + 26, "DROP", ha="center", color="green")

robot_marker = Circle(START, ROBOT_RADIUS, color="royalblue")
object_marker = Circle(OBJECT, 7, color="orange")
ax.add_patch(robot_marker)
ax.add_patch(object_marker)

heading_line, = ax.plot([], [], color="navy", linewidth=2)
trail_line, = ax.plot([], [], color="teal", linewidth=1.5)
path_line, = ax.plot([], [], "k--", linewidth=1, alpha=0.4)
status = ax.text(0.02, 1.02, "", transform=ax.transAxes)
fig.subplots_adjust(top=0.88, bottom=0.13)
fig.text(0.5, 0.04, "SPACE: Pause / Resume     R: Reset", ha="center")


def update(_frame):
    if not robot["paused"] and robot["phase"] not in ("DONE", "BLOCKED"):
        step_simulation()

    x, y = robot["x"], robot["y"]
    robot_marker.center = (x, y)
    heading_line.set_data(
        [x, x + 19 * math.cos(robot["heading"])],
        [y, y + 19 * math.sin(robot["heading"])],
    )

    if robot["carrying"]:
        object_marker.center = (x, y + 17)
    elif robot["phase"] == "DONE":
        object_marker.center = DROP_ZONE
    else:
        object_marker.center = OBJECT

    trail_line.set_data(trail_x, trail_y)
    xs, ys = zip(*robot["path"])
    path_line.set_data(xs, ys)
    status.set_text(
        f"Task: {robot['phase']} | Carrying: {robot['carrying']} | "
        f"Moves: {robot['steps']} | Distance: {robot['distance']:.0f} cm"
    )


def on_key(event):

    global START, OBJECT

    demonstrations.clear()
    
    if event.key == " ":
        robot["paused"] = not robot["paused"]

    elif event.key == "r":

        # Create new random positions
        START, OBJECT = choose_random_positions()

        # Reset robot
        robot.clear()
        robot.update(create_robot())

        # Clear previous trajectory
        trail_x[:] = [robot["x"]]
        trail_y[:] = [robot["y"]]

        print("\nNew simulation started!")
        print("Robot position:", START)
        print("Object position:", OBJECT)


fig.canvas.mpl_connect("key_press_event", on_key)
animation = FuncAnimation(fig, update, interval=60, cache_frame_data=False)

if __name__ == "__main__":
    plt.show()
