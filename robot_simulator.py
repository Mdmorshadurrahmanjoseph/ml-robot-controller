
import math
import random
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

from controller import robot_controller


# ============================================
# 1. SIMULATION SETTINGS
# ============================================

WORLD_WIDTH = 600
WORLD_HEIGHT = 400

ROBOT_RADIUS = 12
SENSOR_RANGE = 100

MOVE_STEP = 3
TURN_STEP = math.radians(12)

# Circular obstacles: (x, y, radius)
OBSTACLES = [
    (210, 205, 45),
    (350, 105, 40),
    (445, 285, 55)
]

# Robot state: position and orientation
robot = {
    "x": 60.0,
    "y": 220.0,
    "heading": random.uniform(math.pi, math.pi),
    "steps": 0,
    "paused": False,
    "action": "READY"
}

trail_x = [robot["x"]]
trail_y = [robot["y"]]


# ============================================
# 2. SIMULATED DISTANCE SENSOR
# ============================================

def measure_distance(x, y, angle):

    dx = math.cos(angle)
    dy = math.sin(angle)

    distances = []

    # Distance to world boundaries
    if dx > 1e-9:
        distances.append(
            (WORLD_WIDTH - ROBOT_RADIUS - x) / dx
        )
    elif dx < -1e-9:
        distances.append(
            (ROBOT_RADIUS - x) / dx
        )

    if dy > 1e-9:
        distances.append(
            (WORLD_HEIGHT - ROBOT_RADIUS - y) / dy
        )
    elif dy < -1e-9:
        distances.append(
            (ROBOT_RADIUS - y) / dy
        )

    distance = min(distances)

    # Distance to circular obstacles
    for cx, cy, radius in OBSTACLES:

        ox = x - cx
        oy = y - cy

        effective_radius = radius + ROBOT_RADIUS

        b = ox * dx + oy * dy

        c = (
            ox * ox + oy * oy
            - effective_radius ** 2
        )

        # Robot already within expanded obstacle
        if c <= 0:
            distance = 0
            continue

        discriminant = b * b - c

        if discriminant >= 0:
            t = -b - math.sqrt(discriminant)

            if t >= 0:
                distance = min(distance, t)

    return max(0, min(distance, SENSOR_RANGE))


def read_sensors():

    x = robot["x"]
    y = robot["y"]
    heading = robot["heading"]

    front = measure_distance(x, y, heading)

    left = measure_distance(
        x, y, heading + math.pi / 2
    )

    right = measure_distance(
        x, y, heading - math.pi / 2
    )

    return front, left, right


# ============================================
# 3. COLLISION CHECKING
# ============================================

def position_is_safe(x, y):

    # Check world boundaries
    if not (
        ROBOT_RADIUS <= x <= WORLD_WIDTH - ROBOT_RADIUS
        and
        ROBOT_RADIUS <= y <= WORLD_HEIGHT - ROBOT_RADIUS
    ):
        return False

    # Check obstacles
    for cx, cy, radius in OBSTACLES:

        distance = math.hypot(
            x - cx, y - cy
        )

        if distance < radius + ROBOT_RADIUS:
            return False

    return True


# ============================================
# 4. ROBOT MOVEMENT
# ============================================

def move_robot():

    front, left, right = read_sensors()

    # Existing controller from controller.py
    action = robot_controller(front, left, right)

    robot["action"] = action
    robot["steps"] += 1

    if action == "FORWARD":

        new_x = (
            robot["x"]
            + MOVE_STEP * math.cos(robot["heading"])
        )

        new_y = (
            robot["y"]
            + MOVE_STEP * math.sin(robot["heading"])
        )

        if position_is_safe(new_x, new_y):

            robot["x"] = new_x
            robot["y"] = new_y

            trail_x.append(new_x)
            trail_y.append(new_y)

        else:
            robot["action"] = "BLOCKED"
            robot["paused"] = True

    elif action == "LEFT":

        robot["heading"] += TURN_STEP

    elif action == "RIGHT":

        robot["heading"] -= TURN_STEP

    elif action == "STOP":

        robot["paused"] = True


# ============================================
# 5. CREATE VISUAL ENVIRONMENT
# ============================================

fig, ax = plt.subplots(figsize=(11, 7))

ax.set_xlim(0, WORLD_WIDTH)
ax.set_ylim(0, WORLD_HEIGHT)
ax.set_aspect("equal")

ax.set_title(
    "2D Robot Obstacle Avoidance Simulation"
)

ax.set_xlabel("X position (cm)")
ax.set_ylabel("Y position (cm)")
ax.grid(True, alpha=0.2)

# Draw obstacles
for cx, cy, radius in OBSTACLES:
    obstacle = Circle(
        (cx, cy),
        radius,
        color="gray",
        alpha=0.6
    )
    ax.add_patch(obstacle)

# Draw robot
robot_circle = Circle(
    (robot["x"], robot["y"]),
    ROBOT_RADIUS,
    color="royalblue"
)
ax.add_patch(robot_circle)

# Robot heading
heading_line, = ax.plot(
    [], [], color="navy", linewidth=3
)

# Sensor rays: front, left, right
sensor_lines = [
    ax.plot([], [], "r--", alpha=0.7)[0],
    ax.plot([], [], "g--", alpha=0.7)[0],
    ax.plot([], [], "b--", alpha=0.7)[0]
]

# Robot trajectory
trail_line, = ax.plot(
    [], [], color="teal", linewidth=1.5
)

status_text = ax.text(
    0.02, 1.02, "",
    transform=ax.transAxes,
    fontsize=10
)

fig.subplots_adjust(top=0.88, bottom=0.13)

fig.text(
    0.5, 0.04,
    "SPACE: Pause / Resume     R: Reset",
    ha="center",
    fontsize=10
)


# ============================================
# 6. ANIMATION LOOP
# ============================================

def update(frame):

    if not robot["paused"]:
        move_robot()

    x = robot["x"]
    y = robot["y"]
    heading = robot["heading"]

    # Update robot position
    robot_circle.center = (x, y)

    # Update heading indicator
    heading_line.set_data(
        [x, x + 20 * math.cos(heading)],
        [y, y + 20 * math.sin(heading)]
    )

    # Update sensor rays
    distances = read_sensors()

    offsets = [
        0,
        math.pi / 2,
        -math.pi / 2
    ]

    for line, distance, offset in zip(
        sensor_lines, distances, offsets
    ):

        sensor_angle = heading + offset

        end_x = x + distance * math.cos(sensor_angle)
        end_y = y + distance * math.sin(sensor_angle)

        line.set_data(
            [x, end_x],
            [y, end_y]
        )

    # Draw traveled path
    trail_line.set_data(trail_x, trail_y)

    status_text.set_text(
        f"Steps: {robot['steps']} | "
        f"Action: {robot['action']} | "
        f"Sensors F/L/R: "
        f"{distances[0]:.1f} / "
        f"{distances[1]:.1f} / "
        f"{distances[2]:.1f} cm"
    )


# ============================================
# 7. KEYBOARD CONTROLS
# ============================================

def on_key(event):

    if event.key == " ":
        robot["paused"] = not robot["paused"]

    elif event.key == "r":

        robot.update({
            "x": 60.0,
            "y": 220.0,
            "heading": random.uniform(-math.pi, math.pi),
            "steps": 0,
            "paused": False,
            "action": "READY"
        })

        trail_x.clear()
        trail_y.clear()

        trail_x.append(robot["x"])
        trail_y.append(robot["y"])


fig.canvas.mpl_connect("key_press_event", on_key)


# ============================================
# 8. START SIMULATION
# ============================================

animation = FuncAnimation(
    fig,
    update,
    interval=80,
    blit=False,
    cache_frame_data=False
)

plt.show()
