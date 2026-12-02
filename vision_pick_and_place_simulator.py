"""Vision-guided 2D pick-and-place simulator.

The camera renders the orange object, OpenCV detects its center, and A* plans
TO THE DETECTED POSITION (never directly to ground-truth object coordinates).
The baseline expert or learned PyTorch policy handles waypoint following.

Run GUI:     python vision_pick_and_place_simulator.py
Headless:    python vision_pick_and_place_simulator.py --episodes 20 --controller learned --seed 42
With noise:  python vision_pick_and_place_simulator.py --episodes 20 --image-noise-std 12
Keys in GUI: E=expert, L=learned, R=new scenario, Space=pause
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np

import learned_pick_and_place_simulator as sim
from object_perception import render_camera, detect_object, annotate_detection

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PICKUP_TOLERANCE = 12.0
END_STATES = {"DONE", "BLOCKED", "TIMEOUT", "MISSED_PICKUP", "NOT_DETECTED"}


class TrackedController:
    """Keep track of actual neural-network calls and expert disagreements."""

    def __init__(self, mode: str):
        self.mode = mode
        self.network = sim.Controller() if mode == "learned" else None
        self.calls = 0
        self.disagreements = 0

    def predict(self, angle_error: float, waypoint_distance: float, mode: str) -> str:
        expert = (
            "TURN_LEFT" if angle_error > sim.HEADING_TOLERANCE else
            "TURN_RIGHT" if angle_error < -sim.HEADING_TOLERANCE else
            "FORWARD"
        )
        if self.mode == "expert":
            return expert
        self.calls += 1
        prediction = self.network.predict(angle_error, waypoint_distance, "learned")
        if prediction != expert:
            self.disagreements += 1
        return prediction


def start_episode(start, actual_object, mode, image_noise_std, image_rng, *, save_images=False):
    """Render -> detect -> estimate coordinates -> plan. Never plan to actual_object."""
    image = render_camera(
        robot_pos=start, object_pos=actual_object,
        obstacles=sim.OBSTACLES, drop_zone=sim.DROP_ZONE,
        width=sim.WIDTH, height=sim.HEIGHT,
        noise_std=image_noise_std, rng=image_rng,
    )
    detection = detect_object(image)
    annotated = annotate_detection(image, detection)
    if save_images:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(RESULTS_DIR / "camera_view.png"), image)
        cv2.imwrite(str(RESULTS_DIR / "camera_detection.png"), annotated)

    if detection is None:
        return None, image, annotated, None, None

    estimate = (detection["world_x"], detection["world_y"])
    if not sim.is_safe(*estimate):
        return None, image, annotated, detection, None

    try:
        state = sim.create_state(start, estimate)  # estimated coordinates ONLY
    except ValueError:
        return None, image, annotated, detection, None
    error_cm = math.dist(actual_object, estimate)  # evaluation ONLY
    return state, image, annotated, detection, error_cm


def vision_step(state, controller, mode, actual_object):
    if state["phase"] == "PICK_OBJECT":
        if math.dist((state["x"], state["y"]), actual_object) > PICKUP_TOLERANCE:
            state["phase"] = "MISSED_PICKUP"
            return
    sim.step_simulation(state, controller, mode)


def run_batch(episodes, seed, mode, image_noise_std):
    scenario_rng = random.Random(seed)
    image_rng = np.random.default_rng(seed + 50000)
    controller = TrackedController(mode)
    outcomes = {}
    errors = []

    for i in range(1, episodes + 1):
        start, actual_object = sim.random_scenario(scenario_rng)
        state, _, _, detection, error = start_episode(
            start, actual_object, mode, image_noise_std, image_rng,
            save_images=(i == 1),
        )
        if state is None:
            outcome = "NOT_DETECTED"
            frames = moves = turns = 0
        else:
            if error is not None:
                errors.append(error)
            while state["phase"] not in END_STATES and state["frames"] < sim.MAX_FRAMES:
                vision_step(state, controller, mode, actual_object)
            if state["frames"] >= sim.MAX_FRAMES and state["phase"] not in END_STATES:
                state["phase"] = "TIMEOUT"
            outcome = state["phase"]
            frames, moves, turns = (state[k] for k in ("frames", "moves", "turns"))
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        err_text = f"{error:.2f} cm" if error is not None else "N/A"
        print(f"Episode {i:3d} | {outcome:13s} | frames={frames:4d} | "
              f"moves={moves:4d} | turns={turns:4d} | detection error={err_text}")

    successes = outcomes.get("DONE", 0)
    print(f"\nController: {mode.upper()} | Vision-guided success: "
          f"{successes}/{episodes} ({successes / episodes * 100:.1f}%)")
    print("Episode results:", outcomes)
    print(f"Mean object-localization error: {np.mean(errors):.2f} cm" if errors
          else "No successful object detections")
    if mode == "learned":
        print(f"Neural-network inference calls: {controller.calls}")
        print(f"Expert-action disagreements: {controller.disagreements}")
    print("Saved camera previews in results/camera_view.png and results/camera_detection.png")


def run_gui(seed, mode, image_noise_std):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle, Rectangle

    scenario_rng = random.Random(seed)
    image_rng = np.random.default_rng(seed + 50000)
    current = {"mode": mode, "paused": False}
    holder = {"state": None, "controller": None, "start": None, "object": None}

    fig, (camera_ax, world_ax) = plt.subplots(1, 2, figsize=(14, 6.4))
    camera_ax.set_title("Synthetic camera + OpenCV detection")
    camera_ax.axis("off")
    camera_artist = camera_ax.imshow(np.zeros((sim.HEIGHT, sim.WIDTH, 3), dtype=np.uint8))

    world_ax.set(xlim=(0, sim.WIDTH), ylim=(0, sim.HEIGHT),
                 xlabel="X (cm)", ylabel="Y (cm)")
    world_ax.set_aspect("equal")
    world_ax.grid(alpha=0.15)
    world_ax.set_title("Robot uses detected object location")
    for cx, cy, rad in sim.OBSTACLES:
        world_ax.add_patch(Circle((cx, cy), rad, color="gray", alpha=0.7))
    world_ax.add_patch(Rectangle((sim.DROP_ZONE[0] - 18, sim.DROP_ZONE[1] - 18),
                                 36, 36, fill=False, edgecolor="green", linewidth=2))
    robot_marker = Circle((0, 0), sim.ROBOT_RADIUS, color="royalblue")
    object_marker = Circle((0, 0), 7, color="darkorange")
    world_ax.add_patch(robot_marker)
    world_ax.add_patch(object_marker)
    (estimated_marker,) = world_ax.plot([], [], "yx", markersize=11, markeredgewidth=2)
    (heading_line,) = world_ax.plot([], [], "navy", linewidth=2)
    (trail_line,) = world_ax.plot([], [], color="teal", linewidth=1.5)
    (path_line,) = world_ax.plot([], [], "k--", linewidth=1, alpha=0.5)
    status = fig.text(0.5, 0.07, "", ha="center", fontsize=9)
    fig.text(0.5, 0.025,
             "E: Expert  |  L: Learned  |  R: New random scenario  |  Space: Pause",
             ha="center", fontsize=10)
    fig.subplots_adjust(bottom=0.19, wspace=0.12)

    def reset(new_scenario=False, new_mode=None):
        if new_mode is not None:
            current["mode"] = new_mode
        if new_scenario or holder["start"] is None:
            holder["start"], holder["object"] = sim.random_scenario(scenario_rng)
        holder["controller"] = TrackedController(current["mode"])
        state, image, annotated, detected, error = start_episode(
            holder["start"], holder["object"], current["mode"],
            image_noise_std, image_rng, save_images=True,
        )
        holder["state"] = state
        holder["detection"] = detected
        holder["error"] = error
        holder["failure"] = state is None
        camera_artist.set_data(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        object_marker.center = holder["object"]
        if detected:
            estimated_marker.set_data([detected["world_x"]], [detected["world_y"]])
        else:
            estimated_marker.set_data([], [])
        current["paused"] = False
        print(f"Scenario start={holder['start']}, actual object={holder['object']}, "
              f"OpenCV estimate={None if not detected else (round(detected['world_x'], 1), round(detected['world_y'], 1))}, "
              f"controller={current['mode'].upper()}")

    def on_key(event):
        if event.key == " ":
            current["paused"] = not current["paused"]
        elif event.key == "e":
            reset(new_mode="expert")
        elif event.key == "l":
            reset(new_mode="learned")
        elif event.key == "r":
            reset(new_scenario=True)

    def update(_frame):
        state = holder["state"]
        if holder["failure"]:
            status.set_text("OBJECT NOT DETECTED — press R to try another scenario")
            return
        if not current["paused"] and state["phase"] not in END_STATES:
            if state["frames"] >= sim.MAX_FRAMES:
                state["phase"] = "TIMEOUT"
            else:
                vision_step(state, holder["controller"], current["mode"], holder["object"])
            if state["phase"] in END_STATES:
                print(f"Task result: {state['phase']} | frames={state['frames']} "
                      f"| perception error={holder['error']:.2f} cm")
        x, y = state["x"], state["y"]
        robot_marker.center = (x, y)
        heading_line.set_data([x, x + 20 * math.cos(state["heading"])],
                              [y, y + 20 * math.sin(state["heading"])])
        object_marker.center = ((x, y + 17) if state["carrying"] else
                                (sim.DROP_ZONE if state["phase"] == "DONE" else holder["object"]))
        trail_line.set_data(state["trail_x"], state["trail_y"])
        px, py = zip(*state["path"])
        path_line.set_data(px, py)
        c = holder["controller"]
        status.set_text(
            f"{current['mode'].upper()} | {state['phase']} | action={state['action']} | "
            f"frame={state['frames']} | error={holder['error']:.2f} cm | "
            f"NN calls={c.calls} | disagreements={c.disagreements}"
        )

    fig.canvas.mpl_connect("key_press_event", on_key)
    reset()
    anim = FuncAnimation(fig, update, interval=40, cache_frame_data=False)
    plt.show()
    return anim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("expert", "learned"), default="learned")
    parser.add_argument("--episodes", type=int, default=0, help="Headless episodes (0 = animated GUI)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-noise-std", type=float, default=0,
                        help="Gaussian camera image noise in pixel intensity units")
    args = parser.parse_args()
    if args.episodes < 0 or args.image_noise_std < 0:
        parser.error("--episodes and --image-noise-std must be nonnegative")
    if args.episodes:
        run_batch(args.episodes, args.seed, args.controller, args.image_noise_std)
    else:
        run_gui(args.seed, args.controller, args.image_noise_std)


if __name__ == "__main__":
    main()
