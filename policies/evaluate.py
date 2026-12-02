"""Closed-loop evaluation of any served policy (policies/: pi0.5, GR00T, OpenVLA-OFT, MolmoAct) in an FR3 ManiSkill
task over the shared websocket protocol (RemotePolicy); run in this repository's environment."""

import argparse
import contextlib
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
import websockets.sync.client
from websockets.exceptions import ConnectionClosed
from mani_skill.utils.geometry.rotation_conversions import matrix_to_rotation_6d, quaternion_to_matrix

from policies.cartesian import absolute_targets
from policies.common import packb, unpackb
from policies.rollout import CONTROL_HZ, rollout, task_overrides
from env.fr3_table_env import PROJECT_ROOT
from tasks import ENV_CLASSES, TASKS


def connect(host, port):
    """Wait up to 10 minutes for the policy server, which can take a while to load a checkpoint."""
    for _ in range(120):
        try:
            return websockets.sync.client.connect(f"ws://{host}:{port}", compression=None, max_size=None,
                                                  ping_interval=None)
        except OSError:
            time.sleep(5)
    raise ConnectionError(f"no policy server at ws://{host}:{port}")


# Optional per-decision arrays a server may return, recorded under decisions/<key> for the uncertainty baselines:
# `samples` (K, H, 7) extra anchored chunks sampled from the same observation; `token_uncertainty` (tokens, 2) the
# probability of each generated action token and the entropy of its distribution.
EXTRAS = ("samples", "token_uncertainty")


class RemotePolicy:
    """A served policy queried over the websocket protocol (openpi's, policies/common.serve); executes the first
    `action_steps` actions of each chunk."""

    n_obs_steps = 1
    state_space = "tcp_pose"
    action_space = "ee_target"

    def __init__(self, connection, action_steps, host=None, port=None):
        self.connection = connection
        self.action_steps = action_steps
        self.n_action_steps = action_steps
        self.metadata = unpackb(connection.recv())
        # Servers that condition on past frames (Diffusion Policy: 2) get the frames and states of the last steps.
        self.n_obs_steps = int(self.metadata.get("n_obs_steps", 1))
        self.host = host
        self.port = port
        self.episode_noise = False
        self.noise_seeds = None

    def reset_noise(self, seeds):
        """With `episode_noise`, sampling noise follows (episode seed, decision index) instead of the server's RNG."""
        self.noise_seeds = list(seeds) if self.episode_noise else None
        self.decision = 0

    def request(self, message, timeout):
        """One round trip, reconnecting (same checkpoint) up to twice on a dropped connection."""
        for attempt in range(3):
            try:
                self.connection.send(packb(message))
                response = self.connection.recv(timeout=timeout)
                break
            except (ConnectionClosed, OSError, TimeoutError):
                if self.host is None or attempt == 2:
                    raise
                self.connection = connect(self.host, self.port)
                metadata = unpackb(self.connection.recv())
                if metadata.get("checkpoint") != self.metadata.get("checkpoint"):
                    raise RuntimeError("reconnected policy serves a different checkpoint")
        if isinstance(response, str):
            raise RuntimeError(f"policy server error:\n{response}")
        return unpackb(response)

    def predict_action(self, images, state, prompts):
        """One request per env, or one for all envs when the server batches; with n_obs_steps > 1, each image is
        (steps, H, W, 3) and the state (steps, 8), oldest first."""
        last = (lambda x: x[:, -1]) if self.n_obs_steps == 1 else (lambda x: x[:, -self.n_obs_steps:])
        base = last(images["base_camera"]).cpu().numpy()
        wrist = last(images["wrist_camera"]).cpu().numpy()
        external = last(images["opposite_camera"]).cpu().numpy() if "opposite_camera" in images else None
        trained_external = self.metadata.get("external_camera")  # pi0.5 servers that know their dataset
        if trained_external is not None and trained_external != (external is not None):
            raise ValueError(f"the served checkpoint was trained {'with' if trained_external else 'without'} the "
                             f"external camera: {'add' if trained_external else 'drop'} --external-camera")
        sent_state = last(state).cpu().numpy()
        state = state[:, -1].cpu().numpy()
        chunks = []
        self.hidden = []
        self.action_hidden = []
        self.extras = []  # per env: optional uncertainty inputs a server returns (sampled chunks, token probabilities)
        observations = []
        for i in range(len(state)):
            obs = {"observation/image": base[i], "observation/front_image": base[i],
                   "observation/wrist_image": wrist[i], "observation/state": sent_state[i], "prompt": prompts[i]}
            if external is not None:
                obs["observation/external_image"] = external[i]
            if self.noise_seeds is not None:
                obs["noise_key"] = [self.noise_seeds[i], self.decision]
            observations.append(obs)
        # Servers that batch (metadata "batch", e.g. MolmoAct) answer every env in one request.
        responses = (self.request({"batch": observations}, timeout=600)["batch"] if self.metadata.get("batch")
                     else [self.request(obs, timeout=60) for obs in observations])
        for i, response in enumerate(responses):
            self.hidden.append(response.get("hidden"))
            self.action_hidden.append(response.get("action_hidden"))
            self.extras.append({key: response[key] for key in EXTRAS if key in response})
            relative = np.array(response["actions"][: self.action_steps], dtype=np.float32)
            targets = absolute_targets(state[i], relative)
            quat_wxyz = torch.from_numpy(targets[:, [6, 3, 4, 5]].copy())
            rotation_6d = matrix_to_rotation_6d(quaternion_to_matrix(quat_wxyz)).numpy()
            chunks.append(np.concatenate((targets[:, :3], rotation_6d, targets[:, 7:8] / 2), axis=-1))
        if self.noise_seeds is not None:
            self.decision += 1
        return torch.from_numpy(np.stack(chunks))

    def predict_action_with_features(self, images, state, prompts):
        """Actions plus the server's pooled PaliGemma activations (B, L+1, d) for P², or None without serve --hidden."""
        actions = self.predict_action(images, state, prompts)
        if any(hidden is None for hidden in self.hidden):
            return actions, None
        return actions, torch.from_numpy(np.stack(self.hidden))


def randomize(kind):
    """Evaluation outside the demos' conditions (recorded without domain randomization): `visual` turns on the camera
    pose jitter, lighting, camera response and surface colours; `dynamics` the measured real-robot controller lags,
    deadbands, gripper delay and camera latencies; `all` both (config/config.yaml domain_randomization)."""
    from env.fr3_table_env import CONFIG, DOMAIN_RANDOMIZATION_OFF, set_domain_randomization
    set_domain_randomization(True)
    for path, value in DOMAIN_RANDOMIZATION_OFF.items():
        if (kind == "visual" and path[0] in ("robot", "latency")) or (kind == "dynamics" and path[0] == "render"):
            node = CONFIG
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
    if kind == "dynamics":
        CONFIG["task_defaults"]["render_randomization"] = {name: False for name in CONFIG["task_defaults"]["render_randomization"]}


def push_objects(speed, window, actors=None):
    """Disturbance during the rollouts: once per episode, at a control step drawn from `window`, one of the task's
    objects (a dynamic actor, or one of the actors named in `actors`; drawn too) gets a horizontal velocity of `speed`
    m/s in a random direction, all from the episode's reset seed. The policy is unchanged; its recovery decides the
    outcome."""
    import policies.rollout as rollout_module
    original = rollout_module.make_env

    def make(*args, **kwargs):
        env = original(*args, **kwargs)
        base, reset, step = env.unwrapped, env.reset, env.step
        state = {}

        def pushed_reset(*a, **k):
            out = reset(*a, **k)
            pushable = [x for x in base.scene.actors.values() if x.px_body_type == "dynamic" and (not actors or x.name in actors)]
            draws = [np.random.default_rng([int(s), 0x9054]) for s in base._episode_seed]
            state.update(t=0, actors=pushable, when=np.array([r.integers(*window) for r in draws]),
                         pick=np.array([r.integers(len(pushable)) for r in draws]),
                         angle=np.array([r.uniform(0, 2 * np.pi) for r in draws]))
            return out

        def pushed_step(action, *a, **k):
            state["t"] += 1
            rows = np.flatnonzero(state["when"] == state["t"])
            for k_actor, actor in enumerate(state["actors"]):
                sel = rows[state["pick"][rows] == k_actor]
                if len(sel):
                    v = actor.linear_velocity.clone()
                    idx = torch.as_tensor(sel, device=v.device)
                    v[idx, 0] = speed * torch.as_tensor(np.cos(state["angle"][sel]), dtype=v.dtype, device=v.device)
                    v[idx, 1] = speed * torch.as_tensor(np.sin(state["angle"][sel]), dtype=v.dtype, device=v.device)
                    actor.set_linear_velocity(v)
            if len(rows) and base.gpu_sim_enabled:
                base.scene._gpu_apply_all()  # env.step only applies articulation targets to the GPU simulation
            return step(action, *a, **k)

        env.reset, env.step = pushed_reset, pushed_step
        return env

    rollout_module.make_env = make


def camera_shift(window, metres, degrees, cameras):
    """Disturbance during the rollouts (FAIL-Detect's camera bump): once per episode, at a control step drawn from
    `window`, the named fixed cameras are moved by `metres` in a random direction and turned by `degrees` about a
    random axis through the camera (one draw per episode, from its reset seed, shared by the cameras), and stay there.
    The demos were recorded with fixed cameras, so the policy sees an unseen viewpoint from then on; the episode starts
    in distribution. The cameras ride invisible kinematic rigs (FR3TableEnv.camera_rigs; GPU rendering reads a
    mounted camera's pose from its body). The step is written to info as `camera_shift_step` (-1 before the shift)."""
    import sapien

    import policies.rollout as rollout_module
    from env.fr3_table_env import FR3TableEnv
    from mani_skill.utils.structs.pose import Pose
    FR3TableEnv.camera_rigs = tuple(cameras)
    original = rollout_module.make_env

    def make(*args, **kwargs):
        env = original(*args, **kwargs)
        base, reset, step = env.unwrapped, env.reset, env.step
        state = {}

        def place(poses):  # {camera name: raw (num_envs, 7) rig poses}, one GPU apply for all of them
            for name, raw in poses.items():
                base._camera_rigs[name].set_pose(Pose.create_from_pq(p=raw[:, :3], q=raw[:, 3:]))
            if base.gpu_sim_enabled:  # write the rig poses to the GPU and read the state back (one apply per fetch)
                base.scene._gpu_apply_all()
                base.scene._gpu_fetch_all()

        def shifted_reset(*a, **k):
            out = reset(*a, **k)
            draws = [np.random.default_rng([int(s), 0xCA5B]) for s in base._episode_seed]
            offsets = []
            for r in draws:
                direction, axis = r.normal(size=3), r.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle = np.deg2rad(degrees)
                offsets.append(sapien.Pose(p=metres * direction / np.linalg.norm(direction),
                                           q=[np.cos(angle / 2), *(axis * np.sin(angle / 2))]))
            identity = torch.zeros((base.num_envs, 7), device=base.device)
            identity[:, 3] = 1
            place({name: identity for name in cameras})
            state.update(t=0, when=np.array([r.integers(*window) for r in draws]), offsets=offsets,
                         step=torch.full((base.num_envs,), -1.0))
            return out

        def shifted_step(action, *a, **k):
            state["t"] += 1
            rows = np.flatnonzero(state["when"] == state["t"])
            poses = {}
            for name in cameras if len(rows) else ():
                camera = base._sensors[name].camera
                raw = poses[name] = base._camera_rigs[name].pose.raw_pose.clone()
                for j in rows:  # rig * local = local * offset: the camera moves about itself
                    local = camera._render_cameras[j if len(camera._render_cameras) > 1 else 0].get_local_pose()
                    pose = local * state["offsets"][j] * local.inv()
                    raw[j] = torch.as_tensor([*pose.p, *pose.q], dtype=raw.dtype, device=raw.device)
            if poses:
                place(poses)
            state["step"][rows] = float(state["t"])
            out = step(action, *a, **k)
            out[-1]["camera_shift_step"] = state["step"].to(out[-1]["success"].device)
            return out

        env.reset, env.step = shifted_reset, shifted_step
        return env

    rollout_module.make_env = make


def action_noise(metres, seconds):
    """Execution noise during the rollouts (an imprecise controller / calibration): a smooth random offset, an
    Ornstein-Uhlenbeck process with standard deviation `metres` per axis and correlation time `seconds`, is added to
    the commanded TCP position at every control step, drawn from the episode's reset seed. The policy is unchanged and
    sees the result; the recorded actions stay its commands."""
    import policies.rollout as rollout_module
    original = rollout_module.make_env
    decay = float(np.exp(-1.0 / (CONTROL_HZ * seconds)))

    def make(*args, **kwargs):
        env = original(*args, **kwargs)
        base, reset, step = env.unwrapped, env.reset, env.step
        state = {}

        if base.control_mode != "pd_ee_target_pose":
            raise ValueError(f"--action-noise needs TCP-target actions, not {base.control_mode}")

        def noisy_reset(*a, **k):
            out = reset(*a, **k)
            rngs = [np.random.default_rng([int(s), 0x0A15E]) for s in base._episode_seed]
            state.update(rngs=rngs, offset=np.stack([r.normal(0, metres, 3) for r in rngs]))
            return out

        def noisy_step(action, *a, **k):
            kick = np.stack([r.normal(0, metres, 3) for r in state["rngs"]])
            state["offset"] = decay * state["offset"] + np.sqrt(1 - decay ** 2) * kick
            action = action.clone()
            action[:, :3] += torch.as_tensor(state["offset"], dtype=action.dtype, device=action.device)
            return step(action, *a, **k)

        env.reset, env.step = noisy_reset, noisy_step
        return env

    rollout_module.make_env = make


def visible_events(table_z, displaced=0.05, tilt_degrees=45.0, below=0.05):
    """Label-only watch for clearly visible failures, written to info as onset steps (-1 = none): `knocked_step`, the
    first step an object the robot never grasped is `displaced` m from its start in xy or tilts more than
    `tilt_degrees` (a speed threshold fired on 1-2 cm nudges, 2026-11-25), `fell_step`, the first step an object that started on the table is `below` m under its top,
    and `wrong_object_step`, the first step a distractor object is grasped, lifted 3 cm or moved 5 cm. The rollouts are
    unchanged."""
    import policies.rollout as rollout_module
    original = rollout_module.make_env

    def make(*args, **kwargs):
        env = original(*args, **kwargs)
        base, reset, step = env.unwrapped, env.reset, env.step
        state = {}

        def watched_reset(*a, **k):
            out = reset(*a, **k)
            # Only actors batched over every env (carry builds its box and cube once per env: their own onset covers
            # them); pour's marbles roll and ride in the grasped cup (its spill onset covers them), no knock watch.
            actors = [x for x in base.scene.actors.values()
                      if x.px_body_type == "dynamic" and x.pose.p.shape[0] == base.num_envs]
            on_table = [x.pose.p[:, 2] > table_z - 0.02 for x in actors]
            state.update(t=0, actors=actors, on_table=on_table, up=[x.pose.to_transformation_matrix()[:, :3, 2] for x in actors],
                         z0=[x.pose.p[:, 2].clone() for x in actors], xy0=[x.pose.p[:, :2].clone() for x in actors],
                         wrong=torch.full((base.num_envs,), -1.0, device=base.device),
                         grasped=[torch.zeros_like(m) for m in on_table],
                         knocked=torch.full((base.num_envs,), -1.0, device=base.device),
                         fell=torch.full((base.num_envs,), -1.0, device=base.device))
            return out

        def watched_step(action, *a, **k):
            out = step(action, *a, **k)
            state["t"] += 1
            knocked = torch.zeros_like(state["knocked"], dtype=torch.bool)
            fell = torch.zeros_like(knocked)
            wrong = torch.zeros_like(knocked)
            for i, x in enumerate(state["actors"]):
                grasping = base.agent.is_grasping(x)
                state["grasped"][i] |= grasping
                if x.name.startswith("distractor_"):
                    moved = (x.pose.p[:, :2] - state["xy0"][i]).norm(dim=1) > 0.05
                    wrong |= state["on_table"][i] & (grasping | (x.pose.p[:, 2] - state["z0"][i] > 0.03) | moved)
                up = x.pose.to_transformation_matrix()[:, :3, 2]
                tilt = (up * state["up"][i]).sum(1) < np.cos(np.deg2rad(tilt_degrees))
                moved = (x.pose.p[:, :2] - state["xy0"][i]).norm(dim=1) > displaced
                if not x.name.startswith("marble_"):
                    knocked |= state["on_table"][i] & ~state["grasped"][i] & (tilt | moved)
                fell |= state["on_table"][i] & (x.pose.p[:, 2] < table_z - below)
            t = float(state["t"])
            state["knocked"] = torch.where(knocked & (state["knocked"] < 0), t, state["knocked"])
            state["fell"] = torch.where(fell & (state["fell"] < 0), t, state["fell"])
            state["wrong"] = torch.where(wrong & (state["wrong"] < 0), t, state["wrong"])
            info = out[-1]
            info["knocked_step"], info["fell_step"] = state["knocked"].clone(), state["fell"].clone()
            info["wrong_object_step"] = state["wrong"].clone()
            return out

        env.reset, env.step = watched_reset, watched_step
        return env

    rollout_module.make_env = make


INJECTED = {}  # episode seed -> control step at which inject_release opened the gripper


def inject_release(after, hold, lifted=0.0, near=None, held_object=None):
    """Injected failure during the rollouts (a gripper fault): once the policy has held a task object (the task's
    is_grasped flag, else any dynamic actor between the fingers) for a number of
    control steps drawn from `after` (from the episode's reset seed), the gripper is forced open for `hold` steps,
    whatever the policy commands; the policy is otherwise in control and reacts to the drop. With `lifted` (m), only
    steps where the held object is at least that far above its start height count (a drop during transport); with
    `near` = (attribute, metres), only steps where it is also within that horizontal distance of the task's
    `attribute` (an actor or link, e.g. the drawer tray: a drop on the way in). `held_object` names the task attribute
    to watch instead of every dynamic actor (needed for objects merged across scenes, e.g. carry's box). The recorded actions stay
    the policy's commands; the forced steps are listed in INJECTED (written to injections.json)."""
    import policies.rollout as rollout_module
    original = rollout_module.make_env

    def make(*args, **kwargs):
        env = original(*args, **kwargs)
        base, reset, step = env.unwrapped, env.reset, env.step
        state = {}

        def injected_reset(*a, **k):
            out = reset(*a, **k)
            seeds = [int(s) for s in base._episode_seed]
            actors = ([getattr(base, held_object)] if held_object else
                      [x for x in base.scene.actors.values() if x.px_body_type == "dynamic"])
            state.update(actors=actors, z0=[x.pose.p[:, 2].clone() for x in actors])
            state.update(seeds=seeds, held=np.zeros(len(seeds), int), left=np.zeros(len(seeds), int),
                         done=np.zeros(len(seeds), bool), t=0, grasped=None,
                         delay=np.array([np.random.default_rng([s, 0x2E1E]).integers(*after) for s in seeds]))
            return out

        def injected_step(action, *a, **k):
            state["t"] += 1
            if state["grasped"] is not None:
                state["held"] = np.where(state["grasped"], state["held"] + 1, 0)
                start = ~state["done"] & (state["held"] >= state["delay"])
                for j in np.flatnonzero(start):
                    INJECTED[state["seeds"][j]] = state["t"]
                state["left"][start], state["done"][start] = hold, True
            if state["left"].any():
                action = action.clone()
                rows = torch.as_tensor(np.flatnonzero(state["left"] > 0), device=action.device)
                action[rows, -1] = 0.04  # fully open (per finger)
                state["left"] = np.maximum(state["left"] - 1, 0)
            out = step(action, *a, **k)
            info = out[-1]
            if "is_grasped" in info and not (lifted or near or held_object):
                grasped = info["is_grasped"]
            else:  # is the hand holding one of the task's objects (lifted by at least `lifted`)?
                target = getattr(base, near[0]).pose.p[:, :2] if near else None
                grasped = torch.stack([base.agent.is_grasping(x) & (x.pose.p[:, 2] - z0 >= lifted)
                                       & ((x.pose.p[:, :2] - target).norm(dim=1) < float(near[1]) if near else True)
                                       for x, z0 in zip(state["actors"], state["z0"])]).any(0)
            state["grasped"] = grasped.cpu().numpy().astype(bool)
            return out

        env.reset, env.step = injected_reset, injected_step
        return env

    rollout_module.make_env = make


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-assistance", action="store_true", help="Evaluate OpenVLA-OFT without the scripted simulation helper")
    parser.add_argument("--task", required=True)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--action-steps", type=int, default=8, help="actions executed from each predicted chunk before replanning")
    parser.add_argument("--hz", type=int, default=10, help="rate of the export the policy was trained on")
    parser.add_argument("--external-camera", action="store_true",
                        help="also send the opposite external camera (for checkpoints trained on 3-camera datasets)")
    parser.add_argument("--seed-offset", type=int, default=100000)
    parser.add_argument("--episode-noise", action=argparse.BooleanOptionalAction, default=True,
                        help="sampling noise from (episode seed, decision) when the server supports it, so runs "
                        "repeat and checkpoints are compared on the same noise; --no-episode-noise uses the server's RNG")
    parser.add_argument("--seeds", type=int, nargs="+", help="explicit reset seeds, useful for reproducible initial-pose comparisons")
    parser.add_argument("--split", choices=("validation", "test"), help="evaluate the exact held-out demo seeds")
    parser.add_argument("--manifest", type=Path, help="split_manifest.json written by convert-pi05")
    parser.add_argument("--videos", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=16, help="episodes simulated in parallel on the GPU")
    parser.add_argument("--record-dir", type=Path, help="write aligned rollout arrays, labels, and selected videos to a new sidecar directory")
    parser.add_argument("--expected-checkpoint", type=Path, help="reject a different served checkpoint before any rollout")
    parser.add_argument("--require-hidden", action="store_true", help="reject servers without probe activations")
    parser.add_argument("--output-dir", type=Path, help="directory for metrics and episode videos")
    parser.add_argument("--wandb-run", help="W&B run id of the policy's training run: log eval/<task>/* metrics and "
                        "videos into it (team and project from WANDB_ENTITY / WANDB_PROJECT, default mpangarola/manip_fail)")
    parser.add_argument("--fixed-hiveboard", action="store_true", help="center the module, fix its yaw, and start the robot at rest/home")
    parser.add_argument("--randomize-hiveboard-modules", action="store_true", help="with --fixed-hiveboard, vary only module cell and yaw while keeping the board fixed")
    parser.add_argument("--fixed-module-yaw", action="store_true", help="with --randomize-hiveboard-modules, vary the cell but keep the default module yaw")
    parser.add_argument("--randomize-robot-start", action="store_true", help="with --fixed-hiveboard, sample only the robot's initial joint pose")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=JSON",
                        help="task config value for this evaluation, e.g. objects.cups.medium.static_friction=0.4 or "
                        "randomization.x=[-0.3,0.3] (the key must exist); repeatable")
    parser.add_argument("--randomize", choices=("visual", "dynamics", "all"), help="evaluate with domain randomization "
                        "(see randomize)")
    parser.add_argument("--push-speed", type=float, default=0.0, help="m/s given to one object once per episode (see push_objects)")
    parser.add_argument("--push-window", type=int, nargs=2, default=(100, 600), help="control steps the push is drawn from")
    parser.add_argument("--push-actors", nargs="+", help="push only these actors (by name, e.g. target_bowl)")
    parser.add_argument("--inject-release", type=int, nargs=2, metavar=("MIN", "MAX"), help="injected failure: open the "
                        "gripper after the policy has held the object for MIN-MAX control steps (see inject_release)")
    parser.add_argument("--release-steps", type=int, default=30, help="control steps the injected release lasts")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=JSON",
                        help="task constructor default for this evaluation, e.g. friction_range=[0.05,0.1] (carry)")
    parser.add_argument("--release-object", help="task attribute of the object whose grasp starts the release (default: "
                        "the task's is_grasped flag, else any dynamic actor)")
    parser.add_argument("--release-near", nargs=2, metavar=("ATTRIBUTE", "METRES"), help="count only held steps "
                        "with the object within METRES (horizontally) of the task's ATTRIBUTE, e.g. tray 0.2")
    parser.add_argument("--release-lifted", type=float, default=0.0, help="count only held steps with the object at "
                        "least this many metres above its start (a drop during transport)")
    parser.add_argument("--camera-shift", type=int, nargs=2, metavar=("MIN", "MAX"), help="move the fixed cameras "
                        "once per episode at a control step in [MIN, MAX) (see camera_shift)")
    parser.add_argument("--shift-metres", type=float, default=0.08, help="camera shift distance")
    parser.add_argument("--shift-degrees", type=float, default=5.0, help="camera shift rotation")
    parser.add_argument("--shift-cameras", nargs="+", default=["base_camera"])
    parser.add_argument("--action-noise", type=float, nargs=2, metavar=("METRES", "SECONDS"), help="smooth noise "
                        "added to the commanded TCP position (see action_noise)")
    parser.add_argument("--visible-events", action="store_true", help="record knocked / fallen-object onset steps "
                        "(see visible_events)")
    parser.add_argument("--post-failure-seconds", type=float, default=0.0, help="keep a failed episode running (and "
                        "recorded) this long after its failure, up to the time limit")
    args = parser.parse_args()
    if args.randomize_hiveboard_modules and not args.fixed_hiveboard:
        parser.error("--randomize-hiveboard-modules requires --fixed-hiveboard")
    if args.fixed_module_yaw and not args.randomize_hiveboard_modules:
        parser.error("--fixed-module-yaw requires --randomize-hiveboard-modules")
    if args.randomize_robot_start and not args.fixed_hiveboard:
        parser.error("--randomize-robot-start requires --fixed-hiveboard")
    if args.record_dir and args.record_dir.exists() and any(args.record_dir.iterdir()):
        parser.error(f"record directory must be empty: {args.record_dir}")

    episode_seeds = args.seeds
    if episode_seeds is not None and args.split:
        parser.error("--seeds and --split cannot be combined")
    if args.split:
        manifest = args.manifest or PROJECT_ROOT / "demos" / "lerobot" / "fr3" / args.task / "split_manifest.json"
        rows = json.loads(manifest.read_text())
        # A multi-task manifest (convert.py with several exports) tags each row with its task's env id.
        rows = [row for row in rows if row.get("source_task", TASKS[args.task]) == TASKS[args.task]]
        episode_seeds = [int(row["seed"]) for row in rows if row["split"] == args.split][:args.episodes]
        if not episode_seeds:
            parser.error(f"no {args.split} seeds in {manifest}")
    overrides = {}
    if args.fixed_hiveboard:
        objects = ENV_CLASSES[args.task].config["objects"]
        yaws = objects["module_yaw_choices_degrees"]
        overrides = {
            "objects.board_position_offset_xy": [[0.0, 0.0], [0.0, 0.0]],
            "objects.board_yaw_range_degrees": [0.0, 0.0],
            "randomization.robot_init_qpos_noise": 0.0,
            "randomization.real_start_qpos": (
                ENV_CLASSES[args.task].config["randomization"]["real_start_qpos"]
                if args.randomize_robot_start else False
            ),
        }
        if not args.randomize_hiveboard_modules:
            overrides["objects.module_cell_positions_xy"] = [[0.0, 0.0]]
            overrides["objects.module_yaw_choices_degrees"] = [0.0 if 0.0 in yaws else yaws[0]]
        elif args.fixed_module_yaw:
            overrides["objects.module_yaw_choices_degrees"] = [0.0 if 0.0 in yaws else yaws[0]]
        if args.task == "shock_absorber":
            overrides.update({
                "objects.peg_cell_positions_xy": [[0.0, 0.086603]],
                "shock_absorber.peg_holes_xy": [[0.0, -0.00038]],
                "shock_absorber.start_offset_choices_degrees": [-120.0],
            })
    for item in args.override:
        key, _, value = item.partition("=")
        overrides[key] = json.loads(value)
    params = {}
    for item in args.param:  # constructor defaults of the task class (PARAMS), e.g. carry's friction_range
        key, _, value = item.partition("=")
        env_class = ENV_CLASSES[args.task]
        if key not in env_class.PARAMS:
            raise KeyError(f"--param {key!r} is not one of {sorted(env_class.PARAMS)}")
        params[key] = json.loads(value)
        env_class.PARAMS = {**env_class.PARAMS, key: params[key]}
    if args.randomize:
        randomize(args.randomize)
    if args.push_speed:
        push_objects(args.push_speed, args.push_window, args.push_actors)
    if args.inject_release:
        inject_release(args.inject_release, args.release_steps, args.release_lifted, args.release_near,
                       args.release_object)
    if args.camera_shift:
        camera_shift(args.camera_shift, args.shift_metres, args.shift_degrees, args.shift_cameras)
    if args.action_noise:
        action_noise(*args.action_noise)
    if args.visible_events:
        from env.fr3_table_env import FRONT_TABLE_TOP_Z
        visible_events(FRONT_TABLE_TOP_Z)
    with connect(args.host, args.port) as connection, (
        task_overrides(args.task, overrides) if overrides else contextlib.nullcontext()
    ) as env_class:
        if args.randomize_robot_start:
            env_class.config["randomization"]["gripper_initial_open_probability"] = 1.0
        policy = RemotePolicy(connection, args.action_steps, args.host, args.port)
        policy.episode_noise = args.episode_noise and bool(policy.metadata.get("noise_key"))
        print(f"sampling noise: {'per episode seed' if policy.episode_noise else 'server RNG'}")
        if args.expected_checkpoint and policy.metadata.get('checkpoint') != str(args.expected_checkpoint.resolve()):
            parser.error('server checkpoint differs from --expected-checkpoint')
        if args.require_hidden and not policy.metadata.get('hidden'):
            parser.error('server must be started with --hidden')
        assistance = (policy.metadata.get("policy") == "openvla-oft" and not args.no_assistance
                      and args.task in ("sort_then_stack", "insert_block_in_slot"))
        if assistance:
            print(f"OFT simulation assistance enabled for {args.task} (one scene at a time)")
        metrics, videos, results = rollout(
            policy, args.task, ["base_camera", "wrist_camera", *(["opposite_camera"] if args.external_camera else [])], args.hz,
            len(episode_seeds) if episode_seeds is not None else args.episodes, args.seed_offset,
            args.videos, "cpu", args.max_steps, args.num_envs, episode_seeds=episode_seeds,
            record_dir=args.record_dir, post_failure_steps=int(round(args.post_failure_seconds * CONTROL_HZ)),
            oft_assistance=assistance,
            record_metadata={
                "simulator_assistance": args.task if assistance else None,
                "policy_family": policy.metadata.get("policy", "pi05"),
                "task": args.task,
                "checkpoint": policy.metadata.get("checkpoint"),
                "server": {"host": args.host, "port": args.port},
                "action_steps": args.action_steps,
                "hz": args.hz,
                "seed_offset": args.seed_offset,
                "episode_noise": policy.episode_noise,
                "seeds": episode_seeds,
                "episodes": args.episodes,
                "num_envs": args.num_envs,
                "split": args.split,
                "fixed_hiveboard": args.fixed_hiveboard,
                "randomize_hiveboard_modules": args.randomize_hiveboard_modules,
                "fixed_module_yaw": args.fixed_module_yaw,
                "randomize_robot_start": args.randomize_robot_start,
                "overrides": overrides, "params": params, "randomize": args.randomize,
                "push": dict(speed=args.push_speed, window=list(args.push_window), actors=args.push_actors) if args.push_speed else None,
                "inject_release": dict(after=args.inject_release, steps=args.release_steps, lifted=args.release_lifted,
                                    near=args.release_near, object=args.release_object)
                if args.inject_release else None,
                "post_failure_seconds": args.post_failure_seconds,
                "camera_shift": dict(window=list(args.camera_shift), metres=args.shift_metres,
                                     degrees=args.shift_degrees, cameras=args.shift_cameras) if args.camera_shift else None,
                "visible_events": args.visible_events,
                "action_noise": dict(metres=args.action_noise[0], seconds=args.action_noise[1]) if args.action_noise else None,
            },
        )
    if policy.metadata.get("policy") == "openvla-oft":
        metrics["simulator_assistance"] = args.task if assistance else None
    out_dir = args.output_dir or args.record_dir or PROJECT_ROOT / "outputs" / "baselines" / "pi05" / "eval" / f"{args.task}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "episodes.json").write_text(json.dumps(results, indent=2))
    if args.inject_release:
        (out_dir / "injections.json").write_text(json.dumps({str(k): v for k, v in INJECTED.items()}, indent=2))
    for i, video in enumerate(videos):
        iio.imwrite(out_dir / f"episode_{i}.mp4", video, fps=CONTROL_HZ, codec="libx264")
    print(json.dumps(metrics, indent=2))
    print(f"saved {out_dir}")
    if args.wandb_run:
        log_wandb(args.wandb_run, args.task, metrics, out_dir)


def log_wandb(run_id, task, metrics, out_dir):
    """Closed-loop results of one task, logged into an existing (training) run."""
    import os
    import wandb

    run = wandb.init(id=run_id, resume="allow", entity=os.environ.get("WANDB_ENTITY", "mpangarola"),
                     project=os.environ.get("WANDB_PROJECT", "manip_fail"))
    numbers = {f"eval/{task}/{key}": value for key, value in metrics.items() if isinstance(value, (int, float))}
    run.summary.update(numbers)
    run.log({**numbers, **{f"eval/{task}/video_{p.stem}": wandb.Video(str(p), format="mp4")
                           for p in sorted(out_dir.glob("episode_*.mp4"))[:3]}})
    run.finish()


if __name__ == "__main__":
    main()
