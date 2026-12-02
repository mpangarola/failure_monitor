"""OpenVLA-OFT on FR3 data (run in OFT's environment): FR3 constants, and a dataset + batch transform that replace OFT's
RLDS ones with the same interface, reading the LeRobot videos and policies/openvla_oft/convert.py arrays."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from policies.common import ACTION_STEPS, bounds_normalize

OFT_DIR = Path(__file__).resolve().parent / "openvla-oft"
CAMERAS = ("image", "wrist_image", "external_image")  # front first; OFT appends the others as its extra images


def use_fr3_constants():
    """OFT picks its constants by sniffing the command line (LIBERO by default); register the FR3 ones before
    anything imports `prismatic`: 10-step chunks of 7-D anchored actions, 10-D state [xyz, 6D rotation, width], both
    normalized by [min, max] (BOUNDS: OFT's model un-normalizes its predictions with the same min and max)."""
    spec = importlib.util.spec_from_file_location("prismatic.vla.constants", OFT_DIR / "prismatic/vla/constants.py")
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM, constants.PROPRIO_DIM = ACTION_STEPS, 7, 10
    constants.ACTION_PROPRIO_NORMALIZATION_TYPE = constants.NormalizationType.BOUNDS
    sys.modules["prismatic.vla.constants"] = constants
    return constants


class FR3BatchTransform:
    """OFT's RLDSBatchTransform for one FR3 frame with the three cameras named explicitly."""

    def __init__(self, action_tokenizer, base_tokenizer, image_transform, prompt_builder_fn, predict_stop_token=True,
                 use_wrist_image=False, use_proprio=False):
        self.action_tokenizer, self.base_tokenizer = action_tokenizer, base_tokenizer
        self.image_transform, self.prompt_builder_fn = image_transform, prompt_builder_fn
        self.predict_stop_token, self.use_wrist_image, self.use_proprio = predict_stop_token, use_wrist_image, use_proprio

    def __call__(self, sample):
        from prismatic.vla.constants import IGNORE_INDEX

        actions = sample["actions"]
        action_string = self.action_tokenizer(actions[0]) + "".join(self.action_tokenizer(actions[1:]))
        prompt_builder = self.prompt_builder_fn("openvla")
        prompt_builder.add_turn("human", f"What action should the robot take to {sample['prompt'].lower()}?")
        prompt_builder.add_turn("gpt", action_string)
        input_ids = torch.tensor(self.base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids)
        labels = input_ids.clone()
        labels[: -(len(action_string) + 1)] = IGNORE_INDEX
        if not self.predict_stop_token:
            labels[-1] = IGNORE_INDEX
        images = [self.image_transform(image) for image in sample["images"]]
        out = dict(pixel_values=images[0], input_ids=input_ids, labels=labels, dataset_name=sample["dataset_name"],
                   actions=actions)
        if self.use_wrist_image:
            out["pixel_values_wrist"] = torch.cat(images[1:], dim=0)
        if self.use_proprio:
            out["proprio"] = sample["proprio"]
        return out


class FR3Dataset(torch.utils.data.IterableDataset):
    """Endless random frames, as OFT's RLDSDataset (same constructor). Each worker keeps `episodes` decoded episodes and
    draws frames from all of them, replacing an episode once it has served `frames_per_episode` frames. Episodes are
    drawn in proportion to their length, so every frame is equally likely (as the other policies' loaders)."""

    def __init__(self, data_root_dir, dataset_name, batch_transform, resize_resolution, shuffle_buffer_size=0,
                 image_aug=True, train=True, episodes=8, frames_per_episode=32):
        self.root, self.name, self.transform = Path(data_root_dir) / dataset_name, dataset_name, batch_transform
        overrides = self.root / "video_overrides.json"
        self.video_overrides = json.loads(overrides.read_text()) if overrides.exists() else {}
        self.dataset_statistics = json.loads((self.root / "dataset_statistics.json").read_text())
        stats = self.dataset_statistics[dataset_name]
        frames = np.load(self.root / "frames.npz")
        self.source, self.prompts = Path(str(frames["source"])), frames["prompts"].tolist()
        self.proprio = bounds_normalize(frames["proprio"], stats["proprio"])
        self.chunks = bounds_normalize(frames["chunks"], stats["action"])
        self.episode, self.frame, self.prompt = frames["episode"], frames["frame"], frames["prompt"]
        self.rows = {e: np.flatnonzero(self.episode == e) for e in np.unique(self.episode)}
        lengths = np.array([len(rows) for rows in self.rows.values()], dtype=np.float64)
        self.episode_weights = lengths / lengths.sum()
        self.size, self.image_aug = tuple(resize_resolution), image_aug
        self.buffer_episodes, self.frames_per_episode = episodes, frames_per_episode

    def __len__(self):
        return len(self.episode)

    def augment(self, images, rng):
        """OFT's RLDS augmentation: random crop of 90 % area resized back, brightness, contrast, saturation, hue
        (torchvision's multiplicative brightness in [0.8, 1.2] in place of TF's additive +-0.2)."""
        import torchvision.transforms as T

        torch.manual_seed(int(rng.integers(2**31)))
        augment = T.Compose([T.RandomResizedCrop(self.size, scale=(0.9, 0.9), ratio=(1.0, 1.0)),
                             T.ColorJitter(brightness=0.2, contrast=(0.8, 1.2), saturation=(0.8, 1.2), hue=0.05)])
        return [augment(image) for image in images]

    def decode(self, episode):
        import imageio.v3 as iio

        override = self.video_overrides.get(str(episode))
        if override is not None:
            return [iio.imread(override[key], plugin="pyav") for key in CAMERAS]
        path = lambda key: self.source / f"videos/chunk-{episode // 1000:03d}/{key}/episode_{episode:06d}.mp4"
        return [iio.imread(path(key), plugin="pyav") for key in CAMERAS]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([torch.initial_seed() % 2**32, info.id if info else 0])
        keys = list(self.rows)
        buffer = []
        while True:
            while len(buffer) < self.buffer_episodes:
                episode = keys[rng.choice(len(keys), p=self.episode_weights)]
                buffer.append([episode, self.decode(episode), self.frames_per_episode])
            slot = buffer[rng.integers(len(buffer))]
            episode, videos = slot[0], slot[1]
            row = self.rows[episode][rng.integers(len(self.rows[episode]))]
            images = [Image.fromarray(video[self.frame[row]]).resize(self.size) for video in videos]
            if self.image_aug:
                images = self.augment(images, rng)
            yield self.transform(dict(images=images, prompt=self.prompts[self.prompt[row]], actions=self.chunks[row],
                                      proprio=self.proprio[row], dataset_name=self.name))
            slot[2] -= 1
            if slot[2] == 0:
                buffer = [other for other in buffer if other is not slot]
