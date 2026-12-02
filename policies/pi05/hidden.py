"""pi0.5 PaliGemma activations: layer-by-layer prefix pass and the serving wrapper that returns them (openpi env)."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi_client import base_policy

MAX_RELATIVE_ERROR = 0.1


def prefix_layers(model, observation, keep_tokens=False, token_layer=None):
    """Residual stream of the PaliGemma expert over the prefix: z^0 (block input) and z^i after block i. With
    `token_layer`, also return the unpooled tokens of z^token_layer and the prefix mask."""
    observation = _model.preprocess_observation(None, observation, train=False)
    tokens, mask, ar_mask = model.embed_prefix(observation)
    attn_mask = _pi0.make_attn_mask(mask, ar_mask)[:, None]
    positions = jnp.cumsum(mask, axis=1) - 1
    llm = model.PaliGemma.llm
    module = llm.module
    layers = nnx.state(llm).to_pure_dict()["layers"]
    block = gemma.Block(configs=tuple(module.configs))
    weights = mask[..., None].astype(jnp.float32)
    pool = lambda x: (x.astype(jnp.float32) * weights).sum(axis=1) / weights.sum(axis=1)
    x = tokens.astype(module.embed_dtype)
    pooled, streams, caches = [pool(x)], [x], []
    layer_tokens = x if token_layer == 0 else None
    for i in range(module.configs[0].depth):
        params = jax.tree.map(lambda p: p[i], layers)
        (x, _), cache = block.apply({"params": params}, [x, None], None, positions, attn_mask, [None, None])
        pooled.append(pool(x))
        if token_layer == i + 1:
            layer_tokens = x
        if keep_tokens:
            streams.append(x)
            caches.append(cache)
    pooled = jnp.stack(pooled, axis=1)
    if token_layer is not None:
        return pooled, layer_tokens.astype(jnp.float32), mask
    return (pooled, streams, caches, mask) if keep_tokens else pooled


def jit_hidden(model):
    """Jitted observation -> (B, L+1, d) pooled activations with the model's weights frozen, like openpi's module_jit."""
    graphdef, state = nnx.split(model)
    run = jax.jit(lambda state, observation: prefix_layers(nnx.merge(graphdef, state), observation))
    return lambda observation: run(state, observation)


def jit_tokens(model, layer):
    """Jitted observation -> (pooled (B, L+1, d), tokens of z^layer (B, S, d), prefix mask (B, S))."""
    graphdef, state = nnx.split(model)
    run = jax.jit(lambda state, observation: prefix_layers(nnx.merge(graphdef, state), observation, token_layer=layer))
    return lambda observation: run(state, observation)


def grid_tokens(tokens, mask, n_images, grid=4):
    """(S, d) prefix tokens -> (valid images * grid^2 + 1, d): each valid image's 16 x 16 patch grid average-pooled
    to grid x grid, then the mean of the valid text tokens."""
    side = 16
    per = side * side
    out = []
    for i in range(n_images):
        if mask[i * per]:
            x = tokens[i * per:(i + 1) * per].reshape(grid, side // grid, grid, side // grid, -1).mean(axis=(1, 3))
            out.append(x.reshape(grid * grid, -1))
    text = mask[n_images * per:]
    out.append(tokens[n_images * per:][text].mean(0, keepdims=True))
    return np.concatenate(out).astype(np.float16)


def check_against_openpi(model, observation):
    """Relative errors of final_norm(z^L) and of every layer's K/V cache against openpi's own prefix pass."""
    _, streams, caches, mask = prefix_layers(model, observation, keep_tokens=True)
    processed = _model.preprocess_observation(None, observation, train=False)
    tokens, _, ar_mask = model.embed_prefix(processed)
    attn_mask = _pi0.make_attn_mask(mask, ar_mask)
    positions = jnp.cumsum(mask, axis=1) - 1
    (reference, _), (k_cache, v_cache) = model.PaliGemma.llm([tokens, None], mask=attn_mask, positions=positions)
    final_norm = nnx.state(model.PaliGemma.llm).to_pure_dict()["final_norm"]
    final, _ = gemma.RMSNorm().apply({"params": final_norm}, streams[-1], None)
    valid = np.asarray(mask)
    error = lambda a, b: float(np.linalg.norm((np.asarray(a, np.float32) - np.asarray(b, np.float32))[valid])
                               / np.linalg.norm(np.asarray(b, np.float32)[valid]))
    return {
        "final": error(final, reference),
        "k": max(error(k, k_cache[i]) for i, (k, _) in enumerate(caches)),
        "v": max(error(v, v_cache[i]) for i, (_, v) in enumerate(caches)),
    }


def batch_inputs(policy, observations):
    """Apply the policy's own input transform to each raw observation dict and stack them into one Observation."""
    inputs = [policy._input_transform(jax.tree.map(lambda x: x, obs)) for obs in observations]
    return _model.Observation.from_dict(jax.tree.map(lambda *x: jnp.asarray(np.stack(x)), *inputs))


def keyed_noise(policy, key):
    """Sampling noise fixed by (episode seed, decision index): reruns of a seed get the same noise sequence."""
    model = policy._model
    rng = jax.random.fold_in(jax.random.key(int(key[0])), int(key[1]))
    return np.asarray(jax.random.normal(rng, (model.action_horizon, model.action_dim)))


class SeededPolicy(base_policy.BasePolicy):
    """openpi Policy that takes its sampling noise from a request's `noise_key`, when it carries one."""

    def __init__(self, policy):
        self.policy = policy

    def infer(self, obs, **kwargs):
        obs = dict(obs)
        key = obs.pop("noise_key", None)
        if key is not None:
            kwargs["noise"] = keyed_noise(self.policy, key)
        return self.policy.infer(obs, **kwargs)


class HiddenPolicy(base_policy.BasePolicy):
    """openpi Policy whose responses also carry `hidden`, the (L+1, d) pooled prefix activations of the observation."""

    def __init__(self, policy, metadata=None, action_expert=False, noise_seed=42, denoising_steps=10):
        self.policy = policy
        self.hidden = jit_hidden(policy._model)
        self._metadata = metadata if metadata is not None else policy.metadata
        self.action_hidden = None
        if action_expert:
            # Separate fixed-noise pass, as in the activation dataset: comparable across frames, actions untouched.
            from policies.pi05.action_hidden import jit_action_hidden
            model = policy._model
            self.action_hidden = jit_action_hidden(model, denoising_steps)
            self.noise = jax.random.normal(jax.random.key(noise_seed), (1, model.action_horizon, model.action_dim))
            self._metadata = {**self._metadata, "action_hidden": True, "action_noise_seed": noise_seed,
                              "action_denoising_steps": denoising_steps}
        self._metadata = {**self._metadata, "noise_key": True, "extras": True}
        self.tokens = None

    def infer(self, obs, **kwargs):
        obs = dict(obs)
        key = obs.pop("noise_key", None)
        extras = obs.pop("extras", None)
        if key is not None:
            kwargs["noise"] = keyed_noise(self.policy, key)
        if extras and extras.get("only"):
            # Offline replay: only the extras and the pooled activations (from the token pass) are needed.
            return self.extras(obs, batch_inputs(self.policy, [obs]), extras)
        outputs = self.policy.infer(obs, **kwargs)
        observation = batch_inputs(self.policy, [obs])
        outputs["hidden"] = np.asarray(self.hidden(observation)[0])
        if self.action_hidden is not None:
            outputs["action_hidden"] = np.asarray(self.action_hidden(observation, self.noise)[1][0, -1])
        if extras:
            outputs.update(self.extras(obs, observation, extras))
        return outputs

    def extras(self, obs, observation, extras):
        """Offline extraction: `samples` action chunks with noise keyed by (seed, decision, j), and the layer-`layer`
        prefix tokens pooled per image grid (`grid_tokens`)."""
        model, out = self.policy._model, {}
        k = int(extras.get("samples", 0))
        if k:
            inputs = self.policy._input_transform(jax.tree.map(lambda x: x, obs))
            size = min(k, int(extras.get("batch", 2)))  # small batches fit a 12 GB GPU next to the simulator
            batch = _model.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(np.stack([np.asarray(x)] * size)), inputs))
            rng = jax.random.fold_in(jax.random.key(int(extras["seed"])), int(extras["decision"]))
            noise = jax.random.normal(jax.random.fold_in(rng, 1), (-(-k // size) * size, model.action_horizon, model.action_dim))
            actions = np.concatenate([np.asarray(self.policy._sample_actions(rng, batch, **self.policy._sample_kwargs,
                                                                             noise=noise[i:i + size]))
                                      for i in range(0, len(noise), size)])[:k]
            out["samples"] = np.stack([self.policy._output_transform(
                {"state": np.asarray(inputs["state"]), "actions": actions[j]})["actions"] for j in range(k)])
        if "layer" in extras:
            if self.tokens is None or self.tokens[0] != int(extras["layer"]):
                self.tokens = (int(extras["layer"]), jit_tokens(model, int(extras["layer"])))
            pooled, tokens, mask = self.tokens[1](observation)
            out["tokens"] = grid_tokens(np.asarray(tokens[0]), np.asarray(mask[0]), len(observation.images))
            out["hidden"] = np.asarray(pooled[0])
        return out

    @property
    def metadata(self):
        return self._metadata


class PrefixPolicy(base_policy.BasePolicy):
    """Extract the frozen policy prefix for scripted trajectories without sampling actions."""

    def __init__(self, policy, metadata=None):
        self.policy = policy
        self.hidden = jit_hidden(policy._model)
        self._metadata = metadata if metadata is not None else policy.metadata

    def infer(self, obs, **kwargs):
        return {'hidden': np.asarray(self.hidden(batch_inputs(self.policy, [obs]))[0])}

    @property
    def metadata(self):
        return self._metadata


def demo_observation(item, index):
    """One LeRobot frame as the dict RemotePolicy sends: uint8 HWC images, the 8-value state, and the prompt."""
    image = lambda key: np.round(255 * item[key][index].numpy().transpose(1, 2, 0)).astype(np.uint8)
    front = image("front_image" if "front_image" in item else "image")
    return {
        "observation/image": front,
        "observation/front_image": front,
        "observation/wrist_image": image("wrist_image"),
        **({"observation/external_image": image("external_image")} if "external_image" in item else {}),
        "observation/state": item["state"][index].numpy(),
        "prompt": item["task"][index],
    }

