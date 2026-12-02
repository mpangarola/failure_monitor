"""Layerwise action-expert residuals along pi0.5's flow-matching inference path."""
import flax.nnx as nnx
import jax
import jax.numpy as jnp
from openpi.models import gemma
from openpi.models import model as model_lib
from openpi.models import pi0


def action_layers(model, observation, noise, num_steps=10):
    """Return actions and (B, denoise step, layer, width) action-token mean residuals."""
    observation = model_lib.preprocess_observation(None, observation, train=False)
    tokens, prefix_mask, prefix_ar = model.embed_prefix(observation)
    _, cache = model.PaliGemma.llm([tokens, None], mask=pi0.make_attn_mask(prefix_mask, prefix_ar),
                                 positions=jnp.cumsum(prefix_mask, axis=1) - 1)
    llm = model.PaliGemma.llm
    parameters = nnx.state(llm).to_pure_dict()
    block = gemma.Block(configs=tuple(llm.module.configs))
    norm = gemma.RMSNorm()
    dt = -1. / num_steps
    batch = observation.state.shape[0]

    def denoise(carry, _):
        actions, time = carry
        x, suffix_mask, suffix_ar, cond = model.embed_suffix(observation, actions, jnp.broadcast_to(time, batch))
        mask = jnp.concatenate([jnp.broadcast_to(prefix_mask[:, None],
            (batch, x.shape[1], prefix_mask.shape[1])), pi0.make_attn_mask(suffix_mask, suffix_ar)], axis=-1)[:, None]
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        x = x.astype(llm.module.embed_dtype)
        initial = x[:, -model.action_horizon:].astype(jnp.float32).mean(axis=1)

        def layer(x, values):
            params, k, v = values
            (_, x), _ = block.apply({'params': params}, [None, x], (k, v), positions, mask, [None, cond])
            return x, x[:, -model.action_horizon:].astype(jnp.float32).mean(axis=1)

        x, pooled = jax.lax.scan(layer, x, (parameters['layers'], cache[0], cache[1]))
        pooled = jnp.concatenate([initial[None], pooled], axis=0).transpose(1, 0, 2)
        normalized, _ = norm.apply({'params': parameters['final_norm_1']}, x, cond)
        velocity = model.action_out_proj(normalized[:, -model.action_horizon:])
        return (actions + dt * velocity, time + dt), pooled

    (actions, _), pooled = jax.lax.scan(denoise, (noise, jnp.asarray(1.)), None, length=num_steps)
    return actions, pooled.transpose(1, 0, 2, 3)


def jit_action_hidden(model, num_steps=10):
    graph, state = nnx.split(model)
    run = jax.jit(lambda state, observation, noise: action_layers(nnx.merge(graph, state), observation, noise, num_steps))
    return lambda observation, noise: run(state, observation, noise)
