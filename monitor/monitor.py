"""Online window-level failure scores from a trained fold: s_{t+H} = sigmoid(h([z_t, z_hat_{t+H}, z_{t+H} - z_hat_{t+H}]))."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from monitor import data
from monitor.model import FailureHead, head_inputs
from monitor.train import load_world_model


class FailureMonitor:
    """Feed every executed control action and every policy decision; a score is returned once H decisions have passed.
    The world model only sees actions that were actually executed, so it never runs ahead of the robot."""

    def __init__(self, fold_dir, method='world_model', alpha=1.0, action_steps=10, stride=2):
        fold_dir = Path(fold_dir)
        self.wm, self.norms, ckpt = load_world_model(fold_dir / 'world_model.pt')
        head = torch.load(fold_dir / f'mil_{method}.pt', weights_only=False)
        self.head = FailureHead(head['inputs'], head['hidden'])
        self.head.load_state_dict(head['state'])
        self.head.eval()
        self.method, self.alpha, self.config = method, alpha, ckpt['config']
        self.horizon, self.layers = ckpt['horizon'], ckpt['layers']
        self.action_steps, self.stride = action_steps, stride
        self.reset()

    def reset(self):
        self.history, self.rows, self.smoothed = [], [], None

    def executed(self, action):
        """One row passed to env.step: xyz, quaternion wxyz, gripper."""
        self.rows.append(np.asarray(action, np.float32))

    def decide(self, activations, state):
        """activations: {'vlm': (L+1, d), 'action_expert': (L+1, d)} of the current observation; state: 8-value TCP state."""
        z = {name: np.asarray(activations[name], np.float32) for name in data.CONFIGS[self.config]}
        z = {name: value[None, data.layer_index(self.layers[name], len(value))] for name, value in z.items()}
        z = data.features(dict(z=z), self.config, self.norms)[0]
        if self.history:
            if len(self.rows) != self.action_steps * self.stride:
                self.history = []  # the previous chunk was not fully executed: restart the window chain
            else:
                self.history[-1]['actions'] = data.action_features(np.stack(self.rows), self.history[-1]['state'], self.stride)
        self.rows = []
        self.history = self.history[-self.horizon:] + [dict(z=z, state=np.asarray(state, np.float32), actions=None)]
        if len(self.history) <= self.horizon:
            return None
        start = self.history[0]
        actions = np.stack([h['actions'] for h in self.history[:-1]])[None]
        actions = torch.from_numpy(data.normalized_actions(actions.reshape(1, -1), self.norms, self.horizon))
        z_t, z_future = torch.from_numpy(start['z'])[None], torch.from_numpy(z)[None]
        with torch.no_grad():
            score = float(self.head(head_inputs(self.method, z_t, z_future, self.wm(z_t, actions)))[0])
        self.smoothed = score if self.smoothed is None else self.alpha * score + (1 - self.alpha) * self.smoothed
        return self.smoothed


class ConsistencyMonitor:
    """Online scores of a method.py fold (`fold_<i>/models.pt`) for one of its heads: `forward_mil`, `forward_vlm_mil`
    or `joint_mil` (on [z^VLM_{k+1}, world-model residual]) or `vlm_mil`. Fed like FailureMonitor: every executed
    control action, then every policy decision; a score comes back from the second decision on. The world models are
    the fold's members averaged, as for its validation and test episodes. With attention pooling the score is the
    attention-pooled score of the windows so far (what evaluate.causal_attention reports), otherwise the window's."""

    def __init__(self, fold_dir, head='forward_mil', action_steps=10, stride=2):
        from monitor.consistency import Regressor, Shape
        from monitor.model import AttentionHead, SADHead
        saved = torch.load(Path(fold_dir) / 'models.pt', weights_only=False)
        self.layers, self.nll = saved['layers'], saved['wm_loss'] == 'nll'
        assert saved.get('wm_arch', 'mlp') == 'mlp', 'online scoring supports the default world model only'
        self.norms = {key: data.Normalizer(**state) for key, state in saved['norms'].items()}
        self.kind = None if head == 'vlm_mil' else head.removesuffix('_mil')
        self.members, self.shape = [], None
        if self.kind:
            for state in saved['kinds'][self.kind]['members']:
                outputs = state['f.4.weight'].shape[0] // (2 if self.nll else 1)
                member = Regressor(state['f.0.weight'].shape[1], outputs, saved['hidden'], self.nll)
                member.load_state_dict(state)
                self.members.append(member.eval())
            self.shape = Shape(**saved['kinds'][self.kind]['shape'])
        # In MSE models the final linear prediction and the residual's PCA projection
        # commute. Predict only the coordinates consumed by the head, rather than
        # reconstructing the full activation and projecting it at every decision.
        self.projected_basis = None
        if self.shape is not None and self.shape.dims and not self.nll:
            self.projected_basis = np.ascontiguousarray(self.shape.basis / self.shape.scale, dtype=np.float32)
            self.projected_offset = self.shape.mean @ self.projected_basis
            basis = torch.from_numpy(self.projected_basis.T.copy())
            with torch.no_grad():
                for member in self.members:
                    last = member.f[-1]
                    projected = torch.nn.Linear(last.in_features, basis.shape[0])
                    projected.weight.copy_(basis @ last.weight)
                    projected.bias.copy_(basis @ last.bias)
                    member.f[-1] = projected.eval()
        state = saved['heads'][head]
        self.attention = saved['pooling'] in ('attention', 'causal_attention', 'causal_hybrid', 'sad')
        pooled = saved['pooling'] in ('attention', 'hybrid', 'causal_attention', 'causal_hybrid')
        self.head = (SADHead(state['f.0.weight'].shape[1], saved['hidden']) if saved['pooling'] == 'sad' else
                     (AttentionHead if pooled else FailureHead)(state['h.0.weight'].shape[1], saved['hidden']))
        self.head.load_state_dict(state)
        self.head.eval()
        self.action_steps, self.stride = action_steps, stride
        # Batch-one CPU inference: immutable NumPy views avoid tensor dispatch and
        # repeated conversions. Keep the original path for Gaussian world models.
        self.fast_mse = not self.nll
        if self.fast_mse:
            def linear(layer):
                return layer.weight.detach().numpy().T, layer.bias.detach().numpy()
            self.fast_members = [[linear(m.f[k]) for k in (0, 2, 4)] for m in self.members]
            self.fast_head = [linear(self.head.h[k]) for k in (0, 2, 4)]
            if self.attention:
                self.fast_attention = [linear(layer) for layer in (self.head.v, self.head.u, self.head.w)]
        self.reset()

    @staticmethod
    def _mlp_numpy(x, layers):
        for weight, bias in layers[:-1]:
            x = x @ weight + bias
            np.maximum(x, 0, out=x)
        weight, bias = layers[-1]
        return x @ weight + bias

    def reset(self):
        self.previous, self.rows, self.scores, self.logits = None, [], [], []
        self.attention_max, self.attention_mass, self.attention_sum = -np.inf, 0.0, 0.0

    def executed(self, action):
        """One row passed to env.step: xyz, quaternion wxyz, gripper."""
        self.rows.append(np.asarray(action, np.float32))

    def decide(self, activations, state):
        """activations: {'vlm': (L+1, d), 'action_expert': (L+1, d)} of the current observation; state: 8-value TCP state."""
        from monitor.consistency import change, io
        z = {key: self.norms[key](np.asarray(value, np.float32)[None, data.layer_index(self.layers[key], len(value))])
             for key, value in activations.items() if value is not None and key in self.layers}
        previous, rows = self.previous, self.rows
        self.previous, self.rows = dict(z=z, state=np.asarray(state, np.float32)), []
        if previous is None or len(rows) != self.action_steps * self.stride:
            self.scores, self.logits = [], []  # first decision, or a chunk that was not fully executed: start again
            self.attention_max, self.attention_mass, self.attention_sum = -np.inf, 0.0, 0.0
            return None
        actions = data.action_features(np.stack(rows), previous['state'], self.stride).reshape(1, -1)
        x = dict(v0=previous['z']['vlm'], v1=z['vlm'], a0=previous['z'].get('action_expert'), a1=z.get('action_expert'),
                 act=self.norms['actions'](actions))
        features = x['v1']
        if self.kind and self.fast_mse:
            inputs, target = io(self.kind, x)
            mean = np.stack([self._mlp_numpy(inputs, layers) for layers in self.fast_members]).mean(0)
            delta = change(self.kind, x)
            if self.projected_basis is not None:
                residual = target @ self.projected_basis - mean
                if self.shape.relative and delta is not None:
                    residual /= np.linalg.norm(delta, axis=1, keepdims=True) + 1e-3
                shaped = residual - self.projected_offset
            else:
                shaped = self.shape(target - mean, delta)
            features = np.concatenate([features, shaped], 1)
        elif self.kind:
            inputs, target = (torch.from_numpy(v.astype(np.float32)) for v in io(self.kind, x))
            with torch.inference_mode():
                if self.nll:
                    predictions = [member(inputs) for member in self.members]
                    mean = torch.stack([mu for mu, _ in predictions]).mean(0)
                    spread = torch.stack([log_var.exp() for _, log_var in predictions]).mean(0).sqrt()
                else:
                    mean = torch.stack([member.f(inputs) for member in self.members]).mean(0)
            if self.projected_basis is not None:
                residual = target.numpy() @ self.projected_basis - mean.numpy()
                delta = change(self.kind, x)
                if self.shape.relative and delta is not None:
                    residual /= np.linalg.norm(delta, axis=1, keepdims=True) + 1e-3
                shaped = residual - self.projected_offset
            else:
                residual = ((target - mean) / spread if self.nll else target - mean).numpy()
                shaped = self.shape(residual, change(self.kind, x))
            features = np.concatenate([features, shaped], 1)
        if self.fast_mse:
            features = features.astype(np.float32, copy=False)
            self.scores.append(float(expit(self._mlp_numpy(features, self.fast_head))[0, 0]))
            if self.attention:
                (v, vb), (u, ub), (w, wb) = self.fast_attention
                gate = np.tanh(features @ v + vb) * expit(features @ u + ub)
                self.logits.append(float((gate @ w + wb)[0, 0]))
        else:
            features = torch.from_numpy(features.astype(np.float32))
            with torch.inference_mode():
                self.scores.append(float(self.head(features)[0]))
                if self.attention:
                    self.logits.append(float(self.head.logits(features)[0]))
        if not self.attention:
            return self.scores[-1]
        # Stable streaming softmax: constant work even for long episodes.
        logit = self.logits[-1]
        maximum = max(self.attention_max, logit)
        old_weight = np.exp(self.attention_max - maximum)
        new_weight = np.exp(logit - maximum)
        self.attention_mass = self.attention_mass * old_weight + new_weight
        self.attention_sum = self.attention_sum * old_weight + new_weight * self.scores[-1]
        self.attention_max = maximum
        return float(self.attention_sum / self.attention_mass)


def attach(monitor, log_path):
    """Hook a FailureMonitor into policies.evaluate rollouts (one env); scores go to a JSON-lines log.
    Neither the policy's actions nor the environment are changed."""
    import policies.rollout as rollout
    from policies import evaluate

    log = Path(log_path).open('a')
    step = [0]
    episode = [0]
    original_make = rollout.make_env

    def make(*args, **kwargs):
        env = original_make(*args, **kwargs)
        reset, env_step = env.reset, env.step

        def monitored_reset(*a, **kw):
            monitor.reset()
            step[0] = 0
            episode[0] += 1
            return reset(*a, **kw)

        def monitored_step(action, *a, **kw):
            monitor.executed(action[0].detach().cpu().numpy() if torch.is_tensor(action) else action[0])
            step[0] += 1
            return env_step(action, *a, **kw)
        env.reset, env.step = monitored_reset, monitored_step
        return env

    original_predict = evaluate.RemotePolicy.predict_action_with_features

    def predict(policy, images, state, prompts):
        actions, hidden = original_predict(policy, images, state, prompts)
        activations = {'vlm': policy.hidden[0], 'action_expert': (policy.action_hidden or [None])[0]}
        score = monitor.decide(activations, state[0, -1].cpu().numpy())
        log.write(json.dumps(dict(episode=episode[0] - 1, step=step[0], score=score)) + '\n')
        log.flush()
        return actions, hidden

    rollout.make_env = make
    evaluate.RemotePolicy.predict_action_with_features = predict
