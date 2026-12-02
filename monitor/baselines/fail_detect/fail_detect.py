"""FAIL-Detect (Xu et al. 2025, "Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure
Detection for Imitation Learning Policies", RSS 2025, arXiv 2503.08558). No failure data.

Inputs as in the paper: the observation O_t = the latest T_O = 2 observation embeddings with the robot state, and for
RND also the generated action chunk A_t. For pi0.5 the observation embedding is the mean-pooled VLM prefix at its last
layer (`--fd-layer 18`, what the action expert conditions on); window k uses decisions k and k+1, and A_t is the chunk
planned at decision k+1 (xyz relative to the TCP). Everything is z-scored on the training successes, which are the only
training data. Scores, per window (no aggregation over time; the episode score is the maximum):
- `logpzo`: a flow-matching network f(O_s, s) ≈ Z - O on O_s = O + s (Z - O), Z ~ N(0, I); score ||O + f(O, 0)||^2,
  the one-step estimate of the latent noise (log p(Z_O) ∝ -||Z_O||^2).
- `rnd`: a predictor f and a frozen random target f_T map (A, O) to an action-shaped output; score = sum over the
  chunk's steps of the L2 distance ||f_T - f|| per step, training loss = its mean (UQ_baselines/RND, RND_UQ).
Both as in the authors' code (CXU-TRI/FAIL-Detect): 200 epochs, batch 128, Adam, lr 1e-4.
The paper's alarm is its time-varying conformal band (alpha = 0.05), which evaluate.py applies to every method.
Deviation: the paper's networks are its policy architecture (a UNet, 4x smaller in simulation); with pi0.5 as the policy
we use MLPs (2 hidden layers of --fd-hidden).
"""

import numpy as np
import torch

from monitor import data
from monitor.model import mlp
from monitor.method import padded, scored


def add_arguments(parser):
    parser.add_argument('--fd-layer', type=data.layer_arg, default=-1, help='VLM layer of the observation embedding (default the last: 18 for pi0.5)')
    parser.add_argument('--fd-hidden', type=int, default=1024)
    parser.add_argument('--fd-batch', type=int, default=128)
    parser.add_argument('--fd-flow-epochs', type=int, default=200, help='logpZO epochs (authors\' code: 200)')
    parser.add_argument('--fd-rnd-epochs', type=int, default=200, help='RND epochs (authors\' code: 200)')


def inputs(e, layer):
    """Per window k: O = [z_k, state_k, z_{k+1}, state_{k+1}] and A = the chunk planned at decision k+1."""
    w = data.windows(e, 1)
    o = np.concatenate([e['z']['vlm'][:, data.layer_index(layer, e['z']['vlm'].shape[1])], e['state']], 1)
    return np.concatenate([o[w['start']], o[w['end']]], 1), e['planned'][w['end']].reshape(len(w['end']), -1)


def train(model, loss, x, epochs, batch, generator):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=generator).split(batch):
            optimizer.zero_grad()
            loss(x[idx.to(x.device)]).backward()
            optimizer.step()
    return model.eval()


def run(episodes, train_idx, val, test, folds, target, args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ok = [i for i in train_idx if not episodes[i]['failed']]
    pairs = {i: inputs(episodes[i], args.fd_layer) for i in (*ok, *val, *test, *target)}
    o_norm = data.Normalizer.fit([pairs[i][0] for i in ok])
    a_norm = data.Normalizer.fit([pairs[i][1] for i in ok])
    obs = lambda i: torch.from_numpy(o_norm(pairs[i][0]).astype(np.float32)).to(device)
    both = lambda i: torch.cat([torch.from_numpy(a_norm(pairs[i][1]).astype(np.float32)).to(device), obs(i)], 1)
    generator = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    d = o_norm.mean.shape[0]
    flow = mlp(d + 1, d, args.fd_hidden).to(device)

    def flow_loss(o):
        z = torch.randn(o.shape, generator=None, device=device)
        s = torch.rand(len(o), 1, device=device)
        return ((flow(torch.cat([o + s * (z - o), s], 1)) - (z - o)) ** 2).mean()
    train(flow, flow_loss, torch.cat([obs(i) for i in ok]), args.fd_flow_epochs, args.fd_batch, generator)
    steps = episodes[ok[0]]['planned'].shape[1]
    width, chunk = d + a_norm.mean.shape[0], a_norm.mean.shape[0]
    rnd_target, predictor = mlp(width, chunk, args.fd_hidden).to(device), mlp(width, chunk, args.fd_hidden).to(device)
    for p in rnd_target.parameters():
        p.requires_grad_(False)
    per_step = lambda x: (predictor(x) - rnd_target(x)).reshape(len(x), steps, -1).norm(dim=2)  # (N, steps)
    rnd_error = lambda x: per_step(x).sum(1)
    train(predictor, lambda x: per_step(x).mean(), torch.cat([both(i) for i in ok]), args.fd_rnd_epochs, args.fd_batch,
          generator)
    scores = dict(logpzo=lambda i: ((obs(i) + flow(torch.cat([obs(i), torch.zeros(len(obs(i)), 1, device=device)], 1))) ** 2).sum(1),
                  rnd=lambda i: rnd_error(both(i)))
    methods = {}
    for name, score in scores.items():
        out = {}
        for split, idx in (('val', val), ('test', test), ('target', target)):
            if len(idx):
                with torch.no_grad():
                    s, mask = padded([score(i).cpu().numpy().astype(np.float32) for i in idx])
                out[split] = scored(episodes, idx, s, mask, 'topk:0.001')  # episode score = maximum
        methods[name] = dict(scores=out, pooling='topk:0.001', method=name, val_loss=float('nan'), history={},
                             inference_ms=float('nan'), feature=f'vlm layer {args.fd_layer} + state, T_O = 2')
    print('fail_detect: done', flush=True)
    return methods
