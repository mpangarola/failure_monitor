"""Per-step latency of each monitor: the time to score one new window (one second of a run, batch 1), i.e. the cost
of the live alarm on top of the policy's own forward pass. Latency depends on the architectures and data sizes, not on
trained weights, so every model is built from the method's own classes at the policy's dimensions (--policy; general
model, the same window banks for every policy) with random weights; median over --repeats calls after warm-up, on the CPU (one thread, like an onboard
computer) and on the GPU.

Not timed: STAC and action uncertainty, whose cost is K extra sampled policy chunks per decision (K = 32 for STAC).

    python -m monitor.latency --policy pi05 --out outputs/monitor/pi05/latency
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from monitor.baselines.fiper.fiper import networks
from monitor.baselines.safe.safe import SafeLSTM, SafeMLP
from monitor.consistency import Regressor
from monitor.model import AttentionHead, SADHead, mlp

# per policy: VLM / condition features, action-expert features (the monitor's layers), TCP state, window actions, plan
POLICIES = {"dp": (406, 1024, 8, 100, 100),  # DP: condition, U-Net bottleneck
            "pi05": (2048, 1024, 8, 100, 100),  # PaliGemma (Gemma 2B) width, action expert (Gemma 300M) width
            "groot": (2048, 1536, 8, 100, 100)}  # Cosmos-Reason2-2B width, DiT inner width (32 heads x 48)
VLM, AE, STATE, ACT, CHUNK = POLICIES["dp"]
FOLDS, RESIDUAL, OK_WINDOWS, FAIL_WINDOWS, TASK_WINDOWS = 5, 32, 60_000, 15_000, 10_000


def timed(fn, device, repeats):
    for _ in range(20):
        fn()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    out = []
    for _ in range(repeats):
        sync(); t = time.perf_counter(); fn(); sync()
        out.append(time.perf_counter() - t)
    return 1e3 * float(np.median(out))


def methods(device, novelty):
    """name -> zero-argument callable scoring one window (state kept across calls where the method is recurrent)."""
    d = lambda *shape: torch.randn(*shape, device=device)
    to = lambda m: m.to(device).eval()
    out = {}

    # ours: 5 cross-fitted world models (averaged), relative residual on 32 directions, attention head, causal bag
    wm = [to(Regressor(AE + ACT, AE)) for _ in range(FOLDS)]
    basis, head = d(AE, RESIDUAL), to(AttentionHead(VLM + RESIDUAL + (1 if novelty else 0)))
    x_wm, z1, v1, bank = d(1, AE + ACT), d(1, AE), d(1, VLM), d(TASK_WINDOWS, RESIDUAL)
    state = {"num": torch.zeros(1, device=device), "den": torch.zeros(1, device=device)}

    def ours():
        pred = torch.stack([m(x_wm)[0] for m in wm]).mean(0)
        r = (z1 - pred) / ((z1 - x_wm[:, :AE]).norm(dim=1, keepdim=True) + 1e-3) @ basis
        if novelty:
            r = torch.cat([r, torch.cdist(r, bank).topk(10, largest=False).values.mean(1, keepdim=True)], 1)
        x = torch.cat([v1, r], 1)
        a = head.logits(x).exp()
        state["num"] = state["num"] + a * head(x)
        state["den"] = state["den"] + a
        return state["num"] / state["den"]
    out["Ours" + (" + novelty" if novelty else "")] = ours

    # the final setting (hidden 512, 64 whitened residual directions): MIL head with the causal attention bag, and the
    # Deep SAD head on the 1-, 2- and 4-step residuals (5 cross-fitted world models per horizon; the H-step model sees
    # z_{k+1-H} and the H executed chunks), live score = mean of the last 3 window distances
    final = {h: [to(Regressor(AE + h * ACT, AE, 512)) for _ in range(FOLDS)] for h in (1, 2, 4)}
    bases = {h: d(AE, 64) for h in (1, 2, 4)}
    x_h = {h: d(1, AE + h * ACT) for h in (1, 2, 4)}
    mil512, sad = to(AttentionHead(VLM + 64, 512)), to(SADHead(VLM + 3 * 64, 512))
    bag = {"num": torch.zeros(1, device=device), "den": torch.zeros(1, device=device)}
    recent = []

    def residual(h):
        pred = torch.stack([m(x_h[h])[0] for m in final[h]]).mean(0)
        return (z1 - pred) @ bases[h]

    def mil_final():
        x = torch.cat([v1, residual(1)], 1)
        a = mil512.logits(x).exp()
        bag["num"], bag["den"] = bag["num"] + a * mil512(x), bag["den"] + a
        return bag["num"] / bag["den"]

    def sad_124():
        dist = sad(torch.cat([v1, residual(1), residual(2), residual(4)], 1))
        recent.append(dist)
        del recent[:-3]
        return torch.stack(recent).mean(0)
    out["Ours MIL (final setting)"] = mil_final
    out["Ours Deep SAD 1-2-4 (trail3)"] = sad_124

    e = d(1, AE)
    safe_mlp, safe_lstm = to(SafeMLP(AE)), to(SafeLSTM(AE))
    hidden = {"h": None}

    def lstm_step():
        y, hidden["h"] = safe_lstm.lstm(e[:, None], hidden["h"])
        return torch.sigmoid(safe_lstm.out(y[:, -1]))
    out["SAFE (MLP)"] = lambda: torch.sigmoid(safe_mlp.g(e))
    out["SAFE (LSTM)"] = lstm_step

    ok_bank, fail_bank = d(OK_WINDOWS, AE), d(FAIL_WINDOWS, AE)
    mu_ok, mu_fail, p_ok, p_fail = d(AE), d(AE), d(AE, AE), d(AE, AE)
    out["Embedding (Mahalanobis)"] = lambda: (((e - mu_ok) @ p_ok * (e - mu_ok)).sum() -
                                              ((e - mu_fail) @ p_fail * (e - mu_fail)).sum())
    out["Embedding (kNN, Euclidean)"] = lambda: (torch.cdist(e, ok_bank).topk(5, largest=False).values.mean() -
                                                 torch.cdist(e, fail_bank).topk(5, largest=False).values.mean())
    nb_ok, nb_fail = nn.functional.normalize(ok_bank, dim=1), nn.functional.normalize(fail_bank, dim=1)
    out["Embedding (kNN, cosine)"] = lambda: ((nn.functional.normalize(e, dim=1) @ nb_ok.T).topk(5).values.mean() -
                                              (nn.functional.normalize(e, dim=1) @ nb_fail.T).topk(5).values.mean())
    proj, cents = d(AE, 128), d(64, 128)
    out["Embedding (PCA-KMeans)"] = lambda: torch.cdist(e @ proj, cents).min()

    o, a = d(1, 2 * (VLM + STATE)), d(1, CHUNK)
    flow = to(mlp(o.shape[1] + 1, o.shape[1], 1024))
    rnd_t, rnd_p = to(mlp(o.shape[1] + CHUNK, CHUNK, 1024)), to(mlp(o.shape[1] + CHUNK, CHUNK, 1024))
    out["FAIL-Detect (logpZO)"] = lambda: (o + flow(torch.cat([o, torch.zeros(1, 1, device=device)], 1))).pow(2).sum()
    out["FAIL-Detect (RND)"] = lambda: (rnd_p(torch.cat([o, a], 1)) - rnd_t(torch.cat([o, a], 1))).norm()

    target, predictor = networks(VLM)
    target, predictor = to(target), to(predictor)
    out["FIPER (RND-OE)"] = lambda: (predictor(v1) - target(v1)).norm()

    w, b = d(VLM), d(1)
    out["P²"] = lambda: v1 @ w + b
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--policy", choices=POLICIES, default="dp")
    parser.add_argument("--out", type=Path, default=Path("outputs/monitor/dp/latency"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    global VLM, AE, STATE, ACT, CHUNK
    VLM, AE, STATE, ACT, CHUNK = POLICIES[args.policy]
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    report = {}
    with torch.inference_mode():
        for device in devices:
            for novelty in (False, True):
                for name, fn in methods(device, novelty).items():
                    if novelty and not name.startswith("Ours"):
                        continue
                    report.setdefault(name, {})[device.type] = timed(fn, device, args.repeats)
                    print(f"{name:28s} {device.type}: {report[name][device.type]:.3f} ms", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latency.json").write_text(json.dumps(report, indent=1))
    lines = ["| Monitor | CPU, 1 thread (ms) | GPU (ms) |", "|---|---|---|"]
    lines += [f"| {n} | {r['cpu']:.2f} | {r.get('cuda', float('nan')):.2f} |" for n, r in report.items()]
    (args.out / "latency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
