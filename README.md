# failure_monitor: detecção de falhas em políticas robóticas (SCC0233)

Monitor de falhas que lê as ativações de uma política robótica congelada (Diffusion Policy, π0.5, GR00T N1.7 e
OpenVLA-OFT) em cinco tarefas simuladas com um Franka FR3 (ManiSkill3).

Requisitos: Linux, GPU NVIDIA e driver Vulkan (`sudo apt install libvulkan1 mesa-vulkan-drivers`).

## Instalação

```bash
git clone <este repositório> failure_monitor && cd failure_monitor
make setup
```

## Reproduzir os resultados (sem treinar as políticas)

Os episódios gravados, as ativações e os checkpoints estão no Hugging Face
([MathAngarola/manip_fail](https://huggingface.co/datasets/MathAngarola/manip_fail)).

```bash
make download POLICY=groot      # dp, pi05, groot ou openvla_oft
make benchmark POLICY=groot     # resultados em results/groot/report.md
```

## Pipeline completo

```bash
make demos && make dataset                          # demonstrações das tarefas
make setup-groot && make train-groot                # treina uma política (dp, pi05, groot, oft)
make serve-groot CKPT=<checkpoint>                  # deixe rodando em outro terminal
make episodes POLICY=groot TASK=nest_cups           # sucessos e falhas para o monitor
make annotate POLICY=groot                          # revisar os vídeos: falha ou sucesso e início da falha
make calibration POLICY=groot TASK=nest_cups
make expert-activations POLICY=groot TASK=nest_cups
make benchmark POLICY=groot
```

`make` lista todos os comandos.

## Organização

| Pasta | Conteúdo |
|---|---|
| `tasks/`, `env/`, `fr3_assets/` | tarefas, ambiente do FR3 e modelos 3D |
| `policies/` | treino e servidor de cada política |
| `monitor/` | nosso método (`method.py`), baselines (`baselines/`) e avaliação (`benchmark.py`) |
| `scripts/` | coleta de episódios de falha e de calibração |
| `config/` | configuração do simulador e das demonstrações |
