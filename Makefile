# failure_monitor (SCC0233) - Detecção de falhas em políticas robóticas. `make` lista os comandos.

TASKS   := pour_marbles nest_cups sort_then_stack put_blocks_in_bin carry_stack_to_shelf
TRAIN_TASKS := $(TASKS) insert_block_in_slot load_drawer_and_close
POLICY  ?= groot
TASK    ?= carry_stack_to_shelf
PORT    ?= 8000
CKPT    ?=
DEMOS   ?= 400
HF_REPO := MathAngarola/manip_fail

UV  := $(or $(shell command -v uv 2>/dev/null),$(HOME)/.local/bin/uv)
PY  := $(UV) run --locked python
LEROBOT := data/lerobot
DATASET := $(LEROBOT)/fr3/bench7_train
OPENPI  := policies/pi05/openpi
GROOT_DIR := policies/groot/Isaac-GR00T
OFT_DIR := policies/openvla_oft/openvla-oft
PI   := OPENPI_DIR=$(abspath $(OPENPI)) HF_LEROBOT_HOME=$(abspath $(LEROBOT)) $(UV) run --project $(OPENPI) --locked python
GR   := PYTHONPATH=$(CURDIR) $(UV) run --project $(GROOT_DIR) python
OFT  := PYTHONPATH=$(CURDIR) policies/openvla_oft/.venv/bin/python
HF   := $(UV) run --with huggingface_hub hf

# Pasta do Hugging Face e argumentos do monitor de cada política (configuração escolhida por grid search).
HF_dp := diffusion_policy
HF_pi05 := pi05
HF_groot := groot
HF_openvla_oft := openvla_oft
OURS := --hidden 512 --head-epochs 100 --pooling sad --only-heads multi_mil forward_mil --head-pooling forward_mil=hybrid
OURS_dp := $(OURS) --residual-dims 64 --horizons 1 2 4 --action-layer 1
OURS_pi05 := $(OURS) --residual-dims 128 --horizons 1 2 4 8 --action-layer 18
OURS_groot := $(OURS) --residual-dims 64 --horizons 1 2 4
OURS_openvla_oft := $(OURS_groot)
BASE_pi05 := --safe-layer 10 --ood-layer 10 --fd-layer 10 --fiper-layer 10
BASE_groot := --fd-layer 50% --fiper-layer 50%
BASE_openvla_oft := $(BASE_groot)
EXTRA := --exclude-failure-types slow stuck never_contacted --match-conditions \
	--success-conditions real natural noise_1cm noise_05cm clutter friction_008 friction_015
EXTRA_dp :=

.DEFAULT_GOAL := help
.PHONY: help setup download demos dataset setup-pi05 setup-groot setup-oft train-dp train-pi05 train-groot train-oft \
	serve-dp serve-pi05 serve-groot serve-oft episodes annotate calibration expert-activations benchmark report clean

help:
	@echo "Instalação"
	@echo "  make setup                      ambiente do simulador e do monitor (uv, Python 3.12)"
	@echo "  make download [POLICY=groot]    dados, checkpoints e resultados do Hugging Face em data/"
	@echo "1. Demonstrações para treinar as políticas"
	@echo "  make demos [DEMOS=400]          demonstrações programadas das 7 tarefas em data/demos"
	@echo "  make dataset                    junta tudo em um dataset LeRobot ($(DATASET))"
	@echo "2. Políticas (cada uma com seu ambiente)"
	@echo "  make setup-pi05 | setup-groot | setup-oft"
	@echo "  make train-dp | train-pi05 | train-groot | train-oft"
	@echo "  make serve-dp | serve-pi05 | serve-groot | serve-oft CKPT=<checkpoint> [PORT=8000]"
	@echo "3. Episódios para o monitor (com a política servida em PORT)"
	@echo "  make episodes POLICY=<p> TASK=<t>            sucessos e falhas (reais, condições novas, induzidas)"
	@echo "  make annotate POLICY=<p>                     revisar os vídeos e marcar falha e início (http://localhost:8767)"
	@echo "  make calibration POLICY=<p> TASK=<t>         30 sucessos de calibração"
	@echo "  make expert-activations POLICY=<p> TASK=<t>  ativações das demonstrações (dp: também CKPT=)"
	@echo "4. Monitor"
	@echo "  make benchmark POLICY=<p>       nosso método e baselines nos três cenários, 3 sementes"
	@echo "  make report POLICY=<p>          só agrega os resultados em results/<p>/report.md"
	@echo "políticas: dp pi05 groot openvla_oft   tarefas: $(TASKS)"

setup:
	@command -v uv >/dev/null 2>&1 || test -x "$(HOME)/.local/bin/uv" || curl -LsSf https://astral.sh/uv/install.sh | sh
	$(UV) python install
	$(UV) sync --locked
	$(PY) -c "import tasks; print('tarefas:', ', '.join(tasks.TASKS))"

download:
	$(HF) download $(HF_REPO) --repo-type dataset --include "$(HF_$(POLICY))/*" --local-dir data

demos:
	@for t in $(TRAIN_TASKS); do $(PY) -m tasks.generate_demos --task $$t -n $(DEMOS) --opposite-camera --record-dir data/demos || exit 1; done

dataset:
	$(PI) -m policies.pi05.convert $$(ls -d data/demos/*/export_oopsie_10hz) --repo-id fr3/bench7 --all-train --overwrite

setup-pi05:
	@test -d $(OPENPI)/.git || GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git $(OPENPI)
	cd $(OPENPI) && git checkout -q 215abfb217dbac7d5f1273282331b9b1866c0479 && git submodule update --init --recursive
	cd $(OPENPI) && GIT_LFS_SKIP_SMUDGE=1 $(UV) sync --locked

setup-groot:
	@test -d $(GROOT_DIR)/.git || GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVIDIA/Isaac-GR00T.git $(GROOT_DIR)
	cd $(GROOT_DIR) && git checkout -q 9fbe86ad985f909d412165033267e9cff239b64c && GIT_LFS_SKIP_SMUDGE=1 $(UV) sync --python 3.12
	$(UV) pip install --python $(GROOT_DIR)/.venv/bin/python msgpack websockets

setup-oft:
	@test -d $(OFT_DIR)/.git || git clone https://github.com/moojink/openvla-oft.git $(OFT_DIR)
	cd $(OFT_DIR) && git checkout -q e4287e94541f459edc4feabc4e181f537cd569a8
	$(UV) venv --python 3.10 policies/openvla_oft/.venv
	$(UV) pip install --python policies/openvla_oft/.venv/bin/python -e $(OFT_DIR) av msgpack websockets packaging ninja \
		"tensorflow-metadata<1.17" "flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.5/flash_attn-2.5.5+cu122torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"

train-dp:
	@for t in $(TASKS); do $(PI) -m policies.diffusion.train $(DATASET) --task $$t --exp-name dp_$$t $(ARGS) || exit 1; done

train-pi05:
	XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $(PI) -m policies.pi05.train pi05_fr3_lora --repo-id fr3/bench7_train --exp-name pi05 $(ARGS)

train-groot:
	$(PI) -m policies.groot.convert $(DATASET) data/groot_train
	$(GR) -m policies.groot.train data/groot_train --exp-name groot $(ARGS)

train-oft:
	$(PI) -m policies.openvla_oft.convert $(DATASET) data/oft_train
	PYTHONPATH=$(CURDIR) policies/openvla_oft/.venv/bin/torchrun --standalone --nnodes 1 --nproc-per-node 1 \
		-m policies.openvla_oft.train data/oft_train --exp-name oft $(ARGS)

serve-dp serve-pi05 serve-groot serve-oft:
	@test -n "$(CKPT)" || { echo "defina CKPT=<checkpoint>"; exit 1; }
	$(if $(filter serve-dp,$@),$(PI) -m policies.diffusion.serve --checkpoint $(CKPT) --port $(PORT) --hidden)
	$(if $(filter serve-pi05,$@),$(PI) -m policies.pi05.serve pi05_fr3_lora --checkpoint $(CKPT) --repo-id fr3/bench7_train --port $(PORT) --hidden --action-hidden)
	$(if $(filter serve-groot,$@),$(GR) -m policies.groot.serve --checkpoint $(CKPT) --port $(PORT) --hidden)
	$(if $(filter serve-oft,$@),$(OFT) -m policies.openvla_oft.serve --checkpoint $(CKPT) --port $(PORT) --hidden)

episodes:
	scripts/collect.sh $(TASK) $(PORT) data/$(HF_$(POLICY))/rollouts

annotate:
	$(PY) -m monitor.annotate data/$(HF_$(POLICY))/rollouts --port 8767

calibration:
	scripts/calibration.sh $(TASK) $(PORT) data/$(HF_$(POLICY))/calibration $(ARGS)

expert-activations:
	$(if $(filter dp,$(POLICY)),$(PI) -m policies.diffusion.demo_activations $(DATASET) data/$(HF_dp)/expert_demos/$(TASK) \
		--checkpoint $(CKPT) --task $(TASK) --episodes 200 $(ARGS),$(PY) -m policies.demo_activations $(DATASET) \
		data/$(HF_$(POLICY))/expert_demos/$(TASK) --task $(TASK) --port $(PORT) --episodes 200 $(ARGS))

benchmark:
	$(PY) -m monitor.benchmark --policy $(POLICY) --out results/$(POLICY) --settings general unseen unseen_failures \
		--shots 0 30 --seeds 0 1 2 --ours-args "$(OURS_$(POLICY))" --baseline-args "$(BASE_$(POLICY))" \
		--extra "$(if $(filter dp,$(POLICY)),$(EXTRA_dp),$(EXTRA))" $(ARGS)

report:
	$(PY) -m monitor.benchmark --policy $(POLICY) --out results/$(POLICY) --report

clean:
	find . -name __pycache__ -prune -exec rm -rf {} +
