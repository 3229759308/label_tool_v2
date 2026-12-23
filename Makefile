.PHONY: build build-gpu shell shell-gpu run-gpu test lint lint-fix format check smoke-full smoke-lite dist-linux-lite dist-linux-full clean

COMPOSE := docker compose
COMPOSE_GPU := docker compose -f docker-compose.yml -f docker-compose.gpu.yml
RUN := $(COMPOSE) run --rm armor-labeler
RUN_GPU := $(COMPOSE_GPU) run --rm armor-labeler

build:
	$(COMPOSE) build

build-gpu:
	$(COMPOSE_GPU) build

shell:
	$(RUN) bash

shell-gpu:
	$(RUN_GPU) bash

run-gpu:
	$(RUN_GPU) armor-labeler

lint:
	$(RUN) bash -lc "ruff check src tests && ruff format --check src tests"

lint-fix:
	$(RUN) bash -lc "ruff check --fix src tests && ruff format src tests"

format:
	$(RUN) ruff format src tests

check:
	$(RUN) bash -lc "ruff check src tests && ruff format --check src tests && QT_QPA_PLATFORM=offscreen pytest -v"

test:
	$(RUN) bash -lc "QT_QPA_PLATFORM=offscreen pytest -v"

smoke-full:
	$(RUN) bash -lc "QT_QPA_PLATFORM=offscreen armor-labeler --smoke-test"

smoke-lite:
	$(RUN) bash -lc "QT_QPA_PLATFORM=offscreen ARMOR_LABELER_FORCE_LITE=1 armor-labeler --smoke-test"

dist-linux-lite:
	$(RUN) bash packaging/linux/build_linux.sh lite

dist-linux-full:
	$(RUN) bash packaging/linux/build_linux.sh full

clean:
	rm -rf build dist release .pytest_cache .ruff_cache
