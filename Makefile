# JamMate developer commands. Run `make` or `make help` for the list.
# Override variables on the command line, e.g. `make run OUTPUT=speakers`.

INPUT      ?= usb
OUTPUT     ?= speakers # usb
CHANNEL    ?= 1
BLOCK      ?= 128
GAIN       ?= 1.0
INSTRUMENT ?= guitar
STYLE      ?= rock
MODEL      ?= mrt2_small
FILE       ?=
OUT        ?= out.wav
DURATION   ?=
PROMPT     ?= stoner rock
VERSION    ?=
RT_BUDGET_US ?= 150
export MACOSX_DEPLOYMENT_TARGET ?= 14.0

.DEFAULT_GOAL := help
.PHONY: help sync test lint format typecheck audit-rt eval check devices gui run capture analyze render app installer release-artifacts bump mrt-check clean

help: ## Show this help
	@echo "Usage: make <target> [VAR=value ...]"
	@echo
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Variables (current value):"
	@echo "  INPUT=$(INPUT)  OUTPUT=$(OUTPUT)  CHANNEL=$(CHANNEL)  BLOCK=$(BLOCK)  GAIN=$(GAIN)"
	@echo "  INSTRUMENT=$(INSTRUMENT)  STYLE=$(STYLE)  MODEL=$(MODEL)"
	@echo "  FILE=$(FILE)  OUT=$(OUT)  DURATION=$(DURATION)  PROMPT=$(PROMPT)"

sync: ## Install / update the environment (uv sync)
	MACOSX_DEPLOYMENT_TARGET=14.0 uv sync

test: ## Run the unit tests (no hardware needed)
	uv run pytest

lint: ## Lint with ruff
	uv run ruff check .

format: ## Auto-format and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Static type check with Pyright
	uv run pyright

audit-rt: ## Run AST architecture & 128-frame realtime callback audit
	uv run python .agents/skills/pre-review-gate/scripts/check_architecture.py
	uv run python .agents/skills/realtime-audio-audit/scripts/audit_realtime_safety.py --budget-us $(RT_BUDGET_US)

eval: ## Run offline accompaniment quality scorecard on recorded guitar fixture
	uv run python .agents/skills/accompaniment-eval/scripts/eval_accompaniment.py --style stoner_rock --backend groove

check: ## Full engineering gate: lint, format, pyright, realtime audit, and tests
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright
	uv run python .agents/skills/pre-review-gate/scripts/check_architecture.py
	uv run python .agents/skills/realtime-audio-audit/scripts/audit_realtime_safety.py --budget-us $(RT_BUDGET_US)
	QT_QPA_PLATFORM=offscreen uv run pytest

devices: ## List audio devices and what INPUT/OUTPUT select
	uv run jammate --list-devices --input "$(INPUT)" --output "$(OUTPUT)"

gui: ## Launch the PySide6 desktop GUI (instrument, model & device refresh built in)
	uv run jammate --instrument $(INSTRUMENT) --model-size $(MODEL)

run: ## Headless runner: live notes + status line (e.g. OUTPUT=speakers, GAIN=0)
	uv run jammate --headless --input "$(INPUT)" --output "$(OUTPUT)" \
		--input-channel $(CHANNEL) --block-size $(BLOCK) --monitor-gain $(GAIN) \
		--instrument $(INSTRUMENT) --model-size $(MODEL)

capture: ## Record raw input to FILE (optional DURATION in s), e.g. FILE=tests/data/riff.wav DURATION=20
	$(if $(FILE),,$(error FILE is required, e.g. make capture FILE=tests/data/riff.wav DURATION=20))
	uv run python scripts/capture_input.py "$(FILE)" --input "$(INPUT)" --output "$(OUTPUT)" \
		--input-channel $(CHANNEL) --monitor-gain $(GAIN) $(if $(DURATION),--seconds $(DURATION))

analyze: ## Print the analysis event timeline of FILE (a WAV), e.g. FILE=tests/data/guitar_open_strings.wav
	$(if $(FILE),,$(error FILE is required, e.g. make analyze FILE=tests/data/guitar_open_strings.wav))
	uv run python scripts/analyze_wav.py "$(FILE)" --instrument $(INSTRUMENT)

render: ## Render an offline jam from FILE to OUT (default out.wav), e.g. FILE=tests/data/guitar_riff_e2_g2_a2_120bpm.wav
	$(if $(FILE),,$(error FILE is required, e.g. make render FILE=tests/data/guitar_riff_e2_g2_a2_120bpm.wav OUT=out.wav))
	uv run python scripts/render_jam.py "$(FILE)" "$(OUT)" --instrument $(INSTRUMENT) --style $(STYLE) --model-size $(MODEL)

app: ## Build the standalone macOS Frelixon JamMate.app bundle
	PYTHONUNBUFFERED=1 uv run python scripts/build_macos_app.py

installer: ## Build the pendrive macOS .pkg installer (Frelixon JamMate.app + mrt2_base AI model)
	PYTHONUNBUFFERED=1 uv run python scripts/build_macos_installer.py

release-artifacts: ## Build standalone Frelixon JamMate.app + fast-patch and full update archives in dist/
	PYTHONUNBUFFERED=1 uv run python scripts/build_macos_app.py --package-release

bump: ## Bump version across pyproject.toml, __init__.py, and Info.plist (VERSION=0.1.1)
	$(if $(VERSION),,$(error VERSION is required, e.g. make bump VERSION=0.2.1))
	uv run python scripts/bump_version.py "$(VERSION)"

mrt-check: ## Generate 4 s with Magenta RT2 (MODEL=mrt2_small or mrt2_base) to check the model install
	uv run mrt mlx generate --prompt "$(PROMPT)" --duration 4.0 --model=$(MODEL)

clean: ## Remove Python, pytest and ruff caches (keeps .venv)
	rm -rf .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
