IMAGE ?= yubi-valuation
SEED  ?= 7
SHOCK ?=
DATA  ?= data
OUT   ?= out
BUILD_FLAGS ?=
# Run as the calling user so files written to the mounted folder are not owned by root.
DOCKER_RUN = docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR):/work" -w /work

.PHONY: run test bench image test-image lock

image:
	docker build $(BUILD_FLAGS) --target runtime -t $(IMAGE) .

test-image:
	docker build $(BUILD_FLAGS) --target test -t $(IMAGE)-test .

# Build, generate a seeded sample market (SEED=7 by default, SHOCK=1 for a regime shock), value it.
# To value your own CSVs instead: make run DATA=path/to/dir (needs terms.csv, trades.csv, curve.csv).
run: image
	@if [ "$(DATA)" = "data" ]; then \
		$(DOCKER_RUN) $(IMAGE) generate --seed $(SEED) --out data $(if $(SHOCK),--shock,); fi
	$(DOCKER_RUN) $(IMAGE) run --data $(DATA) --out $(OUT)

test: test-image
	docker run --rm $(IMAGE)-test

bench: image
	$(DOCKER_RUN) $(IMAGE) bench --out $(OUT)

# Regenerate uv.lock and the two hash-pinned exports the Docker image installs from (needs uv).
lock:
	uv lock
	uv export --frozen --no-dev --no-emit-project --format requirements-txt -o requirements.lock
	uv export --frozen --only-dev --no-emit-project --format requirements-txt -o requirements-dev.lock
