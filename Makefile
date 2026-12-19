# Lint the Spinloop files the same way CI does.
#
# The linter is spinloop-ai/spinloop-lint — the same version .github/workflows/lint.yml
# pins. The `lint` target downloads the matching release binary into ./bin/
# on first run and reuses it afterwards, so no prior install is needed.

LINT_VERSION ?= v0.2.0
LINT_BIN     := bin/spinloop-lint

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  LINT_OS := darwin
else ifeq ($(UNAME_S),Linux)
  LINT_OS := linux
else
  $(error unsupported platform: $(UNAME_S))
endif

ifeq ($(UNAME_M),arm64)
  LINT_ARCH := arm64
else ifeq ($(UNAME_M),x86_64)
  LINT_ARCH := amd64
else
  $(error unsupported architecture: $(UNAME_M))
endif

$(LINT_BIN):
	mkdir -p bin
	curl -fsSL -o bin/spinloop-lint.tar.gz \
	  https://github.com/spinloop-ai/spinloop-lint/releases/download/$(LINT_VERSION)/spinloop-lint_$(LINT_VERSION)_$(LINT_OS)_$(LINT_ARCH).tar.gz
	tar -xzf bin/spinloop-lint.tar.gz -C bin
	mv bin/spinloop-lint_$(LINT_VERSION)_$(LINT_OS)_$(LINT_ARCH) $(LINT_BIN)
	rm bin/spinloop-lint.tar.gz
	chmod +x $(LINT_BIN)

.PHONY: lint
lint: $(LINT_BIN)
	$(LINT_BIN) .

.PHONY: clean
clean:
	rm -rf bin
