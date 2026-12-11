SPHINXBUILD ?= python -m sphinx
SPHINXOPTS ?= -W --keep-going
SOURCEDIR = .
BUILDDIR = _build

.PHONY: help html doctest clean

help:
	$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS)

html doctest clean:
	$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS)
