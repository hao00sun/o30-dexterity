PYTHON ?= python

.PHONY: install assets check smoke test
install:
	$(PYTHON) -m pip install -e ".[preview,test]"
assets:
	$(PYTHON) scripts/fetch_o30_assets.py
check:
	$(PYTHON) scripts/check_assets.py --side right
smoke:
	$(PYTHON) scripts/smoke.py --task all
test:
	pytest
