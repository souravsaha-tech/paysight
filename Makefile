.PHONY: install test reproduce
install:
	pip install -r requirements.txt
test:
	pytest -q
reproduce:
	python -m experiments.run_all all
	python -m experiments.make_figures
