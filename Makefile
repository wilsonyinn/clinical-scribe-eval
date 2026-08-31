.PHONY: gold test eval eval-llm gate

gold:
	python data/build_gold.py

test:
	pytest -q

eval:
	python scripts/run_eval.py --system baseline

eval-llm:
	python scripts/run_eval.py --system pipeline --compare baseline

gate:
	python scripts/run_eval.py --system baseline --gate
