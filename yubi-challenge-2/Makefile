export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run test evaluate bench docker
run:
	python -m yubi_val.cli generate --n 3000 --seed 7 --messy --out data/sample_raw.csv
	python -m yubi_val.cli report --input data/sample_raw.csv --out reports/report.html --valuations reports/valuations.csv

test:
	python -m pytest -q tests

docker:
	docker build -t yubi-p2 . && docker run --rm yubi-p2

evaluate:
	python -m yubi_val.cli evaluate --n 3000 --seed 7

bench:
	python -m yubi_val.cli bench --out reports/benchmark.md
