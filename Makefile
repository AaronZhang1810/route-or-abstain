.PHONY: data demo test release-check clean

data:
	python download_data.py --accept-license

demo:
	python run_demo.py

test:
	python -m unittest discover -s tests -v

release-check:
	python public_release.py --check
	python public_release.py --check --staged --history
	python public_release.py --source-digest --staged --history
	git diff --cached --check

clean:
	python -c "from pathlib import Path; import shutil; [shutil.rmtree(Path(p), ignore_errors=True) for p in ('artifacts', '.pytest_cache', '.ruff_cache', '__pycache__', 'tooluse_lab/__pycache__', 'tests/__pycache__')]"
