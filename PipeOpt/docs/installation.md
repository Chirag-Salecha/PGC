# Installation

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU benchmarks install a CUDA build of PyTorch that matches your driver (see pytorch.org). Simulation runs on CPU.

## Commands (from the repository root)

```bash
python run_demo.py --simulation-only   # no GPU needed
python run_demo.py --quick             # short GPU run
python run_demo.py --full              # longer GPU and multi-model run
python demo.py --skip-gpu              # step-by-step walkthrough
python -m streamlit run app.py         # dashboard
python -m pytest -q                    # tests
```

Note: demo runs write into `results/` and `graphs/` and can replace committed sample outputs. Check `git status` afterwards and use `git restore` to keep the historical files.
