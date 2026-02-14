# Repository Guidelines

## Project Structure & Module Organization
- `training/`: Core EDM2 training code (`networks_edm2.py`, `dataset.py`, `encoders.py`, `training_loop.py`, `phema.py`).
- `training_1d/`: 1D EDM2 network (`networks_edm2_1d.py`). Keep 1D‑specific logic here.
- `torch_utils/`, `dnnlib/`: Infrastructure (distributed, persistence, stats, URL/cache utilities).
- `tests/`: Script‑style tests for 1D model (`test_network_1d.py`, `detailed_test_1d.py`, `test_edge_cases_1d.py`).
- Top‑level entrypoints: `generate_images.py`, `train_edm2.py`, `reconstruct_phema.py`, `dataset_tool.py`, `calculate_metrics.py`, `toy_example.py`, `count_flops.py`.
- `docs/`: CLI help and images. `Dockerfile` for containerized dev.

## Build, Test, and Development Commands
- Install (local): `pip install click Pillow psutil requests scipy tqdm diffusers==0.26.3 accelerate==0.27.2` (plus PyTorch 2.1+ per your CUDA).
- Docker: `docker build -t edm2:latest .` then `docker run --gpus all -it --rm -v \`pwd\`:/scratch -w /scratch -e HOME=/scratch edm2:latest ...`.
- Generate images: `python generate_images.py --preset=edm2-img512-s-guid-dino --outdir=out`.
- Train: `torchrun --standalone --nproc_per_node=8 train_edm2.py --data=datasets/img512-sd.zip --outdir=training-runs/exp`.
- Tests (1D): `python tests/test_network_1d.py`, `python tests/detailed_test_1d.py`, `python tests/test_edge_cases_1d.py`.
- Datasets/Metrics: `python dataset_tool.py convert ...`; `python calculate_metrics.py ref --data=... --dest=...`.

## Coding Style & Naming Conventions
- Python 3.9+, PEP 8, 4‑space indent. Functions/modules `snake_case`; classes `PascalCase`; constants `UPPER_SNAKE_CASE`.
- Use type hints where reasonable; mirror APIs in `training/networks_edm2.py` when extending `training_1d/`.
- Filenames follow existing patterns (e.g., `networks_edm2_1d.py`, `tests/test_*.py`).

## Testing Guidelines
- Place new tests in `tests/` following current script style (run via `python ...`).
- Keep shapes/batch sizes small; ensure CPU paths work when CUDA is unavailable.
- Cover: tensor shapes, attention, diffusion forward, gradients, and edge cases.

## Commit & Pull Request Guidelines
- Commits: concise, imperative subject (≤72 chars) + rationale. Example: `training_1d: fix 1D attention head sizing`.
- PRs: clear scope, linked issue, reproduction commands, sample outputs (e.g., `out/*.png`) or logs; update docs/help if CLIs change.
- Prefer isolating 1D changes under `training_1d/` unless core refactors are required.

## Environment & Configuration Tips
- Set `DNNLIB_CACHE_DIR` to control pre‑trained model cache location.
- Use `--batch-gpu` to fit memory; keep total batch size consistent when comparing results.
- In Docker, pass `--gpus all` and `-e HOME=/scratch`; large snapshot downloads are sizable—plan storage accordingly.

