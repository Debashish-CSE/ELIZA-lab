# ELIZA Lab — your AI research sidekick
> Named after **ELIZA**, the first chatbot (Joseph Weizenbaum, MIT, 1966): the ancestor of every assistant that turns plain language into action. ELIZA Lab applies that idea to research: describe an experiment, and it builds, runs, evaluates and documents it.

Desktop app: **Tauri 2 (Rust)** shell · **React + TypeScript + Vite + Tailwind** UI (React Flow workflow builder, Recharts; light & dark mode) · **Python FastAPI** engine (scikit-learn, PyTorch / Hugging Face on GPU) for preprocessing, feature extraction, training, evaluation and inference.

## What it does
- **Domains:** NLP, Computer Vision, Tabular. Pick a domain, then compose a visual pipeline (preprocess → features → model) and run it from the UI.
- **Models:** classic ML + **fine-tuning of Hugging Face transformers on your GPU** (BERT, RoBERTa, DeBERTa, XLM-R, BanglaBERT…, ViT, DeiT, ResNet, ConvNeXt, Swin…), grid/random search, frozen-embedding features, Stanza POS, VADER, AFINN, HOG, …
- **Rigorous evaluation:** hold-out, **stratified k-fold** or **repeated seeds** (preprocessing/features refit inside every split → no leakage); mean ± std; 95% CIs (bootstrap / t); accuracy, balanced accuracy, macro-P/R/F1, MCC, κ, ROC-AUC, **calibration (ECE, Brier)**; train/test duplicate (leakage) warnings.
- **Research tools:** **ablation studies** (remove each component, paired bootstrap on ΔF1), **learning curves**, **significance tests** (paired bootstrap, McNemar, paired t / Wilcoxon), error analysis, top features, experiment history, lab notes, run reports, **LaTeX / CSV export**, and **export the whole research as a runnable Jupyter notebook**.
- **Saved models** with inference on new data; **free assistant** (basic parser, built-in local LLM, Ollama, or free-tier keys — no paid API).
- **Efficiency:** single-worker job queue, on-disk **feature cache** (model sweeps/HPO/ablations reuse features and expensive embeddings), mixed precision, early stopping, indexed dataset registry.

## Run it (development, Windows PowerShell)
    python -m venv .venv ; .venv\Scripts\activate
    pip install -r requirements.txt
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # NVIDIA GPU (use /whl/cpu for CPU only)
    python run.py                                                  # terminal 1: engine on http://127.0.0.1:8765
    npm --prefix frontend install ; npm --prefix frontend run dev  # terminal 2: open http://localhost:5173
Tests: `python tests/smoke_test.py` (no GPU needed).

## Desktop window / installer
Dev window: install Rust + VS Build Tools ("Desktop development with C++") + WebView2, then `npm install` and `npm run dev`.
MSI: push to GitHub and `git tag v0.1.0 && git push --tags`; the workflow tests, builds and attaches `ELIZA Lab_0.1.0_x64_en-US.msi` to the Release. Locally: put `uv.exe` in `src-tauri/binaries/`, then `npm run build`.

## Methodology notes (for papers)
- Splits, model seeds and searches are all driven by the run's seed; the exported notebook and report contain the exact spec and environment.
- Hyper-parameter search runs on the training portion only (nested inside every outer fold). Test data is never used for selection. Transformers select epochs/trials on a 10% validation split.
- Use k-fold/seeds for small datasets; compare runs only when they share data, split and protocol (the app enforces this for significance tests).
- Saved models are Python pickles: only load models you created or trust.

## Extending
Add functions to the registries in `backend/engine.py` (preprocess, features, models) — they appear in the UI automatically with their help text.
