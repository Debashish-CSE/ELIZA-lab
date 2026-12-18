<div align="center">

<img src="src-tauri/icons/128x128.png" alt="ELIZA Lab logo" width="120" />

# ELIZA Lab

**From hypothesis to paper-ready results — describe an experiment in plain language, and ELIZA Lab builds, runs, evaluates and documents it.**

[![License: MIT](https://img.shields.io/badge/License-MIT-115e59.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Debashish-CSE/ELIZA-lab?logo=github&color=0284c7)](https://github.com/Debashish-CSE/Eliza-lab/releases)


*One desktop app for data → preprocessing → features → model → evaluation → paper-ready results. Runs locally on your own GPU.*

</div>

---

## What is ELIZA Lab?

ELIZA Lab is a **free & open-source desktop app** for running rigorous machine-learning experiments without writing boilerplate code. It is named after **ELIZA**, the first chatbot (Joseph Weizenbaum, MIT, 1966) — the ancestor of every assistant that turns plain language into action. ELIZA Lab applies that idea to research.

Pick a domain — **NLP**, **Computer Vision** or **Tabular** — upload a dataset, and ELIZA Lab will:

- **Build pipelines visually** on a React Flow canvas (preprocess → features → model), or from a plain-language request
- **Train classic ML and transformers** — scikit-learn models plus GPU fine-tuning of Hugging Face models (BERT, RoBERTa, DeBERTa, XLM-R, BanglaBERT, ViT, DeiT, ResNet, ConvNeXt, Swin…)
- **Evaluate without leakage** — hold-out, stratified k-fold or repeated seeds, with preprocessing and features refit inside every split
- **Report the right numbers** — mean ± std, 95% CIs (bootstrap / t), accuracy, balanced accuracy, macro-P/R/F1, MCC, Cohen's κ, ROC-AUC and calibration (ECE, Brier)
- **Run research analyses** — ablation studies, learning curves and significance tests (paired bootstrap, McNemar, paired t / Wilcoxon)
- **Export everything** — LaTeX tables, CSV, Markdown run reports and the **whole study as a runnable Jupyter notebook**

## Highlights

| | |
|---|---|
| **Local by design** | The engine runs on `127.0.0.1` on your machine. Datasets, models and runs stay in your app-data folder. |
| **Research-grade evaluation** | Nested hyper-parameter search, leakage warnings for train/test duplicates, and significance tests that only compare runs sharing data, split and protocol. |
| **GPU-ready** | PyTorch with CUDA (or CPU fallback), mixed precision and early stopping for transformer fine-tuning. |
| **Free assistant** | Built-in keyword parser, a local Hugging Face LLM (Qwen 2.5, Phi-3.5), Ollama, or any OpenAI-compatible free tier — no paid API required. |
| **Efficient** | Single-worker job queue, on-disk feature cache (sweeps, HPO and ablations reuse expensive embeddings) and an indexed dataset registry. |
| **Projects** | Group experiments by research question, compare them in one table and reopen any run in the workflow. |
| **Paper to workflow** | Import a paper; the assistant proposes a pipeline with the sentence behind each step, and lists what the app cannot reproduce. |
| **Notebook import** | Read Jupyter and Colab `.ipynb` files into searchable records, separating recorded results from values inferred from code. |
| **Models and ensembles** | Classic models, bagging, boosting, voting, stacking, blending and LSTM, BiLSTM and CNN-BiLSTM for text. |
| **RAG experiments** | Chunking, embeddings, retrieval and answering over your documents, with hit rate and MRR per setting. |
| **Reproducible** | Every split, seed and search is driven by the run's seed; reports and notebooks record the exact spec and environment. |

## Installation

### Download (recommended)

Grab the installer from the [**Releases page**](https://github.com/YOUR-USERNAME/eliza-lab/releases):

| Platform | Artifact |
|---|---|
| Windows (x64) | `ELIZA Lab_<version>_x64_en-US.msi` |

On first launch ELIZA Lab sets up its own private Python engine using the bundled [`uv`](https://github.com/astral-sh/uv) — **no Python installation needed**. You choose the PyTorch build (*Auto-detect GPU*, *NVIDIA CUDA* or *CPU only*); the one-time download is roughly 1–3 GB with GPU support.

> [!NOTE]
> The installer is not code-signed, so Windows SmartScreen may ask you to choose *More info → Run anyway*.

### Build from source

Prerequisites: **Python 3.11**, **Node.js ≥ 18**, **Rust (stable)**, and on Windows the *Desktop development with C++* workload of VS Build Tools plus WebView2 (see the [Tauri v2 prerequisites](https://tauri.app/start/prerequisites/)).

```powershell
git clone https://github.com/YOUR-USERNAME/eliza-lab.git
cd eliza-lab

# Python engine
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # use /whl/cpu for CPU only

# Frontend + desktop shell
npm install
npm --prefix frontend install
npm run dev      # desktop window (development)
```

<details>
<summary><b>Browser-only development (no Rust needed)</b></summary>

```powershell
python run.py                         # terminal 1: engine on http://127.0.0.1:8765
npm --prefix frontend run dev         # terminal 2: open http://localhost:5173
```
</details>

<details>
<summary><b>Building the MSI installer</b></summary>

- **Locally:** place `uv.exe` in `src-tauri/binaries/`, then run `npm run build`.
- **CI:** push a version tag — the workflow runs the tests, builds the MSI and attaches it to the GitHub Release.

```bash
git tag v0.1.0 && git push --tags
```
</details>

## Quick start

1. Launch ELIZA Lab and choose your PyTorch build (first launch only).
2. Select a domain in the top bar, then add data in the **Datasets** tab — or load a built-in demo (text, digits, wine).
3. Compose your pipeline on the **Workflow** canvas, or type a request such as *"lowercase, remove stopwords, TF-IDF, linear SVM with grid search, 5-fold, then run"*.
4. Press **Run**, then open **Experiments** to inspect metrics, compare runs, add lab notes and export results.
5. Use **Models** to apply a saved model to new data.

### Supported data

| Domain | Format |
|---|---|
| NLP | `.csv`, `.tsv`, `.txt`, `.json`, `.jsonl` with a text and a label column (auto-detected, e.g. `text`, `label`) |
| Computer Vision | `.zip` of `class_name/image.png` folders (`.png`, `.jpg`, `.jpeg`, `.bmp`) |
| Tabular | Any of the table formats above; the last column is the target by default |

## Workspace tabs

| Tab | Purpose |
|---|---|
| **Projects** | Create projects, choose the active one, compare its experiments |
| **Workflow** | Top-to-bottom pipeline builder: drag steps, click a box to edit settings, Recommend settings, Ctrl+K command search |
| **Datasets** | Upload, profile and register datasets; import from local or synced Drive, OneDrive and Dropbox folders |
| **Paper to flow** | Turn a paper's methodology into a reviewable workflow |
| **RAG** | Document retrieval and answering experiments |
| **Notebooks** | Import, search and compare `.ipynb` notebooks |
| **Experiments** | Run history, metrics, CIs, ablations, learning curves, comparisons, notes and exports |
| **Models** | Saved pipelines with inference on single inputs or whole files |
| **Settings** | Assistant provider, storage folder for data and models, theme (light / dark) and engine information |

## Importing notebooks

Open **Notebooks**, choose **Import .ipynb** (Jupyter or Colab), then search, inspect or compare the records. Code is parsed, never executed. Metrics, errors and outputs are *recorded* (read from saved outputs); parameters, datasets, preprocessing and models are *inferred* from source and should be checked. Metric detection is pattern based (`name: value` or `name=value`), so metrics shown only in tables or plots are not extracted. The original file is kept unchanged.

## Projects, folder import and recommended settings

Create a project in **Projects** and pick it in the top bar; new runs are saved to it. In **Datasets**, browse local folders, including folders synced by Google Drive for desktop, OneDrive or Dropbox (there is no cloud sign-in). On the **Workflow** canvas, **Recommend settings** proposes a pipeline from dataset size, class balance, text length and the selected model. These are rule-based starting points, not tuned optima. Drag steps onto the canvas, or press **Ctrl+K**.

## Ensembles, sequence models and storage

Bagging, AdaBoost, extra trees, soft voting, stacking and blending are available in every domain. NLP adds LSTM, BiLSTM and CNN-BiLSTM (use the **Word sequences** feature) and **API embeddings**, which send texts to the provider set under Settings > Assistant. **Settings** lets you choose the folder for datasets, runs and downloaded models; restart to apply.

## RAG experiments

The **RAG** tab runs documents, chunking, embeddings, retrieval, answering and evaluation, per project. Test lines are `question | text the right passage contains`; hit rate and MRR are recorded for each setting. These score retrieval only, not answer quality. Answers need a model under Settings > Assistant, and API options send your text to that provider. PDF files are not supported yet.

## Paper to workflow

In **Paper to flow**, upload a paper (.pdf, .txt, .md) and pick the domain. The assistant reads the method and proposes preprocessing, features, model, settings and evaluation. Each step shows the sentence it came from and whether that sentence was found in the paper; anything the app cannot express is listed under *Not reproduced*. Choose **Build this flow**, then add your dataset. Without a model set under Settings > Assistant it falls back to keyword matching, which is much less complete. Only settings stated in the paper are applied; everything else keeps its default. Scanned PDFs, tables and figures are not read. PDFs can also be added in the RAG tab.

## Assistant

Type what you want and the assistant maps it to pipeline steps, hyper-parameters, evaluation protocol and analyses — or ask it to explain your best result. Providers are free only:

| Provider | Setup |
|---|---|
| `rules` | Built-in keyword parser — works out of the box |
| `builtin` | Local Hugging Face LLM on your GPU (Qwen2.5 0.5B / 1.5B / 3B, Phi-3.5-mini) |
| `ollama` | Any model served by a local Ollama instance |
| `openai` | Any OpenAI-compatible endpoint (Groq, OpenRouter, Gemini free tiers, LM Studio) |

## Architecture at a glance

```
┌──────────────────────────── WebView (frontend) ────────────────────────────┐
│  React 18 + TypeScript + Vite + Tailwind + React Flow + Recharts + Zustand │
│  ├─ Workflow canvas (nodes = pipeline steps)                               │
│  └─ Datasets · Experiments · Models · Settings                             │
└──────────────────────────────────┬─────────────────────────────────────────┘
                                   │ HTTP  127.0.0.1:8765
┌──────────────────────────────────▼─────────────────────────────────────────┐
│  Python engine (FastAPI + Uvicorn)                                         │
│  ├─ engine.py   registries: preprocess · features · models · datasets      │
│  ├─ core.py / runner.py   job queue, splits, HPO, evaluation, feature cache│
│  ├─ stats.py    CIs, significance tests, calibration                       │
│  ├─ transformers_ml.py   Hugging Face fine-tuning (PyTorch)                │
│  ├─ notebook.py   Jupyter export        └─ assistant.py   NL → spec        │
└──────────────────────────────────▲─────────────────────────────────────────┘
                                   │ spawns on first launch (uv venv)
┌──────────────────────────────────┴─────────────────────────────────────────┐
│  Rust shell (Tauri 2): native window, CSP, engine setup & lifecycle        │
└────────────────────────────────────────────────────────────────────────────┘
```

## Project structure

```
eliza-lab/
├── backend/              # Python FastAPI engine
│   ├── app.py            # REST API
│   ├── engine.py         # Step registries (preprocess, features, models) and datasets
│   ├── core.py           # Pipeline fitting and evaluation
│   ├── runner.py         # Job queue and run lifecycle
│   ├── stats.py          # Confidence intervals and significance tests
│   ├── transformers_ml.py# Hugging Face fine-tuning
│   ├── notebook.py       # Jupyter notebook export
│   ├── nbimport.py       # .ipynb import and extraction
│   ├── workspace.py      # Projects, folder import, recommended settings, storage folder
│   ├── rag.py            # RAG experiments
│   ├── paper.py          # Paper to workflow
│   └── assistant.py      # Natural language → experiment spec
├── frontend/             # React + TypeScript UI (Vite, Tailwind)
│   └── src/              # App, Workflow canvas, Pages, Projects, Notebooks, Rag, Paper, Palette, store, Setup
├── src-tauri/            # Rust shell (window, CSP, engine bootstrap)
├── tests/                # Smoke, models, notebook import, RAG and paper tests
├── .github/workflows/    # Test + MSI release pipeline
├── requirements.txt
└── run.py                # Dev engine launcher
```

## Methodology notes (for papers)

- Splits, model seeds and searches are all driven by the run's seed; the exported notebook and report contain the exact spec and environment.
- Hyper-parameter search runs on the training portion only (nested inside every outer fold). Test data is never used for selection. Transformers select epochs/trials on a 10% validation split.
- Use k-fold or repeated seeds for small datasets, and compare runs only when they share data, split and protocol — the app enforces this for significance tests.

## Testing

```bash
python tests/smoke_test.py
python tests/models_test.py          # ensembles; LSTM models run only if PyTorch is installed
python tests/notebook_import_test.py
python tests/rag_test.py
python tests/paper_test.py
```

The end-to-end smoke test covers hold-out, caching, k-fold, seeds, ablation, learning curves and run comparison. It needs no GPU or PyTorch (the transformer path uses a stub).

## Extending

Add a function to the registries in `backend/engine.py` (preprocess, features or models). It appears in the UI automatically, together with its help text and parameters.

## Contributing

Contributions are welcome — code, docs, bug reports and feature ideas. Fork the repo, create a branch, make sure the scripts in `tests/` pass, and open a pull request.

## Security

Saved models are Python pickles: **only load models you created or trust.** If you find a vulnerability, please report it privately to the maintainer instead of opening a public issue.

## License

[MIT](LICENSE) © 2026 Debashish Chakraborty

---

<div align="center">

If ELIZA Lab helps your research, please consider giving the repo a ⭐ — it helps others discover the project!

[Report Bug](https://github.com/YOUR-USERNAME/eliza-lab/issues) · [Request Feature](https://github.com/YOUR-USERNAME/eliza-lab/issues)

</div>
