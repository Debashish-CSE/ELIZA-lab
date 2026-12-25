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

Bagging, AdaBoost, extra trees, soft voting, stacking and blending are available in every domain. Voting, stacking and blending choose their base learners from the data: sparse non-negative text features use logistic regression, naive Bayes and a calibrated linear SVM, while dense data uses logistic regression, random forest and extra trees (100 trees each). In a test this took stacking on 3,000 texts from 43 s to about 1 s. NLP adds LSTM, BiLSTM and CNN-BiLSTM (use the **Word sequences** feature) and **API embeddings**, which send texts to the provider set under Settings > Assistant. **Settings** lets you choose the folder for datasets, runs and downloaded models; restart to apply.

## RAG experiments

The **RAG** tab runs documents, chunking, embeddings, retrieval, answering and evaluation, per project. Test lines are `question | text the right passage contains`; hit rate and MRR are recorded for each setting. These score retrieval only, not answer quality. Answers need a model under Settings > Assistant, and API options send your text to that provider. PDF files are not supported yet.

## Paper to workflow

In **Paper to flow**, upload a paper (.pdf, .txt, .md) and pick the domain. The assistant reads the method and proposes preprocessing, features, model, settings and evaluation. Each step shows the sentence it came from and whether that sentence was found in the paper; anything the app cannot express is listed under *Not reproduced*. Choose **Build this flow**, then add your dataset. Without a model set under Settings > Assistant it falls back to keyword matching, which is much less complete. Only settings stated in the paper are applied; everything else keeps its default. Scanned PDFs, tables and figures are not read. PDFs can also be added in the RAG tab.

**Reproduction scorecard.** Below the plan, **Find reported results** extracts the numbers the paper reports (with the sentence each came from), you can correct them, then **Compare** against any finished run. Each metric gets a verdict: consistent (the reported value lies inside your 95% interval, or within 0.02 when no interval exists), lower or higher than reported, or not measured. The comparison is only fair on the same dataset and split as the paper, and the app reports macro-F1 only. Scorecards are saved with the paper.

## Reliability

Every run is saved when it is queued and again as it progresses, using atomic writes. If the app closes mid-run, that run appears as **interrupted** after the next start, and the **Not finished** panel in Experiments offers **Re-run**. LSTM, BiLSTM and CNN-BiLSTM runs also save a checkpoint after every epoch: if such a run is interrupted, fails or is cancelled, **Resume** in the *Not finished* panel continues from the last finished epoch and ends with exactly the same result as an uninterrupted run (tested on CPU; GPU training may differ slightly). A checkpoint from a different configuration is ignored, finished runs delete their checkpoints, and checkpoints are read with PyTorch's tensors-only loader. Other models, including transformer fine-tuning, are not covered yet and restart from the beginning with **Re-run**. Unreadable run files are skipped instead of breaking the history.

## Research capsules

In **Experiments**, tick runs and choose **Export capsule**: one zip with every spec, seed, result, the software environment, dataset fingerprints (hashes), a results table and a runnable notebook. Data is not included. To check a capsule, import it under **Research capsules**, pick your copy of the dataset (a tick shows when its hash matches the original), and click **Verify**. The run is repeated and compared with the original: *reproduced exactly*, *within 0.01* (with the environment differences that may explain it) or *not reproduced*. Only `manifest.json` is read from an imported capsule, and nothing is extracted to disk.

## Data exploration

**Datasets > Explore data** analyses any registered dataset and lists findings first: class imbalance, tiny classes, duplicates and conflicting labels, words that appear in only one class (possible artefacts), very short or long texts, constant or near-duplicate columns, columns that almost equal the label (possible leakage), extreme values, blank images and lighting differences between classes. Charts and samples follow: text-length histogram and top words per class, label correlations, or image thumbnails. Findings are heuristics: they point at things to check and do not prove a problem.

## Plugins

**Settings > Plugins** installs a Python file that adds preprocessing, feature, augmentation or model steps (see the template there). Steps appear in the workflow as `x_<id>`; a feature plugin may return plain lists. **A plugin is ordinary code with full access to your computer**: it is installed only by you, after an explicit confirmation, and is never installed from a capsule or a paper. Plugins that fail to load are rejected, and a plugin cannot replace an existing step. Capsules that use plugins include the plugin source for you to read and record its checksum; verifying refuses to run if the plugin is missing or has changed. Exported notebooks include the code of any plugin a run used, in its own cell with a warning to read it first, and an exported notebook is tested by executing it outside the app. If a plugin was removed after the run, the notebook says so instead of failing silently.

## Next-experiment advisor

Select a finished run in **Experiments** to see **Suggested next experiments**: for example cross-validation when the score interval is wide, grid search when defaults were used, character n-grams for text, the next model up, an investigation prompt for a weak class, and a warning when test items also appear in training. Each suggestion shows the evidence from your run and its likely cost. **Nothing starts until you press Approve and run**, and a suggested run is linked to its parent. The rules are deterministic guidance to test; they do not promise improvement, and they do not use the assistant model.

## Moving datasets between computers

In **Datasets**, **Export** saves a registered dataset as one `.eliza-dataset.npz` file, and **Import dataset file** registers it on another computer. The file holds plain arrays and a fingerprint; on import the fingerprint is recomputed, and files that were edited or damaged, or that contain pickled objects, are refused. An identical dataset that is already registered is reused, so capsule verification still matches.

## Deploying a model

In **Models**, **Deploy package** downloads a zip with the model, the code it needs, a small prediction server (`serve.py`), a Dockerfile, requirements and a README. Unzip, `pip install -r requirements.txt`, and run `python -m uvicorn serve:app`; send `{"texts": [...]}` (or `rows`, `records`, `images`) to `/predict`. Set `ELIZA_API_KEY` to require an `X-API-Key` header (the Docker image refuses to start without it). Plugins used by the model are bundled. The model file is still a pickle, so run only packages you built yourself; put the server behind HTTPS before exposing it. The package also serves `/drift`, which compares recent text length, unfamiliar-word share, image brightness or column means, and the predicted class mix against the training data (30+ predictions needed; summary numbers are kept in memory only and reset on restart). It flags input shift, not wrong predictions. To measure real accuracy, `/predict` returns an id per prediction; send the true labels later to `/feedback` and read `/performance` (accuracy, macro-F1 with a 95% interval, and a verdict against the research result; 30+ labels, in memory only).

## Python packages

**Settings > Python packages** checks every package in `requirements.txt` (plus PyTorch) against what is installed, marks anything missing or at an unusable version, and **Download lock file** saves the exact installed versions in `requirements.txt` form for reproducing the environment. It cannot install or repair packages itself: it tells you to reinstall the Python engine or run `pip install -r requirements.txt`. Capsule verification already reports environment differences from the original run.

## Resource monitor

The top bar shows live CPU, memory, NVIDIA GPU (read through `nvidia-smi`, so other GPUs are not shown) and free disk space for your data folder, refreshed every 3 seconds while the window is visible. It warns when memory is over 90% full or less than 2 GB is free where data and models are saved. Each run also records its peak process memory (and peak GPU memory when CUDA is used), shown in the run details. The readings describe this computer, not a single run, and CPU load includes other programs.

## Performance

The experiment list opens only the 300 most recently used runs (a **show 300 more** button appears when there are more), so the history stays quick with thousands of runs; with 3,000 runs on disk the list request dropped from about 2 s and 7 MB to about 0.1 s and 0.6 MB (see `tests/scale_test.py`). Run files are parsed once per change, and exports such as *Export capsule* with nothing ticked still include every finished run. Per-run training speed depends on your data and model and has not been benchmarked here.

## Accessibility

An automated axe-core audit (`tests/a11y_audit.py`) of every tab in light and dark mode, the node settings, the command palette and a selected model currently reports no violations. Inputs have accessible names, a page heading is exposed for each tab, the command palette is a labelled dialog, and drag-and-drop always has a click alternative. Automated checks catch only part of what matters: screen-reader and keyboard walkthroughs by real users are still needed.

## Reproducing a notebook

Select an imported notebook and use **Reproduce in ELIZA Lab**: **Build workflow from code** maps the notebook's libraries and calls (for example `TfidfVectorizer`, `LogisticRegression(C=10)`, `cv=5`) to workflow steps, each with the code it came from. Add your dataset, run it, then **Find reported results** reads the metrics the notebook recorded (training-set scores are skipped) and **Compare** scores your run against them. Without an assistant model the mapping is pattern matching and covers common scikit-learn and Keras names only; models and steps the app does not have are listed as not reproduced. A comparison is only fair on the same data and split as the notebook.

## First-run guide

The first time you open the app, an 11-step spotlight tour highlights the real parts of the screen (research area, sidebar, data, pipeline steps, canvas, Run, results, assistant, Ctrl+K). Use the buttons or the ← → keys; Esc leaves. A **Getting started** checklist in the corner then tracks six first steps (add a dataset, choose it in the workflow, run, read results, create a project, ask the assistant), can be collapsed or closed for good, and **Settings > Show welcome tour** replays everything.

## Free AI providers (no model download)

One setting, **Settings > Assistant**, drives every AI feature: the assistant, RAG answers, paper-to-flow, notebook reproduction and claim extraction. Presets, checked against public documentation in December 2026:

| Preset | What you need | Notes |
|---|---|---|
| Groq: Qwen | free key from console.groq.com | at last check Qwen3.8 27B and gpt-oss-120b were free (about 30 requests/min); the older Llama model this app used to preset was retired |
| OpenRouter: free Qwen / any free model | free key from openrouter.ai | free models are rate limited and change often |
| Google Gemini | free key from aistudio.google.com | `gemini-flash-latest` alias; also offers embeddings for RAG; free-tier prompts may be used by Google |
| Alibaba Cloud Model Studio | key (free trial quota may apply) | Qwen from its makers |
| Hugging Face Inference Providers | access token | many open models incl. Qwen; credits depend on your account |
| Unsloth Studio / Desktop | install it, load a model, create an `sk-unsloth-` key | runs on your computer (one-time model download); serves chat and embeddings through an OpenAI-compatible API on `http://localhost:8888/v1` |
| Ollama, LM Studio | install and load a model | local |

Free model names change quickly, so press **Refresh model list**: the app asks the provider what exists right now, shows chat models only, lists Qwen and free models first (free is read from the provider's pricing, or `:free` names), and can filter to Qwen. Qwen3-style `<think>` reasoning blocks are removed from answers. A saved key is only ever sent to the address it was saved for. Free tiers can log or train on prompts, so do not send private data; papers, notebooks and RAG passages are sent to the provider you choose. RAG embeddings need a provider with an embeddings endpoint (Gemini, Unsloth, OpenAI-style); Groq has none, and local TF-IDF needs no provider. Fine-tuning with Unsloth (LoRA/QLoRA) is not built into this app: train in Unsloth Studio, serve the result there, and connect it here. These providers were tested against fake servers, not live accounts.

## Assistant

The assistant panel offers clickable **Try asking** suggestions that match your research area and your progress (for example *How do I get started?* before you have data, *Explain my results* once you have runs). It understands model, preprocessing and feature names (including LSTM, stacking, voting and the other newer models), settings such as "C=10", "3 epochs", "batch size 16" or "300 trees", cross-validation, seeds, grid or random search, and answers "what should I try next?" from the app's advisor. Changes appear on the canvas with an **Undo changes** button, and **a run only starts when you press Run now** (a warning appears for transformer models). If you use a language model (an OpenAI-compatible endpoint or Ollama), its replies are validated against the app's own catalog, so invented steps are dropped; a JSON answer wrapped in text or code fences is still understood, and if the model is unreachable or rejects your key the assistant says so and falls back to built-in mode. These paths are tested against fake servers over HTTP, not against live providers.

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
# ... and the other tests/*_test.py scripts; the release workflow runs all of them (PyTorch-dependent ones skip if PyTorch is missing)
```

Browser tests (not run on releases): `tests/e2e_journey.py` walks the main user journey in a real browser and `tests/a11y_audit.py` runs an accessibility audit; both are described at the top of each file, and the **Browser tests (manual)** workflow in the Actions tab runs them. That workflow file is untested, so expect to adjust it on first use.

The end-to-end smoke test covers hold-out, caching, k-fold, seeds, ablation, learning curves and run comparison. It needs no GPU or PyTorch (the transformer path uses a stub).

## Extending

Add a function to the registries in `backend/engine.py` (preprocess, features or models). It appears in the UI automatically, together with its help text and parameters.

## Contributing

Contributions are welcome — code, docs, bug reports and feature ideas. Fork the repo, create a branch, make sure the scripts in `tests/` pass, and open a pull request.

## Security

The local API listens on 127.0.0.1 only and rejects any request whose `Origin` is not the app (blocking cross-site requests) or whose `Host` is not `127.0.0.1`, `localhost` or `[::1]` (blocking DNS-rebinding pages that try to read your data through the browser). Other programs running as you on the same computer are not blocked, since they can read your files anyway; this protects against websites.

The assistant API key is kept in the operating system credential store (Windows Credential Manager) when one is available; an older plain-text key is moved there automatically. If no store exists, it falls back to a file readable only by you. Saved models record a SHA-256 checksum and are refused if the file changes, which catches corruption and tampering. Datasets are now stored as plain-array `.npz` files read without pickle, so a dataset file cannot run code; datasets saved by older versions are converted automatically the first time they are opened. This is not a safe format for models: model files are still Python pickles, so only load models you created yourself, and do not copy in models from other people.

Saved models are Python pickles: **only load models you created or trust.** If you find a vulnerability, please report it privately to the maintainer instead of opening a public issue.

## License

[MIT](LICENSE) © 2026 Debashish Chakraborty

---

<div align="center">

If ELIZA Lab helps your research, please consider giving the repo a ⭐ — it helps others discover the project!

[Report Bug](https://github.com/YOUR-USERNAME/eliza-lab/issues) · [Request Feature](https://github.com/YOUR-USERNAME/eliza-lab/issues)

</div>
