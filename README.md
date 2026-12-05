# RadAgent

Agentic decision-support system for chest X-ray analysis (CNN + NLP + MCP). MSc project, Thème 3: *Développement d'un système agentique d'aide à l'analyse d'images médicales*.

> **Decision support only — not a medical diagnosis.**
> RadAgent is an experimental prototype, not an autonomous diagnostic system.

![Architecture](docs/radagent_architecture.png)

## What it does

| Requirement | How RadAgent covers it |
|---|---|
| Analyse a medical image | DenseNet-121 (ImageNet weights) fine-tuned on Indiana frontal X-rays, Platt-calibrated on validation; second opinion from a ResNet-18 trained on NIH ChestX-ray14 |
| Identify a pathology | Calibrated probabilities for Cardiomegaly, Effusion, Atelectasis, Lung Opacity (DenseNet-121 fine-tuned on Indiana) |
| Analyse a medical text | LLM extraction (Groq, `ml/text_nlp.py`): entities located verbatim in the text, negation, a status per class |
| Access resources via MCP | 3 MCP servers: `vision-server`, `patient-server`, `knowledge-server` (PubMed, ICD-10, guidelines) |
| Combine the results | Log-odds fusion + image/text conflict detection + critic with abstention |
| Explain the result | Grad-CAM heatmaps, highlighted text evidence, PubMed citations, structured report |

## Repository layout

```
ml/            Person A — models (vision.py, text_nlp.py, labels.py, artifacts/)
eval/          Person A — calibration, evaluation, figures
scripts/       Person A — text cache, gold set, demo-case finder
servers/       Person B — MCP servers (MCP SDK v2)
agents/        Person B — LangGraph state, agents, fusion, critic, explainer
app/           Person B — Streamlit app
data/          splits.csv, preds_image.csv, text_cache.json, icd10.csv, demo/ (no raw dataset in git)
results/       metrics.csv, metrics.json, ablation.md, test_cases.csv; nih_resnet18/ (second-opinion model)
report/figures/ evaluation figures (300 dpi)
notebooks/     RadAgent_Indiana_finetune.ipynb (image model training, Kaggle)
examples/      3 complete valid outputs (agreement, conflict, abstention)
tests/         contract tests
docs/          plan, Person A guide, architecture diagram
contracts.md   the data contract (contracts.py = the same rules, executable)
```

## Data contract

Every JSON exchanged between components is defined in [`contracts.md`](contracts.md) and enforced by [`contracts.py`](contracts.py).

```bash
python -m pytest tests/test_contracts.py -q
RUN_ML_TESTS=1 python -m pytest tests/test_contracts.py -q   # also checks ml/vision.py and ml/text_nlp.py
```

Never change a field alone: agree first, update both files in the same pull request, and bump `CONTRACT_VERSION`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows
source .venv/bin/activate              # macOS / Linux
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                   # then fill in your Groq key and model names
```

## Run

```bash
python -m servers.warm_cache        # once, online: PubMed cache for the offline demo
streamlit run app/streamlit_app.py  # the app (demo cases in the sidebar)
python -m agents.graph              # the 3 example cases in the terminal, checked against the contract
python -m pytest tests -q           # all tests
```

The report is written by the LLM (Groq) when `GROQ_API_KEY` is set in `.env`, with a deterministic template as fallback. The text agent reads `data/text_cache.json` first (the analyses used in the evaluation), then calls Groq; without a key it falls back to the demo placeholder. With `GEMINI_API_KEY` set, a second LLM from another vendor (Gemini) checks every sentence of the LLM report against the evidence and removes unsupported ones (`agents/judge.py`); without it the step is skipped. The *Second opinion (NIH model)* tab runs Ahmed's ResNet-18 on demand; it never changes the findings, the decision or the report.

### Run it in the browser (GitHub Codespaces)

On the repo page: **Code → Codespaces → Create codespace on main**. Everything installs automatically (≈ 3–5 min the first time). Then, in the codespace terminal:

```bash
python -m pytest tests -q
streamlit run app/streamlit_app.py --server.enableXsrfProtection false
```

The app opens in a new tab (port 8501). For the LLM report writer, add `GROQ_API_KEY` and `GROQ_MODEL` once at github.com/settings/codespaces → *Secrets* (grant access to this repo). They become environment variables in every codespace.

## Evaluation (reproduces every number in the report)

```bash
python -m scripts.build_text_cache   # once, needs GROQ_API_KEY: LLM text agent on val + test indications -> data/text_cache.json
python -m eval.calibrate             # VALIDATION only: Platt calibration, thresholds, fusion weight beta
python -m eval.run_eval              # TEST split, frozen artifacts -> results/metrics.csv, metrics.json, ablation.md
python -m eval.make_figures          # report/figures/*.png
python -m eval.gradcam_gallery --images <Indiana images_normalized folder>   # needs the PNGs + torch
python -m scripts.find_demo_cases    # demo candidates from the test split -> results/demo_candidates.md
```

Image model on the test split (738 studies, one frontal image each, used once):

| Class | Positives | AUC (95% bootstrap CI) |
|---|---|---|
| Cardiomegaly | 71 | 0.929 (0.904–0.952) |
| Effusion | 28 | 0.929 (0.890–0.962) |
| Atelectasis | 58 | 0.798 (0.731–0.854) |
| Lung Opacity | 74 | 0.774 (0.716–0.826) |

Macro AUC 0.858. Calibration lowers the expected calibration error from 0.095–0.220 (raw) to 0.012–0.025.
Nodule was dropped by the cut rule (validation AUC 0.564 < 0.65). Text-only and fused results appear in
`results/ablation.md` once the text cache is built.

## Team

| Role | Person | Owns |
|---|---|---|
| A — Perception & ML | Ahmed Amokrane ([@ahmed-amo](https://github.com/ahmed-amo)) | `ml/`, `eval/`, `scripts/`, A's data files |
| B — Agentic & Platform | Mohammed Yassine Sekhri ([@yacine-svg](https://github.com/yacine-svg)) | `agents/`, `servers/`, `app/`, B's data files |

**Rules for both of us and for any AI assistant: [`AGENTS.md`](AGENTS.md).** Cursor loads them automatically (`.cursor/rules/radagent.mdc`); for ChatGPT or Claude chats, upload `AGENTS.md` + `contracts.md` at the start of the conversation.

## Team workflow

- One branch per block (`a2-vision`, `b2-knowledge-server`), merged into `main` through a pull request.
- `main` must always run.
- Never commit `.env`, API keys or the raw dataset.
- Plan and day-by-day schedule: [`docs/RadAgent_2-week_plan.pdf`](docs/RadAgent_2-week_plan.pdf)
- Person A step-by-step guide: [`docs/RadAgent_PersonA_beginner_guide.pdf`](docs/RadAgent_PersonA_beginner_guide.pdf)

## Data

Indiana University Chest X-ray collection (Open-i). Download it on Kaggle (`raddar/chest-xrays-indiana-university`); it is not stored in this repository.
