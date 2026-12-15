# Agentic AI Framework for Early Sepsis Detection and Clinical Decision Support

Proof-of-concept five-agent pipeline combining three natural language processing (NLP) methods for end-to-end sepsis detection and clinical decision support, evaluated on fully synthetic electronic health record (EHR) data. No real patient data were accessed or used at any stage.

This repository accompanies the manuscript: *An agentic artificial intelligence framework for early sepsis detection and clinical decision support using natural language processing and synthetic electronic health record data* (Vidit Jain, Rutgers University).

## Architecture

Orchestrated with LangGraph as a stateful directed acyclic graph with conditional routing — downstream agents activate only when the sepsis risk score is ≥ 2, so LLM inference is incurred only on alert.

1. **Perceptor Agent** — three NLP methods: LOINC-coded named entity recognition on structured vital signs (8867-4 heart rate, 9279-1 respiratory rate, 8310-5 temperature, 32693-4 lactate); Sepsis-3 threshold pattern matching (weighted risk score, alert at ≥ 2); and MedCAT free-text entity extraction from clinical notes (UMLS CUIs), with a deterministic keyword fallback.
2. **Planner Agent** — retrieval-augmented generation over `sepsis_guidelines.txt` with a locally running Ollama/Gemma LLM, generating Hour-1 Sepsis Bundle orders as structured JSON, with a deterministic parse-failure fallback.
3. **Executor Agent** — simulated FHIR R4 order placement with order IDs and status logging.
4. **Verifier Agent** — SHAP-proxy feature importance (normalized absolute deviation from clinical baselines; scores sum to 1.0 per encounter).
5. **Evaluator Agent** — LLM-as-a-Judge scoring of the generated treatment plan against entities extracted from the clinical note (0–100, Low/Medium/High alignment).

## Data

A synthetic cohort of 200 patients and 629 encounters (random seed 42), generated programmatically (`generate_synthetic_data.py`) to mirror the MIMIC-IV CHARTEVENTS/LABEVENTS schema, then harmonized into patient-centric JSON (`harmonize_data.py`). Each encounter carries four LOINC-coded vital signs and a synthetic clinical note.

## Results (synthetic cohort)

- Sepsis alerts: 304 of 629 encounters (48.3%)
- AUROC 0.989, AUPRC 0.977, expected calibration error 0.053
- All four Hour-1 Bundle orders generated in every alerted encounter
- Dominant SHAP-proxy feature: heart rate (mean importance 0.723)
- LLM-as-a-Judge scores 40–85/100, sensitive to clinical note specificity
- Mean latency: 3.86 s (alert path), 0.10 s (non-alert path); latency is simulated

**Interpretation caveat:** these metrics measure internal consistency within a controlled synthetic environment, not clinical performance. The same Sepsis-3 thresholds embedded in the data generator are used by the Perceptor for detection (circular validation). Validation on credentialed real-world data (e.g., MIMIC-IV) is the planned next step. This is a research proof of concept, not a clinical tool.

## Usage

Prerequisites: Python 3.9+, Ollama running locally with the `gemma` model.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
python medcat_setup.py          # generate the local MedCAT concept database
ollama pull gemma

python3 generate_synthetic_data.py
python3 harmonize_data.py
python3 orchestrator.py
python3 evaluate.py
```

## AI assistance disclosure

Pipeline code was generated with AI assistance (Claude, Anthropic) under the author's direction; the author designed the system architecture and clinical specifications and reviewed, tested, and debugged all generated code, as declared in the manuscript.

## Contact

Vidit Jain, Department of Health Informatics, Rutgers University — vidit.jain@rutgers.edu — ORCID 0009-0004-8654-4435
