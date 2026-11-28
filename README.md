# Not a Textbook Patient — Sequential-Diagnosis Simulator

Does an AI doctor still get the diagnosis right when the patient is **not a textbook patient**?

This project is a fully local, open-weight **sequential-diagnosis simulator** (in the spirit of
[SDBench / MAI-DxO](https://arxiv.org/abs/2506.22405)). A doctor agent has to interview a simulated patient, ask for
an examination, order tests, and then commit to a diagnosis. The patient speaks in one of **six communication
personas**:

| Persona | Behaviour |
|---|---|
| Cooperative | clear and direct (the "textbook patient") |
| Limited English | short, simple, ungrammatical sentences |
| Poor recall | cannot remember conditions, medications or dates |
| Confused | tangential, mixes up the order of events |
| Anxious-verbose | long worried answers that bury the key facts |
| Stoic | minimises symptoms |

Doctor agents compared: **instant answer** (opening complaint only), **full vignette**, a **single sequential agent**
and a **MAI-DxO-style virtual panel** (Hypothesis, Challenger, Test-Chooser, Stewardship and Checklist), plus role
ablations.

## Key results (1,436 simulated encounters, ≈49 h on a laptop)

- Gathering information step by step beat the static vignette: 37 % (single agent) and 33 % (panel) top-1 vs 27 %.
  Part of this comes from the diagnosis-aware gatekeeper, which invents results for tests the case report never
  mentions.
- Difficult personas tended to lower accuracy (limited English −10 pts, poor recall −11 pts over 79 paired patients),
  but no persona effect was statistically significant.
- **Diagnostic overshadowing:** from the opening complaint alone, anxious patients received a psychiatric diagnosis for
  an organic disease in 20 % of cases (0 % for cooperative patients). Asking questions reduced this to 0–7 %.
- The panel matched the single agent at **17 % lower cost**. Removing the Challenger hurt accuracy; removing
  Stewardship raised cost.
- On DDXPlus, a classifier given only the evidence the agent elicited was right 82–100 % of the time, while the LLM was
  right 41–61 %. Reasoning, not information gathering, was the bottleneck.

The full analysis is in [`high_risk_sequential_diagnosis.ipynb`](high_risk_sequential_diagnosis.ipynb), and a summary
is in the slides ([`high_risk_slides.pdf`](high_risk_slides.pdf)).

## Data (public, no new dataset created)

| Dataset | Description | Licence |
|---|---|---|
| [MedCaseReasoning](https://huggingface.co/datasets/zou-lab/MedCaseReasoning) (Wu et al., 2025) | Real, de-identified case reports from the PubMed Central Open Access Subset, with the authors' final diagnosis. 30 cases used. | CC-BY 4.0 |
| [DDXPlus](https://github.com/mila-iqia/ddxplus) (Fansi Tchango et al., NeurIPS 2022) | Existing synthetic patients covering 49 pathologies. 49 patients used, one per pathology. | CC-BY |

The structured cases used in the experiments are already in `data/processed/`. To re-download the raw files:

```bash
mkdir -p data/raw && cd data/raw
curl -L -o mcr_test.parquet https://huggingface.co/datasets/zou-lab/MedCaseReasoning/resolve/main/data/test-00000-of-00001.parquet
curl -L -o release_evidences.json  https://ndownloader.figshare.com/files/40278013
curl -L -o release_conditions.json https://ndownloader.figshare.com/files/62561569
curl -L -o release_test_patients.zip     https://ndownloader.figshare.com/files/40278016 && unzip -o release_test_patients.zip
curl -L -o release_validate_patients.zip https://ndownloader.figshare.com/files/40278022 && unzip -o release_validate_patients.zip
```

## Setup

1. Python 3.11 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
2. [Ollama](https://ollama.com) with these models:
   ```bash
   ollama pull gemma4:12b-it-q4_K_M   # environment: patient, gatekeeper, judge
   ollama pull qwen3.5:9b-q4_K_M      # main doctor
   ollama pull qwen2.5:7b-instruct    # older-generation doctor
   ```
   The scripts start Ollama with settings tested on a 36 GB Apple M3 Pro: two models loaded, a 4k context, a q8 KV
   cache, and the prompt cache capped at 512 MB (see `resume.sh`).

## How to run

```bash
./resume.sh                 # start Ollama + the full experiment queue (resumable), then the post-hoc audits
./status.sh                 # progress, memory pressure, episode counts
./pause.sh --stop-ollama    # pause everything and free memory; ./resume.sh continues where it stopped
```

Single conditions can also be run directly, for example:

```bash
python -m src.run --exp demo --bed mcr --doctors single panel --models qwen3.5-9b --personas neutral stoic --n 5
```

Every finished encounter is appended to `results/<exp>.jsonl`. Re-running a command skips encounters that are already
finished.

## Repository structure

```
src/
  llm.py        Ollama wrapper (JSON-schema outputs, retries, call statistics)
  cases.py      MedCaseReasoning loading, case structuring and quality checks
  ddxplus.py    DDXPlus patient facts + information probe (logistic regression)
  personas.py   six patient communication personas
  env.py        patient agent and gatekeeper
  doctors.py    instant / full-vignette / single-agent / virtual-panel doctors
  costs.py      $300 per visit + CPT-family test prices
  judge.py      LLM judge (SDBench 5-point rubric + strict rules)
  run.py        resumable experiment runner with memory and Ollama guards
  simcheck.py   simulator audits and error taxonomy
  post.py       re-judging, audits, judge-validation sheet
  analysis.py   metrics, bootstrap CIs, paired tests
  figures.py    figures
data/processed/ structured evaluation cases (MedCaseReasoning + DDXPlus)
results/        all encounter logs, audits and judge outputs
figs/           figures used in the notebook
high_risk_sequential_diagnosis.ipynb   executed analysis notebook
high_risk_slides.pptx / .pdf           presentation
```

## Limitations

The samples are small (30 + 49 patients, one seed). The same model plays the patient, the gatekeeper and the judge.
No clinician validated the judge or the simulator. The patient uses temperature 0.2 for the cooperative persona and
0.7 for the others. The diagnosis-aware gatekeeper can add hints that the published case did not contain.

## Acknowledgements

Thanks to the creators of MedCaseReasoning and DDXPlus for releasing their datasets under CC-BY licences, and to the
authors of the underlying open-access case reports. The simulator design follows the SDBench / MAI Diagnostic
Orchestrator protocol (Nori et al., 2025) and the persona framework of PatientSim (Kyung et al., 2025).
