# xCARE: Continual LoRA Adaptation for Knowledge Tracing under Concept Drift

Official implementation, data and experimental results for the paper submitted to the *Journal of Educational Data Mining* (JEDM).

> **Paper:** *<full title>*, <authors>, <year>. <DOI or preprint link once available>

## Overview

xCARE adapts a pretrained xLSTM knowledge-tracing model to a detected concept drift with a low-rank adapter (LoRA) whose capacity is routed by the drift type (sudden, gradual, recurring). A decision-support layer (AuraTutor: retrieval-augmented agent and teacher dashboard) turns the diagnosis into remediation proposals for the teacher.

The experiments answer four questions:

1. Does the adapter restore predictive performance on learners never seen during adaptation?
2. How much does adaptation degrade the historical (pre-drift) behaviour (Backward Transfer, BWT), compared with full fine-tuning (FFT) and with replay?
3. What does adaptation change in the remediation decisions, and what happens when the drift detector makes errors (routing audit)?
4. How robust are the results across 15 random seeds?

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── code/
│   └── xCARE_experiments.ipynb
├── aura_tutor_app/
│   ├── teacher_dashboard.py     teacher-facing dashboard
│   ├── rag_engine.py            retrieval-augmented agent
│   ├── adaptation_engine.py     adaptation logic
│   ├── bridge_xcare.py          interface with the xCARE model
│   ├── inference.py             model inference
│   ├── missions.py              remediation missions
│   ├── evaluate_rag.py          RAG evaluation
│   ├── knowledge_base.json      remediation knowledge base
│   ├── model_features.json
│   └── secrets.toml.example     template for the API key (copy to secrets.toml)
├── data/
│   ├── reliable_xlstm_model.pth       pretrained base model (W0)
│   ├── baseline_block.csv             historical (pre-drift) block
│   ├── drift_block.csv                post-drift block
│   ├── drift_alert_snapshot_25.json   example drift diagnostic
│   └── model_features.json
└── results/                     outputs of the notebook and paper figures
```

## Quick start

1. Clone the repository and install the dependencies: `pip install -r requirements.txt`.
2. Download the large tensor files (see "Large data files") and place them in `data/`.
3. Open `code/xCARE_experiments.ipynb` in Google Colab or JupyterLab and run all cells in order.
   - On Colab, the notebook mounts Google Drive; set `DATA_DIR` in the first cell to your folder.
   - Locally, set the environment variables `XCARE_DATA_DIR` (default `../data/`) and `XCARE_RESULTS_DIR` (default `../results/`).
4. Step 4 (retrieval-augmented agent) needs a Groq API key in the `GROQ_API_KEY` environment variable (or a Colab secret). It is never stored in the repository.

All random seeds are fixed: `SEED = 42` for the main run and 15 seeds (`42, 100, 2026, 777, 999, 1234, 111, 222, 333, 444, 555, 666, 888, 7777, 8888`) for the statistical evaluations. Steps 11-bis and 12 resume automatically after a disconnection.

## Notebook steps

| Step | Content |
|---|---|
| 1-3 | Environment, seeds, base model (W0, frozen), ingestion of the drift diagnostic |
| 4 | Retrieval-augmented agent and teacher dashboard (human-in-the-loop, simulated validation) |
| 5-6 | LoRA router (rank / alpha / epochs / learning rate by drift type) and adaptation |
| 7 | Evaluation on never-seen learners (Accuracy, AUC-ROC, F1, RMSE); pilot-study statistics; TAM and SUS |
| 8 | Backward Transfer on the historical block |
| 9, 9-bis | Ablations: full fine-tuning; static LoRA (r = 16) |
| 10 | Sensitivity to the LoRA rank (15 seeds) |
| 11 | Gradual and recurring drift, 15 seeds, Wilcoxon test and Cohen's d |
| 11-bis | Corrected evaluation: temporal held-out split, original model reloaded, BWT, remediation decisions |
| 12 | Decision audit, detector-error routing, replay baseline, learner-level bootstrap |

## Results (`results/`)

| File | Content |
|---|---|
| `eval_corrigee_par_seed.csv` | Step 11-bis: per-seed held-out metrics, BWT and remediation decisions (original, LoRA, FFT) |
| `eval_corrigee_resume.csv` | Step 11-bis: mean and standard deviation over the 15 seeds |
| `exp12_audit_par_seed.csv` | Step 12: unneeded and missed remediations, per-learner change rates |
| `exp12_routage_resume.csv` | Step 12: accuracy and decision changes under detector errors (epsilon from 0 to 0.5) |
| `exp12_replay_resume.csv` | Step 12: LoRA, FFT and FFT with replay of historical sequences |
| `exp12_bootstrap.csv` | Step 12: 95 % confidence intervals (resampling of learners) |
| `exp12_params.csv` | Step 12: trainable parameters and storage reduction |
| `fig9_bwt_revised.pdf` | Paper figure: Backward Transfer |
| `fig_routing.pdf` | Paper figure: routing under detector errors |
| `predictions.pkl` | Raw per-seed predictions (Python pickle: load only from a trusted source) |

## Main results (held-out test, sudden drift, 15 seeds)

| Model | AUC-ROC | Accuracy | BWT (accuracy, points) |
|---|---|---|---|
| Original (no adaptation) | 0.633 | 0.580 | 0 |
| Continual-LoRA (r = 16) | 0.937 ± 0.008 | 0.865 ± 0.017 | -20.9 ± 1.9 |
| FFT, budget equal to LoRA | 0.943 ± 0.005 | 0.875 ± 0.009 | -20.4 ± 1.2 |
| FFT with replay (Step 12, half of the history) | 0.925 ± 0.010 | 0.850 ± 0.021 | -10.7 ± 2.1 |

- LoRA restores post-drift performance, but with the adapter kept active it forgets as much as full fine-tuning. Its advantages are storage (9,504 trainable parameters against 21,569 for a full copy, 55.9 % fewer) and the possibility of disabling the adapter to recover the original model exactly.
- Routing between the original model and the adapter protects stationary data when the drift detector is reliable; the accuracy lost when the detector errs is in `exp12_routage_resume.csv`.
- Gradual and recurring drifts (Step 11) and the rank sensitivity (Step 10) are printed by the notebook; see the paper for the tables.

## Data

The benchmark is the public ASSISTments 2009-2010 dataset (`<license / source URL>`). Pilot-study data (30 learners, TAM / SUS questionnaires) are released only in anonymised or aggregated form.

`data/drift_alert_snapshot_25.json` is an example of the diagnostic produced by the drift-detection module. The notebook reads `drift_alert.json` if present, otherwise this snapshot.

### Large data files

GitHub's size limits prevent hosting the tensors (`X_baseline_tensor.pt`, `y_baseline_tensor.pt`, `X_drift_tensor.pt`, `y_drift_tensor.pt`) and the other large files directly. Download them and place them in `data/`:

| # | File | Link |
|---|---|---|
| 1 | `<file name>` | [Download](https://drive.google.com/file/d/1FHgAZrWVuf0zgrzWn5Ilh5434lwXu5eU/view?usp=sharing) |
| 2 | `<file name>` | [Download](https://drive.google.com/file/d/1ZDLq3DxTpY9XZTLWFjcIltkH5_Czim8E/view?usp=sharing) |
| 3 | `<file name>` | [Download](https://drive.google.com/file/d/1_ZV7VG17pRjhiPsEt_SDo9K4Gy9Jjf0p/view?usp=sharing) |
| 4 | `<file name>` | [Download](https://drive.google.com/file/d/1azZFLjZi81GycjnBhV8UyA1Vl9-V8lKM/view?usp=sharing) |
| 5 | `<file name>` | [Download](https://drive.google.com/file/d/1cEqsTQ5oTZzvbUMgSjoeLJ9T2uIPDL88/view?usp=sharing) |
| 6 | `<file name>` | [Download](https://drive.google.com/file/d/1dIfS3Lvmx9CeYmgOND98tZ6-6OetynMs/view?usp=sharing) |
| 7 | `<file name>` | [Download](https://drive.google.com/file/d/1goyXEXMtH_qlHffIXQ5S_lg6ia3ASI9s/view?usp=sharing) |

A permanent archive (Zenodo DOI) will be added here: `<DOI>`.

## AuraTutor application

`aura_tutor_app/` contains the Streamlit prototype. To run it:

```
cp aura_tutor_app/secrets.toml.example aura_tutor_app/secrets.toml   # then add your API key
streamlit run aura_tutor_app/teacher_dashboard.py
```

`secrets.toml` is listed in `.gitignore` and must never be committed.

## License

See [`LICENSE`](LICENSE).
