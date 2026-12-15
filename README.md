# xCARE: Topology-Aware Continual LoRA for Concept Drift Mitigation (Journal Extension)

Official implementation, data and experimental results for the paper submitted to the *Journal of Educational Data Mining* (JEDM).

> **Paper:** *<full title>* — <authors>, <year>. <DOI or preprint link once available>

## Core contribution: the Memory Sanctuary mechanism

The Memory Sanctuary is designed to reduce catastrophic forgetting when a knowledge-tracing model is adapted to a concept drift. It combines three components:

- **Functional distillation**: a KL-divergence term computed on a learner-disjoint retention split (`H_retain`).
- **Stratified replay**: a replay buffer sampled from the pre-drift distribution.
- **Asymmetric early stopping**: a quadratic penalty that balances stability (retention) and plasticity (post-drift accuracy).

**Key result.** Over 15 seeds, the Memory Sanctuary reduces Backward Transfer (BWT) loss to `-8.85 ± 1.72` points (`-0.98` with asymmetric early stopping), compared with `-22.4` for standard unconstrained LoRA, while keeping strong post-drift performance.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── code/             Notebook(s): data loading, Memory Sanctuary training, Pareto sweep, RAG evaluation
├── aura_tutor_app/   Streamlit app of the AuraTutor decision-support system (Phase 3)
├── data/             Pretrained weights, feature metadata, RAG annotations (large files: see below)
├── results/          results_long.csv, paired_tests.csv, predictions.pkl
└── manuscript/       LaTeX source and generated figures
```

| Folder | Content |
|---|---|
| `code/` | `xCARE_Official_Implementation_v3.ipynb`, the full pipeline. |
| `aura_tutor_app/` | Streamlit application. See `aura_tutor_app/README.md` to run it. |
| `data/` | `reliable_xlstm_model.pth`, `model_features.json`, RAG annotations. |
| `results/` | Per-seed metrics (`results_long.csv`), statistical tests (`paired_tests.csv`), raw predictions (`predictions.pkl`). |
| `manuscript/` | LaTeX source and figures. |

## Quick start

1. Clone the repository.
2. Install the dependencies: `pip install -r requirements.txt`.
3. Download the large data files (next section) and place them in `data/`.
4. Open `code/xCARE_Official_Implementation_v3.ipynb` in Google Colab or JupyterLab.
   If you run it locally, set `CFG["DRIVE_DIR"]` at the top of the notebook to the path of this repository's `data/` folder.
5. Run all cells in order. The notebook has a checkpointing mechanism (`RESILIENT RUN`) that resumes training automatically after an interruption.

The Groq API key used by the RAG evaluation is read from the `GROQ_API_KEY` environment variable (or Colab secret). It is never stored in the repository.

## Main results (held-out test, 15 seeds)

| Quantity | Value |
|---|---|
| Sudden drift, accuracy | 0.717 ± 0.028 |
| Sudden drift, AUC-ROC | 0.820 ± 0.015 |
| Memory retention (BWT), Memory Sanctuary | -8.85 ± 1.72 |
| Memory retention (BWT), standard full fine-tuning | -11.69 |
| Trainable parameters | 9,504 (56 % fewer than full fine-tuning) |

All values can be recomputed from `results/results_long.csv`. Statistical tests (paired, per seed) are in `results/paired_tests.csv`.

## Large data files

GitHub's size limits prevent hosting the pre-processed tensors (`.pt`) and `train_block.csv` in this repository. Download the files below and place them in `data/`:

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

## Data and ethics

The benchmark is the public ASSISTments 2009–2010 dataset (`<license / source URL>`). Pilot-study data (learners, TAM/SUS questionnaires) are released only in anonymised or aggregated form.

## Citation

```bibtex
@article{loussaief2026xcare,
  title   = {<full title>},
  author  = {Loussaief, Wissal and Yanes, Nacim},
  journal = {Journal of Educational Data Mining},
  year    = {2026}
}
```

## License

See [`LICENSE`](LICENSE).

## 📥 Large Data Files (Tensors & Train Block)
Due to GitHub's file size limits, the large pre-processed tensors (`.pt`) and the `train_block.csv` are not hosted directly in this repository. You can download them from our public Google Drive folder:

👉 **[Download Tensors and Train Block from Google Drive](https://drive.google.com/file/d/1FHgAZrWVuf0zgrzWn5Ilh5434lwXu5eU/view?usp=sharing, https://drive.google.com/file/d/1ZDLq3DxTpY9XZTLWFjcIltkH5_Czim8E/view?usp=sharing, https://drive.google.com/file/d/1_ZV7VG17pRjhiPsEt_SDo9K4Gy9Jjf0p/view?usp=sharing, https://drive.google.com/file/d/1azZFLjZi81GycjnBhV8UyA1Vl9-V8lKM/view?usp=sharing, https://drive.google.com/file/d/1cEqsTQ5oTZzvbUMgSjoeLJ9T2uIPDL88/view?usp=sharing, https://drive.google.com/file/d/1dIfS3Lvmx9CeYmgOND98tZ6-6OetynMs/view?usp=sharing, https://drive.google.com/file/d/1goyXEXMtH_qlHffIXQ5S_lg6ia3ASI9s/view?usp=sharing)**

*Once downloaded, place these files inside the `data/` folder of this repository before running the notebook.*
