# Customer Churn Prediction on Telco Customer Churn

[Español](README.md) · **English**

![Lost signal: Telco Customer Churn, Jupyter Book edition](https://raw.githubusercontent.com/Nataly-Cardenas/Nataly-Cardenas/main/assets/proyectos/telco-jupyter-book-en.svg)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-0601AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter Book](https://img.shields.io/badge/Jupyter_Book-0.15-2044FA?style=for-the-badge&logo=jupyter&logoColor=white)](https://nataly-cardenas.github.io/Telco_Churn_JBook/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-776EFE?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24268653.svg)](https://doi.org/10.5281/zenodo.24268653)
[![MIT License](https://img.shields.io/badge/License-MIT-776EFE?style=for-the-badge)](LICENSE)

This repository gathers the Machine Learning project on customer churn at a telecommunications company, developed for the
Data Visualization and Machine Learning course at Universidad del Norte. It contains the data, the notebooks, the saved
results of every experiment and the Jupyter Book that presents them.

*The book, notebooks and papers are in Spanish unless stated otherwise.*

**Permanent archive:** [doi.org/10.5281/zenodo.24268653](https://doi.org/10.5281/zenodo.24268653)

## The four editions of the project

| Edition | What you will find | Live | Code |
|---|---|---|---|
| **Jupyter Book** (this repository) | Experiments, our own model and the book in Python | [Open](https://nataly-cardenas.github.io/Telco_Churn_JBook/) | [Telco_Churn_JBook](https://github.com/Nataly-Cardenas/Telco_Churn_JBook) |
| **Bookdown** | The book, R edition | [Open](https://nataly-cardenas.github.io/Telco_Churn_Bookdown/) | [Telco_Churn_Bookdown](https://github.com/Nataly-Cardenas/Telco_Churn_Bookdown) |
| **Dash** | Python dashboard with live prediction | [Open](https://dash-telco-churn-ml.onrender.com/#inicio) | [Dash_Telco_Churn](https://github.com/Nataly-Cardenas/Dash_Telco_Churn) |
| **Shiny** | R dashboard with live prediction | [Open](https://z2nlvx-n0taly-c0rdenas.shinyapps.io/telco-churn/) | [Shiny_Telco_Churn](https://github.com/Nataly-Cardenas/Shiny_Telco_Churn) |

---

## About the project

IBM's public Telco Customer Churn dataset describes 7,043 customers in 21 columns: contracted services, account data,
demographics and whether the customer left the service in the last month (26.5% did). The goal is to identify the
customers at highest risk of churning and the associated factors, without producing too many false alarms. The work has
two stages.

**1. Comparison of reference models.** After an exploratory analysis done on the training set only and a leakage-free
preprocessing, 112 configurations were evaluated (7 models, 4 balancing techniques and 4 hyperparameter optimization
methods) with nested cross-validation. Random Forest and XGBoost with SMOTE reached the highest F1 for the churn class
(0.638), followed by logistic regression (0.634), with no statistically detectable differences between them. Contract
type, internet service and tenure are the most influential variables according to SHAP.

**2. Our own model: RegionalMAPEM.** It is a rule for combining calibrated classifiers with weights that change with the
region of the customer space. The weights are estimated by maximum a posteriori with EM and a Dirichlet prior towards the
global weights, with a proof of convergence to the global optimum. It was compared with 11 benchmarks under a
pre-registered protocol (5 × 5 nested validation, 223 comparisons with Holm correction and a hold-out evaluated only
once) on Telco and three additional datasets. The result is negative: it ties with the best benchmark, logistic
regression with splines (log-loss of 0.41127 versus 0.41130), beats 7 of the 11 benchmarks and does not meet the
definition of superiority. The ablation shows that on Telco the regions add nothing over the global weights.

---

## Book contents

| Chapter | File | Contents |
|---|---|---|
| Introduction | `intro.md` | Executive summary, problem, objectives, theoretical framework and data dictionary |
| Correction log | `01_correcciones.md` | Feedback on the previous deliverable, original model criteria and data leakage audit |
| Exploratory analysis | `EDA_.ipynb` | Data quality, 80/20 split, distributions, churn rates and association between variables |
| Preprocessing | `PREPROCESAMIENTO.ipynb` | Imputation, derived variables, encoding, scaling and logistic regression base model |
| Advanced modeling | `MODELADO_AVANZADO.ipynb` | The 112 configurations, statistical tests, calibration, multi-fidelity, computational cost and interpretability |
| 4. Literature and novelty | `04_literatura.ipynb` | Searches in institutional and open databases, citation search, related repositories and novelty statement |
| 5. Our own model | `MODELO_PROPIO.ipynb` | RegionalMAPEM formulation, EM derivation, proof, algorithm, complexity, implementation and pilots |
| 6. Statistical validation | `06_validacion.ipynb` | Protocol, budget fairness, hypothesis tests, ablation and superiority verdict |
| 7. Extended evaluation | `07_evaluacion_ampliada.ipynb` | Additional datasets, sensitivity, stability, noise, scalability, calibration, conformal prediction, errors and SHAP |
| 8. Dashboard | `08_dashboard.md` | Architecture, screenshots, artifacts, model card and deployment on Render |
| 9. Conclusions | `09_conclusiones.md` | Findings, verdict on novelty, implementation and superiority, limitations and future work |
| 10. Reproducibility | `10_reproducibilidad.ipynb` | Environment, seeds, search spaces, master experiment table, run times and bibliography |
| Appendix | `CODIGO_EXPERIMENTO.ipynb` | Exact code used to train the 112 configurations |
| Appendix | `paper.md` | Web version of the paper |
| Appendix | `README.md` | Repository guide (in Spanish) |

---

## Repository structure

```text
Telco_Churn_JBook/
│
├── intro.md, *.md, *.ipynb      # Book chapters (see the table above)
├── _config.yml, _toc.yml        # Book configuration and table of contents
├── references.bib               # Bibliography
├── style/                       # Book styles
├── Imagenes/                    # Logo, favicon and dashboard screenshots
├── paper/                       # Papers in PDF, LaTeX source, figures and tables
│
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Original data (IBM)
├── train_index.csv, test_index.csv       # 80/20 split (development and hold-out)
├── X_*_processed.csv, y_*.csv            # Processed sets from preprocessing
│
├── src/original_model.py        # RegionalMAPEM implementation (numpy and scipy, scikit-learn interface)
├── src/presentacion.py          # Table and figure formatting for the results chapters
├── tests/                       # Unit tests for the model and the statistical tests
├── complementos/                # Isotonic calibration, multi-fidelity and computational optimization
├── resultados_modelado/         # Saved results of the 112 configurations
├── experiments/                 # Protocol, scripts and results of our own model's evaluation
│
├── MODEL_CARD.md                # RegionalMAPEM model card
├── DATA_STATEMENT.md            # Data statement
├── CITATION.cff, LICENSE        # Citation and MIT license
├── requirements.txt             # Analysis dependencies (exact versions)
├── requirements-book.txt        # Dependencies to build the book
├── verificar_reproduccion.py    # Checks environment, data and saved artifacts
└── notebooks.sha256             # Notebook checksums
```

Inside `experiments/`:

| Folder or file | Contents |
|---|---|
| `protocolo.md` | Evaluation protocol, fixed with the Git tag `protocolo-v1` before the definitive experiments, with its deviations |
| `espacios.json`, `familia_holm.json` | Hyperparameter search spaces and the family of 223 comparisons |
| `datos/` | The three additional datasets (Iranian Churn, OpenML 40701 and KDDCup09) with their SHA-256 checksums |
| `confirmatorio/` | Scripts for nested validation, statistical analysis, robustness, hold-out and building chapters 6, 7 and 10 |
| `resultados/` | Versioned tables read by the chapters and tables sealed before opening the hold-out |
| `literatura/` | Search log, novelty matrix, citation search and repository review |
| `pilotos/` | Exploratory pilots prior to the protocol |

---

## Requirements and setup

Python 3.12 is required.

1. Clone the repository and enter the folder:

   ```bash
   git clone https://github.com/Nataly-Cardenas/Telco_Churn_JBook.git
   cd Telco_Churn_JBook
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

   With Anaconda or Miniconda, `conda create --name telco python=3.12 -y` and `conda activate telco` also work.

3. Install the dependencies at their exact versions:

   ```bash
   pip install -r requirements.txt
   ```

4. Check the environment and the saved results:

   ```bash
   python verificar_reproduccion.py
   ```

   The script compares the installed versions with `requirements.txt`, the SHA-256 checksums of the data with the training
   manifest, and the checksums of the artifacts of the experiment's 1,680 units. With `--rapida` it skips this last step.

---

## Reproducing the results

The book notebooks do not retrain models: they read the versioned results. To generate them again:

**First stage (112 configurations).** Run `EDA_.ipynb`, `PREPROCESAMIENTO.ipynb` and `MODELADO_AVANZADO.ipynb` in order.
The training code is in `CODIGO_EXPERIMENTO.ipynb` and the code of the complementary experiments in `complementos/`
(`python -m complementos.<module>`). Retraining everything from scratch takes several days on a laptop.

**Second stage (our own model).**

| Step | Command |
|---|---|
| Nested validation on the 4 datasets | `bash experiments/confirmatorio/correr_con_reintentos.sh 10` |
| Dashboard combinations, robustness and tenure shift | `bash experiments/confirmatorio/correr_etapas_post.sh 10` |
| Confirmatory analysis and seal before the hold-out | `python experiments/confirmatorio/analizar.py` and `python experiments/confirmatorio/sellar_pre_holdout.py` |
| Hold-out, final analysis, scalability and SHAP | `bash experiments/confirmatorio/correr_etapas_post.sh 10 final` |
| Book tables | `python experiments/confirmatorio/derivar_tablas_libro.py` |
| Chapters 6, 7 and 10 | `python experiments/confirmatorio/construir_capitulos.py` |

With fixed seeds, a new run produces the same numbers. The reproducibility chapter details the run times, the hardware and
how the seeds are derived.

**Unit tests.** `python -m pytest -v tests/` runs the tests for our own model and for the statistical tests; GitHub Actions
runs them on every push.

---

## Building the book

The book is published with the outputs saved in the notebooks: the build neither runs nor modifies them.

```bash
pip install -r requirements-book.txt
jupyter-book build .
```

The site is written to `_build/html/`; just open `_build/html/intro.html` in the browser. When the `main` branch is
updated, GitHub Actions builds the book, verifies the checksums in `notebooks.sha256` and publishes it to GitHub Pages.

---

## Related resources

- Interactive dashboard (Plotly Dash): [Dash_Telco_Churn_ML](https://github.com/lauraformore/Dash_Telco_Churn_ML)
- R version of the book (Bookdown): [Telco_Churn_Bookdown](https://github.com/Nataly-Cardenas/Telco_Churn_Bookdown)
- Model comparison paper: [`paper/paper.pdf`](paper/paper.pdf)
- Manuscript of the proposed model: [`paper/paper_regionalmapem.pdf`](paper/paper_regionalmapem.pdf)
- Dataset: [Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## How to cite

Rivera Figueredo, L. S. y Cárdenas Izaquita, N. A. (2026). *Predicción de abandono de clientes en Telco Customer Churn
y modelo RegionalMAPEM* (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24268653

The citation data are also in `CITATION.cff`. The code is distributed under the MIT license.

---

## Authors

- Laura S. Rivera Figueredo (`sriveral@uninorte.edu.co`)
- Natalý A. Cárdenas Izaquita (`nizaquita@uninorte.edu.co`)

Department of Mathematics, Physics and Data Science, Universidad del Norte, Barranquilla, Colombia.
