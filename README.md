# CIND860

Sentiment classification on IMDb movie reviews with SHAP-based interpretability.
Models: Logistic Regression, Naive Bayes, Random Forest (TF-IDF), a BiLSTM with
GloVe embeddings, and DistilBERT.

## Getting started

### 1. Clone the repository

```sh
git clone https://github.com/murphy99/CIND860.git
cd CIND860
```

### 2. Get the dataset (not stored in git)

The raw data and GloVe embeddings are excluded from git (`data/*` in `.gitignore`).

**IMDb reviews.** Download `aclImdb_v1.tar.gz` from one of these sources (the
Stanford server is sometimes unreachable):

- https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
- https://huggingface.co/datasets/NolanChai/aclImdb_v1/blob/main/aclImdb_v1.tar.gz

Then extract it so that `data/aclImdb/` exists:

```sh
mkdir -p data
tar -xzf aclImdb_v1.tar.gz -C data
```

**Cleaned CSVs.** Build them from the raw reviews (about one minute):

```sh
Rscript scripts/build_imdb_csv.R
Rscript scripts/build_imdb_csv_binary.R
Rscript scripts/build_imdb_csv_stars.R
```

See [scripts/README.md](scripts/README.md) for what each script produces.

**GloVe embeddings** (for the BiLSTM) go in `data/glove/glove.6B.100d.txt`.

### 3. Set up Python environments

Two environments are needed because TensorFlow and the SHAP stack pin
incompatible NumPy versions:

- **`cind860`** (Python 3.12): pandas, scikit-learn, shap, matplotlib. Used for
  the sklearn models, SHAP, the Quarto documents, and the `cind860` Jupyter kernel.
  ```sh
  python3.12 -m venv ~/.virtualenvs/cind860
  ~/.virtualenvs/cind860/bin/pip install pandas numpy scikit-learn shap matplotlib ipykernel
  ~/.virtualenvs/cind860/bin/python -m ipykernel install --user --name cind860
  ```
- **`tf311`** (Python 3.11): TensorFlow 2.16.2, used only by the LSTM scripts in
  `scripts/`. It needs `numpy<2`, so it must stay separate from `cind860`.

The deep learning models were trained on Google Colab (GPU). See the notebook
section below.

### 4. Render the results document

```sh
quarto render Final_Results.qmd --to html --output-dir docs
```

## Notebooks and scripts that run on Google Colab

These need a Google Drive folder at `MyDrive/CIND860/` containing
`IMDB_Binary_Class.csv` and `glove.6B.100d.txt`.

- `BiLSTM_improved.ipynb` runs `Bi-LSTM_improved.py` (BiLSTM with GloVe and
  multi-head attention), saves the model and results to Drive, then computes
  GradientSHAP values.
- `BERT_colab.ipynb` fine-tunes DistilBERT with PyTorch, saves the results, and
  computes Partition SHAP values. `BERT.py` is an older TensorFlow version kept
  for reference only; it does not run in the current environments.

## File structure (git-tracked files)

```
CIND860/
├── .gitignore
├── README.md
├── references.bib                     # Bibliography
├── Abstract.qmd                       # Project abstract (source)
├── Abstract.pdf                       # Project abstract (rendered)
├── LitReview.qmd                      # Literature review (source)
├── LitReview.pdf                      # Literature review (rendered)
├── IMDb_EDA_Report.pdf                # EDA report (rendered)
├── Bellwether_Analysis.qmd            # Earlier bellwether analysis draft
├── Initial_Results.qmd                # Baseline results (source, obsolete)
├── Initial_Results.ipynb              # Baseline results (notebook, obsolete)
├── Initial_Results_Binary.qmd         # Binary-class modeling results (source)
├── Initial_Results_multi.qmd          # Multi-class modeling results (source)
├── Final_Results.qmd                  # Final results: all models and SHAP analysis
├── BERT.py                            # DistilBERT (TensorFlow, obsolete; see BERT_colab.ipynb)
├── BERT_colab.ipynb                   # DistilBERT fine-tuning and Partition SHAP (Colab)
├── Bi-LSTM_improved.py                # BiLSTM with multi-head attention (Colab script)
├── BiLSTM_improved.ipynb              # Runs the BiLSTM script and GradientSHAP (Colab)
├── docs/
│   ├── Final_Results.html             # Final results (rendered)
│   └── Final_Results.pdf              # Final results (rendered)
└── scripts/
    ├── README.md                      # Details on each script below
    ├── build_imdb_csv.R               # Builds imdb_labeled_clean/train/test.csv from raw aclImdb
    ├── build_imdb_csv_binary.R        # Builds binary-class CSV (IMDB_Binary_Class.csv)
    ├── build_imdb_csv_stars.R         # Builds star-level CSV (IMDB_Stars_Class.csv)
    ├── cv_model_comparison.py         # Cross-validation comparison (LR, NB, RF x 3 vectorizers)
    ├── pre_run_lstm_ver4.py           # Pre-processing for the LSTM (GloVe with stopword filtering)
    ├── run_lstm.py                    # LSTM v3 (frozen GloVe), runs in tf311
    └── run_lstm_ver4.py               # LSTM v4 (unfrozen embeddings, attention), runs in tf311
```
