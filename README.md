# Antigen Specificity Prediction

This repository presents a tutorial-style machine learning pipeline for predicting T-cell receptor (TCR) antigen specificity using VDJdb data.
**Note**: It is designed as a learning and exploration resource, and does not represent a fully optimized or production-ready model.
. It processes TCR beta (TRB) sequences, generates appropriate negative samples (such as shuffled CDR3s or mismatched pairs), extracts meaningful features, and trains classification models (like XGBoost, Random Forest, and Logistic Regression) to predict TCR-epitope binding.
The dataset has downloaded from VDJdb.

## Project Structure

* **`predict_antigen_specificity.ipynb`**: Interactive Jupyter Notebook for data exploration, visualization, and step-by-step model training.
* **`vdjdb_trb_ml_pipeline.py` / `encoding_vdjdb_trb_ml_pipeline.py`**: Automated Python scripts for running the end-to-end machine learning pipeline.
* **`src/`**: Core source code modules used by the notebooks and scripts.
  * `transform.py`: Functions for data loading, filtering, and generating negative samples.
  * `helpers.py`: Utility functions for sequence validation, encoding, and feature extraction (e.g., k-mers).
  * `model.py`: Definitions for initializing and configuring machine learning models.
  * `evaluate.py`: Functions for evaluating model performance (binary/multi-class classification) and plotting ROC/PR curves.
* **`config/`**: Configuration files, including the conda environment definition.
* **`data/`**: Directory for input datasets (e.g., `All_vdj_TCR_data.tsv`).
* **`results/`**: Directory where evaluation metrics, plots, and model outputs are saved.

## Environment Setup

The project dependencies are managed using Conda. A YAML file is provided in the `config` directory to generate the required environment.

1. **Create the Conda environment** using the provided `environment.yml` file:
   ```bash
   conda env create -f config/environment.yml
   ```

2. **Activate the environment**:
   ```bash
   conda activate tcr_ml_env
   ```

3. **Verify installation**:
   Ensure that Jupyter and the required ML libraries (like `xgboost`, `scikit-learn`, `pandas`, `numpy`) are successfully installed.

## Usage

* **Interactive Exploration**: Open `predict_antigen_specificity.ipynb` in Jupyter Notebook or JupyterLab to explore the dataset, visualize CDR3 length and V/J gene usage distributions, and run model evaluations interactively.
* **Run Pipeline Scripts**: Execute the ML pipeline directly from the command line:
  ```bash
  python vdjdb_trb_ml_pipeline.py
  ```

## Data Note

The primary input dataset should be placed in the `data/` directory (e.g., `data/All_vdj_TCR_data.tsv`). The data is expected to be in VDJdb format containing columns for CDR3, V gene, J gene, and Epitope.
