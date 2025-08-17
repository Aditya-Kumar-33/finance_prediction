# Financial Health Prediction System

This project is an **end-to-end machine learning system** designed to assess and classify a user's financial health into three categories:

* **`at_risk`**
* **`ok`**
* **`good`**

It integrates **data preprocessing, feature engineering, model training, evaluation, and an API for inference**.

---

## Project Structure

```
project-root/
│
├── app.py                  # FastAPI application serving predictions
├── config.py               # Centralized configuration (paths, hyperparameters, constants)
├── ml/
│   ├── preprocess.py       # Data loading, cleaning, feature engineering, dataset splits
│   ├── train.py            # Model building, training, saving
│   ├── evaluate.py         # Model evaluation (confusion matrix, report)
│
├── data/
│   └── dataset.csv         # Input dataset (CSV format)
│
├── models/
│   ├── financial_health_model.keras   # Trained Keras model (SavedModel format)
│   └── metrics.json                  # Evaluation metrics (test loss/accuracy)
│
└── README.md               # Project documentation (this file)
```

---

## Configuration (`config.py`)

Central location for defining constants:

* **Paths**

  * `DATA_PATH`: Dataset location (`data/dataset.csv`)
  * `MODEL_PATH`: Saved model (`models/financial_health_model.keras`)
  * `METRICS_PATH`: Evaluation results JSON

* **Hyperparameters**

  * `RANDOM_SEED = 42`
  * `BATCH_SIZE = 256`
  * `EPOCHS = 25`
  * `VAL_SPLIT = 0.15`
  * `PATIENCE = 4` (for early stopping)

* **Target labels**: `CLASSES = ["at_risk", "ok", "good"]`

---

## Data Preprocessing (`ml/preprocess.py`)

Responsibilities:

1. **Load dataset** from CSV.
2. **Type coercion**: ensure numeric columns are floats and categorical columns are strings.
3. **Feature engineering**:

   * `spend_ratio = monthly_expenses / monthly_income`
   * `dti_norm` = normalized debt-to-income ratio
   * `savings_to_income_ratio = savings / annual_income`
4. **Missing value handling**:

   * Numeric → `0`
   * Categorical → `"Unknown"`
5. **Label creation** using rule-based logic:

   * `good`: strong credit, safe ratios
   * `at_risk`: poor credit, overspending, risky debt
   * `ok`: intermediate cases
6. **Split data** into Train (70%), Validation (15%), and Test (15%) using stratified sampling.

---

## Model Training (`ml/train.py`)

Responsibilities:

1. **Convert DataFrames → tf.data.Dataset** (`df_to_tf_dataset`).
2. **Build preprocessing layers**:

   * `Normalization` for numeric features
   * `StringLookup` (one-hot) for categorical features
   * `TextVectorization + Embedding + GlobalAveragePooling` for text features (`job_title`)
3. **Model architecture**:

   * Input layers for numeric, categorical, and text features
   * Concatenation of all processed features
   * Dense layers: `128 → Dropout(0.25) → 64`
   * Output: softmax over 3 classes

```text
Input (numeric + categorical + text)
        │
Preprocessing layers (Normalization, StringLookup, TextVectorization)
        │
Concatenate all features
        │
Dense (128, relu) → Dropout → Dense (64, relu)
        │
Output: Dense(3, softmax)
```

4. **Training setup**:

   * Optimizer: Adam (1e-3)
   * Loss: SparseCategoricalCrossentropy
   * Metrics: Accuracy
   * EarlyStopping (patience = 4)

5. **Save trained model** in `.keras` format and evaluation metrics in JSON.

---

## Model Evaluation (`ml/evaluate.py`)

Responsibilities:

1. Load preprocessed dataset.
2. Split into Train, Validation, and Test sets.
3. Load the saved trained model.
4. Run predictions on the Test set.
5. Compute metrics:

   * **Confusion Matrix**
   * **Classification Report** (precision, recall, f1-score, accuracy)

---

## API (`app.py`)

Built with **FastAPI** to serve predictions.

### Endpoint

* `POST /api/health/predict`

### Request Schema (`HealthInput`)

* **Numerical**

  * `age`, `monthly_income_usd`, `monthly_expenses_usd`, `savings_usd`, `loan_amount_usd`, `loan_term_months`, `monthly_emi_usd`, `loan_interest_rate_pct`, `credit_score`, `savings_to_income_ratio`, `spend_ratio`, `dti_norm`

* **Categorical**

  * `education_level`, `employment_status`, `has_loan`, `loan_type`, `region`

* **Optional text**

  * `job_title`

### Example Request

```json
{
  "age": 30,
  "monthly_income_usd": 5000,
  "monthly_expenses_usd": 2500,
  "savings_usd": 10000,
  "loan_amount_usd": 20000,
  "loan_term_months": 24,
  "monthly_emi_usd": 900,
  "loan_interest_rate_pct": 5.5,
  "credit_score": 720,
  "savings_to_income_ratio": 0.25,
  "spend_ratio": 0.5,
  "dti_norm": 0.3,
  "education_level": "Bachelor",
  "employment_status": "Employed",
  "has_loan": "Yes",
  "loan_type": "Personal",
  "region": "North",
  "job_title": "Software Engineer"
}
```

### Example Response

```json
{
  "label": "good",
  "probabilities": {
    "at_risk": 0.02,
    "ok": 0.15,
    "good": 0.83
  }
}
```

---

## Installation and Usage

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd project-root
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare dataset

Place your dataset at:

```
data/dataset.csv
```

### 4. Train the model

```bash
python -m ml.train
```

The model and metrics will be saved under `models/`.

### 5. Evaluate the model

```bash
python -m ml.evaluate
```

### 6. Run the API

```bash
uvicorn app:app --reload
```

Visit: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Responsibilities Summary

* **`config.py`** → Paths, hyperparameters, class labels
* **`ml/preprocess.py`** → Clean data, engineer features, split dataset, generate labels
* **`ml/train.py`** → Build preprocessing pipeline and model, train, save
* **`ml/evaluate.py`** → Evaluate model performance
* **`app.py`** → FastAPI service for predictions

---

## Technology Stack

* **Python 3.10+**
* **TensorFlow / Keras** → Deep learning framework
* **Pandas, NumPy** → Data processing
* **Scikit-learn** → Metrics, train-test split
* **FastAPI** → API framework

---

## Future Improvements

* Add user authentication and role-based access
* Deploy model with Docker and Kubernetes
* Integrate explainability tools (SHAP/LIME)
* Expand features to include transaction history, assets, and demographic information

---

## Author

**Aditya Kumar**
Student ID: `2022033`
