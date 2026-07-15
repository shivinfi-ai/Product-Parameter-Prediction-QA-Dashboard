# Product Parameter Prediction & QA Dashboard

A machine learning and visualization system designed to extract and predict physical product parameters (e.g., weights, volumes, and counts) from catalog metadata. It uses **CLIP text embeddings** paired with a **Ridge regression model** for lightweight, CPU-friendly regression, and a **Streamlit** dashboard to inspect predictions.

---

## Features
1. **Physical Parameter Extraction**: Extracts ground-truth physical quantities (`Value` and `Unit`) from raw catalog content using regex helpers.
2. **Text Feature Representation**: Encodes cleaned catalog text descriptions using OpenAI's `CLIP` text encoder (`clip-vit-base-patch32`).
3. **Value Prediction**: Trains a Ridge Regression model on CLIP text representations to predict physical product values for the entire catalog.
4. **Bypassed Image Download & Processing**: Execution is streamlined to run without downloading product images or running GPU-intensive visual embedding computations.
5. **Interactive Streamlit Explorer**: A rich, responsive UI to search through catalog products, view raw/cleaned metadata, inspect actual values, and view predicted values.

---

## Project Structure
* `main.py` - The primary execution pipeline. Cleans data, generates text embeddings, trains the regression model, and saves results.
* `utils.py` - Text cleaning (`clean_catalog_text`), target extraction (`extract_value`), and async image utilities.
* `price_predictor.py` - The `PricePredictor` class wrapper utilizing scikit-learn's `Ridge` regression.
* `mismatch_detector.py` - Mismatch anomaly detector logic (currently bypassed for visual elements).
* `config.py` - Project configurations, sample size limit (currently set to 300), and threshold values.
* `app.py` - The Streamlit-based web dashboard.
* `test.csv` - The raw product catalog input dataset.
* `predictions_result.csv` - Output containing the sample details, cleaned text, actual extracted values, and predicted values.

---

## How to Run the Project (via Command Prompt / cmd)

Ensure you have your python environment set up with standard packages (`pandas`, `numpy`, `streamlit`, `scikit-learn`, `transformers`, `torch`).

### 1. Open Command Prompt and navigate to the project directory:
```cmd
d:
cd "d:\price prediction project"
```

### 2. Run the QA and Prediction Pipeline:
This will process the first 300 products, train the model, and save predictions to `predictions_result.csv`:
```cmd
python main.py
```

### 3. Launch the Interactive Dashboard:
This starts the local web server to inspect predictions:
```cmd
streamlit run app.py
```
After running, open your web browser and navigate to: **`http://localhost:8501`**
