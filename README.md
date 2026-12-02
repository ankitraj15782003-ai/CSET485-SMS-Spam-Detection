# CSET485 — AI-Based SMS Spam Detection

**Student:** Ankit Raj  
**Enrollment:** S24CSEU2544  
**Course:** CSET485 — AI and Society

## Project overview
A supervised SMS text-classification prototype using TF-IDF word unigrams/bigrams and three classical classifiers: Multinomial Naive Bayes, Logistic Regression, and Linear SVM. Spam is the positive class.

## Dataset and attribution
Almeida, T. and Hidalgo, J. (2011), **SMS Spam Collection**, UCI Machine Learning Repository, DOI: https://doi.org/10.24432/C5CC84. The corpus contains 5,574 English messages (4,827 ham and 747 spam) and is distributed under CC BY 4.0. The code downloads the UCI archive and falls back to a mirror if UCI is temporarily unavailable. For offline use, download and extract `SMSSpamCollection` and pass its path with `--data`.

## Files
- `sms_spam_detection.py` — complete training/evaluation pipeline.
- `CSET485_SMS_Spam_Detection.ipynb` — Google Colab notebook.
- `streamlit_app.py` — interactive local demo.
- `requirements.txt` — dependencies.
- `CSET485_SMS_Spam_Report.pdf` — formatted report draft; measured results must be inserted after a full real-data run.

## Run in Google Colab
1. Upload the notebook to Google Colab and select **Runtime → Run all**.
2. Keep internet enabled so the UCI dataset can be downloaded.
3. Inspect the generated `outputs` directory.
4. Use the values in `model_comparison_results.csv`, `cross_validation_results.csv`, `logistic_regression_tuning.csv`, `run_metadata.json`, and `confusion_matrix.png` to complete the report. Do not invent or copy metrics from unrelated studies.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python sms_spam_detection.py
streamlit run streamlit_app.py
```

Offline dataset example:
```bash
python sms_spam_detection.py --data ./SMSSpamCollection
```

## Experimental design
- Stratified 80:20 train/test split; random seed 42.
- Training-only stratified 5-fold CV for baseline selection.
- TF-IDF with lowercase text, word unigrams/bigrams, `min_df=2`, and sublinear TF.
- Models: MultinomialNB (`alpha=0.5`), class-weighted Logistic Regression, and class-weighted LinearSVC.
- Logistic Regression C values: 0.1, 1, 3, 10, tuned only within training folds.
- Held-out metrics: accuracy, spam precision, spam recall, F1, and confusion matrix.

## Limitations and responsible use
The dataset is historical and English-only; it may not represent current Indian SMS, Hindi/regional languages, or modern scam patterns. False positives can hide legitimate alerts; false negatives can miss scams. Use predictions as decision support, not proof. Do not automatically delete or block messages. Avoid entering private or sensitive SMS content into demos.

## Submission note
The course brief specifies groups of 3–5. If submitting individually, obtain explicit faculty approval. Run the notebook and populate all measured results before submitting the report.
