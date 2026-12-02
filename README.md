# CSET485 - AI-Based SMS Spam Detection

**Student:** Ankit Raj  
**Enrollment:** S24CSEU2544  
**Course:** CSET485 - AI and Society

## Overview
A reproducible supervised SMS text-classification experiment using TF-IDF word unigrams/bigrams and three classical classifiers: Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Machine (LinearSVC). Spam is the positive class.

## Dataset and attribution
The project uses the UCI SMS Spam Collection by Almeida and Hidalgo. It contains 5,574 labelled English SMS messages (4,827 ham and 747 spam) and is distributed under CC BY 4.0. DOI: https://doi.org/10.24432/C5CC84. The program downloads the UCI archive and has a fallback source. An extracted local file can be supplied with --data.

## Files
- sms_spam_detection.py - training, model selection, tuning, and evaluation.
- CSET485_SMS_Spam_Detection.ipynb - Google Colab notebook.
- streamlit_app.py - interactive demonstration.
- requirements.txt - Python dependencies.
- generate_report.py - generates a PDF report from measured outputs.
- .github/workflows/evaluate.yml - executes the full experiment after a push and commits evaluation artifacts.

## Run in Google Colab
Open the notebook in Colab, enable internet access, and select Runtime > Run all. The notebook installs dependencies, downloads the dataset, and generates outputs/.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python sms_spam_detection.py
python generate_report.py --output-dir outputs
streamlit run streamlit_app.py
```
For offline use:
```bash
python sms_spam_detection.py --data ./SMSSpamCollection
```

## Experimental protocol
- Stratified 80:20 train/test split; random seed 42.
- Stratified 5-fold cross-validation on training data for baseline selection.
- TF-IDF word unigrams/bigrams, lowercase text, min_df=2, sublinear term frequency.
- Multinomial Naive Bayes (alpha=0.5), class-weighted Logistic Regression, class-weighted LinearSVC.
- Logistic Regression C tuning over 0.1, 1, 3, 10 within training folds.
- Held-out accuracy, spam precision, spam recall, F1-score, and confusion matrix.

## Responsible-use limitations
The corpus is historical and English-only; it may not represent current Indian SMS, regional languages, or modern scams. False positives can hide legitimate messages; false negatives can miss scams. Treat results as assistive warnings, not proof, and do not automatically delete or block messages. Avoid entering private SMS content into public demos.

## Submission notes
The course brief specifies teams of 3-5. Individual submission requires explicit faculty approval. Submit the final report only after a successful run on the full UCI corpus; never use synthetic smoke-test metrics as experiment results.
