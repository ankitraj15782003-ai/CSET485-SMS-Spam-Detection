"""Generate a results-complete IEEE-style CSET485 report from measured CSV/JSON outputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
    PageBreak, NextPageTemplate, Image, KeepTogether
)

REFERENCES = [
"[1] S. J. Delany, M. Buckley, and D. Greene, “SMS spam filtering: Methods and data,” Expert Systems with Applications, vol. 39, no. 10, pp. 9899-9908, 2012, doi: 10.1016/j.eswa.2012.02.053.",
"[2] S. M. Abdulhamid et al., “A review on mobile SMS spam filtering techniques,” IEEE Access, vol. 5, pp. 15650-15666, 2017, doi: 10.1109/ACCESS.2017.2666785.",
"[3] T. A. Almeida, J. M. G. Hidalgo, and A. Yamakami, “Contributions to the study of SMS spam filtering: New collection and results,” Proc. 11th ACM Symposium on Document Engineering, pp. 259-262, 2011, doi: 10.1145/2034691.2034742.",
"[4] T. Almeida and J. Hidalgo, “SMS Spam Collection,” UCI Machine Learning Repository, 2011, doi: 10.24432/C5CC84.",
"[5] X. Liu, H. Lu, and A. Nayak, “A Spam Transformer Model for SMS Spam Detection,” IEEE Access, vol. 9, pp. 80253-80263, 2021, doi: 10.1109/ACCESS.2021.3081479.",
"[6] S. DasGupta, S. Saha, and S. K. Das, “SMS Spam Detection Using Machine Learning,” Journal of Physics: Conference Series, vol. 1797, no. 1, art. 012017, 2021, doi: 10.1088/1742-6596/1797/1/012017.",
"[7] T. Sowmya Krishna, P. Jyothsna, P. Pravallika, and T. Pavani, “SMS Spam Detection,” Mathematical Statistician and Engineering Applications, vol. 71, no. 2, pp. 470-475, 2022, doi: 10.17762/msea.v71i2.1936.",
"[8] S. Pudasaini, A. Shakya, S. P. Pandey, P. Paudel, S. Ghimire, and P. Ale, “SMS Spam Detection using Relevance Vector Machine,” Procedia Computer Science, vol. 230, pp. 337-346, 2023, doi: 10.1016/j.procs.2023.12.089.",
"[9] M. Salman, M. Ikram, and M. A. Kaafar, “Investigating evasive techniques in SMS spam filtering: A comparative analysis of machine learning models,” IEEE Access, vol. 12, pp. 24306-24324, 2024, doi: 10.1109/ACCESS.2024.3364671.",
"[10] S. Maheshwari, S. Aggarwal, and R. Kaushal, “A novel SMS spam dataset and bi-directional transformer based short-text representations for SMS spam detection,” International Journal of Information and Decision Sciences, vol. 16, no. 4, pp. 341-359, 2024, doi: 10.1504/IJIDS.2024.142636.",
"[11] M. R. Al Saidat, S. Y. Yerima, and K. Shaalan, “Advancements of SMS Spam Detection: A Comprehensive Survey of NLP and ML Techniques,” Procedia Computer Science, vol. 244, pp. 248-259, 2024, doi: 10.1016/j.procs.2024.10.198.",
"[12] K. V. Vangapandu, M. V. Rama Sundari, S. Neelima, P. S. S. Prasad, P. P. R. Mohan, and A. Lakshmanarao, “SMS Spam Detection using NLP and Deep Learning Recurrent Neural Network Variants,” Proc. 2024 International Conference on Cognitive Robotics and Intelligent Systems, 2024, doi: 10.1109/ICC-ROBINS60238.2024.10533895.",
"[13] V. Jain, “Optimizing SMS Spam Detection: An In-Depth Analysis of Machine Learning Approaches,” Proc. 5th International Conference on Data Intelligence and Cognitive Informatics, 2024, doi: 10.1109/ICDICI62993.2024.10810775.",
"[14] L. Shen, Y. Wang, Z. Li, and W. Ma, “SMS spam detection using BERT and multi-graph convolutional networks,” International Journal of Intelligent Networks, vol. 6, pp. 79-88, 2025, doi: 10.1016/j.ijin.2025.06.002.",
"[15] M. F. Johari, K. L. Chiew, A. R. Hosen, K. S. C. Yong, A. S. Khan, I. A. Abbasi, and D. Grzonka, “Key insights into recommended SMS spam detection datasets,” Scientific Reports, vol. 15, art. 8162, 2025, doi: 10.1038/s41598-025-92223-1.",
"[16] A. McCallum and K. Nigam, “A comparison of event models for naive Bayes text classification,” AAAI Workshop on Learning for Text Categorization, pp. 41-48, 1998.",
"[17] T. Joachims, “Text categorization with support vector machines: Learning with many relevant features,” Proc. European Conference on Machine Learning, pp. 137-142, 1998, doi: 10.1007/BFb0026683.",
"[18] F. Sebastiani, “Machine learning in automated text categorization,” ACM Computing Surveys, vol. 34, no. 1, pp. 1-47, 2002, doi: 10.1145/505282.505283."
]

def fmt(x):
    return f"{float(x):.4f}"

def make_pdf(out_dir: Path, pdf_path: Path):
    needed = ["model_comparison_results.csv", "cross_validation_results.csv",
              "logistic_regression_tuning.csv", "run_metadata.json", "confusion_matrix.png"]
    missing = [n for n in needed if not (out_dir/n).exists()]
    if missing:
        raise FileNotFoundError("Cannot generate a results-complete report. Missing: " + ", ".join(missing))
    test = pd.read_csv(out_dir/"model_comparison_results.csv")
    cv = pd.read_csv(out_dir/"cross_validation_results.csv")
    tuning = pd.read_csv(out_dir/"logistic_regression_tuning.csv")
    meta = json.loads((out_dir/"run_metadata.json").read_text(encoding="utf-8"))
    if int(meta.get("dataset_records", 0)) != 5574:
        raise ValueError(f"Expected complete 5,574-message UCI corpus, got {meta.get('dataset_records')}. Refusing submission report.")
    if len(test) != 3 or len(cv) != 3:
        raise ValueError("Expected results for all three baseline classifiers.")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    page_w, page_h = A4
    margin = 14*mm
    gap = 6*mm
    col_w = (page_w - 2*margin - gap)/2
    full_frame = Frame(margin, margin, page_w-2*margin, page_h-2*margin, id="full", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    left = Frame(margin, margin, col_w, page_h-2*margin, id="left", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right = Frame(margin+col_w+gap, margin, col_w, page_h-2*margin, id="right", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 7)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(margin, 8*mm, "CSET485 Mini Project | AI-Based SMS Spam Detection")
        canvas.drawRightString(page_w-margin, 8*mm, str(doc.page))
        canvas.restoreState()
    doc = BaseDocTemplate(str(pdf_path), pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin)
    doc.addPageTemplates([
        PageTemplate(id="title", frames=[full_frame], onPage=footer),
        PageTemplate(id="two", frames=[left, right], onPage=footer),
    ])
    styles = getSampleStyleSheet()
    title = ParagraphStyle("TitleX", parent=styles["Title"], fontName="Times-Bold", fontSize=16, leading=19, alignment=TA_CENTER, spaceAfter=5)
    author = ParagraphStyle("AuthorX", parent=styles["Normal"], fontName="Times-Roman", fontSize=9, leading=11, alignment=TA_CENTER, spaceAfter=3)
    abstract = ParagraphStyle("AbstractX", parent=styles["BodyText"], fontName="Times-Roman", fontSize=8.7, leading=11, alignment=TA_JUSTIFY, spaceAfter=5)
    h1 = ParagraphStyle("H1X", parent=styles["Heading1"], fontName="Times-Bold", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=4, spaceAfter=4)
    h2 = ParagraphStyle("H2X", parent=styles["Heading2"], fontName="Times-Bold", fontSize=9, leading=10, alignment=TA_LEFT, spaceBefore=3, spaceAfter=2)
    body = ParagraphStyle("BodyX", parent=styles["BodyText"], fontName="Times-Roman", fontSize=8.1, leading=9.5, alignment=TA_JUSTIFY, spaceAfter=3)
    small = ParagraphStyle("SmallX", parent=body, fontSize=7.4, leading=8.6, spaceAfter=2)
    refstyle = ParagraphStyle("RefX", parent=body, fontSize=6.5, leading=7.5, alignment=TA_LEFT, spaceAfter=3)
    caption = ParagraphStyle("CaptionX", parent=body, fontSize=7.5, leading=8.5, alignment=TA_CENTER, spaceBefore=2, spaceAfter=3)
    def P(txt, sty=body): return Paragraph(txt, sty)
    def sec(txt): return P(txt, h1)
    def sub(txt): return P(txt, h2)
    def para(txt): return P(txt, body)
    def table(data, widths):
        t=Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9eef5")),
            ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#182b49")),
            ("FONTNAME",(0,0),(-1,0),"Times-Bold"),
            ("FONTNAME",(0,1),(-1,-1),"Times-Roman"),
            ("FONTSIZE",(0,0),(-1,-1),6.5),
            ("LEADING",(0,0),(-1,-1),7.5),
            ("GRID",(0,0),(-1,-1),0.35,colors.HexColor("#9aa5b1")),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("ALIGN",(1,1),(-1,-1),"CENTER"),
            ("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3),
            ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3),
        ]))
        return t

    story=[]
    story += [Spacer(1,8*mm), P("AI-BASED SMS SPAM DETECTION USING TF-IDF AND CLASSICAL MACHINE LEARNING", title),
      P("Ankit Raj (Enrollment No.: S24CSEU2544)", author),
      P("Department of Computer Science Engineering &amp; Technology, Bennett University", author), Spacer(1,5*mm),
      P("<b>Abstract—</b> Unsolicited and deceptive short message service (SMS) messages can expose mobile users to phishing, financial fraud, unwanted charges, and privacy risks. This project implements a supervised text-classification pipeline to distinguish spam messages from legitimate messages (ham). It uses the UCI SMS Spam Collection, validates labelled records, represents messages using term frequency–inverse document frequency (TF-IDF) word unigrams and bigrams, and compares Multinomial Naive Bayes, Logistic Regression, and Linear Support Vector Machine classifiers. The experimental protocol uses a stratified 80:20 training/test split, training-only five-fold cross-validation for baseline selection, and separate training-fold tuning of Logistic Regression regularization. The complete 5,574-message corpus was used. Measured test metrics, cross-validation results, tuned parameters, and a confusion matrix are reported below. The report also discusses dataset limitations, false-positive risks, privacy, and responsible use.", abstract),
      P("<b>Index Terms—</b> SMS spam detection, text classification, TF-IDF, Naive Bayes, Logistic Regression, Support Vector Machine, responsible AI.", abstract),
      sec("I. INTRODUCTION"),
      para("SMS remains widely used for personal, commercial, delivery, and financial notifications. Unsolicited messages can imitate trusted organisations, advertise fraudulent offers, include malicious links, or request sensitive information. A text classifier can provide a warning before a recipient acts on a suspicious message. However, a mistaken prediction can itself create harm: a legitimate message may be hidden, while a deceptive message may pass through."),
      para("This mini-project studies binary SMS classification as spam or ham. The goal is not to propose a novel algorithm, but to build a reproducible baseline and compare three established linear or probabilistic classifiers using a shared TF-IDF representation. The experiment uses training-only validation and a held-out test set to limit data leakage. The research context includes classical filtering surveys [1], [2], an early public SMS corpus and benchmark study [3], [4], and more recent studies of transformer representations and adversarial evasion [5], [9], [10]."),
      sub("Project objectives"),
      para("(1) Validate and describe the labelled dataset; (2) convert messages to sparse TF-IDF features; (3) compare Multinomial Naive Bayes, Logistic Regression, and Linear SVM; (4) select a baseline with stratified five-fold cross-validation on training data; (5) tune Logistic Regression without touching the test partition; and (6) discuss practical limitations, risks, and responsible deployment."),
      NextPageTemplate("two"), PageBreak()]

    story += [sec("II. LITERATURE SURVEY"),
      para("Delany, Buckley, and Greene review SMS spam filtering methods and datasets, framing the special challenges of short messages and representative evaluation [1]. Abdulhamid et al. survey mobile SMS spam filtering techniques and compare approaches, datasets, and open limitations [2]. Almeida, Hidalgo, and Yamakami introduce a public SMS spam corpus and benchmark classifiers that helped establish a shared experimental reference [3], while the maintained UCI repository makes the dataset accessible for reproducible study [4]."),
      para("Recent research explores neural and contextual features beyond conventional bag-of-words representations. Liu, Lu, and Nayak propose a transformer model and evaluate it against established approaches [5]. DasGupta et al. and Sowmya Krishna et al. report machine-learning SMS classifiers [6], [7]. Pudasaini et al. compare relevance vector machines with SVM, Naive Bayes, and K-nearest neighbours in a TF-IDF and voting-based approach [8]. These studies motivate using common text features and evaluation metrics for a baseline comparison."),
      para("The threat model is not static. Salman, Ikram, and Kaafar analyse evasive techniques and find that classifiers and deployed services can be affected by adversarial changes to spam text [9]. Maheshwari, Aggarwal, and Kaushal extend a classical collection and study bidirectional transformer representations for short text and fine-grained SMS categories [10]. A 2024 survey synthesises NLP and machine-learning techniques for SMS phishing and smishing detection [11]. Other recent work studies recurrent neural network variants [12] and compares machine-learning approaches for SMS filtering [13]. Shen et al. explore BERT with multi-graph convolutional networks [14], while Johari et al. examine SMS spam dataset suitability and selection [15]."),
      para("Across this literature, model performance depends on the corpus, split design, class balance, language, and threat patterns. Published scores should therefore not be compared as though experiments used identical data and protocols. This project uses a transparent classical baseline and reports precision, recall, F1, and the confusion matrix in addition to accuracy. Foundational references on Naive Bayes, SVM text categorisation, and automated text classification inform the selected methods [16]–[18]."),
      sec("III. PROPOSED METHODOLOGY"),
      sub("A. Dataset"),
      para(f"The UCI SMS Spam Collection contains {meta['dataset_records']:,} labelled English messages: {meta['ham_records']:,} ham and {meta['spam_records']:,} spam. The repository includes the extracted public corpus for reproducibility. It is checked for the two expected labels, missing values, and empty message bodies. Spam is mapped to positive class 1 and ham to class 0. The dataset is attributed to its creators and repository [3], [4]."),
      sub("B. Text representation and classifiers"),
      para("Each pipeline contains a TF-IDF vectorizer followed by one classifier. The vectorizer lowercases text, extracts word unigrams and bigrams, uses min_df=2, and applies sublinear term-frequency scaling. Keeping vectorisation inside the pipeline ensures vocabulary and inverse document frequency are learned only from the training folds. The models are Multinomial Naive Bayes (alpha=0.5), class-weighted Logistic Regression, and class-weighted LinearSVC. Probabilistic and margin-based text classifiers are established baselines [16]–[18]."),
      sub("C. Training and evaluation"),
      para(f"A stratified 80:20 split produces {meta['train_records']:,} training messages and {meta['test_records']:,} held-out test messages (random seed {meta['random_state']}). Stratified five-fold cross-validation on training data selects the baseline using spam-class F1. Logistic Regression is also tuned over C ∈ {{0.1, 1, 3, 10}} using training folds only. Test data is not used for model selection. Metrics are accuracy, spam precision, spam recall, F1-score, and a 2×2 confusion matrix."),
      sub("D. Metric interpretation"),
      para("Precision = TP/(TP+FP) measures how many predicted spam messages are truly spam. Recall = TP/(TP+FN) measures how much spam is found. F1 is the harmonic mean of precision and recall. A false positive is a legitimate message incorrectly labelled spam; a false negative is spam incorrectly labelled ham. Since ham is the majority class, accuracy alone can conceal poor spam detection."),
      PageBreak()]

    story += [sec("IV. EXPERIMENTAL RESULTS"),
      para("The complete UCI corpus was used for this run. Results below are computed from the stated stratified split and fixed random seed. Spam is the positive class. Values are rounded to four decimal places."),
      P("TABLE I. HELD-OUT TEST PERFORMANCE", caption),
      table([["Model","Accuracy","Precision","Recall","F1-score"]] + [
        [str(row["Model"]), fmt(row["Accuracy"]), fmt(row["Precision"]), fmt(row["Recall"]), fmt(row["F1-score"])]
        for _,row in test.iterrows()
      ], [36*mm,19*mm,19*mm,19*mm,19*mm]),
      Spacer(1,3*mm), P("TABLE II. TRAINING-ONLY 5-FOLD CROSS-VALIDATION", caption),
      table([["Model","Mean F1","Std. dev."]] + [
        [str(row["Model"]),fmt(row["CV F1 mean"]),fmt(row["CV F1 std"])] for _,row in cv.iterrows()
      ], [48*mm,28*mm,28*mm]),
      Spacer(1,3*mm), P("TABLE III. LOGISTIC REGRESSION C TUNING", caption),
      table([["C","Mean CV F1","Std. dev."]] + [
        [str(row["C"]),fmt(row["CV F1 mean"]),fmt(row["CV F1 std"])] for _,row in tuning.iterrows()
      ], [40*mm,32*mm,32*mm]),
      Spacer(1,3*mm),
      para(f"Cross-validation selected <b>{meta['selected_baseline']}</b> as the baseline model. Logistic Regression tuning selected C = <b>{meta['best_logistic_regression_C']}</b> with mean training-fold F1 = <b>{fmt(meta['best_logistic_regression_cv_f1'])}</b>. The selected baseline confusion matrix is arranged with true classes in rows and predicted classes in columns (ham, spam)."),
      Image(str(out_dir/"confusion_matrix.png"), width=76*mm, height=61*mm),
      P("Fig. 1. Confusion matrix for the cross-validation-selected baseline model.", caption),
      PageBreak()]

    cm = meta["selected_model_confusion_matrix"]
    tn, fp = cm[0]
    fn, tp = cm[1]
    best_row = test[test["Model"]==meta["selected_baseline"]].iloc[0]
    story += [sec("V. RESULTS ANALYSIS AND DISCUSSION"),
      para(f"The baseline selected by training-only cross-validation was {meta['selected_baseline']}. On the held-out test set it achieved accuracy {fmt(best_row['Accuracy'])}, spam precision {fmt(best_row['Precision'])}, spam recall {fmt(best_row['Recall'])}, and F1-score {fmt(best_row['F1-score'])}. These scores describe this specific random split and corpus; they should not be interpreted as a guarantee of future performance."),
      sub("A. Confusion-matrix analysis"),
      para(f"The confusion matrix contains {tn} true ham correctly retained as ham, {fp} legitimate messages incorrectly flagged as spam, {fn} spam messages missed as ham, and {tp} spam messages correctly detected. False positives can conceal delivery, banking, or university notifications. False negatives can leave deceptive messages without a warning. Both error types matter, so a deployment should show a warning and allow user review rather than automatically deleting messages."),
      sub("B. Baseline comparison"),
      para("Table I provides a common held-out test comparison for the three classical classifiers. Table II provides a different view: cross-validation F1 means and standard deviations were calculated on training data and used to select a baseline. The values are not interchangeable. The Logistic Regression tuning table likewise reflects training-fold validation; the tuned model's held-out performance is available in run_metadata.json and can be reported separately when comparing a tuned configuration with the baseline."),
      sub("C. Reproducibility and implementation"),
      para(f"The run used Python {meta['python']} and scikit-learn {meta['scikit_learn']}. The experiment fixes the seed, split proportion, feature settings, classifiers, and parameter grid. The code saves CSV metrics, model metadata, a confusion-matrix figure, and a reusable model artifact. Reproducing the run on another software stack may produce small numerical differences."),
      sub("D. Comparison with published work"),
      para("Recent studies examine transformer models, recurrent networks, and resistance to evasive spelling or syntactic changes [5], [9]–[14]. Those papers use differing datasets and evaluation protocols, so their reported scores are background context rather than directly comparable baselines. This experiment deliberately prioritises a modest and auditable pipeline; future evaluation should include contemporary, multilingual, and adversarially modified samples."),
      PageBreak()]

    tuned = meta["tuned_logistic_regression_test_metrics"]
    story += [sec("VI. RESPONSIBLE AI AND SOCIETAL IMPACT"),
      para("A spam detector is a decision-support tool that affects access to messages. Incorrect filtering can cause users to miss school, employment, health, delivery, or financial information. The Streamlit prototype communicates that predictions are fallible, recommends independent verification of unexpected requests, and does not automatically block or delete messages."),
      sub("A. Dataset and representation limits"),
      para("The UCI corpus is historical and English-only. It may not represent current Indian mobile messaging, regional languages, code-mixed text, URL shorteners, new fraud campaigns, or changes in sender behaviour. A high score on a historical benchmark does not demonstrate generalisation to present-day traffic. Dataset choice and representativeness are central to credible SMS spam evaluation [9], [15]."),
      sub("B. Fairness, privacy, and security"),
      para("Performance may vary across languages, writing styles, age groups, regions, and message purposes. Future evaluation should report subgroup performance where lawful and ethically collected data is available. SMS bodies can include personal or financial information. A deployment should minimise collection, restrict retention and access, avoid sending messages to third parties without clear consent, and favour on-device processing where feasible. Adversarial users may alter spelling or insert spaces, punctuation, or homoglyphs to evade a text classifier [9]."),
      sub("C. Human oversight"),
      para("Users should be able to inspect, dismiss, and correct warnings. A flagged message should be presented as suspicious rather than definitively fraudulent. High-impact actions such as account blocking or message deletion require additional safeguards and should not rely on this prototype alone. Monitoring should detect distribution drift and trigger periodic retraining using representative, consented data."),
      sec("VII. CONCLUSION AND FUTURE WORK"),
      para(f"This project implements and evaluates three classical SMS text classifiers using a shared TF-IDF pipeline and the complete UCI corpus of {meta['dataset_records']:,} messages. A stratified held-out test set and training-only five-fold cross-validation provide separate measures for evaluation and model selection. The selected baseline was {meta['selected_baseline']}; its observed performance is given in Table I, with error counts in Fig. 1. These findings apply to the benchmark and split used here, not to all current SMS traffic."),
      para("Future work should evaluate a recent Indian and multilingual SMS corpus, character-level or subword features for obfuscation, calibration and threshold selection, explainability, temporal validation, and robustness against adversarial messages. Transformer and graph-based methods are promising research directions, but should be compared under matched datasets, splits, and metrics [5], [9]–[15]. The prototype should be treated as decision support, not proof that a message is fraudulent."),
      PageBreak()]

    story += [sec("REFERENCES")]
    for ref in REFERENCES:
        story.append(P(ref, refstyle))
    doc.build(story)
    return pdf_path

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--output-dir",default="outputs")
    ap.add_argument("--pdf",default="CSET485_SMS_Spam_Report.pdf")
    ns=ap.parse_args()
    path=make_pdf(Path(ns.output_dir),Path(ns.pdf))
    print(f"Created results-complete report: {path}")
