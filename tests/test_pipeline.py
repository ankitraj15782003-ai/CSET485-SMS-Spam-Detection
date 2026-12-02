from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sms_spam_detection import load_dataset, make_pipeline
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[1]

def test_full_uci_corpus_counts():
    data = load_dataset(str(ROOT / "data" / "SMSSpamCollection"))
    assert len(data) == 5574
    assert data["label"].value_counts().to_dict() == {"ham": 4827, "spam": 747}
    assert data["target"].value_counts().to_dict() == {0: 4827, 1: 747}

def test_pipeline_can_fit_and_predict():
    texts = [
        "team meeting at nine tomorrow", "please bring notes to class",
        "free prize claim your cash now", "win a free voucher click now",
        "see you after lunch", "send the report tonight",
        "urgent winner call now for prize", "claim your free reward today",
    ]
    labels = [0, 0, 1, 1, 0, 0, 1, 1]
    model = make_pipeline(MultinomialNB(alpha=0.5))
    model.fit(texts, labels)
    predictions = model.predict(["free reward winner", "team meeting tomorrow"])
    assert list(predictions) == [1, 0]
