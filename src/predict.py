import os
import sys
import joblib

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocess import preprocess_text

BASE_DIR = os.path.dirname(current_dir)
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'phishing_model.pkl')

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"مدل یافت نشد: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def predict_sms(raw_text: str, model=None):
    if model is None:
        model = load_model()
    
    clean = preprocess_text(raw_text)
    prediction = model.predict([clean])[0]
    probabilities = model.predict_proba([clean])[0]
    
    # استخراج احتمال بر اساس کلاس‌ها
    classes = list(model.classes_)
    phishing_prob = probabilities[classes.index('phishing')] * 100
    ham_prob = probabilities[classes.index('ham')] * 100
    
    return {
        'prediction': prediction,
        'is_phishing': prediction == 'phishing',
        'confidence': phishing_prob if prediction == 'phishing' else ham_prob,
        'phishing_prob': phishing_prob,
        'ham_prob': ham_prob,
        'cleaned_text': clean
    }

if __name__ == "__main__":
    # تست سریع کنسولی
    sample_sms = "ابلاغیه قضایی شما صادر شد. جهت مشاهده پرونده سریعا وارد شوید: http://adliran-sana.me/login"
    result = predict_sms(sample_sms)
    print(f"نتیجه تست: {result}")
