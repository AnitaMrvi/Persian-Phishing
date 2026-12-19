import os
import sys
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# افزودن مسیر به sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocess import preprocess_text

# مسیردهی فایل‌ها
BASE_DIR = os.path.dirname(current_dir)
DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'sms_dataset.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'phishing_model.pkl')
REPORT_PATH = os.path.join(BASE_DIR, 'reports', 'evaluation_report.txt')
FIGURE_PATH = os.path.join(BASE_DIR, 'reports', 'figures', 'confusion_matrix.png')

print("1. در حال بارگذاری دیتاست...")
df = pd.read_csv(DATA_PATH)
print(f"تعداد کل نمونه‌ها: {len(df)}")
print("توزیع دسته‌ها:\n", df['label'].value_counts())

print("\n2. پیش‌پردازش متون...")
df['clean_text'] = df['text'].apply(preprocess_text)

X = df['clean_text']
y = df['label']

# تقسیم داده‌ها به آموزش و آزمون
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\n3. ساخت و آموزش پایپ‌لاین مدل...")
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

pipeline.fit(X_train, y_train)

# ارزیابی مدل
y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report_str = classification_report(y_test, y_pred)

print(f"\nدقت مدل روی داده‌های آزمون (Accuracy): {acc * 100:.2f}%\n")
print("گزارش ارزیابی:")
print(report_str)

# ذخیره گزارش ارزیابی در فایل متنی
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
with open(REPORT_PATH, 'w', encoding='utf-8') as f:
    f.write(f"Accuracy: {acc * 100:.2f}%\n\n")
    f.write("Classification Report:\n")
    f.write(report_str)
print(f"گزارش ارزیابی در {REPORT_PATH} ذخیره شد.")

# محاسبه و ذخیره ماتریس درهم‌ریختگی (Confusion Matrix)
os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap=plt.cm.Blues, ax=ax)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(FIGURE_PATH, dpi=300)
plt.close()
print(f"تصویر ماتریس درهم‌ریختگی در {FIGURE_PATH} ذخیره شد.")

# ذخیره مدل
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)
print(f"مدل با موفقیت ذخیره شد در: {MODEL_PATH}")
