import os
import sys
import pandas as pd
import joblib

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocess import preprocess_text

BASE_DIR = os.path.dirname(current_dir)
DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'sms_dataset.csv')
FEEDBACK_PATH = os.path.join(BASE_DIR, 'data', 'feedback_data.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'phishing_model.pkl')

FEEDBACK_THRESHOLD = 5  # بعد از این تعداد بازخورد جدید، مدل مجدداً آموزش می‌بیند


def merge_feedback(total_df, feedback_df):
    """ادغام بازخوردها با دیتاست اصلی، حذف نمونه‌های تکراری بر اساس متن"""
    total_texts = set(total_df['text'].astype(str).str.strip())
    new_rows = []
    for _, row in feedback_df.iterrows():
        text = str(row['text']).strip()
        if text not in total_texts:
            new_rows.append({'text': text, 'label': row['label']})
            total_texts.add(text)
    return pd.concat([total_df, pd.DataFrame(new_rows)], ignore_index=True)


def retrain(total_df):
    """آموزش مجدد مدل با دیتاست کامل + بازخوردها"""
    df = total_df.dropna().copy()
    df['clean_text'] = df['text'].apply(preprocess_text)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    pipeline.fit(df['clean_text'], df['label'])

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline


def maybe_update_model():
    """
    چک می‌کند اگر بیش از نصاب بازخورد جدید وجود دارد، مدل را آپدیت می‌کند.
    برمی‌گرداند True اگر آپدیت صورت گرفت.
    """
    if not os.path.exists(FEEDBACK_PATH):
        return False

    feedback_df = pd.read_csv(FEEDBACK_PATH)
    if len(feedback_df) < FEEDBACK_THRESHOLD:
        return False

    # ادغام با دیتاست اصلی
    original_df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else pd.DataFrame(columns=['text', 'label'])
    original_df = original_df[['text', 'label']]

    # واحدسازی برچسب‌ها
    feedback_df['label'] = feedback_df['label'].map({'0': 'ham', '1': 'phishing', 'فیشینگ': 'phishing', 'مشکوک': 'phishing'}).fillna(feedback_df['label'])

    merged = merge_feedback(original_df, feedback_df)

    # ذخیره دیتاست ادغام‌شده برای دائمی شدن
    merged.to_csv(DATA_PATH, index=False)

    # آپدیت مدل
    retrain(merged)

    # پاک کردن فایل بازخورد (چون ادغام صورت گرفت)
    feedback_df.iloc[0:0].to_csv(FEEDBACK_PATH, index=False)
    return True
