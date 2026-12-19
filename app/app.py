import os
import sys
import streamlit as st

# مسیردهی به پوشه src
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from preprocess import preprocess_text

FEEDBACK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'feedback_data.csv')


# ============================================================
# تنظیمات صفحه
# ============================================================

st.set_page_config(
    page_title="سامانه تشخیص فیشینگ پیامک",
    page_icon="🛡️",
    layout="centered"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800&display=swap');

    .stApp,
    .stApp * {
        font-family: 'Vazirmatn', sans-serif !important;
    }

    [data-testid="stToast"],
    [data-testid="stToast"] * {
        font-family: 'Vazirmatn', sans-serif !important;
        direction: rtl;
        text-align: right;
    }

    .stApp,
    .stApp [data-testid="stAppViewContainer"],
    .stApp [data-testid="stHeader"] {
        direction: rtl;
        text-align: right;
    }

    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp p,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stAlert"],
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stMetricLabel"],
    .stApp [data-testid="stMetricValue"] {
        direction: rtl;
        text-align: right !important;
    }

    .stApp h1 {
        white-space: nowrap;
        text-align: center !important;
        font-size: clamp(1.1rem, 4vw, 2rem) !important;
    }

    .stApp input,
    .stApp textarea,
    .stApp [data-baseweb="select"],
    .stApp [data-testid="stMetric"] {
        direction: rtl;
        text-align: right !important;
    }

    .stApp input::placeholder,
    .stApp textarea::placeholder {
        direction: rtl;
        text-align: right;
    }

    .stApp button {
        direction: rtl;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# توابع کمکی
# ============================================================

@st.cache_resource
def load_model():
    import joblib

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "phishing_model.pkl")
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


def save_feedback(sms_text, true_label):
    """ثبت یک بازخورد انسانی در فایل بازخوردها"""
    import pandas as pd

    new_data = pd.DataFrame([{'text': sms_text, 'label': true_label}])
    if os.path.exists(FEEDBACK_PATH):
        old_data = pd.read_csv(FEEDBACK_PATH)
        df = pd.concat([old_data, new_data], ignore_index=True)
    else:
        df = new_data
    os.makedirs(os.path.dirname(FEEDBACK_PATH), exist_ok=True)
    df.to_csv(FEEDBACK_PATH, index=False)


# ============================================================
# عنوان سامانه
# ============================================================

st.title("🛡️ سامانه هوشمند تشخیص پیامک‌های فیشینگ")

st.write(
    "متن پیامک موردنظر خود را وارد کنید تا سامانه "
    "احتمال مشکوک بودن آن به فیشینگ را بررسی کند."
)


# ============================================================
# بررسی وجود مدل
# ============================================================

# ============================================================
# دریافت پیامک
# ============================================================

sms_text = st.text_area(
    "متن پیامک:",
    height=150,
    placeholder=(
        "برای مثال:\n"
        "کاربر گرامی، حساب شما مسدود خواهد شد. "
        "برای فعال‌سازی روی لینک زیر کلیک کنید."
    )
)


# ============================================================
# پردازش و پیش‌بینی
# ============================================================

if st.button("🔍 بررسی پیامک", use_container_width=True):
    if not sms_text.strip():
        st.warning("لطفاً متن پیامک را وارد کنید.")
    else:
        try:
            model = load_model()
            if model is None:
                st.error(
                    "مدل تشخیص فیشینگ پیدا نشد. "
                    "ابتدا مدل را آموزش داده و در پوشه models قرار دهید."
                )
                st.stop()

            prediction = model.predict([preprocess_text(sms_text)])[0]
            pred_str = str(prediction).lower()
            is_phishing = pred_str in ["1", "phishing", "مشکوک", "فیشینگ"]

            phishing_prob = 0.0
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([preprocess_text(sms_text)])[0]
                classes = [str(c).lower() for c in model.classes_]
                for c_name, prob in zip(classes, probs):
                    if c_name in ["1", "phishing", "مشکوک", "فیشینگ"]:
                        phishing_prob = prob
                        break
            else:
                phishing_prob = 1.0 if is_phishing else 0.0

            # ذخیره وضعیت برای جلوگیری از پریدن نتیجه موقع زدن دکمه بازخورد
            st.session_state["last_evaluated_text"] = sms_text
            st.session_state["is_phishing"] = is_phishing
            st.session_state["phishing_prob"] = phishing_prob
            st.session_state["has_result"] = True

        except Exception as error:
            st.error("در هنگام بررسی پیامک مشکلی رخ داد.")
            st.caption(f"جزئیات خطا: {error}")


# ============================================================
# نمایش نتیجه و بخش بازخورد
# ============================================================

if st.session_state.get("has_result", False):
    st.divider()
    
    is_phishing = st.session_state["is_phishing"]
    phishing_prob = st.session_state["phishing_prob"]
    eval_text = st.session_state["last_evaluated_text"]

    if is_phishing:
        st.error("⚠️ این پیامک مشکوک به فیشینگ تشخیص داده شد.")
    else:
        st.success("✅ این پیامک مشکوک به فیشینگ تشخیص داده نشد.")

    st.metric("احتمال فیشینگ", f"{phishing_prob * 100:.1f}%")

    # بخش بازخورد انسانی
    st.write("---")
    st.subheader("آیا تشخیص مدل درست بود؟")
    col1, col2 = st.columns(2)

    if is_phishing:
        if col1.button("✅ بله، واقعاً فیشینگ است", use_container_width=True):
            save_feedback(eval_text, "phishing")
            st.toast("بازخورد ثبت شد! ممنون از شما.")
        if col2.button("❌ خیر، پیامک سالمه (اشتباه شد)", use_container_width=True):
            save_feedback(eval_text, "ham")
            st.toast("گزارش اشتباه ثبت شد. مدل به زودی اصلاح می‌شود.")
    else:
        if col1.button("✅ بله، پیامک سالمه", use_container_width=True):
            save_feedback(eval_text, "ham")
            st.toast("بازخورد ثبت شد! ممنون از شما.")
        if col2.button("❌ خیر، فیشینگه (اشتباه شد)", use_container_width=True):
            save_feedback(eval_text, "phishing")
            st.toast("گزارش اشتباه ثبت شد. مدل به زودی اصلاح می‌شود.")

    # بررسی و رترین خودکار در صورت رسیدن به حد نصاب
    from update_model import maybe_update_model

    if maybe_update_model():
        st.success("🔁 مدل با دریافت ۵ بازخورد جدید به‌صورت خودکار مجدداً آموزش دید و به‌روز شد!")
        st.cache_resource.clear()


# ============================================================
# توضیح پایانی
# ============================================================

st.divider()
st.caption(
    "توجه: نتیجه سامانه یک ارزیابی خودکار است و به‌تنهایی "
    "نمی‌تواند سالم یا مخرب بودن قطعی یک پیامک را تضمین کند."
)
