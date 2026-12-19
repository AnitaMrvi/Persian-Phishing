import re
import hazm

# ساخت یک شیء نرمالایزر یکپارچه
normalizer = hazm.Normalizer()


def preprocess_text(text: str) -> str:
    """
    پیش‌پردازش متن فارسی برای تشخیص فیشینگ:
    1. نرمال‌سازی حروف فارسی و فاصله‌ها
    2. جایگزینی لینک‌ها و URLها با توکن [LINK]
    3. جایگزینی اعداد با توکن [NUM]
    """

    if not isinstance(text, str):
        return ""

    # 1. نرمال‌سازی متن فارسی
    text = normalizer.normalize(text)

    # 2. جایگزینی URLها و آدرس‌های وب با [LINK]
    url_pattern = r'(https?://\S+|www\.\S+|\b[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b(?:/\S*)?)'
    text = re.sub(url_pattern, ' [LINK] ', text)

    # 3. جایگزینی اعداد فارسی و انگلیسی با [NUM]
    num_pattern = r'\b\d+\b|[۰-۹]+'
    text = re.sub(num_pattern, ' [NUM] ', text)

    # 4. حذف فاصله‌های اضافی
    text = re.sub(r'\s+', ' ', text).strip()

    return text