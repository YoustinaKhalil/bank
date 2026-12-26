import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Bank Deposit Prediction', page_icon='🏦', layout='centered')

# column name: (English, Arabic)
FIELDS = {
    'age': ('Age', 'السن'), 'job': ('Job', 'الوظيفة'),
    'marital': ('Marital status', 'الحالة الاجتماعية'),
    'education': ('Education', 'التعليم'), 'default': ('Credit default', 'متعثر في السداد'),
    'balance': ('Balance', 'الرصيد'), 'housing': ('Housing loan', 'قرض سكن'),
    'loan': ('Personal loan', 'قرض شخصي'), 'contact': ('Contact type', 'وسيلة الاتصال'),
    'day': ('Day of month', 'يوم الشهر'), 'month': ('Month', 'الشهر'),
    'campaign': ('Contacts in this campaign', 'مرات الاتصال في الحملة'),
    'pdays': ('Days since last contact (-1 = never)', 'أيام من آخر اتصال (-1 يعني مفيش)'),
    'previous': ('Previous contacts', 'اتصالات سابقة'),
    'poutcome': ('Previous outcome', 'نتيجة الحملة السابقة'),
}

AR_VALUES = {
    'yes': 'نعم', 'no': 'لا', 'unknown': 'غير معروف',
    'admin.': 'إداري', 'blue-collar': 'عامل', 'entrepreneur': 'رائد أعمال',
    'housemaid': 'عمالة منزلية', 'management': 'مدير', 'retired': 'متقاعد',
    'self-employed': 'عمل حر', 'services': 'خدمات', 'student': 'طالب',
    'technician': 'فني', 'unemployed': 'بدون عمل',
    'married': 'متزوج', 'single': 'أعزب', 'divorced': 'مطلق',
    'primary': 'ابتدائي', 'secondary': 'ثانوي', 'tertiary': 'جامعي',
    'cellular': 'موبايل', 'telephone': 'تليفون أرضي',
    'jan': 'يناير', 'feb': 'فبراير', 'mar': 'مارس', 'apr': 'أبريل', 'may': 'مايو',
    'jun': 'يونيو', 'jul': 'يوليو', 'aug': 'أغسطس', 'sep': 'سبتمبر',
    'oct': 'أكتوبر', 'nov': 'نوفمبر', 'dec': 'ديسمبر',
    'success': 'ناجحة', 'failure': 'فاشلة', 'other': 'أخرى',
}

MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
ORDER = {'month': MONTHS, 'education': ['primary', 'secondary', 'tertiary', 'unknown']}
THEMES = {  # base, background, boxes, text
    'light': ('light', '#f4f6fb', '#ffffff', '#1f2330'),
    'dark': ('dark', '#0b1220', '#17243a', '#fafafa'),
}

_, c1, c2 = st.columns([2.4, 1, 1])
lang = c1.selectbox('Language / اللغة', ['عربي', 'English'], key='lang')
ar = lang == 'عربي'
MODES = {'light': '☀️ فاتح / Light', 'dark': '🌙 أسود / Dark'}
mode = c2.selectbox('Appearance / المظهر', list(MODES), format_func=MODES.get, key='mode')

# Streamlit's own theme colours every widget and dropdown list correctly.
# (set_option on a private module: fine for a local, single-user app)
keys = ['base', 'backgroundColor', 'secondaryBackgroundColor', 'textColor']
if any(st._config.get_option(f'theme.{k}') != v for k, v in zip(keys, THEMES[mode])):
    for k, v in zip(keys, THEMES[mode]):
        st._config.set_option(f'theme.{k}', v)
    st.rerun()


def t(en, arabic):
    return arabic if ar else en


def show(v):
    return AR_VALUES.get(v, v) if ar else v


st.markdown(f'''<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap');
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label {{font-family:Cairo, sans-serif;}}
[data-testid="stMain"] {{direction:{'rtl' if ar else 'ltr'};}}
.block-container {{max-width:1080px;}}
.hero {{background:linear-gradient(120deg,#1e3a8a,#2563eb 65%,#38bdf8);
    border-radius:18px; padding:30px; margin:10px 0 18px;}}
.hero h1, .hero p {{color:#fff !important; margin:0;}}
</style>''', unsafe_allow_html=True)


@st.cache_resource
def load():
    return joblib.load('model.joblib')


bundle = load()
model, data = bundle['model'], bundle['data']

# allowed ranges for the numeric fields
LIMITS = {'age': (18, 95), 'balance': (-10000, 100000), 'day': (1, 31),
          'campaign': (1, 63), 'pdays': (-1, 999), 'previous': (0, 60)}


def check(v):
    errors = []
    for name, (low, high) in LIMITS.items():
        x, label = v[name], FIELDS[name][ar]
        if pd.isna(x):
            errors.append(t(f'{label}: is empty', f'{label}: الخانة فاضية'))
        elif not low <= x <= high or x != int(x):
            errors.append(t(f'{label}: must be a whole number from {low} to {high}',
                            f'{label}: لازم رقم صحيح من {low} لـ {high}'))
    for name in data.columns.drop(list(LIMITS)):
        if v[name] not in set(data[name]):
            errors.append(t(f'{FIELDS[name][0]}: unknown value', f'{FIELDS[name][1]}: قيمة غير معروفة'))
    if errors:
        return errors
    last_day = {'feb': 29, 'apr': 30, 'jun': 30, 'sep': 30, 'nov': 30}.get(v['month'], 31)
    if v['day'] > last_day:
        errors.append(t('This day does not exist in the chosen month', 'اليوم ده مش موجود في الشهر المختار'))
    if v['pdays'] == 0:
        errors.append(t('Days since last contact: use -1 or 1 and above',
                        'أيام من آخر اتصال: اكتب -1 أو 1 فأكتر'))
    if (v['pdays'] == -1) != (v['previous'] == 0):
        errors.append(t('If there was no earlier contact, days must be -1 and previous contacts 0',
                        'لو مفيش اتصال سابق: الأيام لازم -1 والاتصالات السابقة 0، والعكس'))
    if v['previous'] == 0 and v['poutcome'] != 'unknown':
        errors.append(t('No previous contacts, so the previous outcome must be unknown',
                        'مفيش اتصالات سابقة، فنتيجة الحملة السابقة لازم تكون غير معروف'))
    if v['job'] == 'retired' and v['age'] < 35:
        errors.append(t('Retired at this age is not plausible', 'متقاعد في السن ده مش منطقي'))
    if v['job'] == 'student' and v['age'] > 60:
        errors.append(t('Student at this age is not plausible', 'طالب في السن ده مش منطقي'))
    return errors


title = t('Term Deposit Prediction', 'توقع الاشتراك في الوديعة')
sub = t('A smart system that estimates the chance a customer subscribes',
        'نظام ذكي لتقدير احتمالية اشتراك العميل في الوديعة')
st.markdown(f'<div class="hero"><h1>🏦 {title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)

SECTIONS = [
    (t('Personal & Financial Information', 'البيانات الشخصية والمالية'),
     ['age', 'job', 'marital', 'education', 'balance'], ['default', 'housing', 'loan']),
    (t('Campaign Information', 'بيانات الحملة'),
     ['contact', 'day', 'month', 'campaign', 'pdays', 'previous', 'poutcome'], []),
]

one, many = st.tabs([t('👤 Single Customer', '👤 عميل واحد'), t('📁 CSV File', '📁 ملف CSV')])

with one:
    values = {}
    for heading, fields, checks in SECTIONS:
        st.subheader(heading)
        with st.container(border=True):
            cols = st.columns(3)
            for i, name in enumerate(fields):
                with cols[i % 3]:
                    col, label = data[name], FIELDS[name][ar]
                    if name in LIMITS:
                        values[name] = st.number_input(
                            label, value=int(col.median()), step=1, key=name)
                    else:
                        options = [o for o in ORDER.get(name, sorted(col.unique())) if o in set(col)]
                        start = options.index('unknown') if name == 'poutcome' else 0
                        values[name] = st.selectbox(
                            label, options, index=start, format_func=show, key=name)
            if checks:
                st.divider()
                for box, name in zip(st.columns(3), checks):
                    values[name] = 'yes' if box.checkbox(FIELDS[name][ar], key=name) else 'no'

    if st.button(t('Predict', 'توقع'), type='primary'):
        errors = check(values)
        if errors:
            for e in errors:
                st.error('⚠️ ' + e)
        else:
            row = pd.DataFrame([values])[list(data.columns)].astype(data.dtypes.to_dict())
            p = model.predict_proba(row)[0, 1]
            st.metric(t('Subscription probability', 'احتمال الاشتراك'), f'{p:.1%}')
            st.progress(float(p))
            if p >= 0.5:
                st.success(t('Likely to subscribe', 'غالباً هيشترك'))
            else:
                st.warning(t('Unlikely to subscribe', 'غالباً مش هيشترك'))

with many:
    file = st.file_uploader(t('Upload a CSV of customers', 'ارفع ملف CSV للعملاء'), type='csv')
    if file:
        try:
            df = pd.read_csv(file)
        except (ValueError, UnicodeDecodeError):
            st.error(t('Could not read this file', 'مش قادر أقرا الملف ده'))
            st.stop()
        missing = [c for c in data.columns if c not in df.columns]
        if missing or df.empty:
            st.error(t('The file is empty or missing columns: ',
                       'الملف فاضي أو ناقص أعمدة: ') + ', '.join(missing))
            st.stop()
        x = df[list(data.columns)].copy()
        for c in LIMITS:
            x[c] = pd.to_numeric(x[c], errors='coerce')
        df['errors'] = [' | '.join(check(r)) for r in x.to_dict('records')]
        ok = df['errors'] == ''
        df['probability'] = float('nan')
        if ok.any():
            good = x[ok].astype(data.dtypes.to_dict())
            df.loc[ok, 'probability'] = model.predict_proba(good)[:, 1].round(3)
        if (~ok).any():
            st.warning(t(f'{(~ok).sum()} rows have errors and were not predicted',
                         f'{(~ok).sum()} صف فيهم أخطاء ومتعملهمش توقع'))
        st.dataframe(df.head(100))
        st.download_button(t('Download results', 'تحميل النتائج'),
                           df.to_csv(index=False).encode('utf-8-sig'), 'predictions.csv')