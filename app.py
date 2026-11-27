import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    return joblib.load("diabetes_model.pkl")


model = load_model()

INPUT_DEFAULTS = {
    "pregnancies": 1,
    "glucose": 120.0,
    "blood_pressure": 70.0,
    "skin_thickness": 20.0,
    "insulin": 79.0,
    "bmi": 25.0,
    "diabetes_pedigree": 0.5,
    "age": 30,
}

MISSING_MEASUREMENT_FIELDS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

for key, default_value in INPUT_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


def reset_inputs():
    for key, value in INPUT_DEFAULTS.items():
        st.session_state[key] = value
    st.session_state.pop("prediction_result", None)


st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --black: #0B0B0B;
        --charcoal: #151515;
        --card: #1C1C1C;
        --red: #FF2D2D;
        --deep-red: #C90000;
        --white: #FFFFFF;
        --grey: #BDBDBD;
        --green: #42B883;
    }

    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
    .stApp {
        background: var(--black) !important;
        color: var(--white) !important;
    }

    [data-testid="stHeader"] {
        background: var(--black);
    }

    [data-testid="stToolbar"] {
        background: var(--black);
    }

    [data-testid="stSidebar"] {
        background: var(--charcoal);
        border-right: 1px solid rgba(255, 45, 45, 0.28);
    }

    [data-testid="stSidebar"] > div:first-child {
        background: var(--charcoal);
    }

    [data-testid="stSidebarContent"] {
        background: var(--charcoal);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3.5rem;
    }

    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        color: var(--white) !important;
        letter-spacing: -0.02em;
    }

    p, li, [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stCaptionContainer"] {
        color: var(--grey);
    }

    strong, b {
        color: var(--white);
    }

    [data-testid="stCaptionContainer"] {
        font-size: 0.9rem;
    }

    [data-testid="stForm"] {
        background: var(--charcoal);
        border: 1px solid rgba(255, 45, 45, 0.3);
        border-radius: 18px;
        padding: 1.5rem 1.6rem 1.6rem;
        box-shadow: 0 10px 34px rgba(201, 0, 0, 0.1);
    }

    [data-testid="stVerticalBlockBorderWrapper"] > div {
        background: var(--card);
        border-color: rgba(255, 45, 45, 0.26) !important;
        border-radius: 16px;
        box-shadow: 0 8px 26px rgba(0, 0, 0, 0.24);
    }

    [data-testid="stMetric"] {
        background: var(--charcoal);
        border: 1px solid rgba(255, 45, 45, 0.34);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: var(--grey) !important;
        font-size: 0.95rem;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: var(--white) !important;
        font-weight: 750;
    }

    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    label,
    .stNumberInput label {
        color: var(--white) !important;
        font-size: 0.98rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stTooltipIcon"] {
        color: var(--grey) !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] input {
        background-color: var(--black) !important;
        color: var(--white) !important;
        border-color: rgba(255, 45, 45, 0.38) !important;
        border-radius: 10px !important;
    }

    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        caret-color: var(--red);
    }

    input::placeholder,
    textarea::placeholder {
        color: var(--grey) !important;
        opacity: 1;
    }

    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: var(--red) !important;
        box-shadow: 0 0 0 1px var(--red) !important;
    }

    [data-testid="stNumberInput"] button {
        background: var(--card) !important;
        color: var(--white) !important;
        border-color: rgba(255, 45, 45, 0.3) !important;
    }

    [data-testid="stNumberInput"] button:hover {
        color: var(--red) !important;
        border-color: var(--red) !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [data-baseweb="select"] ul {
        background: var(--card) !important;
        color: var(--white) !important;
    }

    [data-baseweb="menu"] li,
    [data-baseweb="select"] li {
        color: var(--white) !important;
    }

    [data-baseweb="menu"] li:hover,
    [data-baseweb="select"] li:hover {
        background: var(--deep-red) !important;
    }

    [data-testid="stFormSubmitButton"] button,
    .stButton > button {
        min-height: 3rem;
        border: 1px solid var(--red) !important;
        border-radius: 11px;
        background: var(--red) !important;
        color: var(--white) !important;
        font-size: 0.98rem;
        font-weight: 800;
        letter-spacing: 0.045em;
        transition: background-color 140ms ease, box-shadow 140ms ease,
                    border-color 140ms ease;
    }

    [data-testid="stFormSubmitButton"] button:hover,
    .stButton > button:hover {
        background: var(--deep-red) !important;
        border-color: var(--deep-red) !important;
        color: var(--white) !important;
        box-shadow: 0 5px 18px rgba(201, 0, 0, 0.3);
    }

    [data-testid="stSidebar"] .stButton > button {
        background: transparent !important;
        color: var(--red) !important;
        border: 1px solid var(--red) !important;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(255, 45, 45, 0.12) !important;
        color: var(--white) !important;
        box-shadow: none;
    }

    [data-testid="stAlert"] {
        background: var(--charcoal) !important;
        color: var(--white) !important;
        border: 1px solid rgba(255, 45, 45, 0.42) !important;
        border-radius: 12px;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span {
        color: var(--white) !important;
    }

    [data-testid="stProgress"] [role="progressbar"] {
        background: var(--charcoal) !important;
        border: 1px solid rgba(255, 45, 45, 0.3);
        border-radius: 999px;
        height: 0.7rem;
    }

    [data-testid="stProgress"] [role="progressbar"] > div {
        background: var(--red) !important;
        border-radius: 999px;
    }

    [data-testid="stProgress"] p {
        color: var(--grey) !important;
    }

    [data-testid="stDivider"] hr {
        border-color: rgba(255, 45, 45, 0.28);
    }

    .hero-kicker, .section-kicker, .sidebar-kicker {
        color: var(--red);
        font-size: 0.8rem;
        font-weight: 800;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }

    .hero-title {
        color: var(--white);
        font-size: clamp(2.4rem, 5vw, 4.2rem);
        font-weight: 850;
        letter-spacing: -0.055em;
        line-height: 1.02;
        margin: 0.55rem 0 0.8rem;
    }

    .hero-title [data-heading-text] {
        color: var(--white) !important;
    }

    .hero-title .hero-highlight {
        color: var(--red);
    }

    .hero-subtitle {
        color: var(--grey);
        font-size: 1.12rem;
        line-height: 1.6;
        margin: 0;
    }

    .hero-icon {
        align-items: center;
        border: 1px solid rgba(255, 45, 45, 0.42);
        border-radius: 16px;
        color: var(--red);
        display: flex;
        font-size: 2.5rem;
        height: 5.2rem;
        justify-content: center;
        margin: 0 auto;
        width: 5.2rem;
        box-shadow: 0 0 24px rgba(201, 0, 0, 0.12);
    }

    .hero-model-label {
        color: var(--grey);
        font-size: 0.78rem;
        letter-spacing: 0.12em;
        margin-top: 0.75rem;
        text-align: center;
        text-transform: uppercase;
    }

    .disclaimer {
        background: var(--charcoal);
        border: 1px solid rgba(255, 45, 45, 0.38);
        border-left: 4px solid var(--red);
        border-radius: 10px;
        color: var(--grey);
        line-height: 1.55;
        margin: 1.2rem 0;
        padding: 0.9rem 1.1rem;
    }

    .disclaimer strong {
        color: var(--white);
    }

    .side-note {
        background: var(--card);
        border: 1px solid rgba(255, 45, 45, 0.3);
        border-radius: 10px;
        color: var(--grey);
        font-size: 0.9rem;
        line-height: 1.55;
        margin: 1rem 0;
        padding: 0.9rem;
    }

    .result-status {
        background: var(--charcoal);
        border: 1px solid rgba(255, 45, 45, 0.4);
        border-left: 5px solid var(--red);
        border-radius: 12px;
        margin-bottom: 1rem;
        padding: 1.1rem 1.2rem;
    }

    .result-status.negative {
        border-color: rgba(66, 184, 131, 0.55);
        border-left-color: var(--green);
    }

    .result-label {
        color: var(--grey);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    .result-value {
        color: var(--red);
        font-size: clamp(1.45rem, 3vw, 2rem);
        font-weight: 850;
        margin-top: 0.25rem;
    }

    .result-status.negative .result-value {
        color: var(--green);
    }

    .feature-list {
        color: var(--grey);
        font-size: 0.94rem;
        line-height: 1.9;
    }

    .feature-list strong {
        color: var(--white);
    }

    .step-number {
        color: var(--red);
        font-weight: 850;
        letter-spacing: 0.08em;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1.1rem 1rem 2.5rem;
        }

        [data-testid="stForm"] {
            padding: 1rem 0.9rem;
        }

        .hero-title {
            font-size: clamp(2.15rem, 11vw, 3.2rem);
        }

        .hero-subtitle {
            font-size: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_feature_guide():
    st.sidebar.markdown(
        '<div class="sidebar-kicker">Health AI dashboard</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("## Project overview")
    st.sidebar.markdown(
        "A classroom demonstration powered by a trained Decision Tree "
        "pipeline. Predictions are estimates, not clinical advice."
    )
    st.sidebar.markdown("### Patient feature guide")
    st.sidebar.markdown(
        """
        <div class="feature-list">
        <strong>Pregnancies</strong> — Number of pregnancies<br>
        <strong>Glucose</strong> — Plasma glucose (mg/dL)<br>
        <strong>Blood Pressure</strong> — Diastolic pressure (mm Hg)<br>
        <strong>Skin Thickness</strong> — Triceps fold (mm)<br>
        <strong>Insulin</strong> — Serum insulin (mu U/mL)<br>
        <strong>BMI</strong> — Body mass index (kg/m²)<br>
        <strong>Diabetes Pedigree Function</strong> — Family-history feature<br>
        <strong>Age</strong> — Age in years
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        """
        <div class="side-note">
        For Glucose, Blood Pressure, Skin Thickness, Insulin, and BMI, enter
        <strong>0</strong> when the measurement is unavailable. The trained
        pipeline will impute those missing values.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.button(
        "↺  RESET INPUTS",
        on_click=reset_inputs,
        use_container_width=True,
    )


show_feature_guide()

with st.container(border=True):
    hero_copy, hero_icon = st.columns([4, 1])
    with hero_copy:
        st.markdown(
            '<div class="hero-kicker">AI health screening</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<h1 class="hero-title">DIABETES '
            '<span class="hero-highlight">PREDICTION</span></h1>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="hero-subtitle">AI-powered health screening using '
            'Machine Learning</p>',
            unsafe_allow_html=True,
        )
    with hero_icon:
        st.markdown('<div class="hero-icon">✚</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-model-label">Decision Tree · ML</div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="disclaimer"><strong>Educational use only.</strong> This '
    'application provides an estimate from a machine-learning model. It is '
    'not a medical diagnosis and does not replace professional medical advice.'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="section-kicker">01 / Patient profile</div>', unsafe_allow_html=True)
st.header("Patient information")
st.caption(
    "Enter all eight features. Use 0 for an unavailable value only for the "
    "five measurements described in the sidebar."
)

with st.form("patient_information"):
    input_col1, input_col2 = st.columns(2, gap="large")

    with input_col1:
        st.markdown("#### Measurements")
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            step=1,
            help="Number of pregnancies.",
            key="pregnancies",
        )
        glucose = st.number_input(
            "Glucose (mg/dL)",
            min_value=0.0,
            max_value=300.0,
            step=1.0,
            help="Plasma glucose concentration. Enter 0 if unavailable.",
            key="glucose",
        )
        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)",
            min_value=0.0,
            max_value=200.0,
            step=1.0,
            help="Diastolic blood pressure. Enter 0 if unavailable.",
            key="blood_pressure",
        )
        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            help="Triceps skin-fold thickness. Enter 0 if unavailable.",
            key="skin_thickness",
        )

    with input_col2:
        st.markdown("#### Additional profile")
        insulin = st.number_input(
            "Insulin (mu U/mL)",
            min_value=0.0,
            max_value=900.0,
            step=1.0,
            help="Serum insulin measurement. Enter 0 if unavailable.",
            key="insulin",
        )
        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=0.0,
            max_value=70.0,
            step=0.1,
            format="%.1f",
            help="Body mass index. Enter 0 if unavailable.",
            key="bmi",
        )
        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            step=0.001,
            format="%.3f",
            help="Family-history-related feature used by this model.",
            key="diabetes_pedigree",
        )
        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            step=1,
            help="Patient age in years.",
            key="age",
        )

    submitted = st.form_submit_button(
        "PREDICT DIABETES",
        type="primary",
        use_container_width=True,
    )

if submitted:
    patient_data = pd.DataFrame(
        {
            "Pregnancies": [pregnancies],
            "Glucose": [glucose],
            "BloodPressure": [blood_pressure],
            "SkinThickness": [skin_thickness],
            "Insulin": [insulin],
            "BMI": [bmi],
            "DiabetesPedigreeFunction": [diabetes_pedigree],
            "Age": [age],
        }
    )

    # Let the trained pipeline's median imputer handle unavailable measurements.
    patient_data[MISSING_MEASUREMENT_FIELDS] = patient_data[
        MISSING_MEASUREMENT_FIELDS
    ].replace(0, np.nan)

    prediction = model.predict(patient_data)[0]
    probabilities = model.predict_proba(patient_data)[0]
    positive_class_index = list(model.classes_).index(1)
    st.session_state["prediction_result"] = {
        "prediction": prediction,
        "positive_probability": float(probabilities[positive_class_index]),
    }

if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    prediction = result["prediction"]
    positive_probability = result["positive_probability"]

    st.divider()
    st.markdown('<div class="section-kicker">02 / Model output</div>', unsafe_allow_html=True)
    st.header("Prediction result")
    with st.container(border=True):
        result_col, probability_col = st.columns([1.2, 1], gap="large")
        with result_col:
            if prediction == 1:
                st.markdown(
                    '<div class="result-status positive">'
                    '<div class="result-label">Model prediction</div>'
                    '<div class="result-value">POSITIVE</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.write(
                    "The model assigned this input to its positive prediction class. "
                    "This is an estimate from the model, not a diagnosis."
                )
            else:
                st.markdown(
                    '<div class="result-status negative">'
                    '<div class="result-label">Model prediction</div>'
                    '<div class="result-value">NEGATIVE</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.write(
                    "The model assigned this input to its negative prediction class. "
                    "This is an estimate from the model, not a diagnosis."
                )
        with probability_col:
            st.metric(
                "Model probability for positive class",
                f"{positive_probability:.1%}",
            )
            st.progress(
                positive_probability,
                text="Positive-class model probability",
            )

    st.markdown(
        '<div class="disclaimer"><strong>Important:</strong> The displayed '
        'probability is not a clinically validated risk score. Do not use this '
        'estimate to make healthcare decisions. Consult a qualified healthcare '
        'professional.</div>',
        unsafe_allow_html=True,
    )

st.divider()
st.markdown('<div class="section-kicker">03 / Process</div>', unsafe_allow_html=True)
st.header("How it works")
how_col1, how_col2, how_col3 = st.columns(3, gap="medium")
with how_col1:
    with st.container(border=True):
        st.markdown('<div class="step-number">STEP 01</div>', unsafe_allow_html=True)
        st.markdown("#### Enter measurements")
        st.write("Provide the eight features used by the trained model.")
with how_col2:
    with st.container(border=True):
        st.markdown('<div class="step-number">STEP 02</div>', unsafe_allow_html=True)
        st.markdown("#### Prepare the input")
        st.write(
            "Unavailable zero-valued measurements are marked missing, then "
            "handled by the pipeline's median imputer."
        )
with how_col3:
    with st.container(border=True):
        st.markdown('<div class="step-number">STEP 03</div>', unsafe_allow_html=True)
        st.markdown("#### View the estimate")
        st.write(
            "The existing pipeline returns a prediction and positive-class "
            "probability for educational demonstration."
        )
