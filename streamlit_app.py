
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import speech_recognition as sr
from gtts import gTTS

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = PROJECT
MODEL_DIR = PROJECT
OUTPUT_DIR = os.path.join(PROJECT, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)
# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

nutrition_df = pd.read_csv(
    os.path.join(DATASET_DIR, "nutrition_dataset.csv")
)

# --------------------------------------------------
# LOAD AI MODEL
# --------------------------------------------------

model = None
scaler = None
label_encoder = None

try:
    from tensorflow.keras.models import load_model

    model = load_model(
        os.path.join(MODEL_DIR, "symptom_model.keras")
    )

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)

except Exception as e:
    st.warning("AI prediction model could not be loaded.")

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="NutrientCare AI",
    page_icon="🥗",
    layout="wide"
)

# --------------------------------------------------

# --------------------------------------------------
# PREMIUM DESIGN
# --------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #f0faf6 0%,
            #f5f8ff 100%
        );
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    h1, h2, h3 {
        color: #145c50 !important;
        font-weight: 750 !important;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #d9eee6;
        padding: 20px;
        border-radius: 18px;
        box-shadow: 0 5px 18px rgba(20, 92, 80, 0.07);
    }

    div.stButton > button {
        background: linear-gradient(
            90deg,
            #168c73,
            #25b58d
        );
        color: white;
        border: none;
        border-radius: 12px;
        padding: 10px 22px;
        font-weight: 650;
    }

    div.stButton > button:hover {
        background: #116c59;
        color: white;
        border: none;
    }

    button[data-baseweb="tab"] {
        border-radius: 10px;
        padding: 12px 15px;
        font-weight: 600;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: #dff5ec;
        color: #116c59;
    }

    [data-testid="stSidebar"] {
        background: #e6f5ee;
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(
            135deg,
            #145c50,
            #25b58d
        );
        padding: 32px;
        border-radius: 22px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 10px 30px rgba(20, 92, 80, 0.18);
    }

    .hero h1 {
        color: white !important;
        margin-bottom: 8px;
    }

    .hero p {
        color: #f2fffb;
        font-size: 17px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 🥗 NutrientCare AI")
    st.write("Smart Nutrition & Health Assistant")

    st.markdown("---")

    st.info(
        "NutrientCare AI provides general nutrition "
        "and educational health guidance."
    )

    st.markdown("---")
    st.caption("AI Project • Final Exam Demo")

# --------------------------------------------------
# HERO
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>Your Smart Nutrition and Health Assistant</h1>
        <p>
        Explore nutrition, balanced diets, health assessment,
        voice assistance and educational AI predictions.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏠 Home",
    "💬 Text Chat",
    "🎤 Voice Assistant",
    "🥗 Nutrition Analysis",
    "🍎 Balanced Diet",
    "📊 Health Assessment",
    "🤖 AI Prediction"
])

# --------------------------------------------------
# HOME
# --------------------------------------------------

with tab1:

    st.subheader("Welcome to NutrientCare AI")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Nutrition Foods", len(nutrition_df))

    with c2:
        st.metric("AI Symptoms", "14")

    with c3:
        st.metric("AI Conditions", "11")

    st.markdown("---")

    st.write(
        "Use the tabs above to explore the different modules "
        "of your smart nutrition assistant."
    )

    st.success(
        "Tip: Try asking the Text Chat: "
        "What are good sources of protein?"
    )

# --------------------------------------------------
# TEXT CHAT
# --------------------------------------------------

with tab2:

    st.header("💬 Nutrition Chat")

    user_message = st.text_input(
        "Ask a nutrition question:"
    )

    if st.button("Ask NutrientCare AI", key="chat_button"):

        if not user_message.strip():
            st.warning("Please enter a question.")

        else:

            msg = user_message.lower()

            if "protein" in msg:
                response = (
                    "Good protein sources include eggs, chicken, "
                    "fish, beans, lentils, milk, yogurt, and nuts."
                )

            elif "calcium" in msg:
                response = (
                    "Good calcium sources include milk, yogurt, "
                    "cheese, leafy green vegetables, and fortified foods."
                )

            elif "iron" in msg:
                response = (
                    "Iron-rich foods include lentils, beans, spinach, "
                    "meat, and fortified cereals."
                )

            elif "vitamin c" in msg:
                response = (
                    "Vitamin C is found in oranges, citrus fruits, "
                    "guava, tomatoes, and peppers."
                )

            elif "fiber" in msg:
                response = (
                    "Good fiber sources include oats, fruits, "
                    "vegetables, beans, lentils, and whole grains."
                )

            elif "vitamin d" in msg:
                response = (
                    "Vitamin D can be obtained from fortified foods, "
                    "eggs, fatty fish, and safe sunlight exposure."
                )

            else:
                response = (
                    "I can provide general nutrition information "
                    "about protein, iron, calcium, vitamin D, "
                    "vitamin C, fiber, foods, and balanced diets."
                )

            st.success(response)

# --------------------------------------------------
# VOICE ASSISTANT
# --------------------------------------------------

# --------------------------------------------------
# VOICE ASSISTANT
# --------------------------------------------------

with tab3:

    def nutrientcare_response(user_message):
        message = user_message.lower()

        if "protein" in message:
            return "Good protein sources include eggs, chicken, fish, beans, lentils, milk, yogurt, and nuts."

        elif "calcium" in message:
            return "Calcium sources include milk, yogurt, cheese, and leafy green vegetables."

        elif "iron" in message:
            return "Iron sources include spinach, lentils, beans, meat, and fortified cereals."

        elif "vitamin c" in message:
            return "Vitamin C sources include oranges, lemons, strawberries, and guava."

        elif "fiber" in message:
            return "Fiber sources include oats, fruits, vegetables, beans, and whole grains."

        elif "vitamin d" in message:
            return "Vitamin D supports bone health. Sources include fortified milk, eggs, and some fish."

        else:
            return "I can help with general nutrition information. Please ask about protein, calcium, iron, vitamins, or fiber."


    st.header("🎤 Voice Assistant")

    st.write(
        "Record your question and NutrientCare AI will "
        "convert your voice into text."
    )

    audio = st.audio_input(
        "Record your nutrition question",
        key="voice_assistant_tab3"
    )

    if audio is not None:

        try:
            recognizer = sr.Recognizer()

            temp_audio = os.path.join(
                OUTPUT_DIR,
                "user_voice_input.wav"
            )

            with open(temp_audio, "wb") as f:
                f.write(audio.getvalue())

            with sr.AudioFile(temp_audio) as source:
                audio_data = recognizer.record(source)

            user_text = recognizer.recognize_google(
                audio_data,
                language="en-US"
            )

            st.success("Voice converted into text!")
            st.write("**You said:**", user_text)

            response = nutrientcare_response(user_text)

            st.write("**NutrientCare AI:**", response)

            tts = gTTS(text=response, lang="en")

            audio_path = os.path.join(
                OUTPUT_DIR,
                "nutrientcare_voice_reply.mp3"
            )

            tts.save(audio_path)
            st.audio(audio_path)

        except sr.UnknownValueError:
            st.warning("Sorry, I could not understand your voice. Please try again.")

        except sr.RequestError:
            st.error("Speech recognition service is unavailable. Please try again.")

        except Exception as e:
            st.error(f"Voice processing error: {e}")
# --------------------------------------------------
# --------------------------------------------------

with tab4:

    st.header("🥗 Nutrition Analysis")

    food = st.selectbox(
        "Select a food",
        nutrition_df["Food"].tolist()
    )

    if st.button(
        "Analyze Nutrition",
        key="nutrition_button"
    ):

        row = nutrition_df[
            nutrition_df["Food"] == food
        ].iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Calories",
                f"{row['Calories']} kcal"
            )

        with c2:
            st.metric(
                "Protein",
                f"{row['Protein']} g"
            )

        with c3:
            st.metric(
                "Carbohydrates",
                f"{row['Carbohydrates']} g"
            )

        with c4:
            st.metric(
                "Fats",
                f"{row['Fats']} g"
            )

# --------------------------------------------------
# BALANCED DIET
# --------------------------------------------------

with tab5:

    st.header("🍎 Balanced Diet")

    foods = st.multiselect(
        "Select foods for your meal",
        nutrition_df["Food"].tolist()
    )

    if st.button(
        "Calculate Meal Nutrition",
        key="diet_button"
    ):

        if not foods:
            st.warning(
                "Please select at least one food."
            )

        else:

            selected = nutrition_df[
                nutrition_df["Food"].isin(foods)
            ]

            calories = selected["Calories"].sum()
            protein = selected["Protein"].sum()
            carbs = selected["Carbohydrates"].sum()
            fats = selected["Fats"].sum()

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric(
                    "Calories",
                    f"{calories:.1f} kcal"
                )

            with c2:
                st.metric(
                    "Protein",
                    f"{protein:.1f} g"
                )

            with c3:
                st.metric(
                    "Carbs",
                    f"{carbs:.1f} g"
                )

            with c4:
                st.metric(
                    "Fats",
                    f"{fats:.1f} g"
                )

# --------------------------------------------------
# HEALTH ASSESSMENT
# --------------------------------------------------

with tab6:

    st.header("📊 Health Assessment")

    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=20
        )

        weight = st.number_input(
            "Weight (kg)",
            min_value=1.0,
            max_value=300.0,
            value=60.0
        )

    with c2:
        height = st.number_input(
            "Height (cm)",
            min_value=50.0,
            max_value=250.0,
            value=170.0
        )

        meals = st.selectbox(
            "Meals per day",
            [
                "Less than 2 meals",
                "2–3 meals",
                "3 or more balanced meals"
            ]
        )

    with c3:

        protein = st.selectbox(
            "Protein intake",
            ["Rarely", "Sometimes", "Regularly"]
        )

        fruits = st.selectbox(
            "Fruits & Vegetables",
            ["Rarely", "Sometimes", "Regularly"]
        )

    water = st.selectbox(
        "Water intake",
        ["Low", "Moderate", "Good"]
    )

    activity = st.selectbox(
        "Physical Activity",
        ["Rarely", "Sometimes", "Regularly"]
    )

    sleep = st.selectbox(
        "Sleep",
        [
            "Less than 6 hours",
            "6–8 hours",
            "More than 8 hours"
        ]
    )

    if st.button(
        "Assess Health",
        key="assessment_button"
    ):

        bmi = weight / ((height / 100) ** 2)

        st.subheader("Assessment Result")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "BMI",
                round(bmi, 2)
            )

        with c2:
            st.metric(
                "Age",
                age
            )

        if activity == "Regularly":
            st.success(
                "Good regular activity level."
            )
        elif activity == "Sometimes":
            st.info(
                "Consider maintaining a consistent activity routine."
            )
        else:
            st.warning(
                "Consider discussing suitable activity options "
                "with a health professional."
            )

        st.caption(
            "BMI is a screening measure, not a medical diagnosis. "
            "For teenagers, BMI needs age- and sex-specific interpretation."
        )

        st.write("Meals:", meals)
        st.write("Protein:", protein)
        st.write("Fruits & Vegetables:", fruits)
        st.write("Water:", water)
        st.write("Sleep:", sleep)

# --------------------------------------------------
# AI PREDICTION
# --------------------------------------------------

with tab7:

    st.header("🤖 AI Symptom Prediction")

    st.write(
        "Select symptoms for an educational neural network model."
    )

    symptom_names = [
        "fever",
        "headache",
        "body_pain",
        "cough",
        "sore_throat",
        "nausea",
        "vomiting",
        "joint_pain",
        "skin_rash",
        "fatigue",
        "abdominal_pain",
        "diarrhea",
        "excessive_thirst",
        "frequent_urination"
    ]

    selected = []

    col1, col2 = st.columns(2)

    for i, symptom in enumerate(symptom_names):

        with (col1 if i < 7 else col2):

            value = st.checkbox(
                symptom.replace("_", " ").title(),
                key="prediction_" + symptom
            )

            selected.append(int(value))

    if st.button(
        "Run AI Prediction",
        key="prediction_button"
    ):

        if sum(selected) == 0:

            st.warning(
                "Please select at least one symptom."
            )

        elif model is None:

            st.error(
                "AI model is not available."
            )

        else:

            input_data = pd.DataFrame(
                [selected],
                columns=symptom_names
            )

            input_scaled = scaler.transform(
                input_data
            )

            prediction = model.predict(
                input_scaled,
                verbose=0
            )

            index = np.argmax(
                prediction,
                axis=1
            )[0]

            predicted_condition = (
                label_encoder.inverse_transform(
                    [index]
                )[0]
            )

            st.subheader("AI Model Output")

            st.info(
                "Closest predicted category: "
                + predicted_condition
            )

            st.warning(
                "Educational demonstration only. "
                "This is NOT a medical diagnosis. "
                "The model uses a small synthetic dataset "
                "and is not clinically validated."
            )

            st.caption(
                "For real health concerns, consult a qualified "
                "health professional."
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "NutrientCare AI • Smart Nutrition Chatbot • "
    "Educational AI Project"
)
