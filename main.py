import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# 1. Load dataset
# -----------------------------
@st.cache_data
def load_data():
    # Dataset from Kaggle: Disease Prediction Dataset 
    df = pd.read_csv("Training.csv")
    return df

df = load_data()

# -----------------------------
# 2. Model training
# -----------------------------
X = df.drop("prognosis", axis=1)
y = df["prognosis"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# -----------------------------
# 3. Streamlit interface
# -----------------------------
st.set_page_config(page_title="Diseases Prediction")
st.title("🩺 Diseases Prediction")

# --- Prediction section ---
st.header("📝 Input your details and symptoms:")
sex = st.selectbox("Sex:", ["Male", "Female"])
age = st.slider("Age:", min_value=0, max_value=120)
height = st.slider("Height (cm):", min_value=0, max_value=250)
weight = st.slider("Weight (kg):", min_value=0, max_value=300)

# get list of symptoms from dataset columns
symptoms = X.columns.tolist()
symptoms = [s.replace("_", " ").title() for s in symptoms]
selected = st.multiselect("Select your symptoms:", symptoms)

input_data = [0]*len(symptoms)
for s in selected:
    idx = symptoms.index(s)
    input_data[idx] = 1

if st.button("🔍 Predict"):
    st.markdown("### Results:")
    bmi = weight / ((height / 100) ** 2)

    # Draw gauge chart for BMI
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=bmi,
        title={'text': "Body Mass Index (BMI)"},
        gauge={
            'axis': {'range': [0, 40]},
            'bar': {'color': "blue"},
            'steps': [
                {'range': [0, 18.5], 'color': "lightblue"},
                {'range': [18.5, 25], 'color': "lightgreen"},
                {'range': [25, 30], 'color': "orange"},
                {'range': [30, 40], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': bmi
            }
        }
    ))

    st.plotly_chart(fig)

    # BMI category explanation
    if bmi < 18.5:
        st.info("You are in the **underweight** category.")
    elif bmi < 25:
        st.success("You are in the **normal weight** category.")
    elif bmi < 30:
        st.warning("You are in the **overweight** category.")
    else:
        st.error("You are in the **obese** category.")

    # Display BMI categories table
    st.subheader("📖 BMI Categories (Adults)")
    bmi_summary = pd.DataFrame({
        "Category": ["Underweight", "Normal weight", "Overweight", "Obese"],
        "BMI Range": ["< 18.5", "18.5 - 24.9", "25 - 29.9", ">= 30"],
        "Color": ["Light blue", "Light green", "Orange", "Red"]
    })
    st.table(bmi_summary)

    # PREDICTION
    prediction = model.predict([input_data])[0]
    proba = model.predict_proba([input_data])[0]
    # st.success(f"👉 You may have: **{prediction}**")

    # Show top 5 diseases with highest probability
    proba_df = pd.DataFrame({
        "Disease": model.classes_,
        "Probability (%)": proba * 100
    }).sort_values(by="Probability (%)", ascending=False).head(5)

    st.header("Top 5 diseases with highest probability you may have:")
    # Draw bar chart with %
    fig = px.bar(
        proba_df,
        x="Disease",
        y="Probability (%)",
        color="Disease", 
        title="",
        labels={"Disease":"Disease", "Probability (%)":"Probability (%)"},
        text=proba_df["Probability (%)"].round(1)
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig)

    # --- STATISTICS ---
    st.header("📊 Statistics of disease occurrence in the dataset")

    disease_counts = df['prognosis'].value_counts().reset_index()
    disease_counts.columns = ['Disease', 'Count']

    fig = px.pie(disease_counts, values='Count', names='Disease',
                title='')
    st.plotly_chart(fig)

