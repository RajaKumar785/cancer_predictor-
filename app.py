import streamlit as st
import pickle
import numpy as np
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

# ---------------- INIT ---------------- #

# store result safely
if "result" not in st.session_state:
    st.session_state["result"] = "No prediction yet"

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(page_title="Cancer Predictor", page_icon="🧠", layout="wide")

# ---------------- CUSTOM CSS ---------------- #

st.markdown("""
<style>
.stApp {
    background: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
                url("https://images.unsplash.com/photo-1588776814546-1ffcf47267a5");
    background-size: cover;
    background-position: center;
}
.glass {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(10px);
    border-radius: 15px;
    padding: 20px;
    color: white;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    background: linear-gradient(45deg, #00c6ff, #0072ff);
    color: white;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ---------------- #

model = pickle.load(open("My_model.pkl", "rb"))

# ---------------- UI ---------------- #

st.title("🧠 Cancer Prediction App")
st.markdown("### AI-powered early detection system")

st.sidebar.header("🧾 Patient Details")

name = st.sidebar.text_input("Patient Name")
radius = st.sidebar.number_input("Radius Mean")
perimeter = st.sidebar.number_input("Perimeter Mean")
area = st.sidebar.number_input("Area Mean")
concavity = st.sidebar.number_input("Concavity Mean")
concave_points = st.sidebar.number_input("Concave Points Mean")

# ---------------- PREDICTION ---------------- #

if st.sidebar.button("🔍 Predict"):

    if name == "":
        st.warning("Please enter patient name")
    elif radius == 0:
        st.warning("Please enter valid values")
    else:
        input_data = np.array([[radius, perimeter, area, concavity, concave_points]])

        prediction = model.predict(input_data)
        prob = model.predict_proba(input_data)[0]

        if prediction[0] == 1:
            result = "⚠️ Cancer Detected"
            st.error(f"{name}, Cancer Detected")
            st.progress(int(prob[1]*100))
            st.write(f"Confidence: {prob[1]*100:.2f}%")
        else:
            result = "✅ No Cancer Detected"
            st.success(f"{name}, No Cancer Detected")
            st.progress(int(prob[0]*100))
            st.write(f"Confidence: {prob[0]*100:.2f}%")

        # store result safely
        st.session_state["result"] = result

        # PDF generation
        doc = SimpleDocTemplate("report.pdf")
        styles = getSampleStyleSheet()

        content = []
        content.append(Paragraph(f"Patient Name: {name}", styles["Normal"]))
        content.append(Paragraph(f"Radius Mean: {radius}", styles["Normal"]))
        content.append(Paragraph(f"Perimeter Mean: {perimeter}", styles["Normal"]))
        content.append(Paragraph(f"Area Mean: {area}", styles["Normal"]))
        content.append(Paragraph(f"Concavity Mean: {concavity}", styles["Normal"]))
        content.append(Paragraph(f"Concave Points Mean: {concave_points}", styles["Normal"]))
        content.append(Paragraph(f"Result: {result}", styles["Normal"]))

        doc.build(content)

        with open("report.pdf", "rb") as file:
            st.download_button(
                label="📄 Download Report",
                data=file,
                file_name="Cancer_Report.pdf",
                mime="application/pdf"
            )

# ---------------- RESULT CARD ---------------- #

st.markdown('<div class="glass"><h2>🧠 Cancer Prediction App</h2></div>', unsafe_allow_html=True)

st.markdown(f"""
<div class="glass">
<h3>📊 Result</h3>
<p>{st.session_state['result']}</p>
</div>
""", unsafe_allow_html=True)