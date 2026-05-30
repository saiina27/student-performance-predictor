import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("student-por.csv")

# Features and target
X = data[["studytime", "failures", "absences", "G1", "G2"]]
y = data["G3"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Cache models for fast loading
@st.cache_data
def train_models():
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    rf = RandomForestRegressor(random_state=42)
    rf.fit(X_train, y_train)

    return lr, rf

lr_model, rf_model = train_models()

# Title
st.title("🎓 Student Performance Predictor (ML App)")

st.markdown("---")

# Model comparison
st.subheader("📊 Model Performance Comparison")

lr_score = lr_model.score(X_test, y_test)
rf_score = rf_model.score(X_test, y_test)

st.write(f"Linear Regression Accuracy: {lr_score*100:.2f}%")
st.write(f"Random Forest Accuracy: {rf_score*100:.2f}%")

# Best model selection
best_model = rf_model if rf_score > lr_score else lr_model

st.success("Best Model Selected Automatically ✅")

st.markdown("---")

# Inputs
st.subheader("🧠 Enter Student Details")

studytime = st.slider("📚 Study Time", 1, 4, 2)
failures = st.slider("❌ Previous Failures", 0, 4, 0)
absences = st.slider("📅 Absences", 0, 30, 2)
g1 = st.slider("📝 G1 Grade", 0, 20, 10)
g2 = st.slider("📝 G2 Grade", 0, 20, 10)

# Prediction
if st.button("Predict Performance"):

    sample = pd.DataFrame(
        [[studytime, failures, absences, g1, g2]],
        columns=["studytime", "failures", "absences", "G1", "G2"]
    )

    prediction = best_model.predict(sample)[0]

    st.success(f"🎯 Predicted Final Grade (G3): {prediction:.2f}")

    # Category
    if prediction >= 16:
        st.success("🌟 Excellent Performance")

    elif prediction >= 12:
        st.info("👍 Good Performance")

    else:
        st.warning("📚 Needs Improvement")

st.markdown("---")

# Visualization
st.subheader("📈 Data Insights")

fig, ax = plt.subplots()
ax.scatter(data["G2"], data["G3"])
ax.set_xlabel("G2")
ax.set_ylabel("G3")
ax.set_title("G2 vs Final Grade (G3)")
st.pyplot(fig)