import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np

# Set Streamlit page config at the very beginning
st.set_page_config(page_title="Spending Habit Predictor", layout="wide", page_icon="💰")

# Load and preprocess dataset
@st.cache_data
def load_data():
    file_path = "spending.csv"  # Update if needed
    df = pd.read_csv(file_path)
    df = df[['Customer Age', 'Customer Gender', 'Product Category', 'Cost']].dropna()
    return df

df = load_data()

# Encode categorical variables
encoder = OneHotEncoder()
encoded_categories = encoder.fit_transform(df[['Product Category']]).toarray()
category_columns = encoder.get_feature_names_out(['Product Category'])
encoded_df = pd.DataFrame(encoded_categories, columns=category_columns)

# Encode gender
label_encoder = LabelEncoder()
df['Customer Gender'] = label_encoder.fit_transform(df['Customer Gender'])
gender_mapping = {0: "Female", 1: "Male"}  # Ensure consistent mapping

def decode_gender(encoded_value):
    return gender_mapping.get(encoded_value, "Unknown")

# Combine encoded data with numerical data
final_df = pd.concat([df[['Customer Age', 'Customer Gender', 'Cost']], encoded_df], axis=1)

# Split data
X = final_df.drop(columns=['Cost'])
y = final_df['Cost']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

# Streamlit UI
st.title("💰 Spending Habit Predictor")
st.write("Predict your estimated spending based on age, gender, and product category.")

# Styling
st.markdown("""
    <style>
        .stMetric { font-size: 24px; font-weight: bold; }
        .stTitle { color: #4CAF50; text-align: center; font-size: 36px; }
        .stButton>button { background-color: #4CAF50; color: white; font-size: 18px; }
        .stSelectbox label, .stNumberInput label { font-size: 18px; }
        .stTextInput input { font-size: 18px; }
        
        /* Reducing padding around visualizations */
        .streamlit-expanderHeader { font-size: 20px; }
        .stImage, .stPlot {
            padding: 5px;
            margin: 5px;
        }
    </style>
""", unsafe_allow_html=True)

# Display model evaluation metrics
st.metric("Model Mean Absolute Error (MAE)", f"${mae:,.2f}")

# User input for prediction
st.subheader("📊 Predict Spending")
age = st.number_input("Enter Age", min_value=18, max_value=100, value=30)
gender_label = st.selectbox("Select Gender", ["Male", "Female"])
gender_encoded = 1 if gender_label == "Male" else 0  # Ensure correct encoding
category = st.selectbox("Select Product Category", df['Product Category'].unique())

# Prepare input data
category_encoded = encoder.transform([[category]]).toarray()[0]
input_data = np.array([age, gender_encoded] + list(category_encoded)).reshape(1, -1)

# Predict spending
if st.button("Predict Spending 💰"):
    predicted_spending = model.predict(input_data)[0]
    st.success(f"💵 Predicted Spending: ${predicted_spending:,.2f}")

    # Visualizations after prediction
    st.subheader("📉 Predicted Spending Over Time (Line Graph)")
    # Generate a simple line graph to show a time series trend for spending predictions.
    months = np.array([f"Month {i}" for i in range(1, 13)])  # Assuming 12 months in a year
    spending_trend = model.predict(X_test[:12])  # Simulating the trend for the first 12 samples
    plt.figure(figsize=(8, 4))  # Maintain graph size but keep the white box tight
    plt.plot(months, spending_trend, marker='o', color='skyblue', linestyle='-', linewidth=2)
    plt.title("Predicted Spending Over 12 Months", fontsize=14)
    plt.xlabel("Months", fontsize=10)
    plt.ylabel("Spending ($)", fontsize=10)
    plt.xticks(rotation=45)
    st.pyplot(plt)

    st.subheader("🍰 Spending by Product Category (Pie Chart)")
    # Pie chart to show the spending distribution for each category
    category_spending = df.groupby("Product Category")["Cost"].sum()
    plt.figure(figsize=(8, 8))  # Maintain graph size but keep the white box tight
    category_spending.plot.pie(autopct="%1.1f%%", colors=['#ff9999','#66b3ff','#99ff99','#ffcc99','#c2c2f0'], startangle=140)
    plt.title("Spending by Product Category", fontsize=14)
    plt.ylabel("")  # Hide the y-label
    st.pyplot(plt)

    st.balloons()
