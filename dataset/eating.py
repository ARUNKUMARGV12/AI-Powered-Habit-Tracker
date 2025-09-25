import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
def load_data():
    file_path = "eating.csv"  # Update with actual path
    df = pd.read_csv(file_path)
    
    # Selecting relevant columns
    df = df[["Gender", "Age", "Height", "Weight", "family_history_with_overweight", "SMOKE", "NObeyesdad"]]
    
    # Encoding categorical variables
    label_encoders = {}
    for col in ["Gender", "family_history_with_overweight", "SMOKE", "NObeyesdad"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
    
    return df, label_encoders

# Train model
def train_model(df):
    X = df.drop("NObeyesdad", axis=1)
    y = df["NObeyesdad"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, scaler, accuracy, X, y

# Streamlit UI
def main():
    st.set_page_config(page_title="Eating Habits & Weight Prediction", layout="wide")
    st.title("🍽️ Eating Habits & Weight Prediction 🏋️")
    
    df, label_encoders = load_data()
    model, scaler, accuracy, X, y = train_model(df)
    
    st.sidebar.header("Enter Details")
    gender = st.sidebar.selectbox("Gender", label_encoders["Gender"].classes_)
    age = st.sidebar.slider("Age", 10, 80, 25)
    height = st.sidebar.number_input("Height (m)", min_value=1.0, max_value=2.5, value=1.7)
    weight = st.sidebar.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)
    family_history = st.sidebar.selectbox("Family History of Overweight", label_encoders["family_history_with_overweight"].classes_)
    smoke = st.sidebar.selectbox("Smoking Habit", label_encoders["SMOKE"].classes_)
    
    if st.sidebar.button("Predict", use_container_width=True):
        input_data = pd.DataFrame([[gender, age, height, weight, family_history, smoke]],
                                  columns=["Gender", "Age", "Height", "Weight", "family_history_with_overweight", "SMOKE"])
        
        for col in ["Gender", "family_history_with_overweight", "SMOKE"]:
            input_data[col] = label_encoders[col].transform(input_data[col])
        
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)
        predicted_label = label_encoders["NObeyesdad"].inverse_transform(prediction)[0]
        
        st.success(f"🎯 Predicted Weight Type: {predicted_label}")
    
    # Visualization
    st.subheader("📊 Data Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Age Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df['Age'], kde=True, bins=20, ax=ax, color="blue")
        st.pyplot(fig)
    
    with col2:
        st.write("### Weight Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df['Weight'], kde=True, bins=20, ax=ax, color="red")
        st.pyplot(fig)
    
    st.write(f"### 📈 Model Accuracy: {accuracy:.2f}")
    
if __name__ == "__main__":
    main()
