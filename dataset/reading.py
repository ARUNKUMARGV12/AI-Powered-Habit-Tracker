import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

# Load dataset
def load_data():
    df = pd.read_csv("reading.csv")
    return df

# Preprocess dataset
def preprocess_data(df):
    selected_features = ["Age", "Sex", "Marital status?", "Education", "Employement"]
    target_books = "How many books did you read during last 12months?"
    target_types = ["Read any printed books during last 12months?", 
                    "Read any audiobooks during last 12months?", 
                    "Read any e-books during last 12months?"]
    
    df = df.dropna(subset=[target_books] + target_types)
    categorical_cols = df[selected_features].select_dtypes(include=['object']).columns
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")
    
    encoders = {}
    for col in categorical_cols:
        encoders[col] = LabelEncoder()
        df[col] = encoders[col].fit_transform(df[col])
    
    X = df[selected_features]
    df[target_books] = pd.to_numeric(df[target_books], errors='coerce').fillna(0).astype(int)
    y_books = df[target_books]  # Ensure numeric type
    y_types = df[target_types].replace({"Yes": 1, "No": 0, "Don’t know": 0}).astype(int)  # Convert to numeric type
    
    return X, y_books, y_types, encoders

# Train models
def train_models(X, y_books, y_types):
    X_train, X_test, y_train_books, y_test_books = train_test_split(X, y_books, test_size=0.2, random_state=42)
    X_train_t, X_test_t, y_train_types, y_test_types = train_test_split(X, y_types, test_size=0.2, random_state=42)
    
    book_model = RandomForestRegressor(n_estimators=100, random_state=42)
    book_model.fit(X_train, y_train_books)
    book_pred = book_model.predict(X_test)
    book_error = mean_absolute_error(y_test_books, book_pred)
    
    type_model = RandomForestClassifier(n_estimators=100, random_state=42)
    type_model.fit(X_train_t, y_train_types)
    type_pred = type_model.predict(X_test_t)
    type_accuracy = accuracy_score(y_test_types, type_pred)
    
    return book_model, type_model, book_error, type_accuracy, X.columns

# Streamlit UI
def main():
    st.set_page_config(page_title="Reading Habits Predictor")
    st.title("📚 Reading Habits Predictor")
    
    df = load_data()
    X, y_books, y_types, encoders = preprocess_data(df)
    book_model, type_model, book_error, type_accuracy, feature_names = train_models(X, y_books, y_types)
    
    
    st.subheader("📝 Enter Your Details")
    user_input = {}
    for feature in feature_names:
        if feature in encoders:
            user_input[feature] = st.selectbox(feature, df[feature].unique())
            user_input[feature] = encoders[feature].transform([user_input[feature]])[0]
        else:
            user_input[feature] = st.number_input(feature, min_value=int(df[feature].min()), max_value=int(df[feature].max()), step=1)
    
    user_input_array = np.array(list(user_input.values())).reshape(1, -1)
    
    if st.button("🔮 Predict"): 
        book_prediction = int(book_model.predict(user_input_array)[0])
        type_prediction = type_model.predict(user_input_array)[0]
        
        st.success(f"📖 Predicted Reading Habits:")
        st.write(f"📚 Estimated Books Read: {book_prediction}")
        st.write(f"📖 Printed Books: {'Yes' if type_prediction[0] else 'No'}")
        st.write(f"🎧 Audiobooks: {'Yes' if type_prediction[1] else 'No'}")
        st.write(f"📱 Ebooks: {'Yes' if type_prediction[2] else 'No'}")

if __name__ == "__main__":
    main()
