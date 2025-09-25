import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
import pickle
from datetime import datetime
import requests

# Set page config
st.set_page_config(page_title="Micro-Habit Tracker", layout="wide", page_icon="📊")

# Simplified CSS for minimal styling
st.markdown("""
    <style>
        .big-title {
            font-size: 3rem;
            font-weight: bold;
            margin-bottom: 2rem;
        }
        .subtitle {
            font-size: 1.5rem;
            margin-bottom: 2rem;
        }
    </style>
""", unsafe_allow_html=True)

# Landing Page
def landing_page():
    st.markdown("<h1 class='big-title'>📊 Micro-Habit Tracker</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Track and Improve Your Daily Habits</p>", unsafe_allow_html=True)
    
    st.write("Welcome to the Micro-Habit Tracker! This app helps you analyze and predict your habits in four key areas:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("🏃‍♂️ Fitness Habits")
        st.write("Track your workouts and analyze your fitness progress")
        
        st.header("📚 Reading Habits")
        st.write("Monitor your reading patterns and get recommendations")
    
    with col2:
        st.header("💰 Spending Habits")
        st.write("Analyze your spending patterns and set budgets")
        
        st.header("🍽️ Eating Habits")
        st.write("Track your nutrition and maintain healthy eating habits")
# Fitness Habits
def fitness_habits():
	file_path = "cleaned_fitness.csv"
	df = pd.read_csv(file_path)

	# Data preprocessing
	df.columns = df.columns.str.strip()
	df["Max_BPM"] = df["Max_BPM"].astype(str).str.replace(r'\D', '', regex=True)
	df["Max_BPM"] = pd.to_numeric(df["Max_BPM"], errors='coerce')

	# Identify column types
	num_cols = df.select_dtypes(include=['int64', 'float64']).columns
	cat_cols = df.select_dtypes(include=['object']).columns

	# Fill missing values
	df[num_cols] = df[num_cols].apply(lambda x: x.fillna(x.median()))
	df[cat_cols] = df[cat_cols].apply(lambda x: x.fillna(x.mode()[0]))

	# Encode categorical variables
	label_encoders = {}
	for col in cat_cols:
		le = LabelEncoder()
		df[col] = le.fit_transform(df[col])
		label_encoders[col] = le

	# Feature selection
	X = df.drop(columns=['Calories_Burned'])
	y = df['Calories_Burned']

	# Model training
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
	scaler = StandardScaler()
	X_train_scaled = scaler.fit_transform(X_train)
	X_test_scaled = scaler.transform(X_test)

	model = RandomForestRegressor(n_estimators=100, random_state=42)
	model.fit(X_train_scaled, y_train)

	# Save model
	with open("model.pkl", "wb") as f:
		pickle.dump((model, scaler, label_encoders), f)

	# Streamlit app
	st.title("🏃‍♂️ Advanced Fitness Analytics Dashboard")
	st.write("Track, analyze, and predict your fitness metrics!")

	# Create tabs
	tab1, tab2, tab3 = st.tabs(["Prediction", "Analysis", "Trends"])

	with tab1:
		st.header("Predict Calories Burned")
		
		# Organize inputs in columns
		col1, col2 = st.columns(2)
		
		with col1:
			user_input = {}
			for col in X.columns[:len(X.columns)//2]:
				if col in label_encoders:
					user_input[col] = st.selectbox(f"{col}", label_encoders[col].classes_)
				else:
					user_input[col] = st.number_input(f"{col}", value=float(df[col].median()))
		
		with col2:
			for col in X.columns[len(X.columns)//2:]:
				if col in label_encoders:
					user_input[col] = st.selectbox(f"{col} ", label_encoders[col].classes_)
				else:
					user_input[col] = st.number_input(f"{col} ", value=float(df[col].median()))

		if st.button("Predict Calories"):
			# Prepare input data
			input_df = pd.DataFrame([user_input])
			for col in label_encoders:
				input_df[col] = label_encoders[col].transform(input_df[col])
			
			input_scaled = scaler.transform(input_df)
			prediction = model.predict(input_scaled)
			
			# Display prediction with gauge chart
			fig = go.Figure(go.Indicator(
				mode = "gauge+number",
				value = prediction[0],
				title = {'text': "Predicted Calories Burned"},
				domain = {'x': [0, 1], 'y': [0, 1]},
				gauge = {
					'axis': {'range': [0, df['Calories_Burned'].max()]},
					'bar': {'color': "darkblue"},
					'steps': [
						{'range': [0, df['Calories_Burned'].quantile(0.33)], 'color': "lightgray"},
						{'range': [df['Calories_Burned'].quantile(0.33), df['Calories_Burned'].quantile(0.66)], 'color': "gray"}
					]
				}
			))
			st.plotly_chart(fig)

			# Feature importance
			importance = pd.DataFrame({
				'feature': X.columns,
				'importance': model.feature_importances_
			}).sort_values('importance', ascending=False)
			
			st.subheader("Feature Importance")
			fig = px.bar(importance, x='feature', y='importance')
			st.plotly_chart(fig)

	with tab2:
		st.header("Workout Analysis")
		
		# Correlation heatmap
		st.subheader("Correlation Analysis")
		corr = df.corr()
		fig = px.imshow(corr, 
						labels=dict(color="Correlation"),
						x=corr.columns,
						y=corr.columns)
		st.plotly_chart(fig)
		
		# Distribution plots
		st.subheader("Distribution of Key Metrics")
		metric = st.selectbox("Select Metric", num_cols)
		fig = px.histogram(df, x=metric, nbins=30)
		st.plotly_chart(fig)

	with tab3:
		st.header("Fitness Trends")
		
		# Create sample time series data
		dates = pd.date_range(end=datetime.now(), periods=len(df), freq='D')
		df['Date'] = dates
		
		# Time series plot
		st.subheader("Calories Burned Over Time")
		fig = px.line(df, x='Date', y='Calories_Burned')
		st.plotly_chart(fig)
		
		# Workout type analysis
		st.subheader("Performance by Workout Type")
		avg_calories = df.groupby('Workout_Type')['Calories_Burned'].mean().reset_index()
		fig = px.bar(avg_calories, x='Workout_Type', y='Calories_Burned',
					title='Average Calories Burned by Workout Type')
		st.plotly_chart(fig)

	# Add insights section
	st.sidebar.header("Quick Insights")
	st.sidebar.metric("Average Calories Burned", f"{df['Calories_Burned'].mean():.0f}")
	st.sidebar.metric("Max Calories Burned", f"{df['Calories_Burned'].max():.0f}")
	st.sidebar.metric("Typical Workout Duration", f"{df['Max_BPM'].mean():.0f} Seconds")

	# Add recommendations
	st.sidebar.header("Recommendations")
	if 'Gender' in df.columns and 'Age' in df.columns:
		avg_by_group = df.groupby(['Gender', pd.qcut(df['Age'], 4)])['Calories_Burned'].mean()
		st.sidebar.write("Typical calories burned for your demographic:", 
						f"{avg_by_group.mean():.0f}")

	# Save current session
	if st.sidebar.button("Save Session Data"):
		st.sidebar.success("Session data saved successfully!")
		# Add your fitness.py code here
		# (Copy and paste the fitness.py code into this function)

# Spending Habits
def spending_habits():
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
        months = np.array([f"Month {i}" for i in range(1, 13)])
        spending_trend = model.predict(X_test[:12])
        plt.figure(figsize=(8, 4))
        plt.plot(months, spending_trend, marker='o', color='skyblue', linestyle='-', linewidth=2)
        plt.title("Predicted Spending Over 12 Months", fontsize=14)
        plt.xlabel("Months", fontsize=10)
        plt.ylabel("Spending ($)", fontsize=10)
        plt.xticks(rotation=45)
        st.pyplot(plt)

        st.subheader("🍰 Spending by Product Category (Pie Chart)")
        category_spending = df.groupby("Product Category")["Cost"].sum()
        plt.figure(figsize=(8, 8))
        category_spending.plot.pie(
            autopct="%1.1f%%",
            colors=['#ff9999','#66b3ff','#99ff99','#ffcc99','#c2c2f0'],
            startangle=140
        )
        plt.title("Spending by Product Category", fontsize=14)
        plt.ylabel("")
        st.pyplot(plt)

        st.balloons()

    # Add your spending.py code here
    # (Copy and paste the spending.py code into this function)

# Reading Habits
def reading_habits():
    def load_data():
        df = pd.read_csv("reading.csv")
        return df

    # Preprocess dataset
    def preprocess_data(df):
        selected_features = ["Age", "Sex", "Marital status?", "Education", "Employement"]
        target_books = "How many books did you read during last 12months?"
        target_types = [
            "Read any printed books during last 12months?",
            "Read any audiobooks during last 12months?",
            "Read any e-books during last 12months?"
        ]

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
            user_input[feature] = st.number_input(
                feature, min_value=int(df[feature].min()), max_value=int(df[feature].max()), step=1
            )

    user_input_array = np.array(list(user_input.values())).reshape(1, -1)

    if st.button("🔮 Predict"):
        book_prediction = int(book_model.predict(user_input_array)[0])
        type_prediction = type_model.predict(user_input_array)[0]

        st.success(f"📖 Predicted Reading Habits:")
        st.write(f"📚 Estimated Books Read: {book_prediction}")
        st.write(f"📖 Printed Books: {'Yes' if type_prediction[0] else 'No'}")
        st.write(f"🎧 Audiobooks: {'Yes' if type_prediction[1] else 'No'}")
        st.write(f"📱 Ebooks: {'Yes' if type_prediction[2] else 'No'}")
    
    st.write(f"### 📈 Model Accuracy: {type_accuracy:.2f}")


# Eating Habits
def eating_habits():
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
        input_data = pd.DataFrame(
            [[gender, age, height, weight, family_history, smoke]],
            columns=["Gender", "Age", "Height", "Weight", "family_history_with_overweight", "SMOKE"]
        )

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






# Sidebar Navigation
st.sidebar.title("Navigation")
options = ["Home", "Fitness Habits", "Spending Habits", "Reading Habits", "Eating Habits" , "Habit Tracker Chatbot"]
choice = st.sidebar.selectbox("Choose a page", options)

# Page Routing
if choice == "Home":
    landing_page()
elif choice == "Fitness Habits":
    fitness_habits()
elif choice == "Spending Habits":
    spending_habits()
elif choice == "Reading Habits":
    reading_habits()
elif choice == "Eating Habits":
    eating_habits()
    
elif choice == "Habit Tracker Chatbot":
    st.title("💬 Habit Tracker Chatbot")

    # Groq API Key should be handled securely (not hardcoded)
    api_key = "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"
    
    def chat_with_groq(user_input, api_key):
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "mixtral-8x7b-32768",
            "messages": [
                {"role": "system", "content": "You are an expert habit tracker coach and you can give tips related to it"},
                {"role": "user", "content": user_input}
            ],
            "temperature": 0.7,
            "max_tokens": 1000
        }
        
        try:
            response = requests.post(url, json=payload, headers=headers)
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return f"Error: {response.status_code} - {response.text}"
        except Exception as e:
            return f"An error occurred: {e}"
    
    user_message = st.text_input("💡 Ask the AI about your habits and suggesions:")
    if user_message:
        response = chat_with_groq(user_message, api_key)
        st.write("**🤖 AI Response:**", response)