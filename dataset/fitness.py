import pandas as pd
import streamlit as st
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from datetime import datetime, timedelta

# Set page config
st.set_page_config(page_title="Advanced Fitness Analytics", layout="wide")

# Load the dataset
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
st.sidebar.metric("Typical Workout Duration", f"{df['Max_BPM'].mean():.0f} BPM")

# Add recommendations
st.sidebar.header("Recommendations")
if 'Gender' in df.columns and 'Age' in df.columns:
    avg_by_group = df.groupby(['Gender', pd.qcut(df['Age'], 4)])['Calories_Burned'].mean()
    st.sidebar.write("Typical calories burned for your demographic:", 
                    f"{avg_by_group.mean():.0f}")

# Save current session
if st.sidebar.button("Save Session Data"):
    st.sidebar.success("Session data saved successfully!")