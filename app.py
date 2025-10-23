import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from model_utils import EmploymentStatusPredictor

# Set page configuration
st.set_page_config(
    page_title="Employment Status Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {font-size: 2.5rem; color: #2c3e50; text-align: center; margin-bottom: 20px;}
    .sub-header {font-size: 1.5rem; color: #3498db; margin-top: 20px; margin-bottom: 10px;}
    .metric-box {background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 10px 0;}
    .stButton>button {background-color: #3498db; color: white; border-radius: 5px;}
    .stButton>button:hover {background-color: #2980b9;}
    .footer {text-align: center; margin-top: 50px; color: #7f8c8d; font-size: 0.9rem;}
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
    st.session_state.model = None
    st.session_state.metrics = None
    st.session_state.feature_importance = None

# Data file path
DATA_PATH = os.path.join('data', 'TABLE 3 Underemployed Persons by Hours Worked and Sector, and Unemployed Persons by Age Group, Sex, and Highest Grade Completed_Jan25.xlsx')

# Initialize the predictor
predictor = EmploymentStatusPredictor(DATA_PATH)

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Data Overview", "🤖 Model Training", "🔮 Prediction", "📈 Results & Insights"])

# Home Page
if page == "🏠 Home":
    st.markdown("<h1 class='main-header'>Predicting Employment Status in the Philippines</h1>", unsafe_allow_html=True)
    st.markdown("<h2 class='sub-header'>Decision Tree Classifier Approach based on PSA Data (2024–2025)</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    ### Project Overview
    This application uses machine learning to analyze and predict underemployment or unemployment status in the Philippines 
    based on data from the Philippine Statistics Authority (PSA). The model considers various factors including hours worked, 
    sector, age group, sex, and education level to make predictions.
    
    ### Features
    - **Data Exploration**: Visualize and explore the employment dataset
    - **Model Training**: Train a Decision Tree Classifier with hyperparameter tuning
    - **Prediction**: Predict employment status based on user inputs
    - **Model Evaluation**: View detailed performance metrics and feature importance
    
    ### How to Use
    1. Navigate through the different sections using the sidebar
    2. Start by exploring the data in the **Data Overview** section
    3. Train the model in the **Model Training** section
    4. Make predictions in the **Prediction** section
    5. View detailed results and insights in the **Results & Insights** section
    
    ### Team
    - **Asio**
    - **Barillo**
    - **Fernandez**
    
    ### About PIT 2025
    This project is part of the PIT (Project in Information Technology) 2025 initiative, focusing on applying data science 
    and machine learning to analyze and address real-world employment challenges in the Philippines.
    """)

# Data Overview Page
elif page == "📊 Data Overview":
    st.title("Data Overview")
    
    if not os.path.exists(DATA_PATH):
        st.error("Data file not found. Please ensure the data file is in the 'data' directory.")
    else:
        # Load data
        try:
            df = pd.read_excel(DATA_PATH)
            st.success("Data loaded successfully!")
            
            # Display raw data
            st.subheader("Raw Data")
            st.dataframe(df.head(10))
            
            # Display summary statistics
            st.subheader("Summary Statistics")
            st.dataframe(df.describe())
            
            # Visualizations
            st.subheader("Data Visualizations")
            
            # Pie chart: Employment Status Distribution
            st.markdown("#### Employment Status Distribution")
            if 'Employment_Status' in df.columns:
                status_counts = df['Employment_Status'].value_counts()
                fig, ax = plt.subplots()
                ax.pie(status_counts, labels=status_counts.index, autopct='%1.1f%%', startangle=90)
                ax.axis('equal')
                st.pyplot(fig)
            else:
                st.warning("Employment_Status column not found in the dataset.")
            
            # Bar chart: Employment Status by Sector
            st.markdown("#### Employment Status by Sector")
            if all(col in df.columns for col in ['Sector', 'Employment_Status']):
                plt.figure(figsize=(10, 6))
                sector_status = pd.crosstab(df['Sector'], df['Employment_Status'])
                sector_status.plot(kind='bar', stacked=True)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                st.pyplot(plt)
            else:
                st.warning("Required columns for sector analysis not found.")
            
            # Histogram: Age Group Distribution
            st.markdown("#### Age Group Distribution")
            if 'Age_Group' in df.columns:
                plt.figure(figsize=(10, 6))
                sns.countplot(data=df, x='Age_Group', order=sorted(df['Age_Group'].unique()))
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(plt)
            else:
                st.warning("Age_Group column not found in the dataset.")
                
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")

# Model Training Page
elif page == "🤖 Model Training":
    st.title("Model Training")
    
    if not os.path.exists(DATA_PATH):
        st.error("Data file not found. Please ensure the data file is in the 'data' directory.")
    else:
        if st.button("🚀 Train Model"):
            with st.spinner('Loading and preprocessing data...'):
                if not predictor.load_data():
                    st.error("Failed to load data. Please check the data file.")
                    st.stop()
                
                if not predictor.preprocess_data():
                    st.error("Error during data preprocessing.")
                    st.stop()
            
            with st.spinner('Training model (this may take a few minutes)...'):
                if not predictor.train_model():
                    st.error("Error during model training.")
                    st.stop()
                
                # Get model metrics
                metrics = predictor.evaluate_model()
                if not metrics:
                    st.error("Error evaluating model.")
                    st.stop()
                
                # Get feature importance
                feature_importance = predictor.get_feature_importance()
                
                # Update session state
                st.session_state.model_trained = True
                st.session_state.model = predictor
                st.session_state.metrics = metrics
                st.session_state.feature_importance = feature_importance
                
                st.success("Model trained successfully!")
                
                # Display metrics
                st.subheader("Model Performance Metrics")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{metrics['accuracy']:.2f}")
                with col2:
                    st.metric("Precision", f"{metrics['precision']:.2f}")
                with col3:
                    st.metric("Recall", f"{metrics['recall']:.2f}")
                with col4:
                    st.metric("F1 Score", f"{metrics['f1_score']:.2f}")
                
                # Display confusion matrix
                st.subheader("Confusion Matrix")
                plt.figure(figsize=(8, 6))
                sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
                plt.xlabel('Predicted')
                plt.ylabel('Actual')
                st.pyplot(plt)
                
                # Display feature importance
                st.subheader("Feature Importance")
                if feature_importance is not None:
                    plt.figure(figsize=(10, 6))
                    sns.barplot(data=feature_importance, x='importance', y='feature')
                    plt.title('Feature Importance')
                    plt.tight_layout()
                    st.pyplot(plt)
                    
                    # Allow downloading feature importance
                    csv = feature_importance.to_csv(index=False)
                    st.download_button(
                        label="Download Feature Importance (CSV)",
                        data=csv,
                        file_name="feature_importance.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Click the button above to train the model.")
            
            if st.session_state.model_trained:
                st.success("Model is already trained. You can proceed to the Prediction section.")

# Prediction Page
elif page == "🔮 Prediction":
    st.title("Employment Status Prediction")
    
    if not st.session_state.model_trained:
        st.warning("Please train the model first in the 'Model Training' section.")
    else:
        st.markdown("### Enter the following details to predict employment status:")
        
        # Create input form
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                hours_worked = st.number_input("Hours Worked (per week)", min_value=0, max_value=168, value=40)
                
                sectors = ["Agriculture", "Industry", "Services"]
                sector = st.selectbox("Sector", sectors)
                
                age_groups = ["15-24", "25-34", "35-44", "45-54", "55+"]
                age_group = st.selectbox("Age Group", age_groups)
            
            with col2:
                sex = st.radio("Sex", ["Male", "Female"])
                
                education_levels = [
                    "No grade", 
                    "Elementary", 
                    "Junior High", 
                    "Senior High", 
                    "College"
                ]
                education_level = st.selectbox("Highest Education Level", education_levels)
            
            submit_button = st.form_submit_button("Predict Employment Status")
        
        if submit_button:
            # Prepare input data
            input_data = {
                'Hours_Worked': hours_worked,
                'Sector': sector,
                'Age_Group': age_group,
                'Sex': sex,
                'Education_Level': education_level
            }
            
            # Make prediction
            try:
                result = st.session_state.model.predict(input_data)
                
                # Display prediction result
                st.subheader("Prediction Result")
                
                if result['prediction'] == 'Underemployed':
                    st.error(f"Predicted Employment Status: **{result['prediction']}**")
                else:
                    st.warning(f"Predicted Employment Status: **{result['prediction']}**")
                
                # Display probabilities
                st.markdown("#### Prediction Probabilities")
                prob_df = pd.DataFrame({
                    'Status': list(result['probabilities'].keys()),
                    'Probability': [f"{p*100:.2f}%" for p in result['probabilities'].values()]
                })
                st.dataframe(prob_df, hide_index=True)
                
                # Display feature importance for this prediction
                st.markdown("#### Key Factors in This Prediction")
                if st.session_state.feature_importance is not None:
                    top_features = st.session_state.feature_importance.head(5)
                    st.bar_chart(top_features.set_index('feature'))
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")

# Results & Insights Page
elif page == "📈 Results & Insights":
    st.title("Results & Insights")
    
    if not st.session_state.model_trained:
        st.warning("Please train the model first in the 'Model Training' section to view results.")
    else:
        st.subheader("Model Performance Summary")
        
        # Display metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        metrics = st.session_state.metrics
        
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.4f}")
        with col4:
            st.metric("F1 Score", f"{metrics['f1_score']:.4f}")
        
        # Detailed classification report
        st.subheader("Classification Report")
        report_df = pd.DataFrame(metrics['classification_report']).transpose()
        st.dataframe(report_df)
        
        # Confusion matrix
        st.subheader("Confusion Matrix")
        plt.figure(figsize=(8, 6))
        sns.heatmap(metrics['confusion_matrix'], 
                   annot=True, fmt='d', 
                   cmap='Blues',
                   xticklabels=['Underemployed', 'Unemployed'],
                   yticklabels=['Underemployed', 'Unemployed'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        st.pyplot(plt)
        
        # Feature importance
        st.subheader("Feature Importance")
        if st.session_state.feature_importance is not None:
            plt.figure(figsize=(10, 6))
            sns.barplot(data=st.session_state.feature_importance, x='importance', y='feature')
            plt.title('Top 10 Most Important Features')
            plt.tight_layout()
            st.pyplot(plt)
        
        # Download section
        st.subheader("Download Results")
        
        # Create a text report
        report_text = f"""Employment Status Predictor - Model Evaluation Report
        
        Performance Metrics:
        - Accuracy: {metrics['accuracy']:.4f}
        - Precision: {metrics['precision']:.4f}
        - Recall: {metrics['recall']:.4f}
        - F1 Score: {metrics['f1_score']:.4f}
        
        Classification Report:
        {report_df.to_string()}
        
        Top 10 Most Important Features:
        {st.session_state.feature_importance.head(10).to_string(index=False)}
        """
        
        # Download buttons
        col1, col2 = st.columns(2)
        
        with col1:
            st.download_button(
                label="Download Report (TXT)",
                data=report_text,
                file_name="employment_status_report.txt",
                mime="text/plain"
            )
        
        with col2:
            # Save model
            if st.button("Download Model (JOBLIB)"):
                with open("models/employment_status_predictor.joblib", "rb") as f:
                    st.download_button(
                        label="Click to download",
                        data=f,
                        file_name="employment_status_predictor.joblib",
                        mime="application/octet-stream"
                    )

# Add footer
st.markdown("""
    <div class="footer">
        <hr>
        <p>Developed by Asio, Barillo, and Fernandez – PIT Project 2025</p>
    </div>
""", unsafe_allow_html=True)
