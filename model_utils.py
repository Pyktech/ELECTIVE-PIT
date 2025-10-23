import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report
)
import joblib
import os

class EmploymentStatusPredictor:
    def __init__(self, data_path):
        """
        Initialize the EmploymentStatusPredictor with the path to the data file.
        
        Args:
            data_path (str): Path to the Excel file containing the employment data.
        """
        self.data_path = data_path
        self.model = None
        self.preprocessor = None
        self.feature_columns = ['Hours_Worked', 'Sector', 'Age_Group', 'Sex', 'Education_Level']
        self.target_column = 'Employment_Status'
        self.categorical_features = ['Sector', 'Age_Group', 'Sex', 'Education_Level']
        self.numerical_features = ['Hours_Worked']
        
    def load_data(self):
        """Load and preprocess the data."""
        try:
            # Load the data
            self.df = pd.read_excel(self.data_path)
            
            # Basic data cleaning
            self.df = self.df.dropna(subset=['Employment_Status'])  # Drop rows with missing target
            
            # Handle missing values
            for col in self.numerical_features:
                if col in self.df.columns:
                    self.df[col].fillna(self.df[col].median(), inplace=True)
            
            for col in self.categorical_features:
                if col in self.df.columns:
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
            
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        """Preprocess the data for model training."""
        try:
            # Define preprocessing for numerical and categorical features
            numeric_transformer = Pipeline(steps=[
                ('scaler', StandardScaler())
            ])
            
            categorical_transformer = Pipeline(steps=[
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ])
            
            # Combine preprocessing steps
            self.preprocessor = ColumnTransformer(
                transformers=[
                    ('num', numeric_transformer, self.numerical_features),
                    ('cat', categorical_transformer, self.categorical_features)
                ])
            
            # Split data into features and target
            X = self.df[self.feature_columns]
            y = self.df[self.target_column]
            
            # Split into train and test sets
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            return True
        except Exception as e:
            print(f"Error in data preprocessing: {e}")
            return False
    
    def train_model(self):
        """Train the Decision Tree Classifier with hyperparameter tuning."""
        try:
            # Create pipeline
            pipeline = Pipeline(steps=[
                ('preprocessor', self.preprocessor),
                ('classifier', DecisionTreeClassifier(random_state=42))
            ])
            
            # Define parameter grid for GridSearchCV
            param_grid = {
                'classifier__max_depth': [3, 5, 7, 10, None],
                'classifier__min_samples_split': [2, 5, 10],
                'classifier__criterion': ['gini', 'entropy']
            }
            
            # Perform grid search with cross-validation
            grid_search = GridSearchCV(
                pipeline, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1
            )
            
            # Fit the model
            grid_search.fit(self.X_train, self.y_train)
            
            # Get the best model
            self.model = grid_search.best_estimator_
            
            # Save the model
            os.makedirs('models', exist_ok=True)
            joblib.dump(self.model, 'models/employment_status_predictor.joblib')
            
            return True
        except Exception as e:
            print(f"Error in model training: {e}")
            return False
    
    def evaluate_model(self):
        """Evaluate the model and return performance metrics."""
        try:
            # Make predictions
            y_pred = self.model.predict(self.X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Create a dictionary of metrics
            metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': cm,
                'classification_report': classification_report(self.y_test, y_pred, output_dict=True)
            }
            
            return metrics
        except Exception as e:
            print(f"Error in model evaluation: {e}")
            return None
    
    def predict(self, input_data):
        """
        Make a prediction for a single input.
        
        Args:
            input_data (dict): Dictionary containing feature values for prediction.
            
        Returns:
            dict: Prediction result with probabilities.
        """
        try:
            # Convert input data to DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Make prediction
            prediction = self.model.predict(input_df)
            probabilities = self.model.predict_proba(input_df)
            
            return {
                'prediction': prediction[0],
                'probabilities': {
                    'Underemployed': float(probabilities[0][0]),
                    'Unemployed': float(probabilities[0][1])
                }
            }
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None
    
    def get_feature_importance(self):
        """Get feature importances from the trained model."""
        try:
            # Get the classifier from the pipeline
            classifier = self.model.named_steps['classifier']
            
            # Get feature names after one-hot encoding
            preprocessor = self.model.named_steps['preprocessor']
            feature_names = self.numerical_features.copy()
            
            # Add one-hot encoded feature names
            for i, transformer in enumerate(preprocessor.transformers_):
                if transformer[0] == 'cat':
                    # Get the one-hot encoder
                    one_hot_columns = list(transformer[1].named_steps['onehot'].get_feature_names_out(self.categorical_features))
                    feature_names.extend(one_hot_columns)
            
            # Get feature importances
            importances = classifier.feature_importances_
            
            # Create a DataFrame with feature importances
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return feature_importance
        except Exception as e:
            print(f"Error getting feature importance: {e}")
            return None
