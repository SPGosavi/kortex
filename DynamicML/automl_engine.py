import pandas as pd
import numpy as np
import joblib
import time
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, f1_score

class AutoMLEngine:
    def __init__(self, target_column, problem_type=None, parsing_config=None):
        self.target_column = target_column
        self.problem_type = problem_type
        self.parsing_config = parsing_config or {}
        self.best_model = None
        self.best_score = -np.inf
        self.best_model_name = ""
        self.leaderboard = {}
        self.trained_models = {}
        self.encoders = {}
        self.target_encoder = None
        self.pipeline = None

    def infer_problem_type(self, y):
        if self.problem_type:
            return self.problem_type
        
        # Heuristic: If target is float and has many unique values -> Regression
        # If target is object/string or int with few unique values -> Classification
        if pd.api.types.is_float_dtype(y):
            return "regression"
        elif pd.api.types.is_object_dtype(y) or pd.api.types.is_categorical_dtype(y):
            return "classification"
        elif pd.api.types.is_integer_dtype(y):
            if len(np.unique(y)) < 20: # Arbitrary threshold, can be tuned
                return "classification"
            else:
                return "regression"
        return "classification" # Default

    def preprocess_data(self, df):
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        # 1. Infer problem type
        self.problem_type = self.infer_problem_type(y)
        print(f"Detected problem type: {self.problem_type}")

        # 2. Preprocess Target (y)
        if self.problem_type == "classification":
            self.target_encoder = LabelEncoder()
            y = self.target_encoder.fit_transform(y)
        
        # 3. Preprocess Features (X)
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
        categorical_features = X.select_dtypes(include=['object', 'bool', 'category']).columns

        # Define transformers
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # Use sparse_output=False for dense matrix
        ])

        # We used to do manual encoding in the previous code, but a Pipeline is more robust for AutoML
        # However, to keep compatibility with the existing "encoders" logic, we might need a custom wrapper.
        # For now, let's stick to a robust sklearn Pipeline.
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='passthrough' # Drop unused columns? Or passthrough?
        )

        return X, y, preprocessor

    def get_models(self):
        if self.problem_type == "classification":
            return {
                "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
                "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
                "LogisticRegression": LogisticRegression(max_iter=1000),
                "SVM": SVC(probability=True),
                "KNN": KNeighborsClassifier()
            }
        else:
            return {
                "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
                "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
                "LinearRegression": LinearRegression(),
                "Ridge": Ridge(),
                "Lasso": Lasso(),
                "SVR": SVR(),
                "KNN": KNeighborsRegressor()
            }

    def train(self, df):
        X, y, preprocessor = self.preprocess_data(df)
        
        # Save feature names for metadata
        self.feature_names = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        models = self.get_models()
        self.best_score = -np.inf
        
        print("Starting model training...")

        for name, model in models.items():
            start_time = time.time()
            # Create a full pipeline
            clf = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', model)])
            
            try:
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_test)
                
                if self.problem_type == "classification":
                    score = accuracy_score(y_test, y_pred)
                else:
                    # For regression, we use R2 or negative MSE. Let's use R2 for now as score.
                    score = r2_score(y_test, y_pred)
                
                duration = time.time() - start_time
                print(f"Model: {name}, Score: {score:.4f}, Time: {duration:.2f}s")
                
                self.leaderboard[name] = score
                
                if score > self.best_score:
                    self.best_score = score
                    self.best_model = clf
                    self.best_model_name = name
                
                # Store all trained models
                self.trained_models[name] = clf

            except Exception as e:
                print(f"Failed to train {name}: {e}")

        print(f"Best Model: {self.best_model_name} with Score: {self.best_score}")
        return self.best_model

    def save_temporary_models(self, path_prefix):
        """
        Saves all trained models to the specified directory.
        Returns a dictionary of metadata for each model.
        """
        import os
        os.makedirs(path_prefix, exist_ok=True)
        
        models_metadata = []
        
        for name, model in self.trained_models.items():
            model_filename = f"{name}.pkl"
            joblib.dump(model, os.path.join(path_prefix, model_filename))
            
            models_metadata.append({
                "name": name,
                "score": self.leaderboard[name],
                "filename": model_filename
            })
            
        # Also save shared metadata (encoders, features)
        metadata = {
            "problem_type": self.problem_type,
            "target_column": self.target_column,
            "feature_names": self.feature_names,
            "models": models_metadata
        }
        joblib.dump(metadata, os.path.join(path_prefix, "metadata.pkl"))
        
        if self.target_encoder:
            joblib.dump(self.target_encoder, os.path.join(path_prefix, "target_encoder.pkl"))
            
        return metadata

    def save_model(self, path_prefix):
        if not self.best_model:
            raise ValueError("No model trained yet!")
        
        # Save the full pipeline
        joblib.dump(self.best_model, f"{path_prefix}_model.pkl")
        
        # Save metadata
        metadata = {
            "model_name": self.best_model_name,
            "score": self.best_score,
            "problem_type": self.problem_type,
            "leaderboard": self.leaderboard,
            "target_column": self.target_column,
            "feature_names": self.feature_names
        }
        joblib.dump(metadata, f"{path_prefix}_metadata.pkl")
        
        if self.target_encoder:
            joblib.dump(self.target_encoder, f"{path_prefix}_target_encoder.pkl")
            
        return metadata
