#!/usr/bin/env python3
"""
Weather Forecast Machine Learning Model
Complete pipeline for weather forecasting using multiple ML algorithms
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
# import xgboost as xgb  # Temporarily disabled due to dependency issue
import joblib

class WeatherForecastModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        self.results = {}
        
    def load_data(self, data_path='weather_data.csv'):
        """Load weather data from CSV file"""
        print("Loading weather data...")
        self.df = pd.read_csv(data_path)
        self.df['date'] = pd.to_datetime(self.df['date'])
        print(f"Loaded {len(self.df)} records")
        return self.df
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic info
        print("\\nDataset Info:")
        print(f"Shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        
        # Missing values
        print("\\nMissing Values:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("No missing values found!")
        else:
            print(missing[missing > 0])
        
        # Basic statistics
        print("\\nBasic Statistics:")
        print(self.df.describe())
        
        # Create visualizations
        self.create_visualizations()
        
    def create_visualizations(self):
        """Create data visualization plots"""
        print("\\nCreating visualizations...")
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Weather Data Analysis', fontsize=16)
        
        # Temperature trend over time
        axes[0, 0].plot(self.df['date'], self.df['temperature'], alpha=0.7, color='red')
        axes[0, 0].plot(self.df['date'], self.df['target_temperature'], alpha=0.7, color='blue')
        axes[0, 0].set_title('Temperature Trends Over Time')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].legend(['Current Temp', 'Next Day Temp'])
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Temperature distribution
        axes[0, 1].hist(self.df['temperature'], bins=50, alpha=0.7, color='red', label='Current')
        axes[0, 1].hist(self.df['target_temperature'], bins=50, alpha=0.7, color='blue', label='Next Day')
        axes[0, 1].set_title('Temperature Distribution')
        axes[0, 1].set_xlabel('Temperature (°C)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        
        # Seasonal patterns
        monthly_temp = self.df.groupby('month')['temperature'].mean()
        axes[1, 0].plot(monthly_temp.index, monthly_temp.values, marker='o', color='green')
        axes[1, 0].set_title('Average Temperature by Month')
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].set_ylabel('Average Temperature (°C)')
        axes[1, 0].set_xticks(range(1, 13))
        
        # Correlation heatmap
        weather_cols = ['temperature', 'humidity', 'pressure', 'wind_speed', 
                       'precipitation', 'cloud_cover', 'visibility', 'target_temperature']
        correlation = self.df[weather_cols].corr()
        im = axes[1, 1].imshow(correlation, cmap='coolwarm', aspect='auto')
        axes[1, 1].set_title('Weather Variables Correlation')
        axes[1, 1].set_xticks(range(len(weather_cols)))
        axes[1, 1].set_yticks(range(len(weather_cols)))
        axes[1, 1].set_xticklabels([col.replace('_', '\\n') for col in weather_cols], rotation=45)
        axes[1, 1].set_yticklabels([col.replace('_', '\\n') for col in weather_cols])
        
        # Add colorbar
        plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.savefig('weather_analysis.png', dpi=300, bbox_inches='tight')
        print("Visualizations saved as 'weather_analysis.png'")
        plt.show()
        
    def feature_engineering(self):
        """Create additional features for better predictions"""
        print("\\n" + "="*50)
        print("FEATURE ENGINEERING")
        print("="*50)
        
        # Create lag features (previous days' data)
        for lag in [1, 2, 3, 7]:  # 1, 2, 3, and 7 days ago
            self.df[f'temperature_lag_{lag}'] = self.df['temperature'].shift(lag)
            self.df[f'humidity_lag_{lag}'] = self.df['humidity'].shift(lag)
            self.df[f'pressure_lag_{lag}'] = self.df['pressure'].shift(lag)
        
        # Moving averages
        for window in [3, 7, 14]:  # 3, 7, and 14-day moving averages
            self.df[f'temp_ma_{window}'] = self.df['temperature'].rolling(window=window).mean()
            self.df[f'humidity_ma_{window}'] = self.df['humidity'].rolling(window=window).mean()
            self.df[f'pressure_ma_{window}'] = self.df['pressure'].rolling(window=window).mean()
        
        # Seasonal features
        self.df['sin_day'] = np.sin(2 * np.pi * self.df['day_of_year'] / 365)
        self.df['cos_day'] = np.cos(2 * np.pi * self.df['day_of_year'] / 365)
        self.df['sin_month'] = np.sin(2 * np.pi * self.df['month'] / 12)
        self.df['cos_month'] = np.cos(2 * np.pi * self.df['month'] / 12)
        
        # Weather indices
        self.df['temp_humidity_index'] = self.df['temperature'] * self.df['humidity'] / 100
        self.df['pressure_change'] = self.df['pressure'].diff()
        self.df['temp_change'] = self.df['temperature'].diff()
        
        # Season categories
        season_map = {12: 'Winter', 1: 'Winter', 2: 'Winter',
                     3: 'Spring', 4: 'Spring', 5: 'Spring',
                     6: 'Summer', 7: 'Summer', 8: 'Summer',
                     9: 'Fall', 10: 'Fall', 11: 'Fall'}
        self.df['season'] = self.df['month'].map(season_map)
        
        # Encode categorical variables
        le = LabelEncoder()
        self.df['season_encoded'] = le.fit_transform(self.df['season'])
        
        # Drop rows with NaN values created by lag and rolling operations
        self.df.dropna(inplace=True)
        
        print(f"Dataset shape after feature engineering: {self.df.shape}")
        print(f"Added {self.df.shape[1] - 14} new features")
        
    def prepare_features(self):
        """Prepare features for modeling"""
        print("\\n" + "="*50)
        print("FEATURE PREPARATION")
        print("="*50)
        
        # Select feature columns (exclude date, target, and original categorical)
        exclude_cols = ['date', 'target_temperature', 'season']
        self.feature_columns = [col for col in self.df.columns if col not in exclude_cols]
        
        print(f"Selected {len(self.feature_columns)} features:")
        for i, col in enumerate(self.feature_columns, 1):
            print(f"{i:2d}. {col}")
        
        # Prepare X and y
        X = self.df[self.feature_columns]
        y = self.df['target_temperature']
        
        return X, y
    
    def train_models(self, X, y):
        """Train multiple ML models"""
        print("\\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers['standard'] = scaler
        
        # Define models
        models_config = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            # 'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42),  # Temporarily disabled
            'Support Vector Regression': SVR(kernel='rbf', C=100, gamma=0.1),
            'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42, max_iter=500)
        }
        
        # Train and evaluate each model
        results = []
        
        for name, model in models_config.items():
            print(f"\\nTraining {name}...")
            
            # Use scaled data for models that benefit from scaling
            if name in ['Support Vector Regression', 'Neural Network', 'Ridge Regression', 'Lasso Regression']:
                model.fit(X_train_scaled, y_train)
                train_pred = model.predict(X_train_scaled)
                test_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                train_pred = model.predict(X_train)
                test_pred = model.predict(X_test)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
            train_mae = mean_absolute_error(y_train, train_pred)
            test_mae = mean_absolute_error(y_test, test_pred)
            train_r2 = r2_score(y_train, train_pred)
            test_r2 = r2_score(y_test, test_pred)
            
            # Store results
            result = {
                'Model': name,
                'Train RMSE': round(train_rmse, 3),
                'Test RMSE': round(test_rmse, 3),
                'Train MAE': round(train_mae, 3),
                'Test MAE': round(test_mae, 3),
                'Train R²': round(train_r2, 3),
                'Test R²': round(test_r2, 3)
            }
            results.append(result)
            
            # Store model
            self.models[name] = model
            
            print(f"  Test RMSE: {test_rmse:.3f}, Test MAE: {test_mae:.3f}, Test R²: {test_r2:.3f}")
        
        # Create results DataFrame
        self.results_df = pd.DataFrame(results)
        
        # Store test data for later use
        self.X_test = X_test
        self.y_test = y_test
        self.X_test_scaled = X_test_scaled
        
        return self.results_df
    
    def evaluate_models(self):
        """Evaluate and compare all models"""
        print("\\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        
        # Display results table
        print("\\nPerformance Comparison:")
        print(self.results_df.to_string(index=False))
        
        # Find best model
        best_model_name = self.results_df.loc[self.results_df['Test R²'].idxmax(), 'Model']
        best_r2 = self.results_df['Test R²'].max()
        
        print(f"\\nBest Model: {best_model_name} (Test R²: {best_r2:.3f})")
        
        # Create comparison visualization
        self.plot_model_comparison()
        
        return best_model_name
    
    def plot_model_comparison(self):
        """Create model comparison plots"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Model Performance Comparison', fontsize=16)
        
        models = self.results_df['Model']
        
        # RMSE Comparison
        axes[0].bar(models, self.results_df['Test RMSE'], color='skyblue', alpha=0.7)
        axes[0].set_title('Root Mean Square Error (Lower is Better)')
        axes[0].set_ylabel('RMSE')
        axes[0].tick_params(axis='x', rotation=45)
        
        # MAE Comparison
        axes[1].bar(models, self.results_df['Test MAE'], color='lightcoral', alpha=0.7)
        axes[1].set_title('Mean Absolute Error (Lower is Better)')
        axes[1].set_ylabel('MAE')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R² Comparison
        axes[2].bar(models, self.results_df['Test R²'], color='lightgreen', alpha=0.7)
        axes[2].set_title('R² Score (Higher is Better)')
        axes[2].set_ylabel('R² Score')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        print("\\nModel comparison plot saved as 'model_comparison.png'")
        plt.show()
    
    def make_prediction(self, model_name, input_data=None):
        """Make weather forecast predictions"""
        print("\\n" + "="*50)
        print("MAKING PREDICTIONS")
        print("="*50)
        
        if input_data is None:
            # Use last few rows of test data as example
            input_data = self.X_test.tail(5)
            actual_temps = self.y_test.tail(5)
            print("Using last 5 days of test data for prediction example:")
        
        model = self.models[model_name]
        
        # Make predictions
        if model_name in ['Support Vector Regression', 'Neural Network', 'Ridge Regression', 'Lasso Regression']:
            if input_data is not None and len(input_data) > 0:
                input_scaled = self.scalers['standard'].transform(input_data)
                predictions = model.predict(input_scaled)
            else:
                predictions = model.predict(self.X_test_scaled.tail(5))
        else:
            predictions = model.predict(input_data)
        
        # Display predictions
        if input_data is not None:
            for i, pred in enumerate(predictions):
                if 'actual_temps' in locals():
                    actual = actual_temps.iloc[i]
                    error = abs(pred - actual)
                    print(f"Day {i+1}: Predicted: {pred:.1f}°C, Actual: {actual:.1f}°C, Error: {error:.1f}°C")
                else:
                    print(f"Day {i+1}: Predicted Temperature: {pred:.1f}°C")
        
        return predictions
    
    def save_model(self, model_name, filename=None):
        """Save the trained model"""
        if filename is None:
            filename = f'weather_forecast_{model_name.lower().replace(" ", "_")}_model.pkl'
        
        model_data = {
            'model': self.models[model_name],
            'scaler': self.scalers.get('standard'),
            'feature_columns': self.feature_columns,
            'model_name': model_name
        }
        
        joblib.dump(model_data, filename)
        print(f"\\nModel saved as '{filename}'")
        return filename
    
    def load_model(self, filename):
        """Load a saved model"""
        model_data = joblib.load(filename)
        model_name = model_data['model_name']
        self.models[model_name] = model_data['model']
        self.scalers['standard'] = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        print(f"Model '{model_name}' loaded from '{filename}'")
        return model_name

def main():
    """Main execution function"""
    print("="*60)
    print("WEATHER FORECAST MACHINE LEARNING MODEL")
    print("="*60)
    
    # Initialize the model
    weather_model = WeatherForecastModel()
    
    # Load and explore data
    weather_model.load_data()
    weather_model.explore_data()
    
    # Feature engineering
    weather_model.feature_engineering()
    
    # Prepare features
    X, y = weather_model.prepare_features()
    
    # Train models
    results_df = weather_model.train_models(X, y)
    
    # Evaluate models
    best_model = weather_model.evaluate_models()
    
    # Make predictions with best model
    weather_model.make_prediction(best_model)
    
    # Save the best model
    model_file = weather_model.save_model(best_model)
    
    print("\\n" + "="*60)
    print("WEATHER FORECAST MODEL TRAINING COMPLETED!")
    print(f"Best Model: {best_model}")
    print(f"Model saved as: {model_file}")
    print("="*60)

if __name__ == "__main__":
    main()
