#!/usr/bin/env python3
"""
Weather Forecast Predictor
Interface for making weather predictions using trained ML model
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class WeatherPredictor:
    def __init__(self, model_path=None):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.model_name = None
        
    def load_model(self, model_path):
        """Load the trained model"""
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.scaler = model_data.get('scaler')
            self.feature_columns = model_data['feature_columns']
            self.model_name = model_data['model_name']
            print(f"Successfully loaded {self.model_name} model from {model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def prepare_input_features(self, weather_data):
        """
        Prepare input features from weather data
        Expected format: dict with keys matching original features
        """
        # Create a DataFrame with the input data
        df = pd.DataFrame([weather_data])
        
        # Add missing features with default values if needed
        required_base_features = [
            'year', 'month', 'day', 'day_of_year', 'day_of_week',
            'temperature', 'humidity', 'pressure', 'wind_speed',
            'precipitation', 'cloud_cover', 'visibility'
        ]
        
        for feature in required_base_features:
            if feature not in df.columns:
                if feature == 'year':
                    df[feature] = datetime.now().year
                elif feature == 'month':
                    df[feature] = datetime.now().month
                elif feature == 'day':
                    df[feature] = datetime.now().day
                elif feature == 'day_of_year':
                    df[feature] = datetime.now().timetuple().tm_yday
                elif feature == 'day_of_week':
                    df[feature] = datetime.now().weekday()
                else:
                    df[feature] = 0  # Default value for missing weather features
        
        # Create engineered features (simplified version)
        # Note: In a real scenario, you'd need historical data for lag features
        # For demo purposes, we'll use current values as approximation
        
        # Lag features (using current values as approximation)
        for lag in [1, 2, 3, 7]:
            df[f'temperature_lag_{lag}'] = df['temperature']
            df[f'humidity_lag_{lag}'] = df['humidity'] 
            df[f'pressure_lag_{lag}'] = df['pressure']
        
        # Moving averages (using current values as approximation)
        for window in [3, 7, 14]:
            df[f'temp_ma_{window}'] = df['temperature']
            df[f'humidity_ma_{window}'] = df['humidity']
            df[f'pressure_ma_{window}'] = df['pressure']
        
        # Seasonal features
        df['sin_day'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['cos_day'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
        df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Weather indices
        df['temp_humidity_index'] = df['temperature'] * df['humidity'] / 100
        df['pressure_change'] = 0  # Would need historical data
        df['temp_change'] = 0     # Would need historical data
        
        # Season encoding
        season_map = {12: 3, 1: 3, 2: 3,  # Winter = 3
                     3: 0, 4: 0, 5: 0,    # Spring = 0
                     6: 1, 7: 1, 8: 1,    # Summer = 1
                     9: 2, 10: 2, 11: 2}  # Fall = 2
        df['season_encoded'] = df['month'].map(season_map)
        
        # Select only the features used in training
        try:
            feature_data = df[self.feature_columns]
            return feature_data
        except KeyError as e:
            print(f"Missing feature columns: {e}")
            print(f"Available columns: {list(df.columns)}")
            print(f"Required columns: {self.feature_columns}")
            return None
    
    def predict_temperature(self, weather_data):
        """
        Make temperature prediction
        
        Args:
            weather_data (dict): Dictionary containing weather features
                Required keys: temperature, humidity, pressure, wind_speed,
                             precipitation, cloud_cover, visibility
                Optional keys: year, month, day, day_of_year, day_of_week
        
        Returns:
            float: Predicted next day temperature
        """
        if self.model is None:
            print("No model loaded. Please load a model first.")
            return None
        
        # Prepare features
        features = self.prepare_input_features(weather_data)
        if features is None:
            return None
        
        # Make prediction
        try:
            # Check if model needs scaled input
            if self.model_name in ['Support Vector Regression', 'Neural Network', 'Ridge Regression', 'Lasso Regression']:
                if self.scaler is not None:
                    features_scaled = self.scaler.transform(features)
                    prediction = self.model.predict(features_scaled)[0]
                else:
                    print("Warning: Model requires scaling but no scaler available")
                    prediction = self.model.predict(features)[0]
            else:
                prediction = self.model.predict(features)[0]
            
            return round(prediction, 1)
        
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None
    
    def predict_multiple_days(self, weather_data_list):
        """
        Make predictions for multiple days
        
        Args:
            weather_data_list (list): List of weather data dictionaries
            
        Returns:
            list: List of predicted temperatures
        """
        predictions = []
        for i, weather_data in enumerate(weather_data_list):
            pred = self.predict_temperature(weather_data)
            if pred is not None:
                predictions.append(pred)
                print(f"Day {i+1}: Predicted temperature: {pred}°C")
            else:
                print(f"Day {i+1}: Prediction failed")
                
        return predictions

def demo_prediction():
    """Demonstrate the weather prediction functionality"""
    print("="*50)
    print("WEATHER FORECAST PREDICTION DEMO")
    print("="*50)
    
    # Initialize predictor
    predictor = WeatherPredictor()
    
    # Try to load the model (adjust path as needed)
    model_files = [
        'weather_forecast_lasso_regression_model.pkl',
        'weather_forecast_random_forest_model.pkl',
        'weather_forecast_gradient_boosting_model.pkl',
        'weather_forecast_linear_regression_model.pkl'
    ]
    
    model_loaded = False
    for model_file in model_files:
        try:
            if predictor.load_model(model_file):
                model_loaded = True
                break
        except:
            continue
    
    if not model_loaded:
        print("No trained model found. Please run the main training script first.")
        return
    
    # Sample weather data for prediction
    sample_weather = {
        'temperature': 25.0,      # Current temperature in °C
        'humidity': 65.0,         # Humidity in %
        'pressure': 1015.2,       # Atmospheric pressure in hPa
        'wind_speed': 8.5,        # Wind speed in km/h
        'precipitation': 0.0,     # Precipitation in mm
        'cloud_cover': 40.0,      # Cloud cover in %
        'visibility': 12.5,       # Visibility in km
        'month': 7,               # July
        'day': 15,                # 15th day
        'day_of_year': 196,       # 196th day of year
        'day_of_week': 2          # Wednesday (0=Monday)
    }
    
    print("\\nSample weather conditions:")
    for key, value in sample_weather.items():
        print(f"  {key}: {value}")
    
    # Make prediction
    print("\\n" + "-"*30)
    predicted_temp = predictor.predict_temperature(sample_weather)
    
    if predicted_temp is not None:
        print(f"\\nPredicted temperature for tomorrow: {predicted_temp}°C")
        
        # Provide interpretation
        current_temp = sample_weather['temperature']
        temp_change = predicted_temp - current_temp
        
        if temp_change > 2:
            trend = "significantly warmer"
        elif temp_change > 0:
            trend = "slightly warmer"
        elif temp_change < -2:
            trend = "significantly cooler"
        elif temp_change < 0:
            trend = "slightly cooler"
        else:
            trend = "about the same"
            
        print(f"Temperature change: {temp_change:+.1f}°C ({trend} than today)")
    else:
        print("\\nPrediction failed!")
    
    print("\\n" + "="*50)

def interactive_prediction():
    """Interactive weather prediction interface"""
    print("="*50)
    print("INTERACTIVE WEATHER PREDICTION")
    print("="*50)
    
    predictor = WeatherPredictor()
    
    # Load model
    model_files = [
        'weather_forecast_lasso_regression_model.pkl',
        'weather_forecast_random_forest_model.pkl',
        'weather_forecast_gradient_boosting_model.pkl',
        'weather_forecast_linear_regression_model.pkl'
    ]
    
    model_loaded = False
    for model_file in model_files:
        try:
            if predictor.load_model(model_file):
                model_loaded = True
                break
        except:
            continue
    
    if not model_loaded:
        print("No trained model found. Please run the main training script first.")
        return
    
    print("\\nEnter current weather conditions:")
    print("(Press Enter to use default values)")
    
    try:
        # Get user input
        weather_data = {}
        
        temp = input("Temperature (°C) [25.0]: ").strip()
        weather_data['temperature'] = float(temp) if temp else 25.0
        
        humidity = input("Humidity (%) [60.0]: ").strip()
        weather_data['humidity'] = float(humidity) if humidity else 60.0
        
        pressure = input("Atmospheric pressure (hPa) [1013.25]: ").strip()
        weather_data['pressure'] = float(pressure) if pressure else 1013.25
        
        wind = input("Wind speed (km/h) [10.0]: ").strip()
        weather_data['wind_speed'] = float(wind) if wind else 10.0
        
        precip = input("Precipitation (mm) [0.0]: ").strip()
        weather_data['precipitation'] = float(precip) if precip else 0.0
        
        clouds = input("Cloud cover (%) [30.0]: ").strip()
        weather_data['cloud_cover'] = float(clouds) if clouds else 30.0
        
        visibility = input("Visibility (km) [15.0]: ").strip()
        weather_data['visibility'] = float(visibility) if visibility else 15.0
        
        # Add current date info
        now = datetime.now()
        weather_data.update({
            'year': now.year,
            'month': now.month,
            'day': now.day,
            'day_of_year': now.timetuple().tm_yday,
            'day_of_week': now.weekday()
        })
        
        # Make prediction
        print("\\n" + "-"*30)
        print("Making prediction...")
        
        predicted_temp = predictor.predict_temperature(weather_data)
        
        if predicted_temp is not None:
            print(f"\\nPredicted temperature for tomorrow: {predicted_temp}°C")
            
            current_temp = weather_data['temperature']
            temp_change = predicted_temp - current_temp
            print(f"Temperature change: {temp_change:+.1f}°C")
        else:
            print("\\nPrediction failed!")
            
    except ValueError:
        print("Invalid input. Please enter numeric values.")
    except KeyboardInterrupt:
        print("\\nPrediction cancelled.")

if __name__ == "__main__":
    print("Weather Forecast Predictor")
    print("1. Demo prediction")
    print("2. Interactive prediction")
    
    try:
        choice = input("\\nSelect option (1 or 2): ").strip()
        
        if choice == "1":
            demo_prediction()
        elif choice == "2":
            interactive_prediction()
        else:
            print("Invalid choice. Running demo prediction...")
            demo_prediction()
            
    except KeyboardInterrupt:
        print("\\nGoodbye!")
