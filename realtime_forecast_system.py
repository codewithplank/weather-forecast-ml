#!/usr/bin/env python3
"""
Real-time Weather Forecast System
Combines live weather data with ML model predictions for real-time forecasting
"""

import pandas as pd
import numpy as np
import joblib
import time
from datetime import datetime, timedelta
import os
import sys
from typing import Dict, Optional, List
import threading
import signal
from realtime_weather_api import WeatherAPI, WeatherDataLogger

class RealtimeWeatherPredictor:
    def __init__(self, model_path: str = None):
        self.model_path = model_path or self._find_best_model()
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.model_name = None
        self.weather_api = WeatherAPI()
        self.data_logger = WeatherDataLogger()
        self.is_running = False
        
        # Load the trained model
        if self.model_path and self.load_model():
            print(f"🤖 Loaded ML model: {self.model_name}")
        else:
            print("❌ Failed to load ML model. Please train a model first.")
            sys.exit(1)
    
    def _find_best_model(self) -> Optional[str]:
        """Find the best trained model file"""
        model_files = [
            'weather_forecast_lasso_regression_model.pkl',
            'weather_forecast_random_forest_model.pkl',
            'weather_forecast_gradient_boosting_model.pkl',
            'weather_forecast_linear_regression_model.pkl'
        ]
        
        for model_file in model_files:
            if os.path.exists(model_file):
                return model_file
        
        return None
    
    def load_model(self) -> bool:
        """Load the trained ML model"""
        try:
            model_data = joblib.load(self.model_path)
            self.model = model_data['model']
            self.scaler = model_data.get('scaler')
            self.feature_columns = model_data['feature_columns']
            self.model_name = model_data['model_name']
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def prepare_features_for_prediction(self, weather_data: Dict) -> Optional[pd.DataFrame]:
        """
        Prepare weather data for ML model prediction
        Note: This is a simplified version since we don't have historical data for lag features
        """
        try:
            # Create base features
            features = {
                'year': weather_data['year'],
                'month': weather_data['month'],
                'day': weather_data['day'],
                'day_of_year': weather_data['day_of_year'],
                'day_of_week': weather_data['day_of_week'],
                'temperature': weather_data['temperature'],
                'humidity': weather_data['humidity'],
                'pressure': weather_data['pressure'],
                'wind_speed': weather_data['wind_speed'],
                'precipitation': weather_data['precipitation'],
                'cloud_cover': weather_data['cloud_cover'],
                'visibility': weather_data['visibility']
            }
            
            # Create engineered features (using current values as approximations)
            # In production, you'd want to maintain a rolling window of historical data
            
            # Lag features (approximated with current values)
            for lag in [1, 2, 3, 7]:
                features[f'temperature_lag_{lag}'] = weather_data['temperature']
                features[f'humidity_lag_{lag}'] = weather_data['humidity']
                features[f'pressure_lag_{lag}'] = weather_data['pressure']
            
            # Moving averages (approximated with current values)
            for window in [3, 7, 14]:
                features[f'temp_ma_{window}'] = weather_data['temperature']
                features[f'humidity_ma_{window}'] = weather_data['humidity']
                features[f'pressure_ma_{window}'] = weather_data['pressure']
            
            # Seasonal features
            features['sin_day'] = np.sin(2 * np.pi * weather_data['day_of_year'] / 365)
            features['cos_day'] = np.cos(2 * np.pi * weather_data['day_of_year'] / 365)
            features['sin_month'] = np.sin(2 * np.pi * weather_data['month'] / 12)
            features['cos_month'] = np.cos(2 * np.pi * weather_data['month'] / 12)
            
            # Weather indices
            features['temp_humidity_index'] = weather_data['temperature'] * weather_data['humidity'] / 100
            features['pressure_change'] = 0  # Would need historical data
            features['temp_change'] = 0     # Would need historical data
            
            # Season encoding
            season_map = {12: 3, 1: 3, 2: 3,  # Winter = 3
                         3: 0, 4: 0, 5: 0,    # Spring = 0
                         6: 1, 7: 1, 8: 1,    # Summer = 1
                         9: 2, 10: 2, 11: 2}  # Fall = 2
            features['season_encoded'] = season_map.get(weather_data['month'], 0)
            
            # Create DataFrame with required features
            df = pd.DataFrame([features])
            
            # Ensure all required features are present
            missing_features = set(self.feature_columns) - set(df.columns)
            for feature in missing_features:
                df[feature] = 0  # Default value for missing features
            
            # Select only the features used in training
            return df[self.feature_columns]
            
        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            return None
    
    def make_prediction(self, weather_data: Dict) -> Optional[float]:
        """Make temperature prediction using the trained model"""
        try:
            # Prepare features
            features = self.prepare_features_for_prediction(weather_data)
            if features is None:
                return None
            
            # Make prediction
            if self.model_name in ['Support Vector Regression', 'Neural Network', 'Ridge Regression', 'Lasso Regression']:
                # Models that need scaling
                if self.scaler is not None:
                    features_scaled = self.scaler.transform(features)
                    prediction = self.model.predict(features_scaled)[0]
                else:
                    prediction = self.model.predict(features)[0]
            else:
                # Models that don't need scaling
                prediction = self.model.predict(features)[0]
            
            return round(prediction, 1)
            
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
            return None
    
    def get_forecast_for_city(self, city: str) -> Optional[Dict]:
        """Get real-time weather forecast for a specific city"""
        # Fetch current weather
        weather_data = self.weather_api.get_realtime_weather(city)
        if not weather_data:
            return None
        
        # Make prediction
        predicted_temp = self.make_prediction(weather_data)
        if predicted_temp is None:
            return None
        
        # Calculate temperature change
        current_temp = weather_data['temperature']
        temp_change = predicted_temp - current_temp
        
        # Determine trend
        if temp_change > 2:
            trend = "significantly warmer ⬆️"
        elif temp_change > 0.5:
            trend = "slightly warmer ↗️"
        elif temp_change < -2:
            trend = "significantly cooler ⬇️"
        elif temp_change < -0.5:
            trend = "slightly cooler ↘️"
        else:
            trend = "about the same ➡️"
        
        # Prepare forecast result
        forecast_result = {
            **weather_data,
            'predicted_temperature': predicted_temp,
            'temperature_change': temp_change,
            'trend': trend,
            'prediction_model': self.model_name
        }
        
        # Log the data
        self.data_logger.log_weather_data(weather_data, predicted_temp)
        
        return forecast_result
    
    def display_forecast(self, forecast: Dict):
        """Display forecast information in a formatted way"""
        print(f"\n{'='*60}")
        print(f"🌤️  REAL-TIME WEATHER FORECAST")
        print(f"{'='*60}")
        print(f"📍 Location: {forecast['location']}")
        print(f"🕒 Time: {forecast['timestamp']}")
        print(f"🔍 Data Source: {forecast['source']}")
        print(f"🤖 ML Model: {forecast['prediction_model']}")
        
        print(f"\n{'Current Conditions:':^30}")
        print(f"🌡️  Temperature: {forecast['temperature']:.1f}°C")
        print(f"💧 Humidity: {forecast['humidity']:.1f}%")
        print(f"🎈 Pressure: {forecast['pressure']:.1f} hPa")
        print(f"💨 Wind Speed: {forecast['wind_speed']:.1f} km/h")
        print(f"🌧️  Precipitation: {forecast['precipitation']:.1f} mm")
        print(f"☁️  Cloud Cover: {forecast['cloud_cover']:.1f}%")
        print(f"👁️  Visibility: {forecast['visibility']:.1f} km")
        
        print(f"\n{'Tomorrow\'s Forecast:':^30}")
        print(f"🎯 Predicted Temperature: {forecast['predicted_temperature']:.1f}°C")
        print(f"📊 Temperature Change: {forecast['temperature_change']:+.1f}°C")
        print(f"📈 Trend: {forecast['trend']}")
        
        # Weather advice
        if forecast['temperature_change'] > 3:
            print(f"💡 Advice: Expect much warmer weather tomorrow!")
        elif forecast['temperature_change'] < -3:
            print(f"💡 Advice: Bundle up! Much cooler weather expected.")
        elif abs(forecast['temperature_change']) < 1:
            print(f"💡 Advice: Similar temperatures expected tomorrow.")
        
        print(f"{'='*60}")
    
    def continuous_monitoring(self, cities: List[str], interval_minutes: int = 30):
        """Continuously monitor weather and make predictions for multiple cities"""
        print(f"🔄 Starting continuous monitoring for {len(cities)} cities")
        print(f"⏰ Update interval: {interval_minutes} minutes")
        print(f"🛑 Press Ctrl+C to stop")
        
        self.is_running = True
        
        def signal_handler(signum, frame):
            print(f"\n🛑 Stopping continuous monitoring...")
            self.is_running = False
        
        signal.signal(signal.SIGINT, signal_handler)
        
        while self.is_running:
            try:
                for city in cities:
                    if not self.is_running:
                        break
                        
                    print(f"\n🔄 Updating forecast for {city}...")
                    forecast = self.get_forecast_for_city(city)
                    
                    if forecast:
                        # Quick summary instead of full display for continuous monitoring
                        print(f"📊 {city}: {forecast['temperature']:.1f}°C → {forecast['predicted_temperature']:.1f}°C ({forecast['temperature_change']:+.1f}°C)")
                    else:
                        print(f"❌ Failed to get forecast for {city}")
                
                if self.is_running:
                    print(f"\\n⏳ Waiting {interval_minutes} minutes for next update...")
                    time.sleep(interval_minutes * 60)
                    
            except KeyboardInterrupt:
                self.is_running = False
                break
            except Exception as e:
                print(f"❌ Error in continuous monitoring: {e}")
                time.sleep(60)  # Wait 1 minute before retrying
        
        print("✅ Continuous monitoring stopped.")

def main():
    """Main function for real-time weather forecasting"""
    predictor = RealtimeWeatherPredictor()
    
    print("🌤️  Real-time Weather Forecast System")
    print("="*50)
    print("1. Single city forecast")
    print("2. Multiple cities forecast") 
    print("3. Continuous monitoring")
    print("4. Exit")
    
    while True:
        try:
            choice = input("\\nSelect option (1-4): ").strip()
            
            if choice == "1":
                city = input("Enter city name: ").strip()
                if city:
                    forecast = predictor.get_forecast_for_city(city)
                    if forecast:
                        predictor.display_forecast(forecast)
                    else:
                        print(f"❌ Could not get forecast for {city}")
                
            elif choice == "2":
                cities_input = input("Enter cities (comma-separated): ").strip()
                cities = [city.strip() for city in cities_input.split(",") if city.strip()]
                
                if cities:
                    for city in cities:
                        print(f"\\n📍 Getting forecast for {city}...")
                        forecast = predictor.get_forecast_for_city(city)
                        if forecast:
                            print(f"🌡️  {city}: {forecast['temperature']:.1f}°C → {forecast['predicted_temperature']:.1f}°C ({forecast['trend']})")
                        else:
                            print(f"❌ Failed to get forecast for {city}")
            
            elif choice == "3":
                cities_input = input("Enter cities for monitoring (comma-separated): ").strip()
                cities = [city.strip() for city in cities_input.split(",") if city.strip()]
                
                if cities:
                    interval = input("Update interval in minutes [30]: ").strip()
                    interval = int(interval) if interval.isdigit() else 30
                    
                    predictor.continuous_monitoring(cities, interval)
                else:
                    print("❌ Please provide at least one city")
            
            elif choice == "4":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please select 1-4.")
                
        except KeyboardInterrupt:
            print("\\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
