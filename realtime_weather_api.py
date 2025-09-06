#!/usr/bin/env python3
"""
Real-time Weather API Integration
Fetches live weather data from OpenWeatherMap API and other sources
"""

import requests
import json
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import time
from typing import Dict, Optional, List
import os

class WeatherAPI:
    def __init__(self, api_key: Optional[str] = None):
        # OpenWeatherMap API (free tier allows 1000 calls/day)
        self.api_key = api_key or self._get_api_key()
        self.base_url = "http://api.openweathermap.org/data/2.5"
        
        # Backup: OpenMeteo (free, no API key required)
        self.backup_url = "https://api.open-meteo.com/v1"
        
    def _get_api_key(self) -> Optional[str]:
        """Get API key from environment variable or prompt user"""
        api_key = os.getenv('OPENWEATHER_API_KEY')
        if not api_key:
            print("🌤️  OpenWeatherMap API key not found.")
            print("📝 You can get a free API key at: https://openweathermap.org/api")
            print("💡 For now, we'll use the free OpenMeteo API as backup")
            return None
        return api_key
    
    def get_current_weather_openweather(self, city: str) -> Optional[Dict]:
        """Fetch current weather from OpenWeatherMap API"""
        if not self.api_key:
            return None
            
        url = f"{self.base_url}/weather"
        params = {
            'q': city,
            'appid': self.api_key,
            'units': 'metric'  # Celsius
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ OpenWeatherMap API error: {response.status_code}")
                return None
        except requests.RequestException as e:
            print(f"❌ Network error: {e}")
            return None
    
    def get_current_weather_openmeteo(self, latitude: float, longitude: float) -> Optional[Dict]:
        """Fetch current weather from OpenMeteo API (free, no API key required)"""
        url = f"{self.backup_url}/forecast"
        params = {
            'latitude': latitude,
            'longitude': longitude,
            'current': 'temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,cloud_cover,pressure_msl,surface_pressure,wind_speed_10m,wind_direction_10m',
            'hourly': 'temperature_2m,relative_humidity_2m,precipitation,pressure_msl,cloud_cover,visibility,wind_speed_10m',
            'timezone': 'auto',
            'forecast_days': 1
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ OpenMeteo API error: {response.status_code}")
                return None
        except requests.RequestException as e:
            print(f"❌ Network error: {e}")
            return None
    
    def get_coordinates_for_city(self, city: str) -> Optional[tuple]:
        """Get latitude and longitude for a city using geocoding"""
        if self.api_key:
            # Use OpenWeatherMap geocoding
            url = f"http://api.openweathermap.org/geo/1.0/direct"
            params = {
                'q': city,
                'limit': 1,
                'appid': self.api_key
            }
            
            try:
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data:
                        return (data[0]['lat'], data[0]['lon'])
            except requests.RequestException:
                pass
        
        # Fallback: Use a simple city coordinates mapping
        city_coords = {
            'london': (51.5074, -0.1278),
            'new york': (40.7128, -74.0060),
            'tokyo': (35.6762, 139.6503),
            'paris': (48.8566, 2.3522),
            'sydney': (-33.8688, 151.2093),
            'san francisco': (37.7749, -122.4194),
            'los angeles': (34.0522, -118.2437),
            'chicago': (41.8781, -87.6298),
            'berlin': (52.5200, 13.4050),
            'moscow': (55.7558, 37.6173),
            'beijing': (39.9042, 116.4074),
            'mumbai': (19.0760, 72.8777),
            'delhi': (28.6139, 77.2090)
        }
        
        city_lower = city.lower().strip()
        return city_coords.get(city_lower)
    
    def convert_to_standard_format(self, raw_data: Dict, source: str) -> Optional[Dict]:
        """Convert API response to standardized format for ML model"""
        try:
            if source == "openweather":
                return self._convert_openweather_format(raw_data)
            elif source == "openmeteo":
                return self._convert_openmeteo_format(raw_data)
        except Exception as e:
            print(f"❌ Error converting weather data: {e}")
            return None
    
    def _convert_openweather_format(self, data: Dict) -> Dict:
        """Convert OpenWeatherMap format to standard format"""
        main = data['main']
        weather = data['weather'][0]
        wind = data.get('wind', {})
        clouds = data.get('clouds', {})
        
        # Convert visibility from meters to kilometers
        visibility = data.get('visibility', 10000) / 1000  # Default 10km
        
        now = datetime.now()
        
        return {
            'temperature': main['temp'],
            'humidity': main['humidity'],
            'pressure': main['pressure'],
            'wind_speed': wind.get('speed', 0) * 3.6,  # Convert m/s to km/h
            'precipitation': 0,  # Current weather doesn't include precipitation
            'cloud_cover': clouds.get('all', 0),
            'visibility': min(visibility, 20),  # Cap at 20km
            'year': now.year,
            'month': now.month,
            'day': now.day,
            'day_of_year': now.timetuple().tm_yday,
            'day_of_week': now.weekday(),
            'location': f"{data['name']}, {data['sys']['country']}",
            'timestamp': now.isoformat(),
            'source': 'OpenWeatherMap'
        }
    
    def _convert_openmeteo_format(self, data: Dict) -> Dict:
        """Convert OpenMeteo format to standard format"""
        current = data['current']
        
        now = datetime.now()
        
        return {
            'temperature': current['temperature_2m'],
            'humidity': current['relative_humidity_2m'],
            'pressure': current['pressure_msl'] if current['pressure_msl'] else current.get('surface_pressure', 1013.25),
            'wind_speed': current['wind_speed_10m'],
            'precipitation': current.get('precipitation', 0),
            'cloud_cover': current['cloud_cover'],
            'visibility': 15,  # Default visibility (OpenMeteo doesn't provide this)
            'year': now.year,
            'month': now.month,
            'day': now.day,
            'day_of_year': now.timetuple().tm_yday,
            'day_of_week': now.weekday(),
            'location': f"Lat: {data.get('latitude', 'N/A')}, Lon: {data.get('longitude', 'N/A')}",
            'timestamp': now.isoformat(),
            'source': 'OpenMeteo'
        }
    
    def get_realtime_weather(self, city: str) -> Optional[Dict]:
        """Get real-time weather data for a city with fallback options"""
        print(f"🌍 Fetching weather data for {city}...")
        
        # Try OpenWeatherMap first (if API key available)
        if self.api_key:
            print("🔄 Trying OpenWeatherMap API...")
            raw_data = self.get_current_weather_openweather(city)
            if raw_data:
                weather_data = self.convert_to_standard_format(raw_data, "openweather")
                if weather_data:
                    print(f"✅ Successfully fetched data from OpenWeatherMap")
                    return weather_data
        
        # Fallback to OpenMeteo
        print("🔄 Trying OpenMeteo API...")
        coordinates = self.get_coordinates_for_city(city)
        if coordinates:
            lat, lon = coordinates
            raw_data = self.get_current_weather_openmeteo(lat, lon)
            if raw_data:
                weather_data = self.convert_to_standard_format(raw_data, "openmeteo")
                if weather_data:
                    print(f"✅ Successfully fetched data from OpenMeteo")
                    return weather_data
        
        print(f"❌ Could not fetch weather data for {city}")
        return None

class WeatherDataLogger:
    def __init__(self, log_file: str = "realtime_weather_log.csv"):
        self.log_file = log_file
        self.ensure_log_file_exists()
    
    def ensure_log_file_exists(self):
        """Create log file with headers if it doesn't exist"""
        if not os.path.exists(self.log_file):
            headers = [
                'timestamp', 'location', 'temperature', 'humidity', 'pressure',
                'wind_speed', 'precipitation', 'cloud_cover', 'visibility',
                'predicted_temperature', 'source', 'year', 'month', 'day',
                'day_of_year', 'day_of_week'
            ]
            
            pd.DataFrame(columns=headers).to_csv(self.log_file, index=False)
            print(f"📁 Created log file: {self.log_file}")
    
    def log_weather_data(self, weather_data: Dict, prediction: Optional[float] = None):
        """Log weather data and prediction to CSV file"""
        log_entry = {
            'timestamp': weather_data['timestamp'],
            'location': weather_data['location'],
            'temperature': weather_data['temperature'],
            'humidity': weather_data['humidity'],
            'pressure': weather_data['pressure'],
            'wind_speed': weather_data['wind_speed'],
            'precipitation': weather_data['precipitation'],
            'cloud_cover': weather_data['cloud_cover'],
            'visibility': weather_data['visibility'],
            'predicted_temperature': prediction,
            'source': weather_data['source'],
            'year': weather_data['year'],
            'month': weather_data['month'],
            'day': weather_data['day'],
            'day_of_year': weather_data['day_of_year'],
            'day_of_week': weather_data['day_of_week']
        }
        
        # Append to CSV
        df = pd.DataFrame([log_entry])
        df.to_csv(self.log_file, mode='a', header=False, index=False)

def demo_realtime_weather():
    """Demonstrate real-time weather fetching"""
    print("="*60)
    print("🌤️  REAL-TIME WEATHER DATA DEMO")
    print("="*60)
    
    api = WeatherAPI()
    logger = WeatherDataLogger()
    
    # Test cities
    test_cities = ["London", "New York", "Tokyo", "Sydney"]
    
    for city in test_cities:
        print(f"\n📍 Testing: {city}")
        print("-" * 40)
        
        weather_data = api.get_realtime_weather(city)
        
        if weather_data:
            print(f"🌡️  Temperature: {weather_data['temperature']:.1f}°C")
            print(f"💧 Humidity: {weather_data['humidity']:.1f}%")
            print(f"🎈 Pressure: {weather_data['pressure']:.1f} hPa")
            print(f"💨 Wind Speed: {weather_data['wind_speed']:.1f} km/h")
            print(f"☁️  Cloud Cover: {weather_data['cloud_cover']:.1f}%")
            print(f"👁️  Visibility: {weather_data['visibility']:.1f} km")
            print(f"📅 Date: {weather_data['year']}-{weather_data['month']:02d}-{weather_data['day']:02d}")
            print(f"🔍 Source: {weather_data['source']}")
            
            # Log the data
            logger.log_weather_data(weather_data)
            
        else:
            print("❌ Failed to fetch weather data")
        
        print()

if __name__ == "__main__":
    demo_realtime_weather()
