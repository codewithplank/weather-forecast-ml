#!/usr/bin/env python3
"""
Weather Data Generator
Creates synthetic historical weather data for training ML models
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_weather_data(days=1095):  # 3 years of data
    """Generate synthetic weather data with realistic patterns"""
    
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Create date range
    start_date = datetime(2021, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Initialize data dictionary
    data = {
        'date': dates,
        'year': [d.year for d in dates],
        'month': [d.month for d in dates],
        'day': [d.day for d in dates],
        'day_of_year': [d.timetuple().tm_yday for d in dates],
        'day_of_week': [d.weekday() for d in dates]
    }
    
    # Generate weather features with seasonal patterns
    temperatures = []
    humidity = []
    pressure = []
    wind_speed = []
    precipitation = []
    cloud_cover = []
    visibility = []
    
    for i, date in enumerate(dates):
        # Seasonal temperature pattern (higher in summer, lower in winter)
        day_of_year = date.timetuple().tm_yday
        seasonal_temp = 20 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        
        # Add random variation
        temp = seasonal_temp + np.random.normal(0, 5)
        temperatures.append(round(temp, 1))
        
        # Humidity (inversely related to temperature with noise)
        humid = 70 - (temp - 20) * 0.5 + np.random.normal(0, 10)
        humidity.append(max(20, min(100, round(humid, 1))))
        
        # Atmospheric pressure (relatively stable with small variations)
        press = 1013.25 + np.random.normal(0, 10)
        pressure.append(round(press, 1))
        
        # Wind speed (more variable in winter)
        wind_base = 10 if 11 <= date.month <= 2 else 7
        wind = wind_base + np.random.exponential(3)
        wind_speed.append(round(wind, 1))
        
        # Precipitation (higher chance in winter months)
        precip_prob = 0.3 if 11 <= date.month <= 2 else 0.1
        if np.random.random() < precip_prob:
            precip = np.random.exponential(5)
        else:
            precip = 0
        precipitation.append(round(precip, 1))
        
        # Cloud cover (correlated with precipitation)
        if precip > 0:
            clouds = 60 + np.random.normal(20, 10)
        else:
            clouds = np.random.normal(30, 20)
        cloud_cover.append(max(0, min(100, round(clouds, 1))))
        
        # Visibility (inversely related to precipitation and cloud cover)
        vis = 15 - (precip * 0.5) - (clouds * 0.05) + np.random.normal(0, 2)
        visibility.append(max(0.1, min(20, round(vis, 1))))
    
    # Add generated features to data
    data['temperature'] = temperatures
    data['humidity'] = humidity
    data['pressure'] = pressure
    data['wind_speed'] = wind_speed
    data['precipitation'] = precipitation
    data['cloud_cover'] = cloud_cover
    data['visibility'] = visibility
    
    # Create next day's temperature as target variable
    next_day_temps = temperatures[1:] + [temperatures[-1]]  # Last day uses same temp
    data['target_temperature'] = next_day_temps
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Generate weather data
    print("Generating synthetic weather data...")
    df = generate_weather_data()
    
    # Save to CSV
    df.to_csv('weather_data.csv', index=False)
    print(f"Generated {len(df)} days of weather data")
    print(f"Data saved to weather_data.csv")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData info:")
    print(df.info())
    print("\nBasic statistics:")
    print(df.describe())
