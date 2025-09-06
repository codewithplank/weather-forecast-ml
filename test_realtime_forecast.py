#!/usr/bin/env python3
"""
Quick test of real-time weather forecasting
"""

from realtime_forecast_system import RealtimeWeatherPredictor

def test_realtime_forecast():
    print("🌤️  Testing Real-time Weather Forecast System")
    print("="*60)
    
    # Initialize predictor
    predictor = RealtimeWeatherPredictor()
    
    # Test cities
    test_cities = ["London", "New York", "Tokyo"]
    
    for city in test_cities:
        print(f"\n📍 Getting forecast for {city}...")
        print("-" * 40)
        
        forecast = predictor.get_forecast_for_city(city)
        
        if forecast:
            print(f"🌍 Location: {forecast['location']}")
            print(f"🌡️  Current: {forecast['temperature']:.1f}°C")
            print(f"🎯 Predicted: {forecast['predicted_temperature']:.1f}°C")
            print(f"📊 Change: {forecast['temperature_change']:+.1f}°C")
            print(f"📈 Trend: {forecast['trend']}")
            print(f"🤖 Model: {forecast['prediction_model']}")
            
        else:
            print("❌ Failed to get forecast")
        
        print()
    
    print("✅ Real-time forecasting test completed!")

if __name__ == "__main__":
    test_realtime_forecast()
