#!/usr/bin/env python3
"""
Real-time Weather Forecast Web Dashboard
Web interface for monitoring weather forecasts with auto-refresh
"""

from flask import Flask, render_template, jsonify, request
import json
from datetime import datetime
import threading
import time
from realtime_forecast_system import RealtimeWeatherPredictor
import os

app = Flask(__name__)
predictor = RealtimeWeatherPredictor()

# Default cities to monitor
DEFAULT_CITIES = ["London", "New York", "Tokyo", "Sydney", "Paris"]

# Store latest forecast data
forecast_cache = {}
cache_lock = threading.Lock()

def update_forecast_cache():
    """Update forecast cache for all monitored cities"""
    global forecast_cache
    
    while True:
        try:
            new_cache = {}
            for city in DEFAULT_CITIES:
                forecast = predictor.get_forecast_for_city(city)
                if forecast:
                    new_cache[city] = forecast
                    print(f"🔄 Updated forecast for {city}")
                else:
                    print(f"❌ Failed to update forecast for {city}")
                
                time.sleep(2)  # Avoid hitting API limits
            
            # Update cache atomically
            with cache_lock:
                forecast_cache.update(new_cache)
            
            print(f"✅ Cache updated with {len(new_cache)} cities")
            
        except Exception as e:
            print(f"❌ Error updating forecast cache: {e}")
        
        # Wait 10 minutes before next update
        time.sleep(600)

# Start background thread to update forecasts
cache_thread = threading.Thread(target=update_forecast_cache, daemon=True)
cache_thread.start()

@app.route('/')
def dashboard():
    """Main dashboard page"""
    return render_template('dashboard.html', cities=DEFAULT_CITIES)

@app.route('/api/forecasts')
def get_forecasts():
    """API endpoint to get all forecast data"""
    with cache_lock:
        return jsonify(forecast_cache)

@app.route('/api/forecast/<city>')
def get_city_forecast(city):
    """API endpoint to get forecast for specific city"""
    forecast = predictor.get_forecast_for_city(city)
    if forecast:
        return jsonify(forecast)
    else:
        return jsonify({"error": f"Could not get forecast for {city}"}), 404

# Create templates directory and HTML template
def create_html_template():
    """Create HTML template for the dashboard"""
    
    templates_dir = "templates"
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
    
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Real-time Weather Forecast Dashboard</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #74b9ff, #0984e3);
            min-height: 100vh;
            color: #2d3436;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        
        .header {
            text-align: center;
            margin-bottom: 30px;
            color: white;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header .subtitle {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .controls {
            text-align: center;
            margin-bottom: 30px;
        }
        
        .refresh-btn {
            background: #00b894;
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 25px;
            font-size: 1rem;
            cursor: pointer;
            transition: all 0.3s ease;
            margin: 0 10px;
        }
        
        .refresh-btn:hover {
            background: #00a085;
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        }
        
        .auto-refresh {
            color: white;
            font-size: 0.9rem;
            margin-left: 20px;
        }
        
        .forecast-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .forecast-card {
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.1);
            transition: transform 0.3s ease;
        }
        
        .forecast-card:hover {
            transform: translateY(-5px);
        }
        
        .city-name {
            font-size: 1.4rem;
            font-weight: bold;
            color: #2d3436;
            margin-bottom: 15px;
            text-align: center;
        }
        
        .current-temp {
            font-size: 3rem;
            font-weight: bold;
            color: #0984e3;
            text-align: center;
            margin: 15px 0;
        }
        
        .prediction {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 15px;
            margin: 15px 0;
            text-align: center;
        }
        
        .predicted-temp {
            font-size: 1.8rem;
            color: #00b894;
            font-weight: bold;
        }
        
        .temp-change {
            font-size: 1.1rem;
            margin-top: 5px;
        }
        
        .temp-change.positive {
            color: #e17055;
        }
        
        .temp-change.negative {
            color: #74b9ff;
        }
        
        .temp-change.neutral {
            color: #636e72;
        }
        
        .weather-details {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 15px;
        }
        
        .detail-item {
            text-align: center;
            padding: 8px;
            background: #f1f2f6;
            border-radius: 8px;
        }
        
        .detail-label {
            font-size: 0.8rem;
            color: #636e72;
            text-transform: uppercase;
        }
        
        .detail-value {
            font-size: 1rem;
            font-weight: bold;
            color: #2d3436;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: white;
            font-size: 1.2rem;
        }
        
        .error {
            background: #fab1a0;
            color: #2d3436;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
            text-align: center;
        }
        
        .timestamp {
            text-align: center;
            color: white;
            font-size: 0.9rem;
            margin-top: 20px;
            opacity: 0.8;
        }
        
        .status-indicator {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 8px;
        }
        
        .status-online {
            background: #00b894;
        }
        
        .status-offline {
            background: #e17055;
        }
        
        @media (max-width: 768px) {
            .forecast-grid {
                grid-template-columns: 1fr;
            }
            
            .header h1 {
                font-size: 2rem;
            }
            
            .current-temp {
                font-size: 2.5rem;
            }
        }
        
        .fade-in {
            animation: fadeIn 0.5s ease-in;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🌤️ Real-time Weather Forecast Dashboard</h1>
            <div class="subtitle">
                <span class="status-indicator status-online"></span>
                AI-Powered Weather Predictions
            </div>
        </div>
        
        <div class="controls">
            <button class="refresh-btn" onclick="refreshForecasts()">
                🔄 Refresh Now
            </button>
            <div class="auto-refresh">
                Auto-refresh: <span id="countdown">60</span>s
            </div>
        </div>
        
        <div id="forecast-container" class="forecast-grid">
            <div class="loading">
                Loading weather forecasts...
            </div>
        </div>
        
        <div class="timestamp">
            Last updated: <span id="last-update">Never</span>
        </div>
    </div>

    <script>
        let countdown = 60;
        let countdownInterval;
        
        function refreshForecasts() {
            const container = document.getElementById('forecast-container');
            container.innerHTML = '<div class="loading">Updating forecasts...</div>';
            
            fetch('/api/forecasts')
                .then(response => response.json())
                .then(data => {
                    displayForecasts(data);
                    document.getElementById('last-update').textContent = new Date().toLocaleString();
                    resetCountdown();
                })
                .catch(error => {
                    console.error('Error fetching forecasts:', error);
                    container.innerHTML = '<div class="error">Failed to load forecasts. Please try again.</div>';
                });
        }
        
        function displayForecasts(forecasts) {
            const container = document.getElementById('forecast-container');
            container.innerHTML = '';
            
            Object.keys(forecasts).forEach(city => {
                const forecast = forecasts[city];
                const card = createForecastCard(city, forecast);
                container.appendChild(card);
            });
        }
        
        function createForecastCard(city, forecast) {
            const card = document.createElement('div');
            card.className = 'forecast-card fade-in';
            
            const tempChange = forecast.temperature_change;
            const changeClass = tempChange > 0.5 ? 'positive' : tempChange < -0.5 ? 'negative' : 'neutral';
            const changeSymbol = tempChange > 0 ? '+' : '';
            
            card.innerHTML = `
                <div class="city-name">${forecast.location}</div>
                <div class="current-temp">${forecast.temperature.toFixed(1)}°C</div>
                
                <div class="prediction">
                    <div>Tomorrow's Forecast</div>
                    <div class="predicted-temp">${forecast.predicted_temperature.toFixed(1)}°C</div>
                    <div class="temp-change ${changeClass}">
                        ${changeSymbol}${tempChange.toFixed(1)}°C ${forecast.trend}
                    </div>
                </div>
                
                <div class="weather-details">
                    <div class="detail-item">
                        <div class="detail-label">Humidity</div>
                        <div class="detail-value">${forecast.humidity.toFixed(0)}%</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">Pressure</div>
                        <div class="detail-value">${forecast.pressure.toFixed(0)} hPa</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">Wind</div>
                        <div class="detail-value">${forecast.wind_speed.toFixed(1)} km/h</div>
                    </div>
                    <div class="detail-item">
                        <div class="detail-label">Clouds</div>
                        <div class="detail-value">${forecast.cloud_cover.toFixed(0)}%</div>
                    </div>
                </div>
            `;
            
            return card;
        }
        
        function updateCountdown() {
            countdown--;
            document.getElementById('countdown').textContent = countdown;
            
            if (countdown <= 0) {
                refreshForecasts();
            }
        }
        
        function resetCountdown() {
            countdown = 60;
            clearInterval(countdownInterval);
            countdownInterval = setInterval(updateCountdown, 1000);
        }
        
        // Initial load and start countdown
        refreshForecasts();
        
        // Refresh every minute
        setInterval(refreshForecasts, 60000);
    </script>
</body>
</html>
    """
    
    with open(os.path.join(templates_dir, "dashboard.html"), "w") as f:
        f.write(html_content)
    
    print("📄 Created HTML template")

def main():
    """Start the web dashboard"""
    print("🌐 Starting Weather Forecast Web Dashboard...")
    
    # Create HTML template
    create_html_template()
    
    # Wait a moment for initial cache population
    print("⏳ Warming up forecast cache...")
    time.sleep(5)
    
    print("🚀 Web dashboard starting at http://localhost:5000")
    print("🔄 Forecasts update automatically every 10 minutes")
    print("🛑 Press Ctrl+C to stop")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\\n🛑 Shutting down web dashboard...")

if __name__ == "__main__":
    main()
