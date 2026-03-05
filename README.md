# Traffic Accident Analysis - Task 05

This project analyzes traffic accident data to identify patterns related to road conditions, weather, and time of day.

## Dataset

Dataset: [US-Accidents](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

**Features analyzed:**
- Road conditions (bumps, crossing, junctions, traffic signals, etc.)
- Weather conditions (rain, fog, snow, etc.)
- Time patterns (hour of day, day of week, time of day)
- Geographic hotspots (city, state, coordinates)
- Accident severity

## Requirements

Install required packages:

```bash
pip install -r requirements.txt
```

## Setup Instructions

1. **Download Dataset:**
   - Go to https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
   - Create a Kaggle account if you don't have one
   - Download the file `US_Accidents_Dec21_updated.csv`
   - Place it in the same directory as the Python script

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Analysis:**
   ```bash
   python traffic_accident_analysis.py
   ```

## Output

The script generates:

### Console Output
- Dataset information and statistics
- Analysis by weather conditions
- Analysis by road conditions
- Analysis by time of day
- Accident severity breakdown
- Geographic hotspots (top cities and states)
- Key insights and statistics

### Visualization Files
1. **traffic_analysis_1.png** - Comprehensive overview showing:
   - Accidents by time of day
   - Hourly distribution
   - Top 10 weather conditions
   - Top 10 accident hotspot cities

2. **traffic_analysis_2.png** - Road features and patterns:
   - Impact of road features
   - Accidents by day of week

3. **traffic_analysis_3.png** - Severity analysis:
   - Distribution of accident severity
   - Weather conditions associated with high severity

4. **traffic_analysis_heatmap.png** - Time-based patterns:
   - Heatmap showing relationships between hour and day of week

5. **traffic_analysis_hotspots.png** - Geographic distribution:
   - Map visualization of accident hotspots

## Key Features

### Data Preprocessing
- Converts datetime columns to proper format
- Extracts time-based features (hour, day, month, year)
- Handles missing values intelligently
- Creates time-of-day categories

### Analysis Components

#### 1. **Time-Based Analysis**
- Peak accident times (hour and time of day)
- Weekly patterns (weekdays vs weekends)
- Monthly/seasonal trends

#### 2. **Weather Impact**
- Most common weather conditions during accidents
- Weather conditions associated with higher severity
- Temperature, humidity, and wind speed statistics

#### 3. **Road Conditions**
- Impact of road features (traffic signals, bumps, junctions, etc.)
- Which road types have more accidents

#### 4. **Geographic Analysis**
- Accident hotspots by city and state
- Geographic distribution visualization
- Latitude/longitude mapping

#### 5. **Severity Analysis**
- Distribution of accident severity levels
- Correlation between conditions and severity
- Weather-severity relationships

## Code Structure

```
traffic_accident_analysis.py
├── Data Loading & Preprocessing
├── Time Feature Extraction
├── Weather Analysis
├── Road Condition Analysis
├── Time of Day Analysis
├── Severity Analysis
├── Geographic Analysis
├── Visualizations (5 different charts)
└── Key Statistics & Insights
```

## Insights to Look For

✓ Peak accident hours and days
✓ Weather conditions that increase accident risk
✓ Geographic accident hotspots
✓ Road features that contribute to accidents
✓ Severity patterns based on time and conditions

## Notes

- Some visualizations use sampled data to improve readability
- All charts are saved at high resolution (300 DPI)
- Weather data is numerical and may have some missing values
- Geographic analysis requires coordinates to be available

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **matplotlib**: Visualization library
- **seaborn**: Statistical data visualization
- **scikit-learn**: Machine learning utilities

## Author

Prodigy AI Task 05 - Traffic Accident Analysis

## License

Dataset source: Kaggle (sobhanmoosavi/us-accidents)
