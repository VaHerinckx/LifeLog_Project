import pandas as pd

from src.topic_processing.fitness.fitness_processing import convert_polar_units


def test_polar_workouts_get_garmin_units():
    polar = pd.DataFrame([{'duration': '01:15:30', 'distance': 5.73, 'calories': 418.2}])
    row = convert_polar_units(polar).iloc[0]
    assert (round(row['duration'], 3), round(row['distance'], 3), round(row['Calories_kcal'], 3)) == (75.5, 5730, 100)
