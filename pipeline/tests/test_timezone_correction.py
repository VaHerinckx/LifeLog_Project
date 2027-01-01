import pandas as pd
import pytest

from src.utils.utils_functions import time_difference_correction


@pytest.mark.parametrize('index', [[0, 1, 2], [2, 0, 1], [0, 0, 1]])
def test_every_row_keeps_its_own_time(workspace, index):
    path = workspace / 'files/topic_processed_files/location/location_processed.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'timestamp': ['2020-01-01T00:00:00+01:00', '2020-07-01T00:00:00+02:00'],
                  'timezone': ['UTC+01:00', 'UTC+02:00']}).to_csv(path, sep='|', index=False)
    df = pd.DataFrame({'name': ['winter', 'summer', 'spring'], 'at': pd.to_datetime(
        ['2020-01-10 10:00', '2020-08-10 10:00', '2020-03-10 10:00'])}, index=index)
    result = time_difference_correction(df, 'at', 'UTC').set_index('name')['at']
    assert result.astype(str).to_dict() == {
        'winter': '2020-01-10 11:00:00', 'summer': '2020-08-10 12:00:00', 'spring': '2020-03-10 11:00:00'}
