"""
Every data source and topic, described once.

Functions are referenced as 'module:function' and only imported when a step runs,
so listing sources (control panel, CLI) stays instant.
"""
import importlib

SP = 'src.sources_processing'
TP = 'src.topic_processing'

# Export types
WEBSITE = 'website'  # downloaded from a web page right away
PHONE = 'phone'      # exported from an app on the phone
EMAIL = 'email'      # requested, then received by email hours or days later
API = 'api'          # fetched automatically during the run
LOCAL = 'local'      # file maintained by hand on this Mac

AIRDROP = 'Send the file to this Mac (AirDrop works) and make sure it ends up in Downloads'

POCKET_CASTS_EMAIL = {
    'to': 'support@pocketcasts.com',
    'subject': 'GDPR request: copy of my personal data',
    'body': """Hello,

Under articles 15 and 20 of the GDPR, I would like to receive a copy of the personal data linked to my Pocket Casts account, in a machine-readable format.

Please include my full listening history (episodes played, dates and time listened), my podcast subscriptions and my listening statistics.

I am writing from the email address of my Pocket Casts account. Please let me know if you need anything else to confirm my identity.

Thank you in advance,
""",
}

# Listed in the order in which sources must be processed.
# 'occasional' sources are left out when a whole topic is updated; they have their own button.
SOURCES = {
    'google_maps': {
        'name': 'Google Maps', 'type': PHONE,
        'process': [f'{SP}.google_maps.google_maps_processing:create_google_maps_file'],
        'instructions': [
            'Open Google Maps on your iPhone',
            'Tap your profile picture, then "Your timeline"',
            'Open the settings menu and choose "Export timeline data"',
            AIRDROP,
        ],
        'tracking': 'source_google_maps',
    },
    'manual_location': {
        'name': 'Manual travel file', 'type': LOCAL,
        'process': [f'{SP}.manual_location.manual_location_processing:create_manual_location_file'],
        'instructions': ['Edit files/work_files/GMT_timediff.xlsx, then save and close it'],
        'tracking': 'source_manual_location',
    },
    'spotify': {
        'name': 'Spotify', 'type': EMAIL,
        'url': 'https://www.spotify.com/account/privacy/',
        'process': [f'{SP}.spotify.spotify_processing:create_spotify_file'],
        'instructions': [
            'Scroll to "Download your data"',
            'Untick "Account data" and tick "Extended streaming history"',
            'Click "Request data", then confirm in the email Spotify sends you',
            'Wait for the second email, which can take up to 30 days',
            'Download the zip to Downloads',
        ],
        'note': 'Your full history. ListenBrainz adds new plays by itself, so you rarely need this.',
        'occasional': True,
        'uses_location': True,
        'tracking': 'source_spotify',
    },
    'listenbrainz': {
        'name': 'ListenBrainz', 'type': API,
        'fetch': f'{SP}.listenbrainz.listenbrainz_processing:download_listenbrainz_data',
        'process': [f'{SP}.listenbrainz.listenbrainz_processing:create_listenbrainz_file'],
        'uses_location': True,
        'tracking': 'source_listenbrainz',
    },
    'pocket_casts': {
        'name': 'Pocket Casts', 'type': EMAIL, 'email': POCKET_CASTS_EMAIL,
        'process': [f'{SP}.pocket_casts.pocket_casts_processing:create_pocket_casts_file'],
        'instructions': [
            'Send the email below from the address of your Pocket Casts account, with your name at the end',
            'Wait for their email, usually 1 to 3 days',
            'Download the zip (data_export.zip) to Downloads',
        ],
        'uses_location': True,
        'tracking': 'source_pocket_casts',
    },
    'garmin': {
        'name': 'Garmin', 'type': EMAIL,
        'url': 'https://www.garmin.com/fr-BE/account/datamanagement/exportdata',
        'process': [f'{SP}.garmin.garmin_processing:create_garmin_files'],
        'instructions': [
            'Log in to your Garmin account',
            'Click to request your data export',
            'Wait for the email, which can take several hours',
            'Download the zip to Downloads',
        ],
        'uses_location': True,
        'tracking': 'source_garmin',
    },
    'offscreen': {
        'name': 'Offscreen', 'type': PHONE,
        'process': [f'{SP}.offscreen.offscreen_processing:create_offscreen_file'],
        'instructions': [
            'Open Offscreen on your phone',
            'Go to Settings > Export Data',
            'Export at least Pickup.csv',
            AIRDROP,
        ],
        'uses_location': True,
        'tracking': 'source_offscreen',
    },
    'goodreads': {
        'name': 'Goodreads', 'type': WEBSITE,
        'url': 'https://www.goodreads.com/review/import',
        'process': [
            f'{SP}.goodreads.goodreads_processing:migrate_excel_to_json',
            f'{SP}.goodreads.goodreads_processing:create_goodreads_file',
        ],
        'instructions': [
            'Click "Export Library"',
            'Wait until the link to your export appears',
            'Download the file (goodreads_library_export.csv)',
        ],
        'note': 'If new books have no reading dates, a Chrome window opens during processing to look them up.',
        'tracking': 'source_goodreads',
    },
    'kindle': {
        'name': 'Kindle', 'type': EMAIL,
        'url': 'https://www.amazon.com/hz/privacy-central/data-requests/preview.html',
        'process': [f'{SP}.kindle.kindle_processing:create_kindle_file'],
        'match': f'{SP}.kindle.kindle_processing:create_asin_bookid_mapping',
        'instructions': [
            'Sign in to your Amazon account',
            'Request your data for "Kindle"',
            'Wait for the email, which can take several days',
            'Download Kindle.zip to Downloads',
        ],
        'tracking': 'source_kindle',
    },
    'letterboxd': {
        'name': 'Letterboxd', 'type': WEBSITE,
        'url': 'https://letterboxd.com/settings/data/',
        'process': [f'{SP}.letterboxd.letterboxd_processing:create_letterboxd_file'],
        'instructions': ['Click "Export your data"', 'Download the zip'],
        'tracking': 'source_letterboxd',
    },
    'trakt': {
        'name': 'Trakt', 'type': WEBSITE,
        'url': 'https://trakt.tv/settings/data',
        'process': [f'{SP}.trakt.trakt_processing:create_trakt_file'],
        'instructions': [
            'Click "Export your data"',
            'Wait until the export is ready',
            'Download the zip',
        ],
        'tracking': 'source_trakt',
    },
    'moneymgr': {
        'name': 'Money Manager', 'type': PHONE,
        'process': [f'{SP}.moneymgr.moneymgr_processing:create_moneymgr_file'],
        'instructions': [
            'Open Money Manager on your phone',
            'Go to Settings > Export Data',
            'Export as Excel (.xlsx)',
            AIRDROP,
        ],
        'tracking': 'source_moneymgr',
    },
    'apple': {
        'name': 'Apple Health', 'type': PHONE,
        'process': [f'{SP}.apple.apple_processing:create_apple_file'],
        'instructions': [
            'Open the Health app on your iPhone',
            'Tap your profile picture',
            'Tap "Export All Health Data" and wait for it to finish',
            AIRDROP,
        ],
        'tracking': 'source_apple',
    },
    'nutrilio': {
        'name': 'Nutrilio', 'type': PHONE,
        'process': [f'{SP}.nutrilio.nutrilio_processing:create_nutrilio_processed_files'],
        'instructions': [
            'Open Nutrilio on your phone',
            'Go to Settings > Export Data',
            'Choose "Export to CSV" (no need to rename the file)',
            AIRDROP,
        ],
        'tracking': 'source_nutrilio',
    },
    'meteostat': {
        'name': 'Meteostat (weather)', 'type': API,
        'process': [f'{SP}.meteostat.meteostat_processing:create_meteostat_file'],
        'fetches_while_processing': True,
        'uses_location': True,
        'tracking': 'source_meteostat',
    },
}

# Listed in display order. 'date' = (website file, column) used for "data up to".
TOPICS = {
    'reading': {
        'name': 'Reading', 'sources': ['goodreads', 'kindle'],
        'create': f'{TP}.reading.reading_processing:create_books_file',
        'upload': f'{TP}.reading.reading_processing:upload_books_results',
        'date': ('files/website_files/reading/reading_page_sessions.csv', 'timestamp'),
    },
    'music': {
        'name': 'Music', 'sources': ['listenbrainz', 'spotify'],
        'create': f'{TP}.music.music_processing:create_music_file',
        'upload': f'{TP}.music.music_processing:upload_music_results',
        'date': ('files/website_files/music/music_page_data.csv', 'timestamp'),
        'tracking_type': 'coordination',
    },
    'podcasts': {
        'name': 'Podcasts', 'sources': ['pocket_casts'],
        'create': f'{TP}.podcasts.podcasts_processing:create_podcasts_topic_file',
        'upload': f'{TP}.podcasts.podcasts_processing:upload_podcasts_results',
        'date': ('files/website_files/podcasts/podcasts_page_data.csv', 'listened_date'),
    },
    'movies': {
        'name': 'Movies', 'sources': ['letterboxd'],
        'create': f'{TP}.movies.movies_processing:create_movies_topic_file',
        'upload': f'{TP}.movies.movies_processing:upload_movies_results',
        'date': ('files/website_files/movies/movies_page_letterboxd_data.csv', 'date'),
    },
    'shows': {
        'name': 'Shows', 'sources': ['trakt'],
        'create': f'{TP}.shows.shows_processing:create_shows_topic_file',
        'upload': f'{TP}.shows.shows_processing:upload_shows_results',
        'date': ('files/website_files/shows/shows_page_data.csv', 'watched_at'),
    },
    'finance': {
        'name': 'Finance', 'sources': ['moneymgr'],
        'create': f'{TP}.finance.finance_processing:create_finance_topic_file',
        'upload': f'{TP}.finance.finance_processing:upload_finance_results',
        'date': ('files/website_files/finance/finance_page_data.csv', 'date'),
    },
    'nutrition': {
        'name': 'Nutrition', 'sources': ['nutrilio'],
        'create': f'{TP}.nutrition.nutrition_processing:create_nutrition_files',
        'upload': f'{TP}.nutrition.nutrition_processing:upload_nutrition_results',
        'date': ('files/website_files/nutrition/nutrition_page_data.csv', 'date'),
    },
    'fitness': {
        'name': 'Fitness', 'sources': ['garmin'],
        'create': f'{TP}.fitness.fitness_processing:create_fitness_topic_file',
        'upload': f'{TP}.fitness.fitness_processing:upload_fitness_results',
        'date': ('files/website_files/fitness/fitness_page_data.csv', 'starttimelocal'),
    },
    'health': {
        'name': 'Health', 'sources': ['apple', 'nutrilio', 'offscreen', 'garmin'],
        # Reads location data too, without being the place to update it from
        'also_reads': ['google_maps', 'manual_location'],
        'create': f'{TP}.health.health_processing:create_health_files',
        'upload': f'{TP}.health.health_processing:upload_health_results',
        'date': ('files/website_files/health/health_page_daily.csv', 'date'),
    },
    'location': {
        'name': 'Location', 'sources': ['google_maps', 'manual_location'],
        'create': f'{TP}.location.location_processing:create_location_files',
        'upload': f'{TP}.location.location_processing:upload_location_results',
        'date': ('files/website_files/location/location_page_data.csv', 'timestamp'),
    },
}

MAINTENANCE = f'{TP}.website_maintenance.website_maintenance_processing:full_website_maintenance_pipeline'
DRIVE_CHECK = 'src.utils.drive_storage:test_drive_connection'


def resolve(reference):
    """Import and return the function behind a 'module:function' reference."""
    module_name, function_name = reference.split(':')
    return getattr(importlib.import_module(module_name), function_name)
