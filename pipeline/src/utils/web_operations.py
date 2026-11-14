import subprocess
from src.utils.logger import log


def open_web_urls(urls):
    """Opens all the web urls in Firefox"""
    for url in urls:
        subprocess.run(['open', '-a', 'Firefox', '-g', url])


def prompt_user_download_status(data_source_name):
    """Prompts user if the download was completed"""
    response = input(f"Did {data_source_name} export get downloaded? (Y/N) ")
    return response.upper() == 'Y'


def prompt_user_data_ready_status(data_source_name):
    """Prompts user for sources where the export arrives later by email (not immediately downloadable)"""
    response = input(f"Do you already have a completed {data_source_name} export ready to import? (Y/N) ")
    return response.upper() == 'Y'
