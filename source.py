"""Availability checks shared by the circular download jobs."""

import json
import os
import tempfile
import time
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

import requests


STATUS_FILE = 'data/source-status.json'


def write_json(data, path, **options):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                         delete=False) as output:
            temporary_path = output.name
            json.dump(data, output, ensure_ascii=False, **options)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


class SourceUnavailable(RuntimeError):
    pass


class CircularTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = 0
        self.pdf = False
        self.valid = False

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.cells = 0
            self.pdf = False
        elif tag == 'td':
            self.cells += 1
        elif tag == 'a':
            self.pdf |= '.pdf' in dict(attrs).get('href', '').lower()

    def handle_endtag(self, tag):
        if tag == 'tr' and self.cells >= 4 and self.pdf:
            self.valid = True


def has_circulars(content):
    parser = CircularTableParser()
    parser.feed(content)
    return parser.valid


class SourceMonitor:
    def __init__(self, headers, status_file=STATUS_FILE):
        self.headers = headers
        self.status_file = status_file
        self.failures = 0
        try:
            with open(status_file, encoding='utf-8') as source:
                self.status = json.load(source)
        except FileNotFoundError:
            self.status = {}

    def save_status(self, available, reason=None):
        self.status.update(available=available,
                           checked_at=datetime.now(timezone.utc).isoformat(),
                           reason=reason)
        write_json(self.status, self.status_file, indent=2)

    def unavailable(self, reason):
        self.save_status(False, reason)
        raise SourceUnavailable(reason)

    def prepare(self, year):
        if self.status.get('available') is False:
            checked = datetime.fromisoformat(self.status['checked_at'])
            if datetime.now(timezone.utc) - checked < timedelta(days=1):
                raise SourceUnavailable('Source check deferred for 24 hours after the last outage.')

        url = f'https://www.epfindia.gov.in/site_en/get_cir_content.php?{year}'
        for attempt in range(2):
            try:
                response = requests.get(url, headers=self.headers, timeout=10)
                with response:
                    response.raise_for_status()
                    if has_circulars(response.text):
                        self.save_status(True)
                        return
                    reason = 'The circulars endpoint did not return a valid circular table.'
            except requests.RequestException:
                reason = 'The circulars endpoint could not be reached.'
            if attempt == 0:
                time.sleep(2)
        self.unavailable(reason)

    def request(self, method, url, **options):
        if self.failures >= 3:
            raise SourceUnavailable('Source requests paused after three consecutive failures.')
        try:
            response = getattr(requests, method)(url, **options)
        except requests.RequestException:
            self.record_failure()
            raise
        if response.status_code >= 500 or response.status_code in (403, 429):
            try:
                self.record_failure()
            except SourceUnavailable:
                response.close()
                raise
        else:
            self.failures = 0
        return response

    def record_failure(self):
        self.failures += 1
        if self.failures >= 3:
            self.unavailable('Source requests paused after three consecutive failures.')

    def metadata_refreshed(self):
        self.status['last_metadata_refresh'] = datetime.now(timezone.utc).isoformat()
        self.save_status(True)
