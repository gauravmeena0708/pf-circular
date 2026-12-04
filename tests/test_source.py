import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, Mock, patch

import requests

import fetch
from source import SourceMonitor, SourceUnavailable, has_circulars


TABLE = '<table><tr><td>1</td><td>Notice</td><td></td><td><a href="a.pdf">EN</a></td></tr></table>'


class TestSourceMonitor(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, 'status.json')
        self.monitor = SourceMonitor({}, self.path)

    def response(self, content=TABLE):
        response = MagicMock(status_code=200, text=content)
        return response

    def test_rejects_error_pages_returning_http_200(self):
        self.assertFalse(has_circulars('<h1>Service unavailable</h1>'))
        self.assertTrue(has_circulars(TABLE))

    @patch('source.time.sleep')
    @patch('source.requests.get')
    def test_outage_probes_twice_then_persists_cooldown(self, get, sleep):
        get.side_effect = requests.ConnectionError('offline')
        with self.assertRaises(SourceUnavailable):
            self.monitor.prepare('yr=2026-2027')
        self.assertEqual(get.call_count, 2)
        retry = SourceMonitor({}, self.path)
        with self.assertRaises(SourceUnavailable):
            retry.prepare('yr=2026-2027')
        self.assertEqual(get.call_count, 2)
        self.assertFalse(retry.status['available'])

    @patch('source.time.sleep')
    @patch('source.requests.get')
    def test_invalid_content_keeps_source_unavailable(self, get, sleep):
        get.return_value = self.response('<h1>Maintenance</h1>')
        with self.assertRaises(SourceUnavailable):
            self.monitor.prepare('yr=2026-2027')
        self.assertEqual(get.call_count, 2)

    @patch('source.requests.get')
    def test_recovers_after_cooldown_without_changing_refresh_date(self, get):
        self.monitor.status = {
            'available': False,
            'checked_at': (datetime.now(timezone.utc) - timedelta(days=2)).isoformat(),
            'last_metadata_refresh': '2026-09-01T00:00:00+00:00',
        }
        get.return_value = self.response()
        self.monitor.prepare('yr=2026-2027')
        self.assertTrue(self.monitor.status['available'])
        self.assertEqual(self.monitor.status['last_metadata_refresh'], '2026-09-01T00:00:00+00:00')
        self.assertEqual(get.call_count, 1)

    @patch('source.requests.get')
    def test_breaker_stops_after_three_failures(self, get):
        get.side_effect = requests.Timeout()
        for _ in range(2):
            with self.assertRaises(requests.Timeout):
                self.monitor.request('get', 'https://example.com/a.pdf')
        for _ in range(2):
            with self.assertRaises(SourceUnavailable):
                self.monitor.request('get', 'https://example.com/a.pdf')
        self.assertEqual(get.call_count, 3)
        self.assertFalse(self.monitor.status['available'])

    @patch('source.requests.head')
    def test_404_does_not_trip_breaker(self, head):
        head.return_value = Mock(status_code=404)
        for _ in range(5):
            self.monitor.request('head', 'https://example.com/a.pdf')
        self.assertEqual(self.monitor.failures, 0)

    @patch('fetch.source_request')
    def test_partial_metadata_fetch_never_writes_archive(self, request):
        first = Mock(text=TABLE, status_code=200)
        second = Mock()
        second.raise_for_status.side_effect = requests.HTTPError('503')
        request.side_effect = [first, second]
        cells = [Mock(), Mock(contents=[]), Mock(), Mock()]
        cells[0].get_text.return_value = '1'
        cells[2].find.return_value = None
        cells[3].find.return_value = None
        row = Mock()
        row.find_all.return_value = cells
        row.find.return_value = None
        soup = Mock()
        soup.find_all.return_value = [row]
        with patch('fetch.bs', return_value=soup, create=True), \
                patch('fetch.YEAR_PARAMS', ['yr=2026-2027', 'yr=2025-2026']), \
                patch('fetch.source_monitor', self.monitor), \
                patch('fetch.save_json_file') as save:
            with self.assertRaises(SourceUnavailable):
                fetch.fetch_circular_metadata()
        save.assert_not_called()

    def test_corrupt_archive_is_not_loaded_as_empty(self):
        with open(self.path, 'w', encoding='utf-8') as output:
            output.write('{')
        with self.assertRaises(ValueError):
            fetch.load_json_file(self.path)

    def test_index_saves_completed_work_when_source_goes_down(self):
        circulars = [{'english_pdf_link': 'first.pdf'}, {'english_pdf_link': 'second.pdf'}]
        with patch('fetch.os.path.exists', return_value=True), \
                patch('fetch.load_json_file', side_effect=[{'years': ['2026-2027']}, circulars, {}]), \
                patch('fetch.extract_pdf_text_from_url', side_effect=[
                    {'ocr_content': 'Extracted text'}, SourceUnavailable('offline')]), \
                patch('fetch.save_json_file') as save:
            with self.assertRaises(SourceUnavailable):
                fetch.update_pdf_index()
        save.assert_called_once_with(
            {'first.pdf': {'ocr_content': 'Extracted text'}}, 'data/index-2026-2027.json')

    def test_failed_pdf_is_deferred_so_later_documents_can_be_indexed(self):
        circulars = [{'english_pdf_link': 'broken.pdf'}, {'english_pdf_link': 'later.pdf'}]
        with patch('fetch.os.path.exists', return_value=True), \
                patch('fetch.load_json_file', side_effect=[{'years': ['2026-2027']}, circulars, {}]), \
                patch('fetch.extract_pdf_text_from_url', return_value=None), \
                patch('fetch.save_json_file') as save:
            fetch.update_pdf_index(max_urls=1)
        saved = save.call_args.args[0]
        self.assertEqual(saved['broken.pdf']['method'], 'failed')
        self.assertIn('retry_after', saved['broken.pdf'])
        with patch('fetch.os.path.exists', return_value=True), \
                patch('fetch.load_json_file', side_effect=[{'years': ['2026-2027']}, circulars, saved]), \
                patch('fetch.extract_pdf_text_from_url', return_value={'ocr_content': 'Good text'}) as extract, \
                patch('fetch.save_json_file'):
            fetch.update_pdf_index(max_urls=1)
        extract.assert_called_once_with('later.pdf', max_pages=2)

    def test_legacy_failed_ocr_is_retried(self):
        circulars = [{'english_pdf_link': 'failed.pdf'}]
        cache = {'failed.pdf': {'ocr_content': 'OCR_ERROR: Tesseract not found', 'method': 'failed'}}
        with patch('fetch.os.path.exists', return_value=True), \
                patch('fetch.load_json_file', side_effect=[{'years': ['2026-2027']}, circulars, cache]), \
                patch('fetch.extract_pdf_text_from_url', return_value={'ocr_content': 'Recovered text'}), \
                patch('fetch.save_json_file') as save:
            fetch.update_pdf_index()
        self.assertEqual(save.call_args.args[0]['failed.pdf']['ocr_content'], 'Recovered text')

    def test_search_rebuild_updates_topics_and_publishes_manifest_last(self):
        circular = {'title': 'Pension notice', 'english_pdf_link': 'notice.pdf'}
        with patch('fetch.load_json_file', side_effect=[
                {'years': ['2026-2027']}, [circular], {}]), \
                patch('fetch.os.makedirs'), \
                patch('fetch.save_compact_json_file') as save, \
                patch('classify.run_classification') as classify:
            fetch.build_static_search_index()
        classify.assert_called_once_with()
        catalog = save.call_args_list[0].args[0]
        manifest, path = save.call_args_list[-1].args
        self.assertEqual(path, os.path.join('data', 'search', 'manifest.json'))
        self.assertEqual(catalog['build_id'], manifest['build_id'])


if __name__ == '__main__':
    unittest.main()
