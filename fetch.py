import io
import hashlib
import requests
from source import SourceMonitor, SourceUnavailable, has_circulars, write_json

import html
import re
import time
import unicodedata
from collections import defaultdict
SCRAPE_DEPENDENCIES_AVAILABLE = True
try:
    from bs4 import BeautifulSoup as bs, NavigableString
    from urllib.parse import urljoin
except ImportError as e:
    SCRAPE_DEPENDENCIES_AVAILABLE = False
import json
OCR_DEPENDENCIES_AVAILABLE = True
try:
    import fitz  # PyMuPDF
    import pytesseract
    from PIL import Image
except ImportError as e:
    OCR_DEPENDENCIES_AVAILABLE = False
    print(f"Warning: OCR dependencies not fully available ({e}).")
from datetime import datetime, timedelta, timezone
import os
import argparse # For command-line arguments

source_monitor = None

def source_request(method, url, **options):
    if source_monitor is not None:
        return source_monitor.request(method, url, **options)
    return getattr(requests, method)(url, **options)


# --- Configuration ---
# Use the common Windows install location when present. Linux/macOS and other
# Windows installations continue to resolve Tesseract from PATH.
WINDOWS_TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
if OCR_DEPENDENCIES_AVAILABLE and os.name == 'nt' and os.path.exists(WINDOWS_TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT_PATH

CIRCULAR_DATA_FILE = "circular-data.json" # Not used directly anymore for output
INDEX_DATA_FILE = "index-data.json" # Not used directly anymore for output
MAX_URLS_TO_INDEX_PER_RUN = 50
SEARCH_INDEX_VERSION = 2

LINK_HEALTH_FILE = os.path.join('data', 'link-health.json')
BROKEN_LINKS_FILE = os.path.join('data', 'search', 'broken-links.json')
RECHECK_INTERVAL_DAYS = 20
MAX_LINKS_TO_CHECK_PER_RUN = 300

HEADERS = {
    'Host': 'www.epfindia.gov.in',
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; WOW64; rv:55.0) Gecko/20100101 Firefox/55.0',
    'Accept': 'text/html, */*; q=0.01',
    'Accept-Language': 'en-US,en;q=0.5',
    'Accept-Encoding': 'gzip, deflate, br',
    'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
    'X-Requested-With': 'XMLHttpRequest',
    'Referer': 'https://www.epfindia.gov.in/site_en/Contact_office_wise.php?id=MHEM',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1'
}

def generate_year_params():
    """Dynamically generates financial year parameters up to the current date."""
    current_date = datetime.now(timezone.utc)
    current_year = current_date.year
    current_month = current_date.month
    
    # Financial year in India starts in April
    if current_month >= 4:
        latest_start_year = current_year
    else:
        latest_start_year = current_year - 1
        
    params = []
    # Oldest explicitly listed year before 'Old Circulars' is 2009-2010
    for year in range(latest_start_year, 2008, -1):
        params.append(f"yr={year}-{year+1}")
        
    params.append("yr=Old+Circulars")
    return params

YEAR_PARAMS = generate_year_params()

# --- Utility Functions ---
def load_json_file(filepath):
    """Loads a JSON file if it exists, otherwise returns an empty dictionary."""
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8-sig') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {filepath}") from e
    return {}

def save_json_file(data, filepath):
    """Saves data to a JSON file."""
    write_json(data, filepath, indent=4)
    print(f"Data saved to {filepath}")

def save_compact_json_file(data, filepath):
    """Saves generated web assets without indentation to reduce transfer size."""
    write_json(data, filepath, separators=(',', ':'))
    print(f"Search asset saved to {filepath}")

def tokenize_for_search(value):
    """Returns normalized Unicode word tokens shared by the static search index."""
    normalized = unicodedata.normalize('NFKC', html.unescape(str(value or ''))).casefold()
    tokens = []
    current = []

    for character in normalized:
        if unicodedata.category(character)[0] in {'L', 'M', 'N'}:
            current.append(character)
        elif current:
            token = ''.join(current)
            if len(token) >= 2:
                tokens.append(token)
            current = []

    if current:
        token = ''.join(current)
        if len(token) >= 2:
            tokens.append(token)

    return tokens

def posting_bucket(token):
    """Maps a token to a safe, cacheable GitHub Pages filename bucket."""
    first = token[0] if token else ''
    return first if first in 'abcdefghijklmnopqrstuvwxyz0123456789' else 'other'

# --- Text Processing & PDF Extraction Functions ---
def clean_extracted_text(text):
    """Normalizes extracted text by removing control characters, fixing hyphenations, and cleaning whitespace."""
    if not text:
        return ""
    # Strip non-printable control characters
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    # Fix broken line-end hyphens (e.g., "communica-\ntion" -> "communication")
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
    # Collapse multiple horizontal spaces and tabs
    text = re.sub(r'[ \t]+', ' ', text)
    # Normalize excessive vertical linebreaks (3+ newlines to 2)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Strip trailing whitespace on each line
    lines = [line.strip() for line in text.splitlines()]
    text = '\n'.join(lines)
    return text.strip()

def extract_pdf_text_from_url(pdf_url, max_pages=2, retries=3):
    """
    Downloads a PDF from a URL with retries and rate limiting, extracts text from up to `max_pages` pages
    using direct PyMuPDF text extraction first, falling back to OCR if needed.
    Returns a metadata dictionary with extracted text or None if error.
    """
    if not pdf_url:
        return None
    
    pdf_bytes = None
    for attempt in range(retries):
        try:
            time.sleep(0.3)  # Rate limiting delay
            print(f"    Downloading PDF (attempt {attempt+1}/{retries}): {pdf_url}")
            pdf_response = source_request("get", pdf_url, headers=HEADERS, timeout=35)
            pdf_response.raise_for_status()
            pdf_bytes = pdf_response.content
            break
        except requests.exceptions.RequestException as e:
            if attempt < retries - 1:
                print(f"    Connection warning ({e}), retrying in {(attempt+1)*2}s...")
                time.sleep((attempt + 1) * 2)
            else:
                print(f"    Failed downloading PDF after {retries} attempts: {pdf_url} ({e})")
                return None

    try:
        print(f"    Opening PDF with PyMuPDF...")
        pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_pages = len(pdf_document)
        if total_pages == 0:
            print(f"    PDF is empty: {pdf_url}")
            pdf_document.close()
            return None

        pages_to_process = min(total_pages, max_pages)
        page_texts = []
        extraction_methods = []

        for page_num in range(pages_to_process):
            page = pdf_document.load_page(page_num)
            direct_text = page.get_text("text").strip()
            
            # Use direct text if it yields >= 50 characters of content
            if len(direct_text) >= 50:
                page_texts.append(direct_text)
                extraction_methods.append("direct_text")
            else:
                # Scanned/image page fallback to Tesseract OCR
                try:
                    pix = page.get_pixmap(dpi=300)
                    img_bytes = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_bytes))
                    ocr_text = pytesseract.image_to_string(img, lang='eng').strip()
                    if ocr_text:
                        page_texts.append(ocr_text)
                        extraction_methods.append("ocr")
                    elif direct_text:
                        page_texts.append(direct_text)
                        extraction_methods.append("direct_text")
                except pytesseract.TesseractNotFoundError:
                    if direct_text:
                        page_texts.append(direct_text)
                        extraction_methods.append("direct_text")
                    else:
                        print("    Tesseract OCR not found.")
                        pdf_document.close()
                        return {
                            "ocr_content": "OCR_ERROR: Tesseract not found",
                            "method": "failed",
                            "total_pages": total_pages,
                            "pages_indexed": 0,
                            "indexed_at": datetime.now(timezone.utc).isoformat()
                        }

        pdf_document.close()

        raw_combined = "\n\n".join(page_texts)
        cleaned_text = clean_extracted_text(raw_combined)

        if "direct_text" in extraction_methods and "ocr" in extraction_methods:
            final_method = "hybrid"
        elif "ocr" in extraction_methods:
            final_method = "ocr"
        else:
            final_method = "direct_text"

        print(f"    Extraction successful for {pdf_url.split('/')[-1]} ({pages_to_process}/{total_pages} pages, method: {final_method}).")

        return {
            "ocr_content": cleaned_text,
            "method": final_method,
            "total_pages": total_pages,
            "pages_indexed": pages_to_process,
            "indexed_at": datetime.now(timezone.utc).isoformat()
        }

    except SourceUnavailable:
        raise
    except requests.exceptions.RequestException as e:
        print(f"    Error downloading PDF {pdf_url}: {e}")
        return None
    except Exception as e:
        print(f"    Error processing PDF {pdf_url}: {e}")
        return None

# --- Main Data Fetching Logic ---
def fetch_circular_metadata():
    """Fetches circular metadata from EPFO website and saves to circular-data.json."""
    parsed_circulars_data = []
    print("Starting to fetch circular metadata...")

    for q_param in YEAR_PARAMS:
        current_page_url = f'https://www.epfindia.gov.in/site_en/get_cir_content.php?{q_param}'
        print(f"  Requesting URL: {current_page_url}")

        try:
            r = source_request("get", current_page_url, headers=HEADERS, timeout=20)
            r.raise_for_status()
            if not has_circulars(r.text):
                raise ValueError(f'No valid circular table for {q_param}')
            soup = bs(r.text, 'html.parser')
            print(f"  Status Code: {r.status_code} for {q_param}")

            table_rows = soup.find_all('tr')
            data_rows = table_rows[1:] if table_rows and table_rows[0].find('th') else table_rows

            for row_idx, row in enumerate(data_rows):
                cells = row.find_all('td')
                if len(cells) < 4:
                    # print(f"    Skipping row {row_idx+1} in {q_param} due to insufficient cells ({len(cells)}).")
                    continue

                serial_no = cells[0].get_text(strip=True)
                subject_cell = cells[1]
                title_parts = [content.strip() for content in subject_cell.contents if isinstance(content, NavigableString) and content.strip()]
                title = " ".join(title_parts).split('Circular No.')[0].split('No.')[0].strip() # Basic title cleaning

                circular_no_date_raw = ""
                after_first_br = False
                temp_circular_parts = []
                for content in subject_cell.contents:
                    if content.name == 'br':
                        if not after_first_br:
                            after_first_br = True
                            continue
                        else: # Second br or end of relevant part
                            break
                    if after_first_br:
                        if isinstance(content, NavigableString):
                            text_content = content.strip()
                            if text_content:
                                temp_circular_parts.append(text_content)
                        elif content.name == 'a' and temp_circular_parts: # Link after some text
                            break
                circular_no_date_raw = " ".join(filter(None, temp_circular_parts))


                circular_no = ""
                date_of_circular = ""
                delimiter_dated = " dated "
                delimiter_date = " date " # some entries use "date" instead of "dated"
                
                actual_delimiter = None
                if delimiter_dated in circular_no_date_raw.lower(): # Check lower case
                    actual_delimiter = delimiter_dated
                elif delimiter_date in circular_no_date_raw.lower():
                    actual_delimiter = delimiter_date

                if actual_delimiter:
                    # Find the actual delimiter with original casing for split
                    delimiter_pos = circular_no_date_raw.lower().find(actual_delimiter)
                    original_delimiter = circular_no_date_raw[delimiter_pos : delimiter_pos + len(actual_delimiter)]
                    
                    parts = circular_no_date_raw.split(original_delimiter, 1)
                    circular_no = parts[0].strip()
                    if len(parts) > 1:
                        date_of_circular = parts[1].strip()
                else:
                    circular_no = circular_no_date_raw.strip()
                
                # Further clean title from circular number if any residue
                if circular_no and title.endswith(circular_no): # simple check
                    title = title[:-len(circular_no)].strip()


                def get_pdf_link(cell, base_url):
                    link_tag = cell.find('a')
                    if link_tag and link_tag.has_attr('href'):
                        relative_link = link_tag['href']
                        return urljoin(base_url, relative_link)
                    return None

                hindi_pdf_link = get_pdf_link(cells[2], current_page_url)
                english_pdf_link = get_pdf_link(cells[3], current_page_url)

                circular_data = {
                    "serial_no": serial_no,
                    "title": title,
                    "circular_no": circular_no,
                    "date": date_of_circular,
                    "hindi_pdf_link": hindi_pdf_link,
                    "english_pdf_link": english_pdf_link
                }
                parsed_circulars_data.append(circular_data)
            print(f"  Successfully processed {q_param}")

        except SourceUnavailable:
            raise
        except Exception as e:
            if source_monitor:
                source_monitor.unavailable(f"Metadata refresh interrupted for {q_param}.")
            raise RuntimeError(f"Metadata refresh interrupted for {q_param}") from e

    if parsed_circulars_data:
        import os
        os.makedirs('data', exist_ok=True)
        years = {}
        for c in parsed_circulars_data:
            url = c.get('english_pdf_link') or c.get('hindi_pdf_link') or ''
            m = re.search(r'/Y(\d{4}-\d{4})/', url)
            year = m.group(1) if m else 'Unknown'
            if year not in years: years[year] = []
            years[year].append(c)
        
        sorted_years = sorted(list(years.keys()), reverse=True)
        if 'Unknown' in sorted_years:
            sorted_years.remove('Unknown')
            sorted_years.append('Unknown')
        metadata = {'years': sorted_years}
        merged_years = {}
        for year, data in years.items():
            path = f'data/circulars-{year}.json'
            previous = {circular_dedupe_key(row): row for row in load_json_file(path) or []}
            data = [dict(previous.get(circular_dedupe_key(row), {}), **row) for row in data]
            merged_years[year] = data
        for year, data in merged_years.items():
            save_json_file(data, f'data/circulars-{year}.json')
        save_json_file(metadata, 'data/metadata.json')
        if source_monitor:
            source_monitor.metadata_refreshed()
    else:
        print("No circular metadata was extracted.")
    print("Finished fetching circular metadata.")

# --- Indexing Logic ---
def update_pdf_index(max_urls=50):
    """
    Reads circular metadata files from data/, extracts text (direct + OCR fallback)
    for English PDF links up to 2 pages, and updates data/index-{year}.json.
    Limits processing to max_urls new URLs per execution (or unlimited if None/0).
    """
    print("\nStarting PDF indexing process...")
    if not os.path.exists('data/metadata.json'):
        print("No metadata found. Run fetch first.")
        return

    metadata = load_json_file('data/metadata.json')
    newly_indexed_count = 0
    processed_urls_in_this_run = 0
    limit = max_urls if max_urls and max_urls > 0 else float('inf')

    for year in metadata.get('years', []):
        if processed_urls_in_this_run >= limit:
            break
        circulars_file = f'data/circulars-{year}.json'
        index_file = f'data/index-{year}.json'
        circulars = load_json_file(circulars_file)
        if not circulars:
            continue

        indexed_data = load_json_file(index_file) or {}
        year_updated = False

        for circular_entry in circulars:
            if processed_urls_in_this_run >= limit:
                break

            pdf_url = circular_entry.get("english_pdf_link")
            if not pdf_url:
                continue

            previous = indexed_data.get(pdf_url, {})
            text = previous.get('ocr_content', '') or ''
            if text.strip() and not text.startswith('OCR_ERROR') and previous.get('method') != 'failed':
                continue
            retry_at = previous.get('retry_after')
            if retry_at and datetime.fromisoformat(retry_at) > datetime.now(timezone.utc):
                continue

            print(f"  Processing new URL for indexing: {pdf_url.split('/')[-1]} (S.No {circular_entry.get('serial_no', 'N/A')})")
            try:
                result = extract_pdf_text_from_url(pdf_url, max_pages=2)
            except SourceUnavailable:
                if year_updated:
                    save_json_file(indexed_data, index_file)
                raise
            processed_urls_in_this_run += 1

            text = (result or {}).get('ocr_content', '') or ''
            if result and text.strip() and not text.startswith('OCR_ERROR') and result.get('method') != 'failed':
                indexed_data[pdf_url] = result
                newly_indexed_count += 1
            else:
                attempts = previous.get('attempts', 0) + 1
                delay = timedelta(days=min(2 ** min(attempts - 1, 5), 30))
                indexed_data[pdf_url] = {
                    **previous,
                    'method': 'failed',
                    'attempts': attempts,
                    'retry_after': (datetime.now(timezone.utc) + delay).isoformat(),
                }
                print(f"    Extraction failed. Retry scheduled for {indexed_data[pdf_url]['retry_after']}.")
            year_updated = True

        if year_updated:
            save_json_file(indexed_data, index_file)

    print(f"Finished PDF indexing process. Successfully indexed {newly_indexed_count} new PDFs across processed batches.")


def circular_dedupe_key(circular):
    """
    Returns a stable identity key for a circular so the same underlying PDF
    scraped into two year buckets (e.g. a dated financial year and the
    'Old Circulars' fallback bucket) is only indexed once. Includes the PDF
    basename because EPFO issues batches of genuinely distinct circulars
    sharing one file number and date (e.g. one flood-relief circular number
    sent as 9 different zonal-office PDFs on the same day) — (circular_no,
    date) alone is not a safe identity key; only an identical file should
    collapse two rows.
    """
    circular_no = re.sub(r'\s+', ' ', (circular.get('circular_no') or '').strip().lower())
    date = (circular.get('date') or '').strip()
    url = circular.get('english_pdf_link') or circular.get('hindi_pdf_link') or ''
    basename = url.rsplit('/', 1)[-1].lower() if url else ''
    if circular_no:
        return (circular_no, date, basename)
    title = re.sub(r'\s+', ' ', (circular.get('title') or '').strip().lower())
    return (title, date, basename)


def classify_link_status(http_status):
    """
    Maps an HTTP status to a link-health verdict. Only 404/410 are treated
    as confidently broken — EPFO's server returns 403 for some bot-like
    requests and occasional 5xx under load, neither of which means the PDF
    is actually gone, so both are reported as 'unknown' rather than shown
    to users as a dead link.
    """
    if http_status in (404, 410):
        return 'broken'
    if http_status is not None and 200 <= http_status < 400:
        return 'ok'
    return 'unknown'


def check_pdf_link(url, timeout=15):
    """
    Checks whether a PDF URL is still reachable without downloading it.
    Returns (status_label, http_status_or_None). Falls back to a GET
    (closed immediately after the headers arrive) when the server rejects
    HEAD requests.
    """
    try:
        response = source_request("head", url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if response.status_code == 405:
            response = source_request("get", url, headers=HEADERS, timeout=timeout, stream=True)
            response.close()
        return classify_link_status(response.status_code), response.status_code
    except SourceUnavailable:
        raise
    except Exception:
        return 'unknown', None


def check_dead_links(max_links=MAX_LINKS_TO_CHECK_PER_RUN):
    """
    Periodically re-verifies that circular PDF links on epfindia.gov.in are
    still reachable, without downloading or storing the PDFs. Limited per
    run (like update_pdf_index) so scheduled CI doesn't hammer the source
    site; a link checked within RECHECK_INTERVAL_DAYS is skipped until it
    ages out, and never-checked links are prioritized first.
    """
    print("\nStarting PDF link health check...")
    metadata = load_json_file('data/metadata.json')
    if not metadata:
        print("No metadata found. Run fetch first.")
        return

    health = load_json_file(LINK_HEALTH_FILE) or {}
    now = datetime.now(timezone.utc)

    all_urls = []
    seen = set()
    for year in metadata.get('years', []):
        for circular in load_json_file(f'data/circulars-{year}.json') or []:
            for url in (circular.get('english_pdf_link'), circular.get('hindi_pdf_link')):
                if url and url not in seen:
                    seen.add(url)
                    all_urls.append(url)

    def last_checked(url):
        record = health.get(url)
        if not record:
            return None
        try:
            return datetime.fromisoformat(record['checked_at'])
        except (KeyError, ValueError):
            return None

    def is_due(url):
        checked = last_checked(url)
        return checked is None or (now - checked).days >= RECHECK_INTERVAL_DAYS

    due_urls = [u for u in all_urls if is_due(u)]
    due_urls.sort(key=lambda u: last_checked(u) or datetime.min.replace(tzinfo=timezone.utc))

    limit = max_links if max_links and max_links > 0 else len(due_urls)
    batch = due_urls[:limit]

    checked_count = 0
    for url in batch:
        try:
            status, http_status = check_pdf_link(url)
        except SourceUnavailable:
            save_compact_json_file(health, LINK_HEALTH_FILE)
            raise
        if status == "unknown":
            continue
        health[url] = {
            'status': status,
            'http_status': http_status,
            'checked_at': now.isoformat(),
        }
        checked_count += 1
        if checked_count % 25 == 0:
            print(f"  Checked {checked_count}/{len(batch)} links...")
        time.sleep(0.2)

    health = {url: record for url, record in health.items() if url in seen}
    save_compact_json_file(health, LINK_HEALTH_FILE)

    broken = sorted(url for url, record in health.items() if record.get('status') == 'broken')
    os.makedirs(os.path.join('data', 'search'), exist_ok=True)
    save_compact_json_file(broken, BROKEN_LINKS_FILE)

    print(f"Link check finished. Checked {checked_count} link(s) this run, {len(broken)} currently marked broken out of {len(health)} known.")


def build_static_search_index():
    """
    Builds the compact, all-years search assets used by the GitHub Pages UI.

    The catalog contains only display metadata. Full OCR text stays in the
    existing year files, while token-to-document postings are split by first
    character so ordinary searches download only the buckets they need.
    """
    metadata = load_json_file('data/metadata.json') or {}
    years = metadata.get('years', [])
    if not years:
        print("No metadata found. Run fetch first.")
        return

    documents = []
    postings = defaultdict(list)
    documents_with_text = 0
    seen_keys = {}
    duplicates = []

    for year in years:
        circulars = load_json_file(f'data/circulars-{year}.json') or []
        indexed_data = load_json_file(f'data/index-{year}.json') or {}

        for circular in circulars:
            dedupe_key = circular_dedupe_key(circular)
            if dedupe_key in seen_keys:
                duplicates.append({
                    'title': circular.get('title'),
                    'circular_no': circular.get('circular_no'),
                    'kept_year': seen_keys[dedupe_key],
                    'dropped_year': year,
                    'dropped_url': circular.get('english_pdf_link') or circular.get('hindi_pdf_link'),
                })
                continue
            seen_keys[dedupe_key] = year

            english_link = circular.get('english_pdf_link')
            hindi_link = circular.get('hindi_pdf_link')
            ocr_link = None
            if english_link and english_link in indexed_data:
                ocr_link = english_link
            elif hindi_link and hindi_link in indexed_data:
                ocr_link = hindi_link

            ocr_record = indexed_data.get(ocr_link, {}) if ocr_link else {}
            ocr_content = ocr_record.get('ocr_content', '') or ''
            if not ocr_content.strip() or ocr_content.startswith('OCR_ERROR:') or ocr_record.get('method') == 'failed':
                ocr_content = ''
                ocr_link = None
            # Guard the comparisons: without this, a missing OCR link and a
            # missing English link compare equal (None == None) and incorrectly
            # mark the document as having an English reproduction.
            ocr_source = 1 if ocr_link and ocr_link == english_link else (
                2 if ocr_link and ocr_link == hindi_link else 0
            )

            document_id = len(documents)
            documents.append([
                circular.get('serial_no'),
                circular.get('title'),
                circular.get('circular_no'),
                circular.get('date'),
                hindi_link,
                english_link,
                year,
                ocr_source,
                circular.get('division') or 'Head Office',
                circular.get('sub_division') or '',
                circular.get('doc_type') or 'Circular',
                circular.get('addl_link') or None,
                circular.get('addl_link_title') or None,
            ])

            searchable_parts = [
                circular.get('title'),
                circular.get('circular_no'),
                circular.get('date'),
                circular.get('division') or 'Head Office',
                circular.get('doc_type') or 'Circular',
                ocr_content,
            ]
            document_tokens = set()
            for part in searchable_parts:
                document_tokens.update(tokenize_for_search(part))

            for token in sorted(document_tokens):
                postings[token].append(document_id)

            if ocr_link:
                documents_with_text += 1

    output_directory = os.path.join('data', 'search')
    os.makedirs(output_directory, exist_ok=True)

    bucket_contents = defaultdict(dict)
    for token in sorted(postings):
        bucket_contents[posting_bucket(token)][token] = postings[token]

    buckets = sorted(bucket_contents)
    digest = hashlib.sha256(json.dumps(documents, ensure_ascii=False).encode('utf-8'))
    for token in sorted(postings):
        digest.update(json.dumps([token, postings[token]], ensure_ascii=False).encode('utf-8'))
    build_id = digest.hexdigest()
    manifest = {
        'version': SEARCH_INDEX_VERSION,
        'build_id': build_id,
        'years': years,
        'document_count': len(documents),
        'documents_with_text': documents_with_text,
        'buckets': buckets,
    }
    catalog = {
        'version': SEARCH_INDEX_VERSION,
        'build_id': build_id,
        'documents': documents,
    }

    save_compact_json_file(catalog, os.path.join(output_directory, 'catalog.json'))
    for bucket in buckets:
        save_compact_json_file(
            bucket_contents[bucket],
            os.path.join(output_directory, f'postings-{bucket}.json'),
        )

    if duplicates:
        save_compact_json_file(duplicates, os.path.join(output_directory, 'duplicates.json'))
        print(f"Removed {len(duplicates)} duplicate circular(s) also listed under another year bucket.")

    print(
        f"Built static search index for {len(documents)} documents "
        f"({documents_with_text} with reproduced text, {len(buckets)} buckets)."
    )

    from classify import run_classification
    run_classification()
    save_compact_json_file(manifest, os.path.join(output_directory, 'manifest.json'))


# --- Main Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch EPFO circular data, update PDF text, and build static search assets.")
    parser.add_argument(
        "--action",
        choices=['fetch', 'index', 'search', 'topics', 'checklinks', 'all'],
        default='all',
        help="Specify action: 'fetch' metadata, 'index' PDFs, 'search' static assets, 'topics' explorer assets, 'checklinks' PDF link health, or 'all' (default)."
    )
    parser.add_argument(
        "--max-urls",
        type=int,
        default=50,
        help="Maximum number of new PDFs to process for indexing in this run (0 for unlimited)."
    )
    parser.add_argument(
        "--max-links",
        type=int,
        default=MAX_LINKS_TO_CHECK_PER_RUN,
        help="Maximum number of PDF links to re-check for reachability in this run (0 for unlimited)."
    )
    args = parser.parse_args()

    try:
        if args.action in {'fetch', 'index', 'checklinks', 'all'}:
            if args.action in {'fetch', 'all'} and not SCRAPE_DEPENDENCIES_AVAILABLE:
                raise RuntimeError('Install beautifulsoup4 before fetching metadata.')
            if args.action in {'index', 'all'} and not OCR_DEPENDENCIES_AVAILABLE:
                raise RuntimeError('Install the OCR dependencies from requirements.txt before indexing.')
            source_monitor = SourceMonitor(HEADERS)
            source_monitor.prepare(YEAR_PARAMS[0])

        if args.action == 'fetch' or args.action == 'all':
            fetch_circular_metadata()

        if args.action == 'index' or args.action == 'all':
            update_pdf_index(max_urls=args.max_urls)

        if args.action == 'checklinks':
            check_dead_links(max_links=args.max_links)

        if args.action in {'fetch', 'index', 'search', 'all'}:
            build_static_search_index()

        if args.action == 'topics':
            from classify import run_classification
            run_classification()

        print("\nScript finished.")

    except SourceUnavailable as error:
        print(f"Archive refresh paused: {error}")
        raise SystemExit(75)
