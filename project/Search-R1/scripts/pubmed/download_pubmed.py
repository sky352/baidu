"""
Download and process PubMed abstracts for search index construction.

Downloads PubMed baseline XML files from NCBI FTP, extracts PMID + title + abstract,
and saves to JSONL format compatible with Search-R1's index_builder.py.

Usage:
    # Download and process (recent 10 years, ~15M abstracts)
    python scripts/pubmed/download_pubmed.py \
        --output_dir /ssd1/qianxiyu/data/pubmed \
        --min_year 2015 \
        --max_workers 8

    # Or use HuggingFace dataset (faster, pre-processed)
    python scripts/pubmed/download_pubmed.py \
        --source huggingface \
        --output_dir /ssd1/qianxiyu/data/pubmed
"""

import argparse
import json
import os
import gzip
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request


PUBMED_FTP_BASE = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"


def download_file(url, dest_path):
    """Download a file from URL to dest_path."""
    if os.path.exists(dest_path):
        return dest_path
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, dest_path)
    return dest_path


def parse_pubmed_xml(xml_path, min_year=None):
    """Parse a PubMed XML file (gzipped) and yield (pmid, title, abstract) tuples."""
    open_fn = gzip.open if xml_path.endswith('.gz') else open

    try:
        with open_fn(xml_path, 'rb') as f:
            for event, elem in ET.iterparse(f, events=('end',)):
                if elem.tag == 'PubmedArticle':
                    pmid = None
                    title = None
                    abstract = None
                    year = None

                    # Extract PMID
                    pmid_elem = elem.find('.//PMID')
                    if pmid_elem is not None:
                        pmid = pmid_elem.text

                    # Extract year
                    year_elem = elem.find('.//PubDate/Year')
                    if year_elem is not None:
                        try:
                            year = int(year_elem.text)
                        except (ValueError, TypeError):
                            pass

                    # Filter by year
                    if min_year and year and year < min_year:
                        elem.clear()
                        continue

                    # Extract title
                    title_elem = elem.find('.//ArticleTitle')
                    if title_elem is not None:
                        title = ''.join(title_elem.itertext()).strip()

                    # Extract abstract
                    abstract_elem = elem.find('.//Abstract')
                    if abstract_elem is not None:
                        abstract_texts = []
                        for at in abstract_elem.findall('.//AbstractText'):
                            label = at.get('Label', '')
                            text = ''.join(at.itertext()).strip()
                            if label:
                                abstract_texts.append(f"{label}: {text}")
                            else:
                                abstract_texts.append(text)
                        abstract = ' '.join(abstract_texts)

                    if pmid and (title or abstract):
                        # Format: "\"title\"\nabstract" to match Search-R1 retrieval_server.py parsing
                        t = title or "Untitled"
                        a = abstract or ""
                        content = f'"{t}"\n{a}'
                        yield {
                            "id": f"PMID_{pmid}",
                            "contents": content,
                            "title": t,
                            "abstract": a,
                            "year": year,
                        }

                    elem.clear()
    except Exception as e:
        print(f"Error parsing {xml_path}: {e}")


def download_from_ftp(output_dir, min_year=None, max_workers=4):
    """Download PubMed baseline from NCBI FTP and convert to JSONL."""
    os.makedirs(output_dir, exist_ok=True)
    xml_dir = os.path.join(output_dir, "xml")
    os.makedirs(xml_dir, exist_ok=True)

    # PubMed baseline has files named pubmed25n0001.xml.gz through pubmed25n1274.xml.gz
    # We'll download a subset for now
    jsonl_path = os.path.join(output_dir, "pubmed.jsonl")

    print("Generating file list from PubMed FTP...")
    # In practice, you'd list the FTP directory. Here we generate the known pattern.
    file_numbers = range(1, 1275)  # pubmed25n0001 to pubmed25n1274
    urls = [
        (f"{PUBMED_FTP_BASE}pubmed25n{i:04d}.xml.gz",
         os.path.join(xml_dir, f"pubmed25n{i:04d}.xml.gz"))
        for i in file_numbers
    ]

    total_docs = 0
    with open(jsonl_path, 'w') as out_f:
        for url, local_path in urls:
            # Download
            try:
                download_file(url, local_path)
            except Exception as e:
                print(f"Failed to download {url}: {e}")
                continue

            # Parse and write
            for doc in parse_pubmed_xml(local_path, min_year=min_year):
                out_f.write(json.dumps(doc, ensure_ascii=False) + '\n')
                total_docs += 1

            if total_docs % 100000 == 0:
                print(f"  Processed {total_docs} documents...")

    print(f"Total documents: {total_docs}")
    print(f"Output: {jsonl_path}")
    return jsonl_path


def download_from_huggingface(output_dir):
    """Download PubMed abstracts from HuggingFace datasets."""
    os.makedirs(output_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "pubmed.jsonl")

    print("Loading PubMed from HuggingFace...")
    try:
        import datasets
        # Try several known PubMed datasets on HuggingFace
        ds = datasets.load_dataset("ccdv/pubmed-summarization", "document", split="train")
    except Exception:
        print("Trying alternative dataset...")
        try:
            import datasets
            ds = datasets.load_dataset("scientific_papers", "pubmed", split="train")
        except Exception as e:
            print(f"Failed to load HuggingFace dataset: {e}")
            print("Falling back to FTP download.")
            return None

    total = 0
    with open(jsonl_path, 'w') as f:
        for item in ds:
            # Adapt field names based on dataset
            title = item.get("title", item.get("article", ""))[:200]
            abstract = item.get("abstract", item.get("summary", ""))
            if not abstract:
                continue

            t = title or "Untitled"
            content = f'"{t}"\n{abstract}'
            doc = {
                "id": f"PMID_{total}",
                "contents": content,
                "title": t,
                "abstract": abstract,
            }
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
            total += 1

            if total % 100000 == 0:
                print(f"  Processed {total} documents...")

    print(f"Total documents: {total}")
    print(f"Output: {jsonl_path}")
    return jsonl_path


def main():
    parser = argparse.ArgumentParser(description="Download PubMed abstracts")
    parser.add_argument("--output_dir", type=str, default="/ssd1/qianxiyu/data/pubmed")
    parser.add_argument("--source", type=str, choices=["ftp", "huggingface"], default="huggingface",
                        help="Download source")
    parser.add_argument("--min_year", type=int, default=None, help="Only include papers from this year onward")
    parser.add_argument("--max_workers", type=int, default=4)
    args = parser.parse_args()

    if args.source == "huggingface":
        result = download_from_huggingface(args.output_dir)
        if result is None:
            print("HuggingFace download failed, trying FTP...")
            download_from_ftp(args.output_dir, min_year=args.min_year, max_workers=args.max_workers)
    else:
        download_from_ftp(args.output_dir, min_year=args.min_year, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
