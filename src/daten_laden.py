"""Lädt die SEC-Jahresabschlüsse (Datensatz auf Hugging Face, CC0) nach data/roh."""
from pathlib import Path

import requests

ROHDATEN = Path(__file__).resolve().parent.parent / "data" / "roh"
# fester Stand des Datensatzes, damit jeder Download dieselben Werte liefert
STAND = "1c86cdf0a31277986441d068dc4abdb9a001244e"
URL = ("https://huggingface.co/datasets/CyberMax-tools/figurewell-sec-xbrl-financials"
       f"/resolve/{STAND}/data/")


def main():
    ROHDATEN.mkdir(parents=True, exist_ok=True)
    for datei in ["filings.parquet", "facts.parquet"]:
        antwort = requests.get(URL + datei, timeout=120)
        antwort.raise_for_status()
        (ROHDATEN / datei).write_bytes(antwort.content)
        print(f"{datei}: {len(antwort.content) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
