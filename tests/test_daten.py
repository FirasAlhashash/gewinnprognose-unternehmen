import pandas as pd

from daten_aufbereiten import DATEN, erstelle_tabelle


def beispiel():
    """Ein Unternehmen mit Bericht (a) und späterer Korrektur (b), dazu eine Bank (c)"""
    werte = []
    for adsh, gewinn_2025 in [("a", 20), ("b", 25), ("c", 99)]:
        werte += [
            (adsh, "Revenues", "2024-12-31", 100),
            (adsh, "Revenues", "2025-12-31", 999),
            (adsh, "NetIncomeLoss", "2024-12-31", -10),
            (adsh, "NetIncomeLoss", "2025-12-31", gewinn_2025),
        ]
    werte = pd.DataFrame(werte, columns=["adsh", "tag", "period_end", "value"])
    berichte = pd.DataFrame({
        "adsh": ["a", "b", "c"],
        "cik": ["1", "1", "2"],
        "company_name": ["Firma", "Firma", "Bank"],
        "sic": ["3711", "3711", "6022"],
        "business_country": "US",
        "business_state": "CA",
        "accepted_utc": pd.to_datetime(["2026-02-01", "2026-03-01", "2026-02-01"]),
    })
    return werte, berichte


def test_jahre_und_korrektur_richtig_zugeordnet():
    tabelle = erstelle_tabelle(*beispiel())
    assert tabelle["cik"].tolist() == ["1"]
    zeile = tabelle.iloc[0]
    assert (zeile["umsatz_2024"], zeile["gewinn_2024"], zeile["gewinn_2025"]) == (100, -10, 25)
    assert pd.isna(zeile["forschung_2024"])  # nicht gemeldet, also nicht 0


def test_unternehmen_sind_eindeutig():
    tabelle = pd.read_csv(DATEN / "unternehmen.csv")
    assert tabelle["cik"].is_unique
    assert tabelle[["umsatz_2024", "gewinn_2024", "gewinn_2025"]].notna().all().all()
