"""Erstellt aus den Rohdaten eine Tabelle mit einer Zeile pro Unternehmen."""
from pathlib import Path

import pandas as pd

DATEN = Path(__file__).resolve().parent.parent / "data"
JAHR_1 = "2024-12-31"
JAHR_2 = "2025-12-31"

# "Revenues" ist der Gesamtumsatz, die anderen beiden enthalten nur Umsätze aus Kundenverträgen.
UMSATZ_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
TAGS = UMSATZ_TAGS + [
    "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense",
    "GeneralAndAdministrativeExpense",
    "SellingAndMarketingExpense",
    "NetIncomeLoss",
]


def lade_rohdaten():
    werte = pd.read_parquet(
        DATEN / "roh" / "facts.parquet",
        filters=[
            ("form", "in", ["10-K", "10-K/A"]),
            ("tag", "in", TAGS),
            ("period_end", "in", [JAHR_1, JAHR_2]),
            ("duration_quarters", "==", 4),  # nur volle Geschäftsjahre
            ("uom", "==", "USD"),
        ],
    )
    berichte = pd.read_parquet(DATEN / "roh" / "filings.parquet")
    return werte, berichte[berichte["period_end"] == JAHR_2]


def erstelle_tabelle(werte, berichte):
    breit = werte.pivot(index="adsh", columns=["tag", "period_end"], values="value")

    def spalte(tag, jahr):
        if (tag, jahr) in breit:
            return breit[(tag, jahr)]
        return pd.Series(float("nan"), index=breit.index)

    umsatz = spalte(UMSATZ_TAGS[0], JAHR_1)
    for tag in UMSATZ_TAGS[1:]:
        umsatz = umsatz.fillna(spalte(tag, JAHR_1))

    # Manche Unternehmen melden Verwaltung und Vertrieb getrennt.
    getrennt = spalte("GeneralAndAdministrativeExpense", JAHR_1) + spalte("SellingAndMarketingExpense", JAHR_1)

    tabelle = pd.DataFrame({
        "umsatz_2024": umsatz,
        "forschung_2024": spalte("ResearchAndDevelopmentExpense", JAHR_1),
        "verwaltung_vertrieb_2024": spalte("SellingGeneralAndAdministrativeExpense", JAHR_1).fillna(getrennt),
        "gewinn_2024": spalte("NetIncomeLoss", JAHR_1),
        "gewinn_2025": spalte("NetIncomeLoss", JAHR_2),
    })
    tabelle = berichte.set_index("adsh").join(tabelle, how="inner")
    tabelle["bundesstaat"] = tabelle["business_state"].where(tabelle["business_country"] == "US", "Ausland")
    tabelle["bundesstaat"] = tabelle["bundesstaat"].replace("", pd.NA)

    tabelle = tabelle.dropna(subset=["umsatz_2024", "gewinn_2024", "gewinn_2025"])
    tabelle = tabelle[tabelle["umsatz_2024"] > 0]
    # Finanz- und Immobiliensektor (Branchencode 6000 bis 6999): Bei Banken steckt im Umsatz-Tag
    # oft nur ein kleiner Teil der Einnahmen, die Werte sind nicht vergleichbar.
    tabelle = tabelle[~tabelle["sic"].str.startswith("6")]
    # Bei Korrekturen (10-K/A) zählt der zuletzt eingereichte Bericht.
    tabelle = tabelle.sort_values("accepted_utc").drop_duplicates("cik", keep="last")

    spalten = ["cik", "company_name", "bundesstaat", "umsatz_2024", "forschung_2024",
               "verwaltung_vertrieb_2024", "gewinn_2024", "gewinn_2025"]
    return tabelle[spalten].rename(columns={"company_name": "name"}).sort_values("cik")


def main():
    werte, berichte = lade_rohdaten()
    tabelle = erstelle_tabelle(werte, berichte)
    tabelle.to_csv(DATEN / "unternehmen.csv", index=False)

    print("Unternehmen mit Wert je Kennzahl (2024 / 2025):")
    print(werte.groupby(["tag", "period_end"])["cik"].nunique().unstack().to_string())
    print(f"\nVerwendbare Unternehmen: {len(tabelle)}, doppelte CIK: {tabelle['cik'].duplicated().sum()}")
    print("\nFehlende Werte:")
    print(tabelle.isna().sum().to_string())
    print(f"\nVerlust 2024: {(tabelle['gewinn_2024'] < 0).sum()}, Verlust 2025: {(tabelle['gewinn_2025'] < 0).sum()}")
    print("\nVerteilung in Mio. USD:")
    print((tabelle.select_dtypes("number") / 1e6).describe(percentiles=[0.1, 0.5, 0.9]).round(1).to_string())


if __name__ == "__main__":
    main()
