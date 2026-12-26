"""Vergleicht Regressionsmodelle mit einfachen Baselines.

python src/modellvergleich.py          Kreuzvalidierung auf den Trainingsdaten
python src/modellvergleich.py --test   zusätzlich die abschließende Auswertung auf dem Testset
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATEI = Path(__file__).resolve().parent.parent / "data" / "unternehmen.csv"
ZAHLEN = ["umsatz_2024", "forschung_2024", "verwaltung_vertrieb_2024", "gewinn_2024"]
MERKMALE = ZAHLEN + ["bundesstaat"]
ZIEL = "gewinn_2025"


def lade_daten():
    daten = pd.read_csv(DATEI)
    daten[ZAHLEN + [ZIEL]] /= 1e6  # Angaben in Mio. USD
    return daten


# Mutter- und Tochterfirmen melden teilweise denselben Umsatz. Der Umsatz dient deshalb
# als Gruppe, damit sie nicht gleichzeitig in Training und Test (oder Validierung) liegen.
def teile_daten(daten):
    aufteilung = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(aufteilung.split(daten, groups=daten["umsatz_2024"]))
    return daten.iloc[train], daten.iloc[test]


def erstelle_folds(train):
    folds = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    return list(folds.split(train, groups=train["umsatz_2024"]))


def mit_vorverarbeitung(modell):
    # "Nicht gemeldet" ist etwas anderes als 0. Fehlende Werte bekommen deshalb
    # den Median und zusätzlich eine Spalte, die das Fehlen markiert.
    zahlen = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    staat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
    spalten = ColumnTransformer([("zahlen", zahlen, ZAHLEN), ("staat", staat, ["bundesstaat"])])
    return make_pipeline(spalten, modell)


def waehle_modelle(train, folds):
    """Legt die Hyperparameter fest, nur mit den Folds der Trainingsdaten."""
    ridge = GridSearchCV(mit_vorverarbeitung(Ridge()), {"ridge__alpha": [10, 100, 1000, 10000]},
                         cv=folds, scoring="neg_mean_absolute_error")
    wald = GridSearchCV(mit_vorverarbeitung(RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
                        {"randomforestregressor__min_samples_leaf": [1, 5, 20]},
                        cv=folds, scoring="neg_mean_absolute_error")
    for suche in [ridge, wald]:
        suche.fit(train[MERKMALE], train[ZIEL])
        print("Gewählt:", suche.best_params_)

    return {
        "Gewinn bleibt gleich": None,
        "Mittelwert": DummyRegressor(strategy="mean"),
        "Lineare Regression": mit_vorverarbeitung(LinearRegression()),
        "Ridge Regression": ridge.best_estimator_,
        "Random Forest": wald.best_estimator_,
    }


def vorhersagen(modell, train, neu):
    if modell is None:  # Baseline: Gewinn 2025 = Gewinn 2024
        return neu["gewinn_2024"].to_numpy()
    return clone(modell).fit(train[MERKMALE], train[ZIEL]).predict(neu[MERKMALE])


def bewerte(echt, vorhersage):
    return {
        "MAE": mean_absolute_error(echt, vorhersage),
        "MedAE": median_absolute_error(echt, vorhersage),
        "R2": r2_score(echt, vorhersage),
    }


def fold_vorhersagen(modelle, train, folds):
    """Vorhersage für jedes Trainingsunternehmen aus dem Fold, in dem es nicht gelernt wurde."""
    ergebnis = pd.DataFrame(index=train.index, columns=list(modelle), dtype=float)
    for name, modell in modelle.items():
        for lernen, pruefen in folds:
            fold = train.iloc[pruefen]
            ergebnis.loc[fold.index, name] = vorhersagen(modell, train.iloc[lernen], fold)
    return ergebnis


def kreuzvalidierung(prognosen, train, folds):
    zeilen = []
    for name in prognosen:
        for _, pruefen in folds:
            zeilen.append({"Modell": name,
                           **bewerte(train[ZIEL].iloc[pruefen], prognosen[name].iloc[pruefen])})
    return pd.DataFrame(zeilen).groupby("Modell", sort=False).agg(["mean", "std"])


def fehler_nach_groesse(prognosen, train):
    """MAE je Umsatzklasse, dazu der Anteil der größten 1 % Fehler am Gesamtfehler"""
    fehler = prognosen.sub(train[ZIEL], axis=0).abs()
    klassen = pd.cut(train["umsatz_2024"], [0, 100, 1000, 10000, float("inf")],
                     labels=["bis 100 Mio.", "bis 1 Mrd.", "bis 10 Mrd.", "über 10 Mrd."])
    tabelle = fehler.groupby(klassen, observed=True).mean().T
    anzahl = len(fehler) // 100
    tabelle["Anteil Top 1 %"] = [fehler[name].nlargest(anzahl).sum() / fehler[name].sum() for name in fehler]
    return tabelle


def testauswertung(modelle, train, test):
    return pd.DataFrame({name: bewerte(test[ZIEL], vorhersagen(modell, train, test))
                         for name, modell in modelle.items()}).T


def main():
    train, test = teile_daten(lade_daten())
    print(f"Training: {len(train)} Unternehmen, Test: {len(test)} Unternehmen")
    folds = erstelle_folds(train)
    modelle = waehle_modelle(train, folds)

    print("\nKreuzvalidierung (MAE und MedAE in Mio. USD)")
    prognosen = fold_vorhersagen(modelle, train, folds)
    print(kreuzvalidierung(prognosen, train, folds).round(2).to_string())
    print("\nMAE nach Umsatz 2024 (Mio. USD)")
    print(fehler_nach_groesse(prognosen, train).round(2).to_string())
    if "--test" in sys.argv:
        print("\nTestset (MAE und MedAE in Mio. USD)")
        print(testauswertung(modelle, train, test).round(2).to_string())


if __name__ == "__main__":
    main()
