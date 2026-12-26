import numpy as np
from sklearn.linear_model import LinearRegression

from modellvergleich import (MERKMALE, ZIEL, erstelle_folds, lade_daten, mit_vorverarbeitung,
                             teile_daten, vorhersagen)


def test_keine_gemeinsamen_unternehmen():
    train, test = teile_daten(lade_daten())
    paare = [(train, test)] + [(train.iloc[a], train.iloc[b]) for a, b in erstelle_folds(train)]
    for lernen, pruefen in paare:
        assert not set(lernen["cik"]) & set(pruefen["cik"])
        assert not set(lernen["umsatz_2024"]) & set(pruefen["umsatz_2024"])


def test_baseline_nimmt_gewinn_aus_vorjahr():
    train, test = teile_daten(lade_daten())
    assert np.array_equal(vorhersagen(None, train, test), test["gewinn_2024"])


def test_zielwert_beeinflusst_vorhersage_nicht():
    assert not any("2025" in merkmal for merkmal in MERKMALE)
    train, test = teile_daten(lade_daten())
    modell = mit_vorverarbeitung(LinearRegression())
    ohne_ziel = test.drop(columns=[ZIEL])
    assert np.allclose(vorhersagen(modell, train, test), vorhersagen(modell, train, ohne_ziel))
