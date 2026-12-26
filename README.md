# Gewinnprognose für Unternehmen

Wie gut lässt sich der Gewinn eines Unternehmens im nächsten Geschäftsjahr aus seinen bisherigen Finanzkennzahlen vorhersagen? Mich hat vor allem interessiert, ob ein Machine-Learning-Modell besser abschneidet, als einfach den Gewinn aus dem Vorjahr zu übernehmen.

## Warum ich den ursprünglichen Datensatz gewechselt habe

Angefangen habe ich mit dem Übungsdatensatz `1000_Companies.csv` und kam dort auf ein R² von 0,80. Beim genaueren Blick ist mir aufgefallen, dass viele Werte ungewöhnlich stark zusammenhängen. Ohne ein Duplikat bleiben 999 Zeilen. Bei 946 davon lassen sich Verwaltung, Marketing und Gewinn exakt aus den Forschungsausgaben berechnen. Vermutlich wurden sie künstlich erzeugt. Ein gutes R² sagt dann wenig über echte Unternehmen aus. Die Rechnung dazu steht im [Notebook](notebooks/analyse.ipynb).

## Daten

Die neuen Daten sind Jahresabschlüsse von Unternehmen, die an die US-Börsenaufsicht SEC berichten. Ich habe sie über einen [frei verfügbaren Datensatz auf Hugging Face](https://huggingface.co/datasets/CyberMax-tools/figurewell-sec-xbrl-financials) (CC0) geladen. Untersucht habe ich 2.293 Unternehmen mit den Geschäftsjahren 2024 und 2025, jeweils bis zum 31. Dezember. Der Finanz- und Immobiliensektor (Branchencodes 6000 bis 6999) fehlt, weil besonders bei Banken der gemeldete Umsatz nicht vergleichbar ist.

Eingaben sind Umsatz, Forschungsausgaben, Verwaltungs- und Vertriebskosten, Gewinn und Bundesstaat aus 2024. Vorhergesagt wird der Gewinn 2025. Fehlende Werte werden nicht als 0 gezählt, sondern mit dem Median gefüllt und markiert.

## Vorgehen

80 % der Unternehmen sind Trainingsdaten, 20 % Testdaten. Die Modelle habe ich nur mit fünffacher Kreuzvalidierung auf den Trainingsdaten ausgewählt. Das Testset kam erst ganz am Ende dran. Mutter- und Tochterfirmen mit gleichem Umsatz bleiben immer zusammen auf einer Seite.

## Ergebnisse

MAE und Median Absolute Error (MedAE) in Mio. USD:

| Modell | MAE (Kreuzvalidierung) | MAE (Test) | MedAE (Test) | R² (Test) |
|---|---:|---:|---:|---:|
| **Gewinn bleibt gleich** | **285 ± 91** | **198** | **28** | **0,63** |
| Random Forest | 363 ± 159 | 224 | 45 | 0,62 |
| Ridge Regression | 400 ± 131 | 271 | 120 | 0,56 |
| Lineare Regression | 418 ± 85 | 282 | 141 | 0,59 |
| Mittelwert | 940 ± 216 | 643 | 500 | −0,11 |

![Vorhergesagter und tatsächlicher Gewinn im Testset](images/test_vorhersage.png)

## Was mir aufgefallen ist

- Kein Modell war besser als die einfache Annahme, dass der Gewinn gleich bleibt.
- Wenige große Unternehmen bestimmen den MAE. In der Kreuzvalidierung machen die größten 1 % der Fehler rund 40 % des Gesamtfehlers aus. Deshalb habe ich auch den Median betrachtet.
- Bei 85 % der Trainingsunternehmen bleibt es in beiden Jahren bei Gewinn oder bei Verlust. Die Wechsel dazwischen sagen die Modelle schlecht vorher.

## Grenzen

- Es gibt nur zwei Geschäftsjahre. Das Ergebnis gilt für andere Unternehmen im selben Zeitraum, nicht für spätere Jahre.
- Forschungsausgaben fehlen bei 55 % und Verwaltungs- und Vertriebskosten bei 32 % der Unternehmen.
- Die Werte für 2024 stammen aus den Berichten für 2025. Manche wurden nachträglich korrigiert.
- Unternehmen, die 2025 keinen Bericht mehr abgegeben haben, fehlen. Branchen werden nicht unterschieden.

## Ausführen

Getestet mit Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python src/modellvergleich.py --test   # Ergebnisse berechnen
pytest
```

Die aufbereiteten Daten liegen in `data/unternehmen.csv`. Neu erstellen lassen sie sich mit `python src/daten_laden.py` und `python src/daten_aufbereiten.py`.
