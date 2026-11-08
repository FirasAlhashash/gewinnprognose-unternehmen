# Gewinn von Unternehmen schätzen

Kleines Lernprojekt zur multiplen linearen Regression. Das Modell schätzt den Gewinn (*Profit*) eines Unternehmens aus vier Merkmalen:

- *R&D Spend*: Ausgaben für Forschung und Entwicklung
- *Administration*: Verwaltungskosten
- *Marketing Spend*: Marketingausgaben
- *State*: US-Bundesstaat (California, Florida oder New York)

Ursprünglicher Projektstand: Dezember 2024. Überarbeitet: November 2026.

## Daten

`data/1000_Companies.csv` hat 1000 Zeilen und 5 Spalten, ohne fehlende Werte. Eine Zeile kommt doppelt vor und wird im Notebook entfernt, danach bleiben 999 Zeilen.

**Die genaue Herkunft der Datei ist unklar.** Sie ist im Netz als Übungsdatensatz verbreitet. Eine eindeutige Originalquelle oder ein bestimmtes Tutorial konnte ich nicht nachweisen.

**Die Daten sind größtenteils künstlich erzeugt.** Das habe ich geprüft:

- Die ersten 50 Zeilen sind identisch mit dem bekannten Übungsdatensatz *50_Startups*. Verglichen habe ich mit [dieser öffentlichen Kopie](https://github.com/krishnaik06/Multiple-Linear-Regression/blob/master/50_Startups.csv). Ob diese 50 Zeilen selbst auf echten Unternehmen beruhen, ist unklar.
- Bei den 946 Zeilen danach liegen *Administration*, *Marketing Spend* und *Profit* exakt auf einer Geraden über *R&D Spend*. Die größte Abweichung beträgt 0,0001 $. Bei echten Firmen kommt das nicht vor.
- Die letzten 3 Zeilen sind Ausreißer mit sehr hohen Werten bei Verwaltung und Gewinn, zum Beispiel 476.485 $ Gewinn.

Diese Aufteilung (50 + 946 + 3 = 999) gilt nach dem Entfernen des Duplikats. Die doppelte Zeile gehört zum erzeugten Teil. In der Originaldatei sind es also 50 + 947 + 3 = 1000 Zeilen.

Die Ausreißer bleiben bewusst im Datensatz. Ohne sie sähen die Kennzahlen besser aus, das wäre aber geschönt.

## Vorgehen

Alles steht im Notebook `companies profits.ipynb`:

1. Daten laden und prüfen (fehlende Werte, Duplikate, Herkunft der Zeilen)
2. Aufteilen in Training und Test (80/20, `random_state=0`), **bevor** irgendetwas kodiert wird
3. *State* mit `OneHotEncoder(drop="first", handle_unknown="ignore")` kodieren, zusammen mit der Regression in einer Pipeline. So lernt der Encoder nur auf den Trainingsdaten.
4. Lineare Regression trainieren
5. MAE, RMSE und R² auf dem Testset berechnen und mit einer Baseline vergleichen, die immer den durchschnittlichen Gewinn der Trainingsdaten vorhersagt

## Ergebnisse

Testset mit 200 Zeilen:

| | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline (immer Mittelwert) | 37.834 $ | 51.218 $ | −0,01 |
| Lineare Regression | 3.044 $ | 22.665 $ | 0,80 |

R² ist hier der Anteil der Streuung im Gewinn, den das Modell erklärt. Es ist keine Genauigkeit in Prozent.

Der Fehler hängt stark davon ab, woher eine Zeile stammt:

| Testzeilen | Anzahl | mittlerer absoluter Fehler | größter Fehler |
|---|---:|---:|---:|
| künstlich erzeugt (linear) | 190 | 205 $ | 585 $ |
| aus *50_Startups* | 8 | 15.178 $ | 30.005 $ |
| Ausreißer | 2 | 224.146 $ | 226.305 $ |

![Tatsächlicher vs. vorhergesagter Gewinn](images/actual_vs_predicted.png)

Die erzeugten Zeilen sagt das Modell fast perfekt vorher, weil sie selbst aus einer linearen Formel stammen. Die beiden Ausreißer verfehlt es um jeweils über 220.000 $. Sie machen den größten Teil des RMSE aus.

Die alte Version des Notebooks kam auf R² 0,91. Seit das Duplikat entfernt ist, verschiebt sich die Aufteilung: Im alten Testset lag nur einer der drei Ausreißer, jetzt sind es zwei.

Die Koeffizienten stehen mit Spaltennamen im Notebook. Einzeln interpretieren sollte man sie nicht, weil *R&D Spend* und *Marketing Spend* fast perfekt miteinander korrelieren.

## Installation und Start

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install notebook
jupyter notebook "companies profits.ipynb"
```

Das Notebook muss aus dem Repo-Ordner gestartet werden, weil die CSV über den relativen Pfad `data/1000_Companies.csv` geladen wird. Getestet mit Python 3.11 und den Versionen aus `requirements.txt`: Kernel neu gestartet und alle Zellen der Reihe nach ausgeführt, ohne Fehler.

## Grenzen

- Das ist ein Lernprojekt. Weil die Daten größtenteils künstlich sind, ist das Modell **keine verlässliche Prognose für echte Unternehmen**.
- Echte Gewinne hängen von viel mehr ab als von drei Kostenarten und dem Bundesstaat.
- Auf den wenigen Zeilen, die nicht aus der linearen Formel stammen, liegt der Fehler bei mehreren tausend bis über 200.000 $.
