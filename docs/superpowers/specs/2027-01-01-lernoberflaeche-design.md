# Lernoberfläche für statistische Methoden: Design

**Status:** freigegeben am 2027-01-01 (mit klassischer Statistik, ohne Übungsaufgaben)

## Absicht
Aus der Vorlagensammlung wird eine Lernoberfläche in JupyterLab, in der jede Methode einmal
komplett durchgespielt wird: nicht nur *wie* man sie aufruft, sondern *warum* sie funktioniert
und wann sie versagt. Annahme: vor allem zum eigenen Lernen und Nachschlagen, andere dürfen mitlesen.

## Lernpfad
0 Grundlagen → 1 Statistik & Tests → 2 Regression → 3 Klassifikation → 4 Modellauswahl
→ 5 Clustering & Dimensionsreduktion → 6 Weitere

Ein Start-Notebook zeigt den Pfad und hilft bei der Methodenwahl.

## Aufbau jedes Kapitels
1. Frage aus der Praxis
2. Idee anschaulich, dann die Formel
3. Selbst gebaut in wenigen Zeilen, wo sinnvoll
4. Dasselbe mit der fertigen Bibliothek
5. Regler zum Ausprobieren
6. Annahmen und typische Fehler

Regression und Klassifikation enden mit einem Methodenvergleich auf denselben Daten.

## Nicht-Ziele
- keine Übungsaufgaben und keine Lösungen
- keine Web-App, kein Hosting
- kein Hochladen auf GitHub ohne Freigabe

## Ansätze
- **JupyterLab mit ipywidgets (gewählt):** passt zum Bestand und zum Wunsch. Regler brauchen einen
  laufenden Kernel, deshalb steht vor jedem Regler eine statische Abbildung, die auch auf GitHub sichtbar ist.
- **Web-App (z. B. Streamlit):** schönere Oberfläche, aber Code und Erklärung wären getrennt.
- **Nur bestehende Notebooks ergänzen:** am schnellsten, behält aber den kopierten, uneinheitlichen Aufbau.

## Rahmen
- Erklärungen auf Deutsch, Code auf Englisch
- Daten offline verfügbar; zufällige Schritte mit festem Seed
- Alte Vorlagen wandern nach `archiv/`, sobald ihr Kapitel ersetzt ist
- Ein Test führt alle neuen Notebooks aus und fährt jeden Regler an seine Grenzen

## Reihenfolge
Zuerst Kapitel 2 (Regression) als Muster plus Start-Notebook. Die übrigen Kapitel folgen nach Rückmeldung zum Stil.
