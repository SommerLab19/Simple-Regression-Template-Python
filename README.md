# Lernlabor: Statistik und maschinelles Lernen in Python

Jupyter-Notebooks, in denen jede Methode einmal komplett durchgespielt wird: Frage aus der Praxis, Idee,
Formel, selbst gebaut, fertige Bibliothek, Schieberegler zum Ausprobieren, Annahmen und typische Fehler.

**Einstieg:** [00_Start.ipynb](00_Start.ipynb) mit Executive Summary über alle Methoden, Lernpfad und Hilfe bei der Methodenwahl.

## Starten (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m jupyterlab 00_Start.ipynb
```

In jedem Notebook zuerst **Run → Run All Cells** wählen, dann erscheinen die Regler. Auf GitHub sind nur die
festen Abbildungen zu sehen.

## Inhalt

| Ordner | Inhalt |
|---|---|
| [00_Grundlagen](00_Grundlagen) | pandas, fehlende Werte, Kategorien, Skalierung, Pipeline |
| [01_Statistik](01_Statistik) | Verteilungen, Konfidenzintervalle, Hypothesentests, ANOVA, Testwahl |
| [02_Regression](02_Regression) | Linear, Polynom, SVR, Entscheidungsbaum, Random Forest, Vergleich |
| [03_Klassifikation](03_Klassifikation) | Logistisch, Gütemaße, KNN, Naive Bayes, SVM, Baum, Random Forest, Vergleich |
| [04_Modellauswahl](04_Modellauswahl) | Kreuzvalidierung, Gittersuche, XGBoost, CatBoost |
| [05_Clustering_Dimensionsreduktion](05_Clustering_Dimensionsreduktion) | K-Means, hierarchisch, PCA, LDA, Kernel-PCA |
| [06_Weitere_Methoden](06_Weitere_Methoden) | Apriori, Eclat, UCB, Thompson Sampling |
| [daten](daten) | gemeinsam genutzte Datensätze |
| [lernlabor](lernlabor) | gemeinsame Helfer: Daten, Diagrammstil, Gütemaße |
| [archiv](archiv) | ersetzte alte Vorlagen |

## Testen

```powershell
.\.venv\Scripts\python -m pytest
```

Führt alle Notebooks aus und stellt jeden Regler auf seine Extremwerte.

## Quellen

Die ursprünglichen Vorlagen sind vom Udemy-Kurs
[Machine Learning A-Z](https://www.udemy.com/share/101Wci3@1uljvE0mDCKsaCTUzttECQ0K7EPwXmj10UoT6qjPSU6jnyGKLVtvF71pUtgm_oI6cg==/)
inspiriert. Mit scikit-learn ausgeliefert werden der Diabetes-Datensatz (Efron et al., 2004, *Least Angle Regression*)
und der Wisconsin-Brustkrebsdatensatz.
