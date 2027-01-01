# Kapitel Regression: Umsetzungsplan

**Goal:** Kapitel 2 als Muster für alle weiteren Kapitel, plus Start-Notebook.

**Architecture:** Gemeinsame Helfer (Daten, Stil, Gütemaße) liegen in `lernlabor/`. Die Notebooks enthalten
Erklärung und Methodencode. Pytest prüft die Helfer und führt alle Notebooks aus.

**Tech Stack:** JupyterLab, ipywidgets, matplotlib, scikit-learn, statsmodels, pytest, nbclient

**Spec:** `docs/superpowers/specs/2027-01-01-lernoberflaeche-design.md`

## Review Focus
- Regler auf Minimum/Maximum: kein Absturz → `test_chapter_runs_and_sliders_survive_extremes`
- Notebook aus seinem Ordner gestartet: `lernlabor` wird gefunden → derselbe Test
- Erneutes Ausführen liefert dieselben Zahlen → `test_split_is_reproducible`
- Ohne Internet nutzbar: nur mit scikit-learn gelieferte oder erzeugte Daten
- Zielgröße als 1D-Array bei SVR (Fehler der alten Vorlage) → Notebook 2_3

## Aufgaben
- [x] **1 Helfer:** `lernlabor/__init__.py` mit `set_style()`, `load_diabetes_data() -> DataFrame`,
  `split(df, features=None)`, `true_curve(x)`, `make_curve(n, noise, seed) -> (X, y)`, `scores(y, y_hat) -> dict`;
  Test `tests/test_lernlabor.py`
- [x] **2 Notebooks** in `02_Regression/`: linear, Polynom, SVR, Baum, Random Forest, Vergleich
- [x] **3 Start:** `00_Start.ipynb`, README, `requirements.txt`
- [x] **4 Archiv:** Skripte `2_1` bis `2_5` nach `archiv/`, bekannte Fehler dort dokumentiert
- [x] **5 Prüfung:** `tests/test_notebooks.py`, Abbildungen einzeln ansehen
