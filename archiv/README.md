# Archiv

Die ursprünglichen Vorlagen, unverändert aufbewahrt.

- **Datenvorbereitung** (`1_Data-Preprocessing…`): ersetzt durch [00_Grundlagen](../00_Grundlagen).
- **Regression** (`2_1` bis `2_5`): ersetzt durch [02_Regression](../02_Regression). Die Skripte erwarten eine eigene
  `Data.csv`, die nicht im Repo liegt.
- **Klassifikation** (Ordner `Classification`, `2-6_Logistic…`, `3_1_k_nearest…`): ersetzt durch
  [03_Klassifikation](../03_Klassifikation). Der zugehörige Datensatz liegt weiterhin daneben.
- **Modellauswahl und Boosting** (Ordner `Model_Selection_and_Boosting`): ersetzt durch
  [04_Modellauswahl](../04_Modellauswahl).
- **Clustering und Dimensionsreduktion** (Ordner `Clustering`, `Dimensionality_Reduction`): ersetzt durch
  [05_Clustering_Dimensionsreduktion](../05_Clustering_Dimensionsreduktion).
- **Assoziationsregeln und Reinforcement Learning** (Ordner `Associate_Rule_Learning`, `Reinforcement_Learning`):
  ersetzt durch [06_Weitere_Methoden](../06_Weitere_Methoden).

Bekannte Fehler und überholte Aussagen:

- **Datenvorbereitung:** Die Vorlage warnt vor Informationen aus den Testdaten, füllt Lücken aber selbst *vor* dem Teilen.
  Messbar war der Unterschied in unserem Versuch nicht, siehe Notebook 0.4.
- **Standardisieren bringt Merkmale „in denselben Bereich“:** Es gleicht nur Mittelwert und Streuung an, siehe Notebook 0.3.
- **Lineare Regression:** Der Kommentar, scikit-learn wähle automatisch signifikante Variablen aus, stimmt nicht.
  `LinearRegression` benutzt immer alle Spalten.
- **SVR:** `StandardScaler` erwartet 2D-Daten, `y_train` ist aber 1D. Die Vorlage bricht dort ab.
- **Lineare SVM „besser als logistische Regression“:** beruhte auf einer einzigen Aufteilung (90 statt 89 von 100
  richtig). Über viele Aufteilungen bestätigt sich das nicht, siehe Notebook 3.7.
- **Entscheidungsbaum „fängt Ausreißer ein“:** Das ist Overfitting, siehe Notebook 3.6.
- **XGBoost und CatBoost:** Die Patientennummer (`Sample code number`) geht als Merkmal ein. Am Ergebnis änderte das
  hier kaum etwas, richtig ist es trotzdem nicht, siehe Notebook 4.3.
- **CatBoost „stellt sich selbst ein“:** gilt nur für die Lernrate, nicht für Baumzahl und Tiefe, siehe Notebook 4.4.
- **Kreuzvalidierung und Gittersuche:** Skaliert wird vor der Kreuzvalidierung statt in einer Pipeline. Der Gewinn der
  Gittersuche (90,33 auf 90,67 %) entspricht einer einzigen Person, siehe Notebook 4.2.
- **Hierarchisches Clustering:** bricht mit aktuellem scikit-learn ab, weil der Parameter `affinity` heute `metric` heißt.
- **PCA, LDA, Kernel-PCA:** 97 und 100 % wurden an nur 36 Weinen gemessen. Über viele Aufteilungen sind es 96 bis 99 %,
  siehe Notebooks 5.3 bis 5.5.
- **Eclat:** Die Vorlage ruft Apriori auf und zeigt nur den Support an. Ein echtes Eclat steht in Notebook 6.2.
- **Apriori und Eclat:** Leere Felder werden als Produkt „nan“ mitgezählt. An den neun gefundenen Regeln ändert das nichts.
- **„500 Runden reichen UCB nicht, Thompson schon“:** gilt nur für die Reihenfolge der Nutzer im Datensatz. Über viele
  Durchläufe liegen beide nach 500 Runden gleichauf, siehe Notebook 6.4.
