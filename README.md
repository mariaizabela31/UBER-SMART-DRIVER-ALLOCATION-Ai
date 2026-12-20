# UBER-SMART-DRIVER-ALLOCATION-Ai
### Predicția cererii de curse și optimizarea distribuirii șoferilor prin algebră liniară și inteligență artificială

**Disciplina:** Matematici fundamentale pentru inteligență artificială  
**Studiu de caz:** Uber  
**Tipul datelor:** set de date sintetice, generate în scop educațional

## 1. Rezumat
Proiectul propune un prototip AI care estimează cererea de curse în șase zone ale Bucureștiului și recomandă distribuirea unui număr fix de șoferi între aceste zone. Modelul folosește regresie liniară multiplă, implementată prin metoda celor mai mici pătrate (OLS), iar etapa de alocare utilizează o funcție-obiectiv și o procedură de optimizare discretă.

## 2. Compania și problema economică
Uber este o platformă de mobilitate care intermediază solicitări de transport între pasageri și șoferi. Într-un oraș mare, cererea nu este uniformă: anumite zone pot avea simultan prea puțini șoferi, în timp ce altele pot avea disponibilitate excedentară.

Problema analizată este dezechilibrul geografic dintre cererea estimată și numărul de șoferi disponibili. Acesta poate contribui la timpi de așteptare mai mari și la curse nepreluate.

**Întrebarea de cercetare:** Cum pot fi folosite regresia liniară și optimizarea matematică pentru a estima cererea pe zone și pentru a distribui mai eficient o flotă limitată de șoferi?

## 3. Soluția propusă
Sistemul are două module:
1. **Predicția cererii:** estimează numărul de solicitări în funcție de oră, zi de weekend, precipitații, evenimente și zonă.
2. **Alocarea șoferilor:** distribuie un număr fix de șoferi între zone, urmărind reducerea diferenței dintre cerere și capacitatea disponibilă.

Flux: date istorice → matrice de caracteristici → regresie OLS → cerere estimată → optimizare → recomandare de alocare.

## 4. Fundamentare matematică

### 4.1 Reprezentarea datelor prin matrice și vectori
Fiecare observație reprezintă o zonă și un interval orar. Matricea caracteristicilor este:

\[
X = \begin{bmatrix}
1 & h_1 & h_1^2 & w_1 & r_1 & e_1 & z_{1,1} & \cdots \\
1 & h_2 & h_2^2 & w_2 & r_2 & e_2 & z_{2,1} & \cdots \\
\vdots & \vdots & \vdots & \vdots & \vdots & \vdots & \vdots & \ddots
\end{bmatrix}
\]

unde:
- \(h\) = ora zilei;
- \(w\) = indicator de weekend;
- \(r\) = indicator de precipitații;
- \(e\) = indicator de eveniment;
- \(z\) = variabile binare pentru zone.

Vectorul \(y\) conține cererea observată, iar vectorul \(\beta\) conține coeficienții modelului.

### 4.2 Regresia liniară multiplă
Modelul estimează relația:

\[
\hat{y}=X\beta
\]

Coeficienții sunt calculați prin metoda celor mai mici pătrate:

\[
\hat{\beta}=(X^T X)^{-1}X^T y
\]

Transpusa \(X^T\) schimbă liniile în coloane. Produsul \(X^T X\) formează matricea Gram. Pentru folosirea inversei, matricea trebuie să fie nesingulară, adică determinantul să fie diferit de zero:

\[
\det(X^T X)\ne 0
\]

În program, determinantul și rangul matricei sunt verificate înainte de calculul inversei. În cazul unei matrice singulare, programul oprește calculul cu un mesaj de eroare.

### 4.3 Optimizarea alocării
Notăm cu \(d_i\) cererea estimată în zona \(i\), iar cu \(x_i\) numărul de șoferi alocați. Se urmărește minimizarea funcției:

\[
J(x)=\sum_{i=1}^{n}\frac{(d_i-x_i)^2}{\max(d_i,1)}
\]

cu restricțiile:

\[
x_i\in\mathbb{Z}_{\geq 0},\qquad \sum_{i=1}^{n}x_i=N
\]

unde \(N\) este numărul total de șoferi disponibili. Algoritmul adaugă pe rând câte un șofer în zona în care această decizie reduce cel mai mult funcția-obiectiv. Astfel, flota totală este păstrată, iar alocarea este un număr întreg.

## 5. Algoritmul AI
Modelul este un exemplu de învățare supervizată: învață relația dintre caracteristicile observațiilor și cererea cunoscută din setul de antrenare. Datele sunt împărțite temporal: primele 24 de zile sunt folosite la antrenare, iar ultimele 6 zile la testare.

După evaluare, modelul estimează cererea într-un scenariu ilustrativ: ora 08:00, zi lucrătoare, precipitații ușoare și fără eveniment special.

## 6. Implementare
Structura repository-ului:

```text
UBER-SMART-DRIVER-ALLOCATION-AI/
├── data/
│   ├── demand_data.csv
│   └── current_drivers.csv
├── results/
│   ├── allocation_recommendation.csv
│   ├── forecast_evaluation.png
│   └── driver_allocation.png
├── src/
│   ├── mathematical_model.py
│   ├── optimization.py
│   └── metrics.py
├── tests/
│   └── test_project.py
├── main.py
├── requirements.txt
└── README.md
```

### Rulare locală
Este necesară instalarea Python 3.10 sau o versiune mai nouă.

```bash
pip install -r requirements.txt
python main.py
```

Programul afișează indicatorii de evaluare și recomandarea de alocare. Rezultatele și graficele sunt salvate în `results/`.

Pentru teste:

```bash
python -m pytest
```

## 7. Testarea și evaluarea
Modelul este evaluat folosind:

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

\[
R^2=1-\frac{\sum_i(y_i-\hat{y}_i)^2}{\sum_i(y_i-\bar{y})^2}
\]

MAE și RMSE măsoară eroarea de predicție, iar \(R^2\) descrie proporția variației explicate de model. Valorile efective sunt generate la rularea programului și nu sunt prestabilite în această documentație.

## 8. Impact economic estimat
O distribuire mai bună a șoferilor poate reduce diferențele dintre zonele cu cerere mare și cele cu disponibilitate excedentară. Programul calculează un indicator simplificat al cererii neacoperite, definit ca suma valorilor pozitive \(d_i-x_i\). Acesta este doar un proxy matematic, nu o măsurare directă a timpului de așteptare sau a veniturilor Uber.

## 9. Limite
- Datele sunt sintetice și nu reprezintă date operaționale Uber.
- Modelul folosește un număr limitat de variabile.
- Nu include distanța dintre zone, timpul de deplasare al șoferilor sau anulările.
- Scenariul de predicție este ilustrativ și nu reprezintă o prognoză live.
- Optimizarea presupune că șoferii pot fi redistribuiți între zone fără costuri de relocare.

O versiune viitoare ar putea folosi date reale anonimizate, modele neliniare, optimizare cu costuri de deplasare și constrângeri geografice.

## 10. Concluzii
Proiectul ilustrează modul în care algebra liniară poate fi utilizată într-o problemă economică aplicată. Matricele și vectorii permit reprezentarea datelor, metoda celor mai mici pătrate estimează coeficienții modelului, iar optimizarea matematică transformă predicția într-o recomandare operațională. Prototipul demonstrează un flux complet de la date la decizie, cu limitările specifice unui experiment bazat pe date sintetice.

## 11. Bibliografie și resurse
- NumPy documentation: https://numpy.org/doc/
- pandas documentation: https://pandas.pydata.org/docs/
- Matplotlib documentation: https://matplotlib.org/stable/
- scikit-learn – Model evaluation (pentru definițiile indicatorilor): https://scikit-learn.org/stable/modules/model_evaluation.html
- Uber – About: https://www.uber.com/about/