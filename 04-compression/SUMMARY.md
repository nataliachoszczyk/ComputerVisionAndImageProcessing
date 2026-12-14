# Projekt 4: Kompresja siatek 3D (SIGK)

Celem jest zmniejszenie siatek 3D z ModelNet10_small do ok. 10% ścian przy jak najmniejszej utracie kształtu. Punktem odniesienia jest `decimate_mesh` z polecenia (QEM z biblioteki trimesh). Porównujemy dwa rozwiązania z siecią neuronową:

1. **MeshLab + sieć (`orig-v1a`).** Sieć analizuje oryginalną siatkę i przypisuje wagę każdemu wierzchołkowi. QEM z biblioteki MeshLab upraszcza siatkę do 10% ścian i dłużej zachowuje wierzchołki z dużą wagą. Zapisany plik to sama uproszczona siatka.
2. **Poprawa wyniku `decimate_mesh` (tryb A+, `enc-v4b`).** Każdy trójkąt siatki po `decimate_mesh` dzielimy na 4. Koder zapisuje dla każdego wierzchołka kod z oryginału (8 bajtów), a dekoder przesuwa wierzchołki bliżej oryginału. Pomysł pochodzi z metody Neural Progressive Meshes (wykład W08, slajdy 34–41).

Metryki: stopień kompresji, odległość Chamfera (główna postać: na wszystkich wierzchołkach obu siatek) i kątowe RMSE normalnych z polecenia.

## Wynik

10 siatek testowych, średnia / mediana. Obie postacie odległości Chamfera opisuje sekcja 2.

| | Chamfer (wierzchołki) ↓ | Chamfer (powierzchnia) ↓ | Kątowe RMSE ↓ | Stopień kompresji ↑ (plik zapisany) |
|---|---:|---:|---:|---:|
| `decimate_mesh` (QEM 10%, baseline) | 27.85 / 10.12 | 292.6 / 31.8 | 57.2° / 52.2° | 5.48 / 6.09 |
| MeshLab QEM 10% bez sieci | 11.87 / 10.37 | 55.9 / 13.6 | 53.1° / 43.2° | 9.22 / 9.30 |
| **Rozwiązanie 1: MeshLab + sieć (`orig-v1a`)** | **11.03 / 8.10** | **31.7 / 13.6** | **52.1° / 42.6°** | **9.21 / 9.41** |
| Rozwiązanie 2: sieć, tryb A+ (`enc-v4b`) | 28.25 / 9.05 | 278.5 / 31.9 | 55.3° / 51.6° | 5.26 / 5.78 |

- **Rozwiązanie 1** jest w średniej lepsze od `decimate_mesh` w każdej metryce, a plik jest średnio o 40% mniejszy. Większość tej przewagi daje jednak sam MeshLab (wiersz 2). Wkład sieci to różnica między wierszami 2 i 3.
- **Rozwiązanie 2** poprawia Chamfer z powierzchni i kąt, ale plik jest większy o ok. 4%. Średni Chamfer z wierzchołków jest minimalnie gorszy (28.25 przy 27.85), bo podział trójkątów dodaje wierzchołki, których nie ma w oryginale (sekcja 4.4).
- Oba rozwiązania mają strażnika: przy kompresji koder porównuje wynik sieci z wynikiem bez sieci i zapisuje lepszy. Dzięki temu żadna siatka nie jest gorsza od wyniku bez sieci w Chamferze z powierzchni ani w kącie.

![Jakość względem stopnia kompresji](results/summary/rate-distortion.png)

*Średnie na 10 siatkach testowych. Szara linia: `decimate_mesh` przy 2.5%, 5%, 10%, 20%, 30% i 50% ścian. Gwiazdki: oba rozwiązania, MeshLab bez sieci i tryb B rozwiązania 2. Stopień kompresji dotyczy pliku zapisanego, z kodami i bajtem strażnika.*

## 1. Dane i QEM z polecenia

ModelNet10_small: 10 klas po 5 siatek w plikach OFF. W każdej klasie 4 pierwsze modele (według numeru) to trening, ostatni to test. Z 40 siatek treningowych czwarty model każdej klasy (10 siatek) służy do wyboru punktu kontrolnego i ustawień (zbiór *tune*). Siatki testowe nie biorą udziału w żadnej decyzji.

Każdą siatkę czyści i normalizuje do sześcianu [−1, 1]³ ten sam kod co w `decimate_mesh`. Oryginał przechodzi to samo czyszczenie i normalizację, bez QEM (uwaga z polecenia). Wszystkie siatki zapisujemy jako binarny PLY z samymi wierzchołkami i ścianami. Wtedy rozmiar pliku to 12 B na wierzchołek, 13 B na ścianę i nagłówek, więc stopień kompresji zależy tylko od liczby wierzchołków i ścian.

**QEM z polecenia często nie osiąga 10% ścian.** Siatki CAD z ModelNet mają wiele osobnych brył, otwarte brzegi i części, których QEM z trimesh nie upraszcza (prostopadłościan to 12 trójkątów). Większa wartość `aggression` prawie nic nie zmienia. QEM z MeshLab dochodzi do celu na prawie wszystkich siatkach (kolumna ostatnia).

| Siatka testowa | Ściany przed | Cel 10% | Po QEM 10% | Po QEM 2.5% | Po MeshLab QEM 10% |
|---|---:|---:|---:|---:|---:|
| bathtub_0154 | 865 | 86 | 625 | 625 | 85 |
| bed_0610 | 6697 | 669 | 1202 | 1202 | 669 |
| chair_0984 | 488 | 48 | 387 | 387 | 45 |
| desk_0255 | 267 | 26 | 164 | 164 | 26 |
| dresser_0278 | 34052 | 3405 | 5260 | 5260 | 3405 |
| monitor_0557 | 1150 | 115 | 122 | 122 | 115 |
| night_stand_0276 | 8399 | 839 | 838 | 623 | 839 |
| sofa_0778 | 7839 | 783 | 783 | 685 | 781 |
| table_0490 | 983 | 98 | 557 | 557 | 98 |
| toilet_0393 | 536 | 53 | 53 | 43 | 53 |

QEM z polecenia potrafi też zniszczyć kształt: stół `table_0490` traci nogi (Chamfer z powierzchni 2293), a w `desk_0255` 31% próbek ma normalną odwróconą o ponad 90°.

## 2. Metryki

- **Stopień kompresji:** rozmiar `original.ply` / rozmiar pliku po kompresji. Podajemy dwie wartości: dla pliku wynikowego (siatka po dekompresji) i dla pliku zapisanego. W rozwiązaniu 1 oba pliki są takie same. W rozwiązaniu 2 plik zapisany to siatka bazowa z kodami, a plik wynikowy powstaje dopiero przy odczycie.
- **Chamfer:** wzór z wykładu W07 (slajd 26), suma kwadratów odległości do najbliższego punktu w obie strony. Wzór jest dla zbiorów punktów, więc podajemy dwie postacie:
  - **wierzchołki (metryka główna):** wszystkie wierzchołki obu siatek, bez losowania. Wynik jest deterministyczny, a oryginał porównany z samym sobą daje 0.
  - **powierzchnia:** 10 000 punktów losowanych z powierzchni każdej siatki ze stałym ziarnem, jak w `compute_normal_error`. Na tej postaci opierają się wybór modeli i strażnik. Suma rośnie mniej więcej proporcjonalnie do liczby punktów, a oryginał porównany z samym sobą daje ok. 10 (szum losowania).
  - Postać z wierzchołków nie widzi ścian: duża płaska ściana ma tylko wierzchołki w rogach. Faworyzuje też siatki, które zachowują wierzchołki oryginału (np. QEM, który nie osiąga 10% ścian: `bathtub_0154` ma 0.01).
- **Kątowe RMSE:** `compute_normal_error` z polecenia bez zmian. Kod losuje punkty wspólnym generatorem trimesh, więc przed wywołaniem ustawiamy jego ziarno. Dwa uruchomienia dają identyczne liczby.

**Kątowe RMSE jest bardzo czułe na cienkie elementy.** Na siatkach tune 10–26% próbek ma błąd ponad 150° i one dają większość RMSE (np. `night_stand_0258`: 89.7°, bez nich 39.1°). Te próbki leżą blisko siatki: oryginał ma tam dwie ściany blisko siebie (cienka płyta), a po QEM najbliższa jest ściana z drugiej strony. Odwrócenie orientacji ścian zmniejsza RMSE tylko o 3–4°, więc większości tego błędu nie da się usunąć.

## 3. Rozwiązanie 1: MeshLab + sieć na oryginale

Kod: `simplify.py`.

### 3.1 Metoda

**Kompresja (koder ma oryginał):**

1. Czyszczenie i cel 10% ścian: kroki 1 i 2 `decimate_mesh` bez zmian.
2. **Sieć** (`WeightNet`) dostaje **oryginalną** siatkę i daje wartość z [−log 100, log 100] dla każdego wierzchołka. Cechy wierzchołka: normalna, wektor do średniej sąsiadów, średnia długość krawędzi, rozrzut normalnych ścian, stopień, flaga brzegu, pole wokół wierzchołka i pole jego spójnej części. Sieć ma 2 warstwy przekazywania wiadomości po krawędziach i ok. 2 tys. parametrów. Na starcie daje 0 dla wszystkich wierzchołków (równe wagi).
3. **QEM z MeshLab z wagami** (`pymeshlab`, `qualityweight`): wierzchołek z dużą wagą jest droższy do usunięcia, więc sieć decyduje, które części zostają. Uczenie priorytetu zapadania krawędzi omawia wykład W08. QEM z trimesh nie przyjmuje wag.
4. Normalizacja do [−1, 1]³: krok 4 `decimate_mesh` bez zmian.
5. **Strażnik:** koder liczy na oryginale wynik z wagami i bez wag. Wynik sieci zostaje tylko wtedy, gdy ani Chamfer z powierzchni, ani kątowe RMSE nie jest gorsze niż bez sieci.
6. Zapis: binarny PLY uproszczonej siatki.

**Dekompresja:** odczyt pliku PLY. Wagi i decyzja strażnika nie są potrzebne do odczytu, więc nic nie kosztują.

MeshLab przelicza wartości wierzchołków na wagi liniowo, od ich minimum do maksimum. Przy równych wartościach dzieli przez 0 i wynik jest losowy. Dlatego dodajemy dwa nieużywane wierzchołki z wartościami −log 100 i log 100. Wtedy równe wartości dają dokładnie wynik bez wag.

**Trening:** kolejność zapadania krawędzi nie jest różniczkowalna, więc sieć uczy się strategią ewolucyjną (OpenAI-ES: pary symetrycznych zaburzeń, ranking wyników, Adam). Populacja 32, σ = 0.05, lr 0.02, 8 losowych siatek treningowych na generację, 500 generacji. Funkcja celu to szybka postać Chamfera i kąta (5000 punktów), jako iloraz do MeshLab bez wag. Parametry wybiera najlepszy wynik na siatkach tune. CPU Kaggle, 4 rdzenie.

### 3.2 Eksperymenty

Wynik tune: szybka postać metryk jako iloraz do MeshLab bez wag (mniej niż 1 = lepiej). Średnie metryk z polecenia na 10 siatkach tune podajemy ze strażnikiem.

| Model | Zmiana | Wynik tune (generacja) | Chamfer (wierzchołki) | Chamfer (powierzchnia) | Kątowe RMSE |
|---|---|---:|---:|---:|---:|
| MeshLab bez sieci | – | 1.000 | 20.34 | 384.8 | 55.6° |
| **`orig-v1a`** | baza: wszystkie cechy | 0.878 (100) | **14.55** | **132.2** | **44.9°** |
| `orig-v1b` | cechy niezależne od obrotu | 0.906 (120) | – | – | – |
| `orig-v2a` | 30 siatek na generację, lr 0.01, 300 generacji | 0.877 (40) | 14.78 | 141.7 | 46.7° |
| `orig-v2b` | `orig-v2a` + Chamfer z wierzchołków w funkcji celu | 0.837 (130) | 16.76 | 141.7 | 46.7° |

- Trening ES z 8 siatkami na generację jest niestabilny: wynik tune zmienia się między 0.88 a 1.35. Ze wszystkimi 30 siatkami (`orig-v2`) wynik na treningu spada równomiernie, ale wynik tune nadal się waha.
- Wynik `orig-v2b` ma inną skalę (trzy ilorazy zamiast dwóch), więc warianty porównujemy metrykami z polecenia. `orig-v1a` jest najlepszy na tune we wszystkich trzech, dlatego jest modelem końcowym. `orig-v1b` odpadł już po wyniku tune, więc nie ma pełnej ewaluacji (–).

### 3.3 Wyniki na zbiorze testowym

Wiersz `_qem10` to `decimate_mesh`, `_meshlab` to QEM z MeshLab bez sieci, `_net` to QEM z MeshLab z wagami sieci i strażnikiem. Wyniki pochodzą z uruchomienia lokalnego (patrz „Wrażliwość na platformę” poniżej).

| Siatka | Ściany | St. kompresji (plik wynikowy) | St. kompresji (plik zapisany) | Chamfer (wierzchołki) | Chamfer (powierzchnia) | Kątowe RMSE (°) |
|---|---:|---:|---:|---:|---:|---:|
| bathtub_0154_qem10 | 625 | 1.35 | 1.35 | 0.01 | 3.05 | 4.75 |
| bathtub_0154_meshlab | 85 | 9.10 | 9.10 | 3.51 | 7.58 | 32.12 |
| bathtub_0154_net | 85 | 9.10 | 9.10 | 3.51 | 7.58 | 32.12 |
| bed_0610_qem10 | 1202 | 5.59 | 5.59 | 53.66 | 13.44 | 47.79 |
| bed_0610_meshlab | 669 | 9.64 | 9.64 | 11.57 | 10.01 | 46.46 |
| bed_0610_net | 667 | 9.77 | 9.77 | 11.25 | 9.80 | 45.29 |
| chair_0984_qem10 | 387 | 1.25 | 1.25 | 0.19 | 6.06 | 27.89 |
| chair_0984_meshlab | 45 | 8.91 | 8.91 | 11.31 | 332.90 | 101.07 |
| chair_0984_net | 47 | 8.41 | 8.41 | 4.07 | 92.04 | 93.81 |
| desk_0255_qem10 | 164 | 1.61 | 1.61 | 0.95 | 243.38 | 102.80 |
| desk_0255_meshlab | 26 | 7.25 | 7.25 | 6.54 | 89.60 | 86.87 |
| desk_0255_net | 26 | 7.25 | 7.25 | 6.54 | 89.60 | 86.87 |
| dresser_0278_qem10 | 5260 | 6.59 | 6.59 | 7.15 | 26.91 | 52.60 |
| dresser_0278_meshlab | 3405 | 10.20 | 10.20 | 0.99 | 26.85 | 39.85 |
| dresser_0278_net | 3405 | 10.20 | 10.20 | 0.99 | 26.85 | 39.85 |
| monitor_0557_qem10 | 122 | 9.16 | 9.16 | 6.75 | 36.75 | 51.76 |
| monitor_0557_meshlab | 115 | 10.13 | 10.13 | 30.48 | 13.85 | 36.43 |
| monitor_0557_net | 115 | 10.13 | 10.13 | 30.48 | 13.85 | 36.43 |
| night_stand_0276_qem10 | 838 | 9.81 | 9.81 | 18.91 | 12.17 | 22.17 |
| night_stand_0276_meshlab | 839 | 9.50 | 9.50 | 9.44 | 11.40 | 21.38 |
| night_stand_0276_net | 838 | 9.71 | 9.71 | 8.65 | 11.13 | 19.46 |
| sofa_0778_qem10 | 783 | 9.78 | 9.78 | 97.73 | 76.67 | 89.15 |
| sofa_0778_meshlab | 781 | 10.35 | 10.35 | 24.35 | 11.84 | 73.91 |
| sofa_0778_net | 781 | 10.35 | 10.35 | 24.35 | 11.84 | 73.91 |
| table_0490_qem10 | 557 | 1.78 | 1.78 | 80.02 | 2292.81 | 110.40 |
| table_0490_meshlab | 98 | 8.55 | 8.55 | 7.54 | 13.44 | 54.56 |
| table_0490_net | 98 | 8.55 | 8.55 | 7.54 | 13.44 | 54.56 |
| toilet_0393_qem10 | 53 | 7.88 | 7.88 | 13.10 | 215.19 | 62.57 |
| toilet_0393_meshlab | 53 | 8.59 | 8.59 | 12.93 | 41.20 | 38.16 |
| toilet_0393_net | 53 | 8.59 | 8.59 | 12.93 | 41.20 | 38.16 |
| **średnia `decimate_mesh`** | 999 | 5.48 | 5.48 | 27.85 | 292.64 | 57.19 |
| **średnia MeshLab bez sieci** | 612 | 9.22 | 9.22 | 11.87 | 55.87 | 53.08 |
| **średnia MeshLab + sieć** | 612 | 9.21 | 9.21 | 11.03 | 31.73 | 52.05 |
| **mediana `decimate_mesh`** | 591 | 6.09 | 6.09 | 10.12 | 31.83 | 52.18 |
| **mediana MeshLab bez sieci** | 106 | 9.30 | 9.30 | 10.37 | 13.64 | 43.16 |
| **mediana MeshLab + sieć** | 106 | 9.41 | 9.41 | 8.10 | 13.64 | 42.57 |

- Większość przewagi nad `decimate_mesh` daje **sam MeshLab**: dochodzi do celu 10% ścian, a QEM z trimesh na wielu siatkach zatrzymuje się wcześniej. Na 4 siatkach (`bathtub_0154`, `chair_0984`, `desk_0255`, `table_0490`) `decimate_mesh` zostawia 6–9 razy więcej ścian. Tam ma mniejszy Chamfer z wierzchołków, ale też dużo mniejszy stopień kompresji.
- Ze strażnikiem sieć działa na 3 z 10 siatek (`bed_0610`, `chair_0984`, `night_stand_0276`). Na wszystkich trzech poprawia też Chamfer z wierzchołków, choć strażnik go nie sprawdza.
- Średni Chamfer z powierzchni spada z 55.9 do 31.7, głównie dzięki `chair_0984` (332.9 → 92.0). Chamfer z wierzchołków spada z 11.87 do 11.03 (mediana 10.37 → 8.10).
- Bez strażnika sieć pogarsza część siatek (`table_0490`: Chamfer z powierzchni 13.4 → 114.5). Wkład sieci jest więc mały, a jego stabilność ogranicza trening ES.

**Wrażliwość na platformę.** Kolejność zapadania krawędzi w QEM bardzo mocno zależy od małych różnic liczbowych. Ta sama sieć daje lokalnie (Windows) inne wyniki niż na Kaggle (Linux) na 2 z 10 siatek testowych: `desk_0255` (Chamfer z powierzchni 25.0 na Kaggle, 210.6 lokalnie) i `table_0490` (207.0 i 114.5). Na Kaggle strażnik przepuszcza sieć także na `desk_0255`, więc tam średni Chamfer z powierzchni wynosi 25.3 (lokalnie 31.7), a RMSE 51.0° (lokalnie 52.1°). Tabela podaje wyniki lokalne, bo można je odtworzyć z repozytorium. Dekompresja tego nie dotyczy, bo zapisany plik to gotowa siatka. Wyniki lokalne: `results/orig-v1ab/orig-v1a/final-local.csv`, wyniki z Kaggle: `final.csv`.

![Siatki testowe, MeshLab z siecią (1/2)](results/summary/test-meshes-meshlab-1.png)

![Siatki testowe, MeshLab z siecią (2/2)](results/summary/test-meshes-meshlab-2.png)

*Kolumny: oryginał, QEM 10% z polecenia (`decimate_mesh`), QEM z MeshLab bez sieci, QEM z MeshLab z wagami sieci i strażnikiem (uruchomienie lokalne). MeshLab dochodzi do 10% ścian i zachowuje np. nogi stołu `table_0490`, które `decimate_mesh` traci.*

## 4. Rozwiązanie 2: sieć poprawia wynik `decimate_mesh` (tryb A+)

Kod: `model.py`, `training.py`.

### 4.1 Metoda

Siatką bazową jest wynik `decimate_mesh`. Rozważamy trzy tryby:

- **A:** baza 10% ścian, bez podziału trójkątów.
- **A+:** baza 10% ścian, z podziałem (tryb końcowy).
- **B:** baza 2.5% ścian, z podziałem (mocniejsza kompresja).

**Kompresja (koder ma oryginał):**

1. `decimate_mesh` z polecenia: 10% ścian (tryby A i A+) albo 2.5% (tryb B).
2. Orientacja każdej ściany według najbliższych ścian oryginału (0 dodatkowych bajtów).
3. Podział każdego trójkąta na 4 (nowe wierzchołki w środkach krawędzi). Tryb A pomija ten krok.
4. **Koder** (sieć) dla każdego wierzchołka czyta 16 najbliższych punktów oryginału (przesunięcia i normalne) przez MLP z max-poolingiem, potem 2 warstwy przekazywania wiadomości po krawędziach siatki. Stan każdego wierzchołka trafia (średnia ważona) do jego „rodziców” w zapisanej siatce. Wynik to 8 liczb z [−1, 1] na wierzchołek zapisanej siatki, kwantyzowanych do 8 bitów.
5. Zapis: binarny PLY siatki bazowej z kodami jako dodatkowymi polami `char` wierzchołków, plus 1 bajt decyzji strażnika (punkt 7).

**Dekompresja (bez oryginału):**

6. **Dekoder** dzieli trójkąty jak w kroku 3, liczy cechy wierzchołków z samej siatki (normalna, wektor do średniej sąsiadów, średnia długość krawędzi, rozrzut normalnych ścian, stopień, flaga nowego wierzchołka) i dokleja kod (średnia kodów rodziców). 3 warstwy przekazywania wiadomości dają przesunięcie każdego wierzchołka, ograniczone przez `tanh` do 0.1.
7. **Strażnik:** koder sprawdza na oryginale, czy wynik sieci ma Chamfer z powierzchni i kątowe RMSE nie gorsze niż sama siatka bazowa. Jeśli nie, wynikiem jest siatka bazowa bez podziału (bez kodów).

Sieć trenujemy w trybie B, bo tam jest najwięcej do poprawy. Sieć jest lokalna (widzi tylko otoczenie wierzchołka), więc bez nowego treningu działa też w trybie A+. Tryb A nie poprawia QEM: QEM ustawia swoje wierzchołki już dobrze, a każde ich przesunięcie pogarsza kąt. Podział daje sieci nowe wierzchołki i nie zmienia położenia dobrych.

Rozmiar: koder 39 tys. parametrów, dekoder 43 tys. Kodowanie i dekodowanie 10 siatek testowych (19 529 wierzchołków) trwa łącznie 0.2 s na CPU.

**Trening** (model `enc-v4b`): strata = Chamfer (średnia) + 0.05 × kąt² między normalną punktu oryginału a normalną najbliższego punktu wyniku, bez par z kątem powyżej 90° + 0.1 × kwadrat różnicy przesunięć sąsiednich wierzchołków. Losowy obrót każdej siatki w każdym kroku. 40 000 kroków (47 min). AdamW (lr 10⁻³, spadek kosinusowy), 4 siatki na krok, 4096 punktów na siatkę. Wybór punktu kontrolnego na 10 siatkach tune. Kaggle, Tesla T4.

### 4.2 Eksperymenty

Wszystkie liczby to średnie na 10 siatkach tune, jako iloraz do siatki bazowej bez sieci (mniej niż 1 = lepiej). Chamfer to postać z powierzchni. Wynik to średnia ilorazu Chamfera i ilorazu kąta. Pełny opis wszystkich uruchomień zawiera `WORKLOG.md`.

| Runda | Co sprawdzaliśmy | Najlepszy wynik | Wniosek |
|---|---|---:|---|
| 1 (`gnn-v1`, `diag-v1`) | sam dekoder, bez kodów | 1.00 (start) | Sieć uczy się 30 siatek treningowych na pamięć (Chamfer na treningu 0.81), na tune nic nie poprawia. Kąt rośnie nawet na treningu. Sama siatka po QEM nie mówi, gdzie były utracone szczegóły. |
| 2 (`enc-v2`) | koder z kodami, strata kąta² | 1.00 (start) | Kody nic nie zmieniają: dekoder nadal uczy się na pamięć (z kodami i bez Chamfer na treningu 0.55). |
| 3 (`enc-v3`) | obroty, strata kąta bez par > 90°, rozmiar kodu | **0.857** (8 kodów) | Obroty i pominięcie par z kątem > 90° są konieczne. Kody pomagają: 0 kodów 0.987, 2 kody 0.950, 8 kodów 0.857. Tryb A nie poprawia QEM. |
| 4 (`enc-v4`) | 40 000 kroków, 16 kodów, większa sieć, 32 punkty, ziarno, tryb A | **0.834** (8 kodów, 16 punktów, 40 000 kroków) | 8 kodów to najlepszy kompromis. 32 punkty: 0.849. To samo z ziarnem 1: 0.859, więc różnica między ziarnami sięga 0.025. Tryb A z kodami nadal nie poprawia QEM (1.075). |
| 5 (`enc-v5`) | waga i kierunek straty kątowej | 0.856 | Strata kąta w obie strony poprawia kąt (0.932 → 0.911) przy tym samym wyniku. |
| 6 (`final-v1`, `enc-v6`) | strata kąta w obie strony z dwoma ziarnami, strata płaskości | 0.868 | Żadna zmiana nie przebija bazy z rundy 4. Strata płaskości z wagą 0.01 daje 0.883, z wagą 0.05 blokuje sieć (0.997). |

Model końcowy to `enc-v4b`, który ma najlepszy wynik tune (0.834). Drugi najlepszy, `enc-v4e` (0.849), daje na teście w trybie A+ podobne wyniki: Chamfer z powierzchni 278.2, RMSE 54.7°, stopień kompresji 5.08.

### 4.3 Wybór trybu i strażnika

10 siatek tune, iloraz do `decimate_mesh` (QEM 10%). Tryb i regułę strażnika wybraliśmy na modelu `enc-v4e`. Dwa ostatnie wiersze pokazują model końcowy `enc-v4b`.

| Model | Tryb | Strażnik | Chamfer średnia / mediana | Kąt średnia / mediana | Stopień kompresji (QEM 10%: 5.37) |
|---|---|---|---:|---:|---:|
| `enc-v4e` | A+ | średnia ilorazów < 1 | 0.756 / 0.772 | 0.937 / 0.956 | 4.49 |
| `enc-v4e` | B | średnia ilorazów < 1 | 0.993 / 0.833 | 1.227 / 0.974 | 6.98 |
| `enc-v4e` | A+ | obie metryki nie gorsze | 0.834 / 0.884 | 0.917 / 0.956 | 4.84 |
| `enc-v4e` | B | obie metryki nie gorsze | 1.142 / 0.965 | 1.205 / 0.974 | 7.71 |
| **`enc-v4b`** | **A+** | **obie metryki nie gorsze** | 0.827 / 0.895 | 0.903 / 0.934 | 4.84 |
| `enc-v4b` | B | obie metryki nie gorsze | 1.154 / 0.960 | 1.165 / 0.981 | 7.71 |

Z regułą „obie metryki nie gorsze” w trybie A+ żadna siatka tune nie jest gorsza od `decimate_mesh` w żadnej metryce. `decimate_mesh` przy tym samym stopniu kompresji (4.84) dałby ok. 0.905 (Chamfer) i 0.94 (kąt), więc tryb A+ jest od niego lepszy przy tym samym rozmiarze pliku.

### 4.4 Wyniki na zbiorze testowym: tryb A+

Wiersz `_qem10` to `decimate_mesh` z polecenia, wiersz `_net` to wynik sieci. „Ściany” to liczba ścian pliku wynikowego. Stopień kompresji podajemy dla pliku wynikowego i dla pliku zapisanego (z kodami i bajtem strażnika).

| Siatka | Ściany | St. kompresji (plik wynikowy) | St. kompresji (plik zapisany) | Chamfer (wierzchołki) | Chamfer (powierzchnia) | Kątowe RMSE (°) |
|---|---:|---:|---:|---:|---:|---:|
| bathtub_0154_qem10 | 625 | 1.35 | 1.35 | 0.01 | 3.05 | 4.75 |
| bathtub_0154_net | 625 | 1.35 | 1.35 | 0.01 | 3.05 | 4.75 |
| bed_0610_qem10 | 1202 | 5.59 | 5.59 | 53.66 | 13.44 | 47.79 |
| bed_0610_net | 1202 | 5.59 | 5.59 | 53.66 | 13.44 | 47.95 |
| chair_0984_qem10 | 387 | 1.25 | 1.25 | 0.19 | 6.06 | 27.89 |
| chair_0984_net | 387 | 1.25 | 1.25 | 0.19 | 6.05 | 27.55 |
| desk_0255_qem10 | 164 | 1.61 | 1.61 | 0.95 | 243.38 | 102.80 |
| desk_0255_net | 656 | 0.43 | 1.29 | 8.05 | 131.52 | 92.88 |
| dresser_0278_qem10 | 5260 | 6.59 | 6.59 | 7.15 | 26.91 | 52.60 |
| dresser_0278_net | 5260 | 6.59 | 6.59 | 7.15 | 26.93 | 52.00 |
| monitor_0557_qem10 | 122 | 9.16 | 9.16 | 6.75 | 36.75 | 51.76 |
| monitor_0557_net | 122 | 9.16 | 9.15 | 6.75 | 36.79 | 51.25 |
| night_stand_0276_qem10 | 838 | 9.81 | 9.81 | 18.91 | 12.17 | 22.17 |
| night_stand_0276_net | 838 | 9.81 | 9.81 | 18.91 | 12.17 | 21.86 |
| sofa_0778_qem10 | 783 | 9.78 | 9.78 | 97.73 | 76.67 | 89.15 |
| sofa_0778_net | 783 | 9.78 | 9.78 | 97.73 | 76.81 | 83.43 |
| table_0490_qem10 | 557 | 1.78 | 1.78 | 80.02 | 2292.81 | 110.40 |
| table_0490_net | 557 | 1.78 | 1.78 | 80.02 | 2295.69 | 108.51 |
| toilet_0393_qem10 | 53 | 7.88 | 7.88 | 13.10 | 215.19 | 62.57 |
| toilet_0393_net | 212 | 2.49 | 5.98 | 10.04 | 182.47 | 62.30 |
| **średnia `decimate_mesh`** | 999 | 5.48 | 5.48 | 27.85 | 292.64 | 57.19 |
| **średnia sieć** | 1064 | 4.82 | 5.26 | 28.25 | 278.49 | 55.25 |
| **mediana `decimate_mesh`** | 591 | 6.09 | 6.09 | 10.12 | 31.83 | 52.18 |
| **mediana sieć** | 640 | 4.04 | 5.78 | 9.05 | 31.86 | 51.63 |

- Sieć działa (strażnik ją przepuszcza) na 2 z 10 siatek: `desk_0255` (Chamfer z powierzchni 243 → 132, kąt 102.8° → 92.9°) i `toilet_0393` (215 → 182, kąt 62.6° → 62.3°). Na pozostałych wynikiem jest siatka QEM 10% z poprawioną orientacją ścian, co zmniejsza RMSE na 6 siatkach (np. `sofa_0778`: 89.2° → 83.4°) i zwiększa je o 0.16° na `bed_0610`.
- Chamfer z wierzchołków na `desk_0255` rośnie (0.95 → 8.05), choć Chamfer z powierzchni spada. QEM zostawił tu 164 z 267 ścian, więc prawie wszystkie wierzchołki leżą na wierzchołkach oryginału. Podział trójkątów dodaje 261 nowych wierzchołków w środkach krawędzi (93 → 354). Leżą one blisko powierzchni oryginału, ale daleko od jego wierzchołków. Strażnik sprawdza tylko Chamfer z powierzchni, więc tej zmiany nie widzi.
- Małe różnice Chamfera z powierzchni przy tej samej geometrii (np. `table_0490`: 2292.8 i 2295.7) wynikają z losowania punktów: odwrócenie ściany zmienia kolejność jej wierzchołków, a więc i wylosowane punkty.

![Siatki testowe, tryb A+ (1/2)](results/summary/test-meshes-final-aplus-1.png)

![Siatki testowe, tryb A+ (2/2)](results/summary/test-meshes-final-aplus-2.png)

*Kolumny: oryginał, QEM 10% z polecenia, zapisana siatka bazowa, wynik dekompresji. Cieniowanie używa |cos|, więc ściana z odwróconą orientacją nie jest czarna.*

### 4.5 Tryb B (mocniejsza kompresja)

| Siatka | Ściany | St. kompresji (plik wynikowy) | St. kompresji (plik zapisany) | Chamfer (wierzchołki) | Chamfer (powierzchnia) | Kątowe RMSE (°) |
|---|---:|---:|---:|---:|---:|---:|
| **średnia `decimate_mesh`** | 999 | 5.48 | 5.48 | 27.85 | 292.64 | 57.19 |
| **średnia sieć** | 1029 | 5.37 | 5.83 | 77.99 | 353.31 | 58.70 |
| **mediana `decimate_mesh`** | 591 | 6.09 | 6.09 | 10.12 | 31.83 | 52.18 |
| **mediana sieć** | 624 | 4.29 | 6.09 | 11.87 | 81.89 | 51.63 |

Tryb B daje wyższy stopień kompresji pliku zapisanego (średnio 5.83 zamiast 5.48), ale Chamfer jest gorszy (z powierzchni: mediana 81.9 zamiast 31.8; z wierzchołków: średnia 78.0 zamiast 27.9). Sieć działa tu tylko na 2 siatkach (`desk_0255`, `toilet_0393`). Na siatkach, na których QEM 2.5% usuwa więcej niż QEM 10% (`night_stand_0276`, `sofa_0778`, `toilet_0393`), sieć nie nadrabia utraconych części, więc wynik jest gorszy od QEM 10%. Pełna tabela: `results/summary/table-final-b.md`.

![Siatki testowe, tryb B (1/2)](results/summary/test-meshes-final-b-1.png)

![Siatki testowe, tryb B (2/2)](results/summary/test-meshes-final-b-2.png)

*Kolumny: oryginał, QEM 10% z polecenia, zapisana siatka bazowa (QEM 2.5%), wynik dekompresji.*

## 5. Wnioski i ograniczenia

- **Upraszczanie ma większe znaczenie niż sieć.** Sama zamiana QEM z trimesh na QEM z MeshLab daje więcej niż każda z sieci. Dlatego w rozwiązaniu 1 porównujemy sieć z MeshLab bez wag, a nie tylko z `decimate_mesh`.
- **Sieć na oryginale pomaga na części siatek.** Wagi chronią elementy, które QEM bez wag usuwa (`chair_0984`: Chamfer z powierzchni 332.9 → 92.0). Trening ES jest jednak niestabilny, a bez strażnika sieć psuje niektóre siatki.
- **Sama siatka po QEM nie wystarcza do jej poprawy.** Dekoder bez dodatkowej informacji (rozwiązanie 2, rundy 1–2) uczy się siatek treningowych na pamięć i nic nie poprawia. Dopiero kody z kodera (informacja z oryginału, 8 bajtów na wierzchołek) i losowe obroty w treningu dają poprawę na nowych siatkach.
- **Sieć w rozwiązaniu 2 nie odtwarza usuniętych części.** Stół `table_0490` traci nogi już w `decimate_mesh`, a sieć tylko przesuwa istniejące wierzchołki, więc nóg nie odbuduje. Rozwiązanie 1 tego problemu nie ma, bo pracuje na oryginale.
- **Kątowe RMSE w dużej części nie zależy od metody.** Cienkie elementy z dwiema ścianami blisko siebie dają błędy ok. 180°, których nie usuwa ani przesuwanie wierzchołków, ani odwracanie ścian.
- **Dwie postacie Chamfera mogą dać różne wnioski.** Postać z wierzchołków nagradza zachowanie wierzchołków oryginału i nie widzi błędów wewnątrz ścian. Postać z powierzchni ocenia cały kształt, ale ma szum losowania. Rozwiązanie 1 jest lepsze od `decimate_mesh` w obu postaciach. Rozwiązanie 2 jest lepsze tylko w postaci z powierzchni.
- **Średnia Chamfera z powierzchni zależy głównie od jednej siatki** (`table_0490` po `decimate_mesh`: 2293 z 2926 sumy), dlatego podajemy też medianę.
- **Mało danych:** 30 siatek treningowych i 10 siatek tune. Sieci lokalne, małe modele i losowe obroty ograniczają przeuczenie, ale różnica między ziarnami (do 0.025 wyniku tune w rozwiązaniu 2) jest tego samego rzędu co część porównań wariantów.

## Pliki

| Plik | Zawartość |
|---|---|
| `data.py` | pobranie danych, podział, `decimate_mesh` z polecenia, zapis PLY |
| `metrics.py` | stopień kompresji, Chamfer (wierzchołki i powierzchnia), `compute_normal_error` z polecenia, krzywa QEM |
| `simplify.py` | rozwiązanie 1: sieć na oryginale, wagi wierzchołków dla QEM z MeshLab, trening ES, ewaluacja |
| `model.py` | rozwiązanie 2: cechy wierzchołków, koder, dekoder |
| `training.py` | rozwiązanie 2: strata, trening, optymalizacja bez sieci, końcowa ewaluacja z orientacją i strażnikiem |
| `figures.py` | tabela z polecenia, rendery, wykres jakości |
| `jobs/` | joby Kaggle (jeden folder na job) |
| `results/` | małe wyniki: CSV, JSON |
| `WORKLOG.md` | lista jobów i dziennik pracy |
