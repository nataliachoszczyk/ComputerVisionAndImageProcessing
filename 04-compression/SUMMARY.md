# Projekt 4: Kompresja siatek 3D (SIGK)

Celem jest zmniejszenie siatek 3D z ModelNet10_small do ok. 10% ścian przy jak najmniejszej utracie kształtu. Punktem odniesienia jest `decimate_mesh` z polecenia (QEM z biblioteki trimesh). Porównujemy dwa rozwiązania z siecią neuronową:

1. **Poprawa wyniku `decimate_mesh`.** Każdy trójkąt siatki po `decimate_mesh` dzielimy na 4. Koder zapisuje dla każdego wierzchołka kod z oryginału (8 bajtów), a dekoder przesuwa wierzchołki bliżej oryginału (pomysł z metody Neural Progressive Meshes).
2. **MeshLab + sieć, rozwiązanie końcowe.** Sieć analizuje oryginalną siatkę i przypisuje wagę każdemu wierzchołkowi. QEM z biblioteki MeshLab upraszcza siatkę do 10% ścian i dłużej zachowuje wierzchołki z dużą wagą. Zapisany plik to sama uproszczona siatka.

**Dlaczego sieć nie upraszcza siatki sama.** Metody, w których sieć sama wybiera wierzchołki i buduje trójkąty, uczą się na tysiącach siatek, a my mamy 30 siatek treningowych. ModelNet to głównie siatki CAD z ostrymi krawędziami i cienkimi elementami, które klasyczny QEM dobrze zachowuje. Dlatego w obu rozwiązaniach sieć współpracuje z QEM: poprawia jego wynik (rozwiązanie 1) albo steruje kolejnością upraszczania (rozwiązanie 2). Próbę sieci bez QEM opisuje sekcja 5.

## Wynik

10 siatek testowych, średnia / mediana. Chamfer z wierzchołków używa wszystkich wierzchołków obu siatek, a Chamfer z powierzchni 10 000 losowych punktów z każdej siatki (sekcja 2).

| | Chamfer (wierzchołki) ↓ | Chamfer (powierzchnia) ↓ | Kątowe RMSE ↓ | Stopień kompresji ↑ (plik zapisany) |
|---|---:|---:|---:|---:|
| `decimate_mesh` (QEM 10%, baseline) | 27.85 / 10.12 | 292.6 / 31.8 | 57.2° / 52.2° | 5.48 / 6.09 |
| Rozwiązanie 1: poprawa wyniku `decimate_mesh` | 28.25 / 9.05 | 278.5 / 31.9 | 55.3° / 51.6° | 5.26 / 5.78 |
| MeshLab QEM 10% bez sieci | 11.87 / 10.37 | 55.9 / 13.6 | 53.1° / 43.2° | 9.22 / 9.30 |
| **Rozwiązanie 2: MeshLab + sieć** | **11.03 / 8.10** | **31.7 / 13.6** | **52.1° / 42.6°** | **9.21 / 9.41** |

- **Rozwiązanie 1** poprawia Chamfer z powierzchni i kąt, ale plik jest większy o ok. 4%, a średni Chamfer z wierzchołków jest minimalnie gorszy.
- **Rozwiązanie 2** jest w średniej lepsze od `decimate_mesh` we wszystkich metrykach, a plik jest średnio o 40% mniejszy. Większość tej przewagi daje jednak sam MeshLab (wiersz 3). Wkład sieci to różnica między wierszami 3 i 4.

![Jakość względem stopnia kompresji](results/summary/rate-distortion.png)

*Średnie na 10 siatkach testowych. Szara linia: `decimate_mesh` z celem 50%, 30%, 20%, 10%, 5% i 2.5% ścian (od lewej). Punkty 5% i 2.5% się pokrywają, bo QEM daje dla nich te same siatki. Na 4 siatkach (`bathtub_0154`, `chair_0984`, `desk_0255`, `table_0490`) QEM zatrzymuje się na tej samej liczbie ścian dla każdego celu. Gwiazdki: oba rozwiązania, rozwiązanie 1 z bazą 2.5% ścian (sekcja 3.3) i MeshLab bez sieci.*

## 1. Dane

ModelNet10_small: 10 klas po 5 siatek. W każdej klasie 4 pierwsze modele to trening, ostatni to test. Czwarty model każdej klasy (10 siatek, zbiór *tune*) służy do wyboru modelu i ustawień. Siatki testowe nie biorą udziału w żadnej decyzji.

Każdą siatkę, także oryginał, czyści i normalizuje do [−1, 1]³ ten sam kod co w `decimate_mesh`. Wszystkie siatki zapisujemy jako binarny PLY z samymi wierzchołkami i ścianami (12 B na wierzchołek, 13 B na ścianę), więc stopień kompresji zależy tylko od ich liczby.

**QEM z polecenia często nie osiąga 10% ścian.** QEM z trimesh odrzuca zapadnięcie krawędzi, które odwraca albo degeneruje sąsiedni trójkąt, i kończy pracę, gdy nie ma już dozwolonych zapadnięć. Siatki CAD mają wiele osobnych, cienkich prostopadłościanów (po 12 trójkątów), których nie da się tak uprościć. Na przykład `chair_0984` ma 12 takich części (144 ściany), a cel to 48 ścian. QEM usuwa za to całe małe części: `table_0490` traci nogi. Na zbiorze testowym `decimate_mesh` osiąga cel tylko na 3 z 10 siatek (np. `chair_0984`: 387 ścian zamiast 48). QEM z MeshLab osiąga cel na wszystkich siatkach z dokładnością do kilku ścian.

## 2. Metryki

- **Stopień kompresji:** rozmiar `original.ply` / rozmiar pliku zapisanego. W rozwiązaniu 1 plik zapisany to siatka bazowa z kodami (sekcja 3.1). Rozmiar pliku nie obejmuje wag dekodera, bo dekoder jest wspólny dla wszystkich siatek, tak jak program do odczytu pliku.
- **Chamfer:** suma kwadratów odległości do najbliższego punktu w obie strony, w dwóch postaciach:
  - **wierzchołki (metryka główna):** wszystkie wierzchołki obu siatek. Wynik jest deterministyczny. Ta postać nie widzi błędów wewnątrz ścian i nagradza siatki, które zachowują wierzchołki oryginału.
  - **powierzchnia:** 10 000 punktów losowanych z powierzchni każdej siatki ze stałym ziarnem. Ta postać ocenia cały kształt, ale ma szum losowania (oryginał porównany z samym sobą daje ok. 10).
- **Kątowe RMSE:** `compute_normal_error` z polecenia bez zmian, ze stałym ziarnem. Ta metryka jest bardzo czuła na cienkie płyty. Tam najbliższa ściana uproszczonej siatki często leży po drugiej stronie płyty, co daje błąd ok. 180°. Takie próbki to 10–26% wszystkich i dają większość RMSE.

## 3. Rozwiązanie 1: sieć poprawia wynik `decimate_mesh`

### 3.1 Metoda

**Kompresja (koder ma oryginał):**

1. `decimate_mesh` z polecenia: 10% ścian.
2. Orientacja każdej ściany według najbliższych ścian oryginału (0 dodatkowych bajtów).
3. Podział każdego trójkąta na 4 (nowe wierzchołki w środkach krawędzi).
4. **Koder** dla każdego wierzchołka czyta 16 najbliższych punktów oryginału przez MLP z max-poolingiem i 2 warstwy przekazywania wiadomości. Wynik to 8 liczb na wierzchołek siatki bazowej, kwantyzowanych do 8 bitów.
5. **Strażnik:** jeśli wynik sieci ma gorszy Chamfer z powierzchni albo kątowe RMSE niż siatka z kroku 2, zapisujemy tę siatkę bez kodów.
6. Zapis: binarny PLY siatki bazowej z kodami jako polami wierzchołków i 1 bajt decyzji strażnika.

**Dekompresja (bez oryginału):** dekoder dzieli trójkąty jak w kroku 3 i liczy cechy wierzchołków z samej siatki. Dokleja do nich kody i przez 3 warstwy przekazywania wiadomości daje przesunięcie każdego wierzchołka (najwyżej 0.1).

Siatka po dekompresji ma 4 razy więcej ścian niż siatka bazowa. Rozwiązanie 1 zmniejsza więc plik do przechowania, a nie siatkę po odczycie. Na `desk_0255` wynik dekompresji ma nawet więcej ścian niż oryginał (656 przy 267).

Podział jest konieczny. Bez niego sieć nie poprawia QEM: QEM ustawia swoje wierzchołki już dobrze, a każde ich przesunięcie pogarsza kąt.

Koder ma 39 tys. parametrów, dekoder 43 tys. Kodowanie i dekodowanie 10 siatek testowych trwa łącznie 0.2 s na CPU.

**Trening:** strata składa się z trzech części:

- Chamfer,
- 0.05 × kąt² między normalnymi najbliższych punktów, bez par z kątem powyżej 90°,
- 0.1 × kwadrat różnicy przesunięć sąsiednich wierzchołków.

Każda siatka jest losowo obracana w każdym kroku. Trening trwa 40 000 kroków, z AdamW i 4 siatkami na krok. Sieć trenujemy na siatce bazowej z 2.5% ścian, bo tam jest najwięcej do poprawy. Sieć jest lokalna, więc bez nowego treningu działa też na bazie z 10% ścian.

### 3.2 Eksperymenty

Wynik tune to średnia ilorazów Chamfera z powierzchni i kąta do siatki bazowej bez sieci (mniej niż 1 = lepiej). Pełny opis wszystkich uruchomień zawiera `WORKLOG.md`.

| Runda | Co sprawdzaliśmy | Najlepszy wynik | Wniosek |
|---|---|---:|---|
| 1 | sam dekoder, bez kodów | 1.00 | Sieć uczy się siatek treningowych na pamięć i nic nie poprawia na tune. |
| 2 | koder z kodami | 1.00 | Bez obrotów kody nic nie zmieniają. |
| 3 | obroty, strata kąta bez par > 90°, rozmiar kodu | 0.857 | Obroty są konieczne. 0 kodów: 0.987, 2 kody: 0.950, 8 kodów: 0.857. |
| 4 | dłuższy trening, 16 kodów, większa sieć, ziarno | **0.834** | 8 kodów to najlepszy kompromis. Różnica między ziarnami sięga 0.025. |
| 5–6 | waga i kierunek straty kątowej, strata płaskości | 0.856 | Żadna zmiana nie przebija rundy 4. |

Model końcowy to najlepszy model z rundy 4. Na siatkach tune z bazą 10% ścian i strażnikiem daje on 0.827 (Chamfer) i 0.903 (kąt) względem `decimate_mesh` przy stopniu kompresji 4.84. `decimate_mesh` przy tym samym stopniu kompresji daje ok. 0.905 i 0.94.

### 3.3 Wyniki na zbiorze testowym

Średnie podaje tabela „Wynik” na początku raportu. Pełna tabela dla każdej siatki: `results/summary/table-final-aplus.md`.

- **Strażnik przepuszcza sieć na 2 z 10 siatek:** `desk_0255` (stopień kompresji pliku zapisanego 1.61 → 1.29, Chamfer z powierzchni 243 → 132, kąt 102.8° → 92.9°) i `toilet_0393` (stopień kompresji 7.88 → 5.98, Chamfer z powierzchni 215 → 182). Na pozostałych wynikiem jest siatka `decimate_mesh` z poprawioną orientacją ścian. To zmniejsza RMSE na 6 siatkach (np. `sofa_0778`: 89.2° → 83.4°).
- **Strażnik porównuje wynik sieci z siatką o poprawionej orientacji, a nie z `decimate_mesh`.** Dlatego 3 siatki są minimalnie gorsze od `decimate_mesh`: kąt na `bed_0610` (+0.16°) i Chamfer z powierzchni na `sofa_0778` i `table_0490`. Ten Chamfer zmienia się przy tej samej geometrii, bo odwrócenie ściany zmienia wylosowane punkty.
- **Chamfer z wierzchołków rośnie na `desk_0255`** (0.95 → 8.05), choć Chamfer z powierzchni spada. Podział dodaje nowe wierzchołki, które leżą blisko powierzchni oryginału, ale daleko od jego wierzchołków.

![Siatki testowe, rozwiązanie 1 (1/2)](results/summary/test-meshes-final-aplus-1.png)

![Siatki testowe, rozwiązanie 1 (2/2)](results/summary/test-meshes-final-aplus-2.png)

*Kolumny: oryginał, `decimate_mesh`, wynik dekompresji. Sieć zmienia kształt tylko na `desk_0255` i `toilet_0393`. Na pozostałych siatkach wynik różni się od `decimate_mesh` tylko orientacją części ścian, a cieniowanie używa |cos|, więc tej różnicy nie widać.*

**Siatka bazowa z 2.5% ścian** zamiast 10% daje plik zapisany mniejszy o ok. 6% (stopień kompresji 5.83 zamiast 5.48). Ma jednak dużo gorszy Chamfer: z wierzchołków 78.0 zamiast 27.9, a z powierzchni (mediana) 81.9 zamiast 31.8. Sieć przesuwa tylko istniejące wierzchołki, więc nie odtwarza części usuniętych przez QEM. Pełna tabela: `results/summary/table-final-b.md`.

## 4. Rozwiązanie 2: MeshLab + sieć na oryginale

Rozwiązanie 1 ma dwa ograniczenia, które wynikają z `decimate_mesh`: QEM z trimesh często nie osiąga 10% ścian, a sieć nie odtwarza części, które QEM już usunął. Rozwiązanie 2 zmienia więc algorytm upraszczania na QEM z MeshLab, a sieć pracuje na oryginale, zanim QEM cokolwiek usunie.


### 4.1 Metoda

**Kompresja:**

1. Czyszczenie i cel 10% ścian: kroki 1 i 2 `decimate_mesh`.
2. **Sieć** (`WeightNet`, ok. 2 tys. parametrów) daje wartość z [−log 100, log 100] dla każdego wierzchołka oryginału. Ma 2 warstwy przekazywania wiadomości po krawędziach. Cechy wierzchołka:
   - normalna i wektor do średniej sąsiadów,
   - średnia długość krawędzi, rozrzut normalnych ścian, stopień,
   - flaga brzegu, pole wokół wierzchołka i pole jego spójnej części.
3. **QEM z MeshLab z wagami** (`pymeshlab`, `qualityweight`): usunięcie wierzchołka z dużą wagą jest droższe. QEM z trimesh nie przyjmuje wag.
4. Normalizacja do [−1, 1]³: krok 4 `decimate_mesh`.
5. **Strażnik:** koder ma oryginał, więc porównuje wynik z wagami i bez wag. Wynik sieci zostaje tylko wtedy, gdy ani Chamfer z powierzchni, ani kątowe RMSE nie jest gorsze.
6. Zapis: binarny PLY uproszczonej siatki. Dekompresja to tylko odczyt pliku, więc wagi nic nie kosztują.

MeshLab przelicza wartości na wagi liniowo od ich minimum do maksimum. Dlatego dodajemy dwa nieużywane wierzchołki z wartościami −log 100 i log 100. Sieć na starcie daje 0, czyli dokładnie wynik bez wag.

**Trening:** kolejność zapadania krawędzi nie jest różniczkowalna, więc sieć uczy się strategią ewolucyjną (OpenAI-ES: pary symetrycznych zaburzeń, ranking wyników, Adam). Populacja 32, σ = 0.05, lr 0.02, 8 losowych siatek treningowych na generację, 500 generacji. Funkcja celu to szybka postać Chamfera i kąta jako iloraz do MeshLab bez wag. CPU Kaggle, 4 rdzenie.

### 4.2 Eksperymenty

Wynik tune to iloraz szybkich metryk do MeshLab bez wag (mniej niż 1 = lepiej). Pozostałe kolumny to średnie metryk z polecenia na 10 siatkach tune, ze strażnikiem.

| Model | Zmiana | Wynik tune | Chamfer (wierzchołki) | Chamfer (powierzchnia) | Kątowe RMSE |
|---|---|---:|---:|---:|---:|
| MeshLab bez sieci | – | 1.000 | 20.34 | 384.8 | 55.6° |
| **`orig-v1a`** | baza | 0.878 | **14.55** | **132.2** | **44.9°** |
| `orig-v1b` | cechy niezależne od obrotu | 0.906 | – | – | – |
| `orig-v2a` | 30 siatek na generację | 0.877 | 14.78 | 141.7 | 46.7° |
| `orig-v2b` | `orig-v2a` + Chamfer z wierzchołków w funkcji celu | 0.837 | 16.76 | 141.7 | 46.7° |

- Trening ES jest niestabilny: w `orig-v1a` wynik tune waha się między 0.88 a 1.35. Przy 30 siatkach na generację wynik na treningu spada równomiernie, ale wynik tune nadal się waha.
- `orig-v2b` ma wynik tune w innej skali (trzy ilorazy), więc warianty porównujemy metrykami z polecenia. `orig-v1a` jest najlepszy we wszystkich trzech, dlatego jest modelem końcowym.

### 4.3 Wyniki na zbiorze testowym

Tabela ma postać z polecenia. Wiersz `_decimate_mesh` to wynik `decimate_mesh`, wiersz `_net` to wynik MeshLab z wagami sieci i strażnikiem. Chamfer to postać z wierzchołków. Średnie i porównanie z MeshLab bez sieci podaje tabela „Wynik” na początku raportu.

| Siatka | St. kompresji | Chamfer | Kątowe RMSE (°) |
|---|---:|---:|---:|
| bathtub_0154_decimate_mesh | 1.35 | 0.01 | 4.75 |
| bathtub_0154_net | 9.10 | 3.51 | 32.12 |
| bed_0610_decimate_mesh | 5.59 | 53.66 | 47.79 |
| bed_0610_net | 9.77 | 11.25 | 45.29 |
| chair_0984_decimate_mesh | 1.25 | 0.19 | 27.89 |
| chair_0984_net | 8.41 | 4.07 | 93.81 |
| desk_0255_decimate_mesh | 1.61 | 0.95 | 102.80 |
| desk_0255_net | 7.25 | 6.54 | 86.87 |
| dresser_0278_decimate_mesh | 6.59 | 7.15 | 52.60 |
| dresser_0278_net | 10.20 | 0.99 | 39.85 |
| monitor_0557_decimate_mesh | 9.16 | 6.75 | 51.76 |
| monitor_0557_net | 10.13 | 30.48 | 36.43 |
| night_stand_0276_decimate_mesh | 9.81 | 18.91 | 22.17 |
| night_stand_0276_net | 9.71 | 8.65 | 19.46 |
| sofa_0778_decimate_mesh | 9.78 | 97.73 | 89.15 |
| sofa_0778_net | 10.35 | 24.35 | 73.91 |
| table_0490_decimate_mesh | 1.78 | 80.02 | 110.40 |
| table_0490_net | 8.55 | 7.54 | 54.56 |
| toilet_0393_decimate_mesh | 7.88 | 13.10 | 62.57 |
| toilet_0393_net | 8.59 | 12.93 | 38.16 |

- **Sieć ma gorszy Chamfer na 4 siatkach.** Na `bathtub_0154`, `chair_0984` i `desk_0255` `decimate_mesh` prawie nie upraszcza siatki (stopień kompresji 1.25–1.61, a u nas 7.25–9.10), więc jego Chamfer jest bliski 0. Na `monitor_0557` przy podobnej liczbie ścian Chamfer z wierzchołków jest gorszy (6.75 → 30.48), ale Chamfer z powierzchni i kąt są dużo lepsze (36.75 → 13.85, 51.8° → 36.4°).
- **Większość przewagi daje sam MeshLab.** Dochodzi do 10% ścian i zachowuje nogi stołu `table_0490`, które `decimate_mesh` traci.
- **Strażnik przepuszcza sieć na 3 z 10 siatek** (`bed_0610`, `chair_0984`, `night_stand_0276`). Na pozostałych wynik jest taki sam jak MeshLab bez sieci. Największy zysk jest na `chair_0984`: Chamfer 11.31 → 4.07, a Chamfer z powierzchni 332.9 → 92.0.
- Bez strażnika sieć psuje część siatek (`table_0490`: Chamfer z powierzchni 13.4 → 114.5).
- **Wyniki zależą od platformy.** Kolejność zapadania krawędzi w QEM bardzo mocno zależy od małych różnic liczbowych. Na Kaggle (Linux) strażnik przepuszcza sieć także na `desk_0255`, więc tam średni Chamfer z powierzchni wynosi 25.3, a RMSE 51.0°. Tabela podaje wyniki lokalne (Windows). Dekompresji to nie dotyczy, bo zapisany plik to gotowa siatka.

![Siatki testowe, MeshLab z siecią (1/2)](results/summary/test-meshes-meshlab-1.png)

![Siatki testowe, MeshLab z siecią (2/2)](results/summary/test-meshes-meshlab-2.png)

*Kolumny: oryginał, `decimate_mesh`, MeshLab bez sieci, MeshLab z wagami sieci i strażnikiem.*

## 5. Próba bez QEM

Sprawdziliśmy też, czy sieć może upraszczać siatkę bez QEM.

**Metoda.** Sieć z rozwiązania 2 daje ocenę każdego wierzchołka oryginału. Zostają wierzchołki z najwyższą oceną, w oryginalnych pozycjach. Każdy pozostały wierzchołek przechodzi do najbliższego zostawionego wierzchołka wzdłuż krawędzi siatki (grupowanie wierzchołków). Trójkąty, które mają dwa rogi w tym samym wierzchołku, znikają. Liczbę zostawionych wierzchołków dobiera wyszukiwanie binarne, tak aby siatka miała ok. 10% ścian. Sieć poprawia prostą regułę: długość wektora do średniej sąsiadów plus 0.5 · log pola wokół wierzchołka. Trening jest taki sam jak w rozwiązaniu 2 (ES, 600 generacji).

**Wynik.** 10 siatek testowych, średnia / mediana:

| | Chamfer (wierzchołki) ↓ | Chamfer (powierzchnia) ↓ | Kątowe RMSE ↓ | Stopień kompresji ↑ |
|---|---:|---:|---:|---:|
| `decimate_mesh` | 27.85 / 10.12 | 292.6 / 31.8 | 57.2° / 52.2° | 5.48 / 6.09 |
| Sama reguła | 58.63 / 43.37 | 109.2 / 64.9 | 70.7° / 71.0° | 9.10 / 9.26 |
| Reguła + sieć | 19.36 / 22.00 | 126.9 / 28.1 | 63.2° / 63.0° | 9.02 / 9.15 |
| MeshLab QEM 10% bez sieci | 11.87 / 10.37 | 55.9 / 13.6 | 53.1° / 43.2° | 9.22 / 9.30 |

- Sieć poprawia regułę w Chamferze z wierzchołków (średnia ok. 3 razy, mediana ok. 2 razy) i w kącie. Średni Chamfer z powierzchni jest jednak gorszy.
- Od `decimate_mesh` wynik ma lepszy średni Chamfer i mniejszy plik, ale gorszy kąt i gorszą medianę Chamfera z wierzchołków.
- Od MeshLaba bez sieci wynik jest gorszy we wszystkich metrykach.
- Na siatkach treningowych sieć była lepsza od MeshLaba (mediana Chamfera z wierzchołków 12.3 wobec 14.6), a na testowych nie. Przy 30 siatkach treningowych sieć nie uogólnia.

Grupowanie wierzchołków nie przesuwa wierzchołków w najlepsze miejsce, a QEM to robi. Dlatego odrzuciliśmy ten wariant.

## 6. Wnioski

- **Sama siatka po QEM nie wystarcza do jej poprawy.** Dekoder bez kodów uczy się siatek treningowych na pamięć. Dopiero kody z oryginału i losowe obroty dają poprawę na nowych siatkach. Sieć nie odtwarza jednak części, które QEM już usunął.
- **Algorytm upraszczania ma większe znaczenie niż sieć.** Sama zamiana QEM z trimesh na QEM z MeshLab daje więcej niż każda z sieci. Sieć bez QEM (sekcja 5) jest gorsza od MeshLaba bez sieci.
- **Sieć na oryginale pomaga na części siatek.** Wagi chronią elementy, które QEM bez wag usuwa. Trening ES jest jednak niestabilny, a bez strażnika sieć psuje niektóre siatki.
- **Kątowe RMSE w dużej części nie zależy od metody.** Cienkie płyty dają błędy ok. 180°, których nie usuwa ani przesuwanie wierzchołków, ani odwracanie ścian.
- **Dwie postacie Chamfera mogą dać różne wnioski.** Rozwiązanie 2 jest lepsze od `decimate_mesh` w obu postaciach, a rozwiązanie 1 tylko w postaci z powierzchni. Średnią Chamfera z powierzchni zdominowała jedna siatka (`table_0490`), dlatego podajemy też medianę.
- **Mało danych:** 30 siatek treningowych i 10 siatek tune. Różnica między ziarnami jest tego samego rzędu co część różnic między wariantami.

## Pliki

- `data.py`: pobranie danych, podział, `decimate_mesh` z polecenia, zapis PLY.
- `metrics.py`: stopień kompresji, Chamfer (wierzchołki i powierzchnia), `compute_normal_error` z polecenia.
- `model.py`, `training.py`: rozwiązanie 1 (koder, dekoder, trening, ewaluacja ze strażnikiem).
- `simplify.py`: rozwiązanie 2 (sieć na oryginale, QEM z MeshLab z wagami, trening ES, ewaluacja) i próba bez QEM (sekcja 5).
- `figures.py`: tabele, rendery, wykres jakości.
- `jobs/`: joby Kaggle, `results/`: małe wyniki jobów, `WORKLOG.md`: historia pracy.
