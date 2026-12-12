# Projekt 4: Kompresja siatek 3D (SIGK)

**Autor:** Mikołaj Rowicki

Sieć neuronowa pomaga skompresować siatkę trójkątów. Koder upraszcza siatkę skryptem QEM z polecenia, dzieli każdy trójkąt na 4 i zapisuje dla każdego wierzchołka krótki kod (8 bajtów). Dekoder odtwarza z tego siatkę: przesuwa wierzchołki tak, żeby była bliżej oryginału. Pomysł pochodzi z metody Neural Progressive Meshes z wykładu W08 (slajdy 34–41). Wyniki porównujemy z `decimate_mesh` z polecenia trzema metrykami: stopniem kompresji, odległością Chamfera i kątowym RMSE normalnych.

## Wynik

Ostateczny model `enc-v4b` (8 kodów na wierzchołek), 10 siatek testowych, tryb **A+** (baza QEM 10% z podziałem trójkątów):

| | Chamfer ↓ średnia / mediana | Kątowe RMSE ↓ średnia / mediana | Stopień kompresji ↑ średnia / mediana |
|---|---:|---:|---:|
| `decimate_mesh` (QEM 10%) | 292.6 / 31.8 | 57.2° / 52.2° | 5.48 / 6.09 |
| **sieć, tryb A+** | **278.5** / 31.9 | **55.3° / 51.6°** | 5.26 / 5.78 |

Sieć poprawia średnie obu metryk jakości przy pliku większym średnio o ok. 4%. Mediana Chamfera się nie zmienia. Przy tym samym rozmiarze pliku sieć jest lepsza od QEM w obu metrykach, w kącie nieznacznie (wykres powyżej; QEM przy stopniu 5.26: ok. 289 i 55.8°). Strażnik gwarantuje, że żadna siatka nie jest gorsza od swojej siatki bazowej w żadnej metryce.

![Jakość względem stopnia kompresji](results/summary/rate-distortion.png)

*Średnie na 10 siatkach testowych. Szara linia: QEM z polecenia przy 2.5%, 5%, 10%, 20%, 30% i 50% ścian. Gwiazdki: sieć w trybie A+ i B (stopień kompresji pliku zapisanego).*

## 1. Dane i QEM z polecenia

ModelNet10_small: 10 klas po 5 siatek w plikach OFF. W każdej klasie 4 pierwsze modele (według numeru) to trening, ostatni to test. Z 40 siatek treningowych czwarty model każdej klasy (10 siatek) służy do wyboru punktu kontrolnego i ustawień (zbiór *tune*). Siatki testowe nie biorą udziału w żadnej decyzji.

Każdą siatkę czyści i normalizuje do sześcianu [−1, 1]³ ten sam kod co w `decimate_mesh`. Oryginał przechodzi to samo czyszczenie i normalizację, bez QEM (uwaga z polecenia). Wszystkie siatki zapisujemy jako binarny PLY z samymi wierzchołkami i ścianami. Wtedy rozmiar pliku to 12 B na wierzchołek, 13 B na ścianę i nagłówek, więc stopień kompresji zależy tylko od liczby wierzchołków i ścian.

**QEM z polecenia często nie osiąga 10% ścian.** Siatki CAD z ModelNet mają wiele osobnych brył, otwarte brzegi i części, których nie da się uprościć (prostopadłościan to 12 trójkątów). Większa wartość `aggression` prawie nic nie zmienia.

| Siatka testowa | Ściany przed | Cel 10% | Po QEM 10% | Po QEM 2.5% |
|---|---:|---:|---:|---:|
| bathtub_0154 | 865 | 86 | 625 | 625 |
| bed_0610 | 6697 | 669 | 1202 | 1202 |
| chair_0984 | 488 | 48 | 387 | 387 |
| desk_0255 | 267 | 26 | 164 | 164 |
| dresser_0278 | 34052 | 3405 | 5260 | 5260 |
| monitor_0557 | 1150 | 115 | 122 | 122 |
| night_stand_0276 | 8399 | 839 | 838 | 623 |
| sofa_0778 | 7839 | 783 | 783 | 685 |
| table_0490 | 983 | 98 | 557 | 557 |
| toilet_0393 | 536 | 53 | 53 | 43 |

QEM potrafi też zniszczyć kształt: stół `table_0490` traci nogi (Chamfer 2293), a w `desk_0255` 31% próbek ma normalną odwróconą o ponad 90°.

## 2. Metryki

- **Stopień kompresji:** rozmiar `original.ply` / rozmiar pliku po kompresji. Podajemy dwie wartości: dla pliku wynikowego (siatka po dekompresji) i dla pliku zapisanego (siatka bazowa z kodami). Kompresja dotyczy pliku zapisanego, a plik wynikowy powstaje dopiero przy odczycie.
- **Chamfer:** wzór z wykładu W07 (slajd 26), suma kwadratów odległości do najbliższego punktu w obie strony. Na każdej siatce losujemy 10 000 punktów ze stałym ziarnem. Wartość jest sumą, więc to ok. 20 000 × średni kwadrat odległości.
- **Kątowe RMSE:** `compute_normal_error` z polecenia bez zmian. Kod losuje punkty wspólnym generatorem trimesh, więc przed wywołaniem ustawiamy jego ziarno. Dwa uruchomienia dają identyczne liczby.

**Kątowe RMSE jest bardzo czułe na cienkie elementy.** Na siatkach tune 10–26% próbek ma błąd ponad 150° i one dają większość RMSE (np. `night_stand_0258`: 89.7°, bez nich 39.1°). Te próbki leżą blisko siatki: oryginał ma tam dwie ściany blisko siebie (cienka płyta), a po QEM najbliższa jest ściana z drugiej strony. Odwrócenie orientacji ścian zmniejsza RMSE tylko o 3–4°, więc większości tego błędu nie da się usunąć.

## 3. Metoda

**Kompresja (koder ma oryginał):**

1. `decimate_mesh` z polecenia: 10% ścian (tryb A+) albo 2.5% (tryb B).
2. Orientacja każdej ściany według najbliższych ścian oryginału (0 dodatkowych bajtów).
3. Podział każdego trójkąta na 4 (nowe wierzchołki w środkach krawędzi).
4. **Koder** (sieć) dla każdego wierzchołka czyta 16 najbliższych punktów oryginału (przesunięcia i normalne) przez MLP z max-poolingiem, potem 2 warstwy przekazywania wiadomości po krawędziach siatki. Stan każdego wierzchołka trafia (średnia ważona) do jego „rodziców” w zapisanej siatce. Wynik to 8 liczb z [−1, 1] na wierzchołek zapisanej siatki, kwantyzowanych do 8 bitów.
5. Zapis: binarny PLY siatki bazowej z kodami jako dodatkowymi polami `char` wierzchołków, plus 1 bajt decyzji strażnika (punkt 7).

**Dekompresja (bez oryginału):**

6. **Dekoder** dzieli trójkąty jak w kroku 3, liczy cechy wierzchołków z samej siatki (normalna, wektor do średniej sąsiadów, średnia długość krawędzi, rozrzut normalnych ścian, stopień, flaga nowego wierzchołka) i dokleja kod (średnia kodów rodziców). 3 warstwy przekazywania wiadomości dają przesunięcie każdego wierzchołka, ograniczone przez `tanh` do 0.1.
7. **Strażnik:** koder sprawdza na oryginale, czy wynik sieci ma Chamfer i kątowe RMSE nie gorsze niż sama siatka bazowa. Jeśli nie, wynikiem jest siatka bazowa bez podziału (bez kodów).

Sieć trenujemy na bazie 2.5% (wariant B), bo tam jest najwięcej do poprawy. Sieć jest lokalna (widzi tylko otoczenie wierzchołka), więc bez nowego treningu działa też na bazie 10% (tryb A+). Wariant A (baza 10% bez podziału) nie poprawia QEM: QEM ustawia swoje wierzchołki już dobrze, a każde ich przesunięcie psuje kąt. Podział daje sieci nowe wierzchołki i nie rusza dobrych.

Rozmiar: koder 39 tys. parametrów, dekoder 43 tys. Kodowanie i dekodowanie 10 siatek testowych (19 529 wierzchołków) trwa łącznie 0.2 s na CPU.

**Trening** (model `enc-v4b`): strata = Chamfer (średnia) + 0.05 × kąt² między normalną punktu oryginału a normalną najbliższego punktu wyniku, bez par z kątem powyżej 90° + 0.1 × kwadrat różnicy przesunięć sąsiednich wierzchołków. Losowy obrót każdej siatki w każdym kroku. 40 000 kroków (47 min). AdamW (lr 10⁻³, spadek kosinusowy), 4 siatki na krok, 4096 punktów na siatkę. Wybór punktu kontrolnego na 10 siatkach tune. Kaggle, Tesla T4.

## 4. Eksperymenty

Wszystkie liczby to średnie na 10 siatkach tune, jako iloraz do siatki bazowej bez sieci (mniej niż 1 = lepiej). Wynik to średnia ilorazu Chamfera i ilorazu kąta. Szczegóły i wszystkie joby: `WORKLOG.md`.

| Runda | Co sprawdzaliśmy | Najlepszy wynik | Wniosek |
|---|---|---:|---|
| 1 (`gnn-v1`, `diag-v1`) | sam dekoder, bez kodów | 1.00 (start) | Sieć uczy się 30 siatek treningowych na pamięć (Chamfer na treningu 0.81), na tune nic nie poprawia. Kąt rośnie nawet na treningu. Sama siatka po QEM nie mówi, gdzie były utracone szczegóły. |
| 2 (`enc-v2`) | koder z kodami, strata kąta² | 1.00 (start) | Kody nic nie zmieniają: dekoder nadal uczy się na pamięć (z kodami i bez Chamfer na treningu 0.55). |
| 3 (`enc-v3`) | obroty, strata kąta bez par > 90°, rozmiar kodu | **0.857** (8 kodów) | Obroty i cięcie straty na 90° są konieczne. Kody pomagają: 0 kodów 0.987, 2 kody 0.950, 8 kodów 0.857. Wariant A nie poprawia QEM. |
| 4 (`enc-v4`) | 40 000 kroków, 16 kodów, większa sieć, 32 punkty, ziarno, wariant A | **0.834** (8 kodów, 16 punktów, 40 000 kroków) | 8 kodów to najlepszy kompromis. 32 punkty: 0.849. To samo z ziarnem 1: 0.859, więc różnica między ziarnami sięga 0.025. Wariant A z kodami nadal nie poprawia QEM (1.075). |
| 5 (`enc-v5`) | waga i kierunek straty kątowej | 0.856 | Strata kąta w obie strony poprawia kąt (0.932 → 0.911) przy tym samym wyniku. |
| 6 (`final-v1`, `enc-v6`) | strata kąta w obie strony z dwoma ziarnami, strata płaskości | 0.868 | Żadna zmiana nie przebija bazy z rundy 4. Strata płaskości z wagą 0.01 daje 0.883, z wagą 0.05 blokuje sieć (0.997). |

Model końcowy to `enc-v4b`, najlepszy wynik tune (0.834). Joby rundy 6 długo czekały w kolejce Kaggle, dlatego pierwsza wersja raportu używała `enc-v4e` (0.849). `enc-v4e` daje na teście w trybie A+ podobne wyniki: Chamfer 278.2, RMSE 54.7°, stopień kompresji 5.08.

**Wybór trybu i strażnika** (10 siatek tune, iloraz do QEM 10%; decyzję podjęliśmy na `enc-v4e`):

| Model | Tryb | Strażnik | Chamfer średnia / mediana | Kąt średnia / mediana | Stopień kompresji (QEM 10%: 5.37) |
|---|---|---|---:|---:|---:|
| `enc-v4e` | A+ | średnia ilorazów < 1 | 0.756 / 0.772 | 0.937 / 0.956 | 4.49 |
| `enc-v4e` | B | średnia ilorazów < 1 | 0.993 / 0.833 | 1.227 / 0.974 | 6.98 |
| `enc-v4e` | A+ | obie metryki nie gorsze | 0.834 / 0.884 | 0.917 / 0.956 | 4.84 |
| `enc-v4e` | B | obie metryki nie gorsze | 1.142 / 0.965 | 1.205 / 0.974 | 7.71 |
| **`enc-v4b`** | **A+** | **obie metryki nie gorsze** | 0.827 / 0.895 | 0.903 / 0.934 | 4.84 |
| `enc-v4b` | B | obie metryki nie gorsze | 1.154 / 0.960 | 1.165 / 0.981 | 7.71 |

Z ostrym strażnikiem w trybie A+ żadna siatka tune nie jest gorsza od QEM 10% w żadnej metryce. QEM przy tym samym stopniu kompresji (4.84) dałby ok. 0.905 (Chamfer) i 0.94 (kąt).

## 5. Wyniki na zbiorze testowym

### Tryb A+ (tabela z polecenia)

Wiersz `_qem10` to `decimate_mesh` z polecenia, wiersz `_net` to wynik sieci. „Faces” to liczba ścian pliku wynikowego. Stopień kompresji podajemy dla pliku wynikowego i dla pliku zapisanego (z kodami i bajtem strażnika).

| Mesh | Faces | Compression ratio (file) | Compression ratio (stored) | Chamfer | RMSE angle (deg) |
|---|---:|---:|---:|---:|---:|
| bathtub_0154_qem10 | 625 | 1.35 | 1.35 | 3.05 | 4.75 |
| bathtub_0154_net | 625 | 1.35 | 1.35 | 3.05 | 4.75 |
| bed_0610_qem10 | 1202 | 5.59 | 5.59 | 13.44 | 47.79 |
| bed_0610_net | 1202 | 5.59 | 5.59 | 13.44 | 47.95 |
| chair_0984_qem10 | 387 | 1.25 | 1.25 | 6.06 | 27.89 |
| chair_0984_net | 387 | 1.25 | 1.25 | 6.05 | 27.55 |
| desk_0255_qem10 | 164 | 1.61 | 1.61 | 243.38 | 102.80 |
| desk_0255_net | 656 | 0.43 | 1.29 | 131.52 | 92.88 |
| dresser_0278_qem10 | 5260 | 6.59 | 6.59 | 26.91 | 52.60 |
| dresser_0278_net | 5260 | 6.59 | 6.59 | 26.93 | 52.00 |
| monitor_0557_qem10 | 122 | 9.16 | 9.16 | 36.75 | 51.76 |
| monitor_0557_net | 122 | 9.16 | 9.15 | 36.79 | 51.25 |
| night_stand_0276_qem10 | 838 | 9.81 | 9.81 | 12.17 | 22.17 |
| night_stand_0276_net | 838 | 9.81 | 9.81 | 12.17 | 21.86 |
| sofa_0778_qem10 | 783 | 9.78 | 9.78 | 76.67 | 89.15 |
| sofa_0778_net | 783 | 9.78 | 9.78 | 76.81 | 83.43 |
| table_0490_qem10 | 557 | 1.78 | 1.78 | 2292.81 | 110.40 |
| table_0490_net | 557 | 1.78 | 1.78 | 2295.69 | 108.51 |
| toilet_0393_qem10 | 53 | 7.88 | 7.88 | 215.19 | 62.57 |
| toilet_0393_net | 212 | 2.49 | 5.98 | 182.47 | 62.30 |
| **mean QEM 10%** | 999 | 5.48 | 5.48 | 292.64 | 57.19 |
| **median QEM 10%** | 591 | 6.09 | 6.09 | 31.83 | 52.18 |
| **mean network** | 1064 | 4.82 | 5.26 | 278.49 | 55.25 |
| **median network** | 640 | 4.04 | 5.78 | 31.86 | 51.63 |

- Sieć działa (strażnik ją przepuszcza) na 2 z 10 siatek: `desk_0255` (Chamfer 243 → 132, kąt 102.8° → 92.9°) i `toilet_0393` (215 → 182, kąt 62.6° → 62.3°). Na pozostałych wynikiem jest siatka QEM 10% z poprawioną orientacją ścian, co zmniejsza RMSE na 6 siatkach (np. `sofa_0778`: 89.2° → 83.4°) i zwiększa je o 0.16° na `bed_0610`.
- Małe różnice Chamfera przy tej samej geometrii (np. `table_0490`: 2292.8 i 2295.7) wynikają z losowania punktów: odwrócenie ściany zmienia kolejność jej wierzchołków, a więc i wylosowane punkty.

![Siatki testowe, tryb A+ (1/2)](results/summary/test-meshes-final-aplus-1.png)

![Siatki testowe, tryb A+ (2/2)](results/summary/test-meshes-final-aplus-2.png)

*Kolumny: oryginał, QEM 10% z polecenia, zapisana siatka bazowa, wynik dekompresji. Cieniowanie używa |cos|, więc ściana z odwróconą orientacją nie jest czarna.*

### Tryb B (mocniejsza kompresja)

| Mesh | Faces | Compression ratio (file) | Compression ratio (stored) | Chamfer | RMSE angle (deg) |
|---|---:|---:|---:|---:|---:|
| **mean QEM 10%** | 999 | 5.48 | 5.48 | 292.64 | 57.19 |
| **median QEM 10%** | 591 | 6.09 | 6.09 | 31.83 | 52.18 |
| **mean network** | 1029 | 5.37 | 5.83 | 353.31 | 58.70 |
| **median network** | 624 | 4.29 | 6.09 | 81.89 | 51.63 |

Tryb B daje wyższy stopień kompresji pliku zapisanego (średnio 5.83 zamiast 5.48), ale Chamfer jest gorszy (mediana 81.9 zamiast 31.8). Sieć działa tu tylko na 2 siatkach (`desk_0255`, `toilet_0393`). Na siatkach, na których QEM 2.5% usuwa więcej niż QEM 10% (`night_stand_0276`, `sofa_0778`, `toilet_0393`), sieć nie nadrabia utraconych części, więc wynik jest gorszy od QEM 10%. Pełna tabela: `results/summary/table-final-b.md`.

![Siatki testowe, tryb B (2/2)](results/summary/test-meshes-final-b-2.png)

### Dodatkowo: sieć na oryginale (uproszczenie z wagami)

Osobny eksperyment (`simplify.py`, job `orig-v1ab`). Sieć (2 warstwy przekazywania wiadomości, ok. 2 tys. parametrów) dostaje **oryginalną** siatkę i daje wagę dla każdego wierzchołka. Waga zmienia kolejność zapadania krawędzi w QEM (W08: „priorytet zapadania krawędzi… nauka który fragment wybrać”). Zapisany plik to sama uproszczona siatka, więc wagi nic nie kosztują.

- **Zgodność z poleceniem:** zostają kroki 1, 2 i 4 `decimate_mesh` (czyszczenie, cel 10% ścian, normalizacja do [-1,1]³). Krok 3 (QEM z trimesh) zastępujemy QEM z MeshLab (`pymeshlab`) z wagą dla każdego wierzchołka.
- **Trening:** zapadanie krawędzi nie jest różniczkowalne, więc sieć uczy się strategią ewolucyjną (OpenAI-ES, 500 generacji, populacja 32). Wariant wybraliśmy na siatkach tune (`orig-v1a`: wynik 0.878, `orig-v1b`: 0.906).
- **Strażnik:** koder ma oryginał, więc używa wyniku sieci tylko wtedy, gdy ani Chamfer, ani RMSE nie jest gorszy niż bez sieci.

| Metoda (zbiór testowy, średnia / mediana) | Compression ratio | Chamfer | RMSE angle (deg) |
|---|---:|---:|---:|
| `decimate_mesh` (QEM 10% z polecenia) | 5.48 / 6.09 | 292.6 / 31.8 | 57.2 / 52.2 |
| MeshLab QEM bez sieci | 9.22 / 9.30 | 55.9 / 13.6 | 53.1 / 43.2 |
| MeshLab QEM + sieć | 9.32 / 9.49 | 51.1 / 20.9 | 53.1 / 49.4 |
| MeshLab QEM + sieć + strażnik | 9.22 / 9.41 | 25.3 / 13.6 | 51.0 / 42.6 |

Większość przewagi nad `decimate_mesh` daje **sam MeshLab**: dochodzi do celu 10% ścian, a QEM z trimesh na wielu siatkach zatrzymuje się wcześniej. Wkład sieci to tylko różnica między dwoma ostatnimi wierszami a wierszem „bez sieci”. Bez strażnika sieć jest niepewna (`table_0490`: Chamfer 13.4 → 207.0). Ze strażnikiem średni Chamfer spada z 55.9 do 25.3, głównie dzięki `chair_0984` (332.9 → 92.0). Trening ES jest niestabilny (wynik tune skacze między 0.88 a 1.35), więc ten wynik traktujemy jako wstępny.

**Wrażliwość na platformę.** Kolejność zapadania krawędzi w QEM bardzo mocno zależy od małych różnic liczbowych. Ta sama sieć daje lokalnie (Windows) inne wyniki niż na Kaggle (Linux) na 2 z 10 siatek testowych: `desk_0255` (Chamfer 25.0 na Kaggle, 210.6 lokalnie) i `table_0490` (207.0 i 114.5). Lokalnie strażnik odrzuca sieć na `desk_0255`, więc średni Chamfer ze strażnikiem wynosi 31.7 (zamiast 25.3), a RMSE 52.1° (zamiast 51.0°). Dekompresja tego nie dotyczy, bo zapisany plik to gotowa siatka. Wyniki lokalne: `results/orig-v1ab/orig-v1a/final-local.csv`.

![Siatki testowe, MeshLab z siecią (1/2)](results/summary/test-meshes-meshlab-1.png)

![Siatki testowe, MeshLab z siecią (2/2)](results/summary/test-meshes-meshlab-2.png)

*Kolumny: oryginał, QEM 10% z polecenia (`decimate_mesh`), QEM z MeshLab bez sieci, QEM z MeshLab z wagami sieci i strażnikiem (uruchomienie lokalne). MeshLab dochodzi do 10% ścian i zachowuje np. nogi stołu `table_0490`, które `decimate_mesh` traci.*

## 6. Wnioski i ograniczenia

- **Sama siatka po QEM nie wystarcza.** Dekoder bez dodatkowej informacji (rundy 1–2) uczy się siatek treningowych na pamięć i nic nie poprawia. Dopiero kody z kodera (informacja z oryginału, 8 bajtów na wierzchołek) i losowe obroty w treningu dają poprawę na nowych siatkach.
- **Sieć pomaga tam, gdzie QEM niszczy kształt** (`desk_0255`, `toilet_0393`). Na siatkach, które QEM upraszcza dobrze, poprawa nie przewyższa kosztu kodów i strażnik zostawia QEM.
- **Sieć nie odtwarza usuniętych części.** Stół `table_0490` traci nogi już w QEM, a sieć tylko przesuwa istniejące wierzchołki, więc nóg nie odbuduje. Pomógłby tu inny podział (np. generowanie nowych wierzchołków w miejscach dużego błędu), ale to wykracza poza ten projekt.
- **Kątowe RMSE w dużej części nie zależy od metody.** Cienkie elementy z dwiema ścianami blisko siebie dają błędy ok. 180°, których nie usuwa ani przesuwanie wierzchołków, ani odwracanie ścian.
- **Średnia Chamfera zależy głównie od jednej siatki** (`table_0490`: 2293 z 2926 sumy), dlatego podajemy też medianę.
- **Mało danych:** 30 siatek treningowych. Losowe obroty, sieć lokalna i mały model (82 tys. parametrów) ograniczają przeuczenie, ale różnica między ziarnami (do 0.025 wyniku tune) jest tego samego rzędu co część porównań wariantów.

## Pliki

| Plik | Zawartość |
|---|---|
| `data.py` | pobranie danych, podział, `decimate_mesh` z polecenia, zapis PLY |
| `metrics.py` | stopień kompresji, Chamfer, `compute_normal_error` z polecenia, krzywa QEM |
| `model.py` | cechy wierzchołków, koder, dekoder |
| `training.py` | strata, trening, optymalizacja bez sieci, końcowa ewaluacja z orientacją i strażnikiem |
| `simplify.py` | sieć na oryginale: wagi wierzchołków dla QEM z MeshLab, trening ES, ewaluacja |
| `figures.py` | tabela z polecenia, rendery, wykres jakości |
| `jobs/` | joby Kaggle (jeden folder na job) |
| `results/` | małe wyniki: CSV, JSON |
| `WORKLOG.md` | lista jobów i dziennik pracy |
