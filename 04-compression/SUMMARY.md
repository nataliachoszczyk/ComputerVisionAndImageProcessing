# Projekt 4: Kompresja siatek 3D (SIGK)

**Autor:** Mikołaj Rowicki

Sieć neuronowa pomaga skompresować siatkę trójkątów. Koder upraszcza siatkę skryptem QEM z polecenia, dzieli każdy trójkąt na 4 i zapisuje dla każdego wierzchołka krótki kod (8 bajtów). Dekoder odtwarza z tego siatkę: przesuwa wierzchołki tak, żeby była bliżej oryginału. Pomysł pochodzi z metody Neural Progressive Meshes z wykładu W08 (slajdy 34–41). Wyniki porównujemy z `decimate_mesh` z polecenia trzema metrykami: stopniem kompresji, odległością Chamfera i kątowym RMSE normalnych.

## Wynik

*Do uzupełnienia po treningu końcowym (`final-v1`).*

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

1. `decimate_mesh` z polecenia do 2.5% ścian (wariant B) albo 10% (wariant A).
2. Orientacja każdej ściany według najbliższych ścian oryginału (0 dodatkowych bajtów).
3. W wariancie B: podział każdego trójkąta na 4 (nowe wierzchołki w środkach krawędzi).
4. **Koder** (sieć) dla każdego wierzchołka czyta 32 najbliższe punkty oryginału (przesunięcia i normalne) przez MLP z max-poolingiem, potem 2 warstwy przekazywania wiadomości po krawędziach siatki. Stan każdego wierzchołka trafia (średnia ważona) do jego „rodziców” w zapisanej siatce. Wynik to 8 liczb z [−1, 1] na wierzchołek zapisanej siatki, kwantyzowanych do 8 bitów.
5. Zapis: binarny PLY siatki bazowej z kodami jako dodatkowymi polami `char` wierzchołków, plus 1 bajt decyzji strażnika (punkt 7).

**Dekompresja (bez oryginału):**

6. **Dekoder** dzieli trójkąty jak w kroku 3, liczy cechy wierzchołków z samej siatki (normalna, wektor do średniej sąsiadów, średnia długość krawędzi, rozrzut normalnych ścian, stopień, flaga nowego wierzchołka) i dokleja kod (średnia kodów rodziców). 3 warstwy przekazywania wiadomości dają przesunięcie każdego wierzchołka, ograniczone przez `tanh` do 0.1.
7. **Strażnik:** koder sprawdza na oryginale, czy wynik sieci jest lepszy niż sama siatka bazowa (średnia z ilorazów Chamfera i RMSE < 1). Jeśli nie, wynikiem jest siatka bazowa bez podziału.

**Trening:** strata = Chamfer (średnia) + 0.05 × kąt² między normalnymi najbliższych punktów, w obie strony, bez par z kątem powyżej 90° + 0.1 × różnica przesunięć sąsiednich wierzchołków. Losowy obrót każdej siatki w każdym kroku. AdamW (lr 10⁻³, spadek kosinusowy), 4 siatki na krok, 4096 punktów na siatkę. Wybór punktu kontrolnego na 10 siatkach tune. Kaggle, Tesla T4.

## 4. Eksperymenty

Wszystkie liczby to średnie na 10 siatkach tune, jako iloraz do siatki bazowej bez sieci (mniej niż 1 = lepiej). Wynik to średnia ilorazu Chamfera i ilorazu kąta. Szczegóły i wszystkie joby: `WORKLOG.md`.

| Runda | Co sprawdzaliśmy | Najlepszy wynik | Wniosek |
|---|---|---:|---|
| 1 (`gnn-v1`, `diag-v1`) | sam dekoder, bez kodów | 1.00 (start) | Sieć uczy się 30 siatek treningowych na pamięć (Chamfer na treningu 0.81), na tune nic nie poprawia. Kąt rośnie nawet na treningu. Sama siatka po QEM nie mówi, gdzie były utracone szczegóły. |
| 2 (`enc-v2`) | koder z kodami, strata kąta² | 1.00 (start) | Kody nic nie zmieniają: dekoder nadal uczy się na pamięć (z kodami i bez Chamfer na treningu 0.55). |
| 3 (`enc-v3`) | obroty, strata kąta bez par > 90°, rozmiar kodu | **0.857** (8 kodów) | Obroty i cięcie straty na 90° są konieczne. Kody pomagają: 0 kodów 0.987, 2 kody 0.950, 8 kodów 0.857. Wariant A nie poprawia QEM. |
| 4 (`enc-v4`) | 16 kodów, większa sieć, 32 punkty, 40 000 kroków, ziarno | 0.849 (32 punkty) | 8 kodów to najlepszy kompromis. Różnica między ziarnami ok. 0.01. |
| 5 (`enc-v5`) | waga i kierunek straty kątowej | 0.856 | Strata kąta w obie strony poprawia kąt (0.932 → 0.911) przy tym samym wyniku. |

*Do uzupełnienia: `final-v1`, `enc-v6ab` (strata płaskości), `enc-v4ab` (wariant A z 8 kodami).*

## 5. Wyniki na zbiorze testowym

*Do uzupełnienia po treningu końcowym: tabela z polecenia, rendery siatek testowych, wykres jakości względem stopnia kompresji.*

## 6. Wnioski i ograniczenia

*Do uzupełnienia.*

## Pliki

| Plik | Zawartość |
|---|---|
| `data.py` | pobranie danych, podział, `decimate_mesh` z polecenia, zapis PLY |
| `metrics.py` | stopień kompresji, Chamfer, `compute_normal_error` z polecenia, krzywa QEM |
| `model.py` | cechy wierzchołków, koder, dekoder |
| `training.py` | strata, trening, optymalizacja bez sieci, końcowa ewaluacja z orientacją i strażnikiem |
| `figures.py` | tabela z polecenia, rendery, wykres jakości |
| `jobs/` | joby Kaggle (jeden folder na job) |
| `results/` | małe wyniki: CSV, JSON |
| `WORKLOG.md` | lista jobów i dziennik pracy |
