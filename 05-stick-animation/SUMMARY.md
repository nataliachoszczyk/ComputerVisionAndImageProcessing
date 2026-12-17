# Projekt 5: Animacja stickmana modelem dyfuzyjnym (SIGK)

**Autorzy:** Natalia Choszczyk, Mikołaj Rowicki

Model dyfuzyjny generuje animację stickmana na podstawie tekstu użytkownika. Obsługiwane są dwa ruchy: chód (*walk*) i skok (*jump*). Animacja ma 48 klatek i 15 stawów w 3D, czyli tensor [48, 15, 3]. Wyniki oceniamy miarami z polecenia: FMD, MPJPE i wariancją między próbkami.

## Wynik

Model końcowy `final-v1a`, zbiór testowy (9 osób, których nie ma w treningu). Wartości to średnia ± odchylenie standardowe z 3 losowań po 500 animacji (job `test-v1`).

| Ruch | FMD ↓ | MPJPE [mm] ↓ | Var [cm²] |
|---|---:|---:|---:|
| walk | 5.6 ± 0.4 | 152.8 ± 0.5 | 400.7 ± 10.2 |
| jump | 14.8 ± 0.2 | 229.7 ± 3.1 | 462.3 ± 12.7 |

Punkt odniesienia: te same miary dla 500 prawdziwych ruchów ze zbioru treningowego, czyli innych osób.

| Ruch | FMD | MPJPE [mm] | Var [cm²] |
|---|---:|---:|---:|
| walk | 5.0 | 148.7 | 437.9 |
| jump | 18.5 | 236.9 | 475.0 |

Model jest na poziomie prawdziwych ruchów innych osób. Dla skoku FMD i MPJPE są nawet niższe niż dla prawdziwych ruchów. Przy 91 skokach testowych miary nie odróżniają więc modelu od danych (sekcja 5).

![Wygenerowane skoki](results/test-v1/figures/generated-jump.gif)

![Wygenerowane chody](results/test-v1/figures/generated-walk.gif)

*Po 3 wygenerowane skoki i chody modelu końcowego. Pojedyncze klatki są w plikach PNG w `results/test-v1/figures/`.*

## 1. Dane

**Źródło:** CMU Motion Capture w formacie BVH (repozytorium `una-dinosauria/cmu-mocap`), odczyt biblioteką `bvhio`.

**Etykiety** pochodzą z opisów w arkuszu Excela zbioru, tak jak każe polecenie:

- nagranie jest chodem albo skokiem, gdy jego opis zawiera słowo „walk” albo „jump”;
- odrzucamy nagrania z drugą czynnością (np. „run jump”, „walk jump”, „stairs”), bo ich etykieta nie jest jednoznaczna;
- wynik to 533 nagrania chodu i 113 nagrań skoku. Po usunięciu duplikatów zostaje 99 nagrań skoku 18 osób.

**Przetwarzanie** (`data.py`):

- **Stawy:** 15 stawów z polecenia, w jego kolejności. Oś Z skierowana w górę, jak w kodzie rysowania z polecenia. Jednostka to metr.
- **Klatki:** 24 kl./s, czyli 48 klatek to 2 s. Okna zaczynają się co 12 klatek.
- **Normalizacja:** w pierwszej klatce okna osoba jest zwrócona w kierunku +X, a średnie położenie miednicy jest w punkcie (0, 0, 0).
- **Filtr ruchu:**
  - okno chodu musi mieć co najmniej 0.5 m drogi miednicy;
  - okno skoku musi mieć fazę lotu, czyli przyspieszenie tułowia w pionie poniżej −6 m/s².
- **Błędy zbioru, które poprawiamy:**
  - klatka 0 każdego pliku to T-poza, więc ją usuwamy;
  - osoby 74, 75, 77, 141 i 143 mają 60 kl./s, choć pliki podają 120 kl./s;
  - osoby 102, 103 i 105 są kopiami osób 78, 93 i 91, więc zostawiamy jedną kopię.

**Podział według osób:**

| Część | Osoby | Okna chodu | Okna skoku |
|---|---:|---:|---:|
| trening | 13 ze skokami, 53 z chodem | 12 074 | 2 323 (397 co 12 klatek) |
| test | 5 ze skokami, 7 z chodem | 942 | 91 |

Skoków jest mało, dlatego okna skoku w treningu zaczynają się co 2 klatki (job `data-v2`). Okna testowe zaczynają się co 12 klatek.

**Zbiór *tune*:** osoby 16, 81, 85, 124 i 131 (63 skoki i 238 chodów) są częścią treningu. Na nich wybieramy ustawienia, więc zbiór testowy nie wpływa na żadną decyzję. Model końcowy trenuje na wszystkich osobach treningowych.

![Prawdziwe skoki testowe](results/test-v1/figures/real-jump.gif)

*Prawdziwe skoki ze zbioru testowego, do porównania z animacjami modelu.*

## 2. Model

**Dyfuzja** (`model.py`):

- DDPM ze 100 krokami i kosinusowym harmonogramem szumu;
- sieć przewiduje czysty ruch, a nie szum;
- cechy ruchu: położenie miednicy i pozostałe stawy względem miednicy, znormalizowane średnią i odchyleniem każdej cechy.

**Sieć:** transformer (6 warstw, szerokość 256, 4.9 mln parametrów). Ma jeden token na każdą klatkę i jeden token z krokiem dyfuzji i etykietą ruchu.

**Tekst:** program szuka w tekście słowa „walk” albo „jump” i daje sieci etykietę. Tekst bez tych słów albo z oboma słowami daje komunikat błędu. Model językowy nie jest potrzebny, bo są tylko dwa ruchy.

**Trening** (`training.py`):

- strata MSE na położeniach + MSE na prędkościach (różnica sąsiednich klatek);
- w każdej paczce połowa to chody i połowa to skoki, bo skoków jest 5 razy mniej;
- augmentacja:
  - odbicie lewa–prawa;
  - losowa wielkość ciała ±10%;
- 10% przykładów bez etykiety, co pozwala użyć *classifier-free guidance*;
- AdamW (lr 2·10⁻⁴), EMA wag (0.999), mieszana precyzja, paczka 256, 40 000 kroków;
- czas: 45 min na Tesla T4.

**Generacja z tekstu:**

```bash
python training.py "a person jumps" --model model.pt --output animation.gif
```

Plik `model.pt` modelu `final-v1a` jest w wynikach joba Kaggle `sigk-p5-final-v1`. Rysowanie animacji (`visualization.py`) używa połączeń stawów i ustawień osi z kodu polecenia.

## 3. Miary

Polecenie nie podaje szczegółów miar, dlatego przyjęliśmy poniższe definicje.

- **FMD:** odległość Frécheta między rozkładami cech. Cechy to 32 liczby z autoenkodera ruchów (konwolucje 1D w czasie), który trenuje tylko na zbiorze treningowym. Wszystkie modele używają tego samego pliku autoenkodera (job `train-v1ab`). Przy 91 skokach testowych kowariancja większej liczby cech nie byłaby wiarygodna.
- **MPJPE:** generowany ruch nie ma swojego wzorca. Dlatego dla każdego prawdziwego ruchu testowego szukamy najbliższego z 500 wygenerowanych i liczymy średni błąd stawu w mm. Wartość zależy od liczby próbek, więc zawsze jest ich 500.
- **Var:** wariancja między 500 wygenerowanymi ruchami, średnia po klatkach, stawach i osiach, w cm². Duża wartość oznacza różnorodny („kreatywny”) model. Powinna być podobna do wariancji danych, nie jak największa.

Dodatkowe sprawdzenia, których miary z polecenia nie pokazują:

- **ruch:** udział animacji, które spełniają filtr ruchu z sekcji 1;
- **kości:** zmiana długości kości w czasie [mm], bo prawdziwy szkielet ma stałe długości;
- **przyspieszenie:** średnie przyspieszenie stawów [m/s²], bo drgania je zwiększają;
- **odległość od treningu:** średni błąd stawu do najbliższego ruchu treningowego lub jego odbicia [mm]. Wartość bliska 0 oznacza kopię.

## 4. Eksperymenty

Każdy wariant zmienia jedną rzecz względem modelu bazowego `train-v2a`. Ocena na osobach *tune*: średnia z 3 losowań, guidance 1 (job `evaluate-v1`). Ostatnia kolumna to miara wyboru modelu: FMD podzielone przez FMD prawdziwych ruchów treningowych, średnia z chodu i skoku.

| Wariant | Zmiana | FMD walk | FMD jump | MPJPE walk | MPJPE jump | FMD / FMD `train` |
|---|---|---:|---:|---:|---:|---:|
| prawdziwe ruchy `train` | – | 6.2 | 70.7 | 145.1 | 234.1 | 1.00 |
| `train-v2a` | bazowy | 6.5 | 74.0 | 144.5 | 236.1 | 1.05 |
| `train-v3g` | bazowy, seed 1 | 6.6 | 73.6 | 146.3 | 238.0 | 1.06 |
| `train-v2b` | bez straty prędkości | 6.5 | 73.4 | 144.1 | 237.5 | 1.05 |
| `train-v2c` | strata długości kości (waga 100) | 7.0 | 76.2 | 147.5 | 237.9 | 1.11 |
| `train-v2d` | okna skoku co 12 klatek (397 zamiast 2323) | 6.6 | 73.2 | 147.1 | 237.7 | 1.05 |
| `train-v2e` | wielkość ciała ±10% | 6.8 | 71.6 | 145.6 | 235.8 | 1.06 |
| `train-v3a` | wielkość ciała ±10%, seed 1 | 6.8 | 70.5 | 144.0 | 239.7 | 1.05 |
| `train-v3b` | wielkość ciała ±20% | 8.2 | 64.5 | 147.4 | 236.4 | 1.12 |
| `train-v2f` | sieć przewiduje szum | 7.6 | 89.6 | 158.9 | 240.3 | 1.24 |
| `train-v2g` | mały model (128 × 4, 0.8 mln) | 6.8 | 75.3 | 154.0 | 237.0 | 1.08 |
| `train-v2h` | duży model (384 × 8, 14.5 mln) | 6.5 | 74.3 | 145.0 | 236.9 | 1.05 |
| `train-v3c` | `v2e` + dropout 0.3 | 7.1 | 70.4 | 148.3 | 242.6 | 1.07 |
| `train-v3d` | `v2e` + strata długości kości (waga 30) | 7.1 | 73.4 | 145.4 | 236.9 | 1.09 |
| `train-v3e` | `v2e` + 1000 kroków dyfuzji | 6.8 | 70.0 | 147.4 | 239.7 | 1.04 |
| `train-v3f` | `v2e` + duży model | 6.4 | 71.8 | 144.3 | 236.1 | 1.03 |

![Krzywe uczenia](results/summary/curves.png)

*FMD na osobach tune w czasie treningu (jedno losowanie).*

Wnioski:

- **Różnica między osobami jest większa niż różnica między modelami.** FMD skoku osób *tune* wynosi ok. 70 także dla prawdziwych ruchów innych osób. Dobre modele są 2–6% od tego poziomu, a różnica między dwoma seedami to ok. 2%.
- **Przewidywanie czystego ruchu jest dużo lepsze niż przewidywanie szumu.** Wariant `v2f` ma najgorsze FMD skoku (90). Jego wariancja jest 2–3 razy za mała, a tylko 70% jego „skoków” ma fazę lotu.
- **Wielkość ciała** zmienia FMD skoku: ±10% daje −3 (w obu seedach), a ±20% daje −10. Przy ±20% chód jest jednak gorszy.
- **Mały model** jest gorszy. **Duży model** i **1000 kroków dyfuzji** dają mniej niż różnica między seedami, a trenują się 2 razy dłużej albo generują 10 razy wolniej.
- **Strata długości kości** zmniejsza zmianę długości kości o połowę (ok. 2.1 → 1.2 mm), ale pogarsza FMD.
- **Strata prędkości** i **gęstsze okna skoku** nie zmieniają wyniku więcej niż szum.
- **Guidance 1.5 i 2.5** zwiększa wariancję o 10–25%. Miara wyboru zmienia się mniej niż różnica między seedami.

**Wybór modelu.** Regułę zapisaliśmy przed wynikami testowymi: najniższa miara wyboru, a przy różnicy mniejszej niż różnica między seedami prostszy model. Model końcowy to więc model bazowy z losową wielkością ciała ±10% i guidance 1. Trenuje on na wszystkich osobach treningowych (job `final-v1`).

## 5. Wyniki na zbiorze testowym i sprawdzenia

Średnia ± odchylenie z 3 losowań (job `test-v1`). `final-v1b` (duży model) i `final-v1c` (seed 1) pokazują rozrzut wyników. `train-v1a` i `train-v1b` to pierwsze modele: bez gęstszych okien skoku i bez zmiany wielkości ciała, bez mieszanej precyzji, ok. 48 600 kroków.

| Model | FMD walk | FMD jump | MPJPE walk | MPJPE jump | Var walk | Var jump |
|---|---:|---:|---:|---:|---:|---:|
| prawdziwe ruchy `train` | 5.0 | 18.5 | 148.7 | 236.9 | 437.9 | 475.0 |
| prawdziwe ruchy testowe | – | – | – | – | 552.8 | 683.0 |
| **`final-v1a`** | **5.6 ± 0.4** | **14.8 ± 0.2** | **152.8 ± 0.5** | **229.7 ± 3.1** | **400.7 ± 10.2** | **462.3 ± 12.7** |
| `final-v1b` | 5.8 ± 0.5 | 14.2 ± 0.2 | 149.9 ± 2.2 | 229.5 ± 4.7 | 414.5 ± 15.0 | 479.9 ± 14.5 |
| `final-v1c` | 5.4 ± 0.4 | 15.7 ± 1.2 | 151.2 ± 1.5 | 230.3 ± 4.1 | 408.5 ± 16.1 | 458.9 ± 18.3 |
| `train-v1a` | 5.5 ± 0.5 | 15.0 ± 0.4 | 151.9 ± 2.3 | 230.1 ± 2.8 | 381.6 ± 5.7 | 447.5 ± 10.4 |
| `train-v1b` | 5.6 ± 0.6 | 14.9 ± 0.8 | 151.6 ± 2.0 | 230.1 ± 3.3 | 397.9 ± 7.0 | 464.1 ± 16.2 |

| Model | Ruch walk / jump | Kości [mm] walk / jump | Przyspieszenie [m/s²] walk / jump | Odległość od treningu [mm] walk / jump |
|---|---:|---:|---:|---:|
| prawdziwe ruchy testowe | 100% / 100% | 0.87 / 1.03 | 4.6 / 10.0 | 114 / 208 |
| `final-v1a` | 97% / 96% | 2.3 / 2.9 | 2.3 / 8.2 | 74 / 73 |

- **Na zbiorze testowym wszystkie modele są równe w granicach szumu.** Na osobach *tune* też były blisko siebie. Ze względu na mały zbiór testowy nie można wskazać lepszego modelu.
- **Ruchy są poprawne.** 97% chodów ma drogę ≥ 0.5 m, a 96% skoków ma fazę lotu. Długość kości zmienia się średnio o 2–3 mm, czego nie widać na animacji.
- **Ruchy są gładsze od prawdziwych** (mniejsze przyspieszenie). Model nie dodaje drgań, ale też nie odtwarza drobnych ruchów.
- **Model nie kopiuje treningu, ale tworzy jego wariacje.** Wygenerowany ruch jest średnio 7 cm od najbliższego ruchu treningowego, a prawdziwy ruch nowej osoby 11–21 cm.
- **Wariancja** jest bliska wariancji ruchów treningowych (400 wobec 438, 462 wobec 475). Ruchy testowe mają większą wariancję, bo osoby testowe mają inne style ruchu.

**Ograniczenia miar:**

- **FMD skoku** liczymy z 91 ruchów 5 osób, więc dużą część wartości daje różnica między osobami. Prawdziwe ruchy treningowe mają FMD 18.5, czyli gorsze od modelu.
- **MPJPE** ocenia tylko, czy któryś z 500 ruchów jest blisko ruchu testowego. Nie ocenia jakości pozostałych ruchów i maleje z liczbą próbek.
- **Var** nagradza także chaotyczne ruchy. Model `v2f` ze zbyt małą wariancją jest gorszy, ale model z bardzo dużą wariancją też nie byłby dobry. Dlatego porównujemy ją z wariancją danych.

## 6. Wnioski

- Model dyfuzyjny z transformerem generuje poprawne chody i skoki z tekstu. Wyniki miar są na poziomie prawdziwych ruchów innych osób.
- Najważniejsza decyzja to przewidywanie czystego ruchu zamiast szumu. Pozostałe zmiany dają efekty bliskie różnicy między seedami.
- Losowa wielkość ciała poprawia skoki, których jest mało. Przy zbyt dużej zmianie pogarsza jednak chód.
- Mały zbiór skoków (99 nagrań, 18 osób) ogranicza zarówno model, jak i dokładność ocen. Bez kilku losowań i oceny prawdziwych ruchów nie da się poprawnie odczytać wyników.

## Pliki

- `data.py`: wybór nagrań, odczyt BVH, okna [48, 15, 3], podział na trening, *tune* i test.
- `model.py`: transformer i model dyfuzyjny, etykieta z tekstu.
- `training.py`: trening, ocena, rysunki i generacja z tekstu (wiersz poleceń).
- `metrics.py`: FMD z autoenkoderem, MPJPE, Var i sprawdzenia.
- `visualization.py`: rysowanie stickmana z kodu polecenia.
- `experiments.ipynb`: wszystkie wyniki i rysunki.
- `jobs/`: joby Kaggle, `results/`: małe wyniki jobów, `WORKLOG.md`: historia pracy.
