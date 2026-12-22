# Projekt 5: Animacja stickmana modelem dyfuzyjnym (SIGK)

**Autorzy:** Natalia Choszczyk, Mikołaj Rowicki

Model dyfuzyjny generuje animację stickmana na podstawie tekstu użytkownika. Obsługiwane są dwa ruchy: chód (*walk*) i skok (*jump*). Animacja ma 48 klatek i 15 stawów w 3D, czyli tensor [48, 15, 3]. Wyniki oceniamy miarami z polecenia: FMD, MPJPE i wariancją między próbkami.

## 1. Dane

**Źródło:** CMU Motion Capture w formacie BVH (repozytorium `una-dinosauria/cmu-mocap`), odczyt biblioteką `bvhio`.

**Etykiety** pochodzą z opisów w arkuszu Excela zbioru, tak jak każe polecenie:

- nagranie jest chodem albo skokiem, gdy jego opis zawiera słowo „walk” albo „jump”;
- odrzucamy nagrania z drugą czynnością (np. „run jump”, „walk jump”, „stairs”), bo ich etykieta nie jest jednoznaczna;
- wynik to 533 nagrania chodu i 113 nagrań skoku. Po usunięciu duplikatów zostaje 99 nagrań skoku 18 osób.

**Przetwarzanie** (`data.py`):

- **Stawy:** 15 stawów z polecenia, w jego kolejności. Oś Z skierowana w górę, jak w kodzie rysowania z polecenia. Jednostka to metr.
- **Klatki:** 24 kl./s. Każde nagranie dzielimy na okna po 48 klatek, czyli 2 s.
- **Normalizacja:** w pierwszej klatce okna osoba jest zwrócona w kierunku +X, a średnie położenie miednicy jest w punkcie (0, 0, 0).
- **Filtr ruchu:**
  - okno chodu musi mieć co najmniej 0.5 m drogi miednicy;
  - okno skoku musi mieć fazę lotu, czyli przyspieszenie tułowia w pionie poniżej −6 m/s².
- **Błędy zbioru, które poprawiamy:**
  - klatka 0 każdego pliku to T-poza, więc ją usuwamy;
  - osoby 74, 75, 77, 141 i 143 mają 60 kl./s, choć pliki podają 120 kl./s;
  - osoby 102, 103 i 105 są kopiami osób 78, 93 i 91, więc zostawiamy jedną kopię.

**Podział według osób:**

| Część | Osoby |
|---|---:|
| trening | 13 ze skokami, 53 z chodem |
| test | 5 ze skokami, 7 z chodem |

## 2. Miary

Polecenie nie podaje szczegółów miar, dlatego przyjęliśmy poniższe definicje.

- **FMD:** odległość Frécheta między rozkładami cech. Cechy to 32 liczby z autoenkodera ruchów (konwolucje 1D w czasie), który trenuje tylko na zbiorze treningowym. Wszystkie modele używają tego samego pliku autoenkodera (job `train-v1ab`). Przy 91 skokach testowych kowariancja większej liczby cech nie byłaby wiarygodna.
- **MPJPE:** generowany ruch nie ma swojego wzorca. Dlatego dla każdego prawdziwego ruchu testowego szukamy najbliższego z 500 wygenerowanych i liczymy średni błąd stawu w mm. Wartość zależy od liczby próbek, więc zawsze jest ich 500.
- **Var:** wariancja między 500 wygenerowanymi ruchami, średnia po klatkach, stawach i osiach, w cm². Duża wartość oznacza różnorodny („kreatywny”) model. Powinna być podobna do wariancji danych, nie jak największa.

## 3. Model

**Dyfuzja** (`model.py`):

- DDPM (*Denoising Diffusion Probabilistic Model*) ze 100 krokami i kosinusowym harmonogramem szumu;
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

## 4. Eksperymenty

Każdy wariant zmienia jedną rzecz względem modelu bazowego `train-v2a`, a warianty `v3c`–`v3f` względem `train-v2e`. Sprawdzamy:

- **Seed** (`v3g`, `v3a`): ten sam trening z innym losowym startem. Pokazuje, jak bardzo wynik zależy od przypadku.
- **Strata prędkości** (`v2b`): model bazowy ma karę za błędną zmianę położenia stawów między klatkami. Ten wariant jej nie ma.
- **Strata długości kości** (`v2c`, `v3d`): dodatkowa kara, gdy długości kości różnią się od prawdziwych. Waga określa siłę kary.
- **Liczba okien skoku** (`v2d`): model bazowy wycina z nagrań skoku okno co 2 klatki, a ten wariant co 12 klatek. Nagrania są te same, ale przykładów jest mniej.
- **Wielkość ciała** (`v2e`, `v3a`, `v3b`): w treningu losowo powiększamy lub zmniejszamy cały ruch, aby dane były bardziej różnorodne.
- **Przewidywanie szumu** (`v2f`): sieć przewiduje dodany szum, a nie czysty ruch. Strata to wtedy tylko MSE na szumie, bez straty prędkości.
- **Wielkość sieci** (`v2g`, `v2h`, `v3f`): mniejszy lub większy transformer. W tabeli podajemy szerokość × liczbę warstw i liczbę parametrów.
- **Dropout** (`v3c`): w treningu losowo wyłączamy 30% neuronów zamiast 10%, aby sieć nie uczyła się przykładów na pamięć.
- **Kroki dyfuzji** (`v3e`): model usuwa szum w 1000 małych kroków zamiast w 100.

Ocena na osobach *tune*, czyli 5 osobach z części treningowej, których te modele nie widziały: średnia z 3 losowań, guidance 1 (job `evaluate-v1`). Ostatnia kolumna to miara wyboru modelu: FMD podzielone przez FMD prawdziwych ruchów treningowych, średnia z chodu i skoku.

| Wariant | Zmiana | FMD walk ↓ | FMD jump ↓ | MPJPE walk [mm] ↓ | MPJPE jump [mm] ↓ | FMD / FMD `train` ↓ |
|---|---|---:|---:|---:|---:|---:|
| prawdziwe ruchy `train` | – | 6.2 | 70.7 | 145.1 | 234.1 | 1.00 |
| `train-v2a` | bazowy | 6.5 | 74.0 | 144.5 | 236.1 | 1.05 |
| `train-v3g` | bazowy, seed 1 | 6.6 | 73.6 | 146.3 | 238.0 | 1.06 |
| `train-v2b` | bez straty prędkości | 6.5 | 73.4 | 144.1 | 237.5 | 1.05 |
| `train-v2c` | strata długości kości (waga 100) | 7.0 | 76.2 | 147.5 | 237.9 | 1.11 |
| `train-v2d` | okna skoku co 12 klatek zamiast co 2 (397 zamiast 2323) | 6.6 | 73.2 | 147.1 | 237.7 | 1.05 |
| **`train-v2e`** | **wielkość ciała ±10% (wybrany)** | **6.8** | **71.6** | **145.6** | **235.8** | **1.06** |
| `train-v3a` | wielkość ciała ±10%, seed 1 | 6.8 | 70.5 | 144.0 | 239.7 | 1.05 |
| `train-v3b` | wielkość ciała ±20% | 8.2 | 64.5 | 147.4 | 236.4 | 1.12 |
| `train-v2f` | sieć przewiduje szum | 7.6 | 89.6 | 158.9 | 240.3 | 1.24 |
| `train-v2g` | mały model (128 × 4, 0.8 mln) | 6.8 | 75.3 | 154.0 | 237.0 | 1.08 |
| `train-v2h` | duży model (384 × 8, 14.5 mln) | 6.5 | 74.3 | 145.0 | 236.9 | 1.05 |
| `train-v3c` | `v2e` + dropout 0.3 | 7.1 | 70.4 | 148.3 | 242.6 | 1.07 |
| `train-v3d` | `v2e` + strata długości kości (waga 30) | 7.1 | 73.4 | 145.4 | 236.9 | 1.09 |
| `train-v3e` | `v2e` + 1000 kroków dyfuzji | 6.8 | 70.0 | 147.4 | 239.7 | 1.04 |
| `train-v3f` | `v2e` + duży model | 6.4 | 71.8 | 144.3 | 236.1 | 1.03 |

↓ – im mniej, tym lepiej. W tej tabeli dotyczy to wszystkich miar.

![Krzywe uczenia](results/summary/curves.png)

*FMD na osobach tune w czasie treningu (jedno losowanie).*

Wnioski:

- **Dobre modele są prawie równe.** Ich FMD jest bliskie FMD prawdziwych ruchów innych osób, a część różnic to przypadek: sama zmiana seeda zmienia wynik o 1–2%.
- **Sieć powinna przewidywać czysty ruch, a nie szum.** Wariant z szumem (`v2f`) jest wyraźnie najgorszy: FMD skoku to 90, a 30% jego „skoków” nie odrywa się od ziemi.
- **Losowa wielkość ciała ±10%** trochę poprawia skoki. Przy ±20% skoki są jeszcze lepsze, ale chód jest gorszy.
- **Mały model** jest gorszy. **Duży model** i **1000 kroków dyfuzji** dają bardzo mały zysk, a trening trwa 2 razy dłużej albo generacja 10 razy dłużej.
- **Strata długości kości** daje stabilniejsze kości, ale gorsze FMD.
- **Strata prędkości**, **więcej okien skoku** i **większe guidance** nie dają wyraźnej poprawy.

## 5. Wynik

### 5.1. Wyniki miar na zbiorze testowym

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

Model jest na poziomie prawdziwych ruchów innych osób. Dla skoku FMD i MPJPE są nawet niższe niż dla prawdziwych ruchów. Przy 91 skokach testowych miary nie odróżniają więc modelu od danych.

### 5.2. Przykłady

**Zbiór treningowy: chód**

![Chód ze zbioru treningowego](results/train-examples/real-walk.gif)

**Zbiór treningowy: skok**

![Skok ze zbioru treningowego](results/train-examples/real-jump.gif)

**Model: chód**

![Wygenerowany chód](results/figures-v2/examples-walk.gif)

**Model: skok**

![Wygenerowany skok](results/figures-v2/examples-jump.gif)

## 6. Wnioski

- Model dyfuzyjny z transformerem generuje chody i skoki z tekstu. Wyniki miar są na poziomie prawdziwych ruchów innych osób.
- 97% wygenerowanych chodów rzeczywiście się przemieszcza, a 96% skoków odrywa się od ziemi. Model nie kopiuje treningu: jego ruchy różnią się od najbliższego ruchu treningowego średnio o ok. 7 cm na staw.
- Najważniejsza decyzja to przewidywanie czystego ruchu zamiast szumu. Pozostałe zmiany dają efekty bliskie różnicy między seedami.
- Losowa wielkość ciała poprawia skoki, których jest mało. Przy zbyt dużej zmianie pogarsza jednak chód.
- Mały zbiór skoków (99 nagrań, 18 osób) ogranicza zarówno model, jak i dokładność ocen. Bez kilku losowań i oceny prawdziwych ruchów nie da się poprawnie odczytać wyników.

