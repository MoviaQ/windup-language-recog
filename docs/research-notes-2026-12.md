# Research: co dalej z modelem (grudzień 2026)

> Notatka wewnętrzna, nie jest częścią publikowanej dokumentacji.
> Przegląd badań 2023–2026 zestawiony z checkpointem v22. Nic z tego nie
> zostało jeszcze zmierzone na naszym modelu: liczby z literatury to wyniki
> innych zespołów, a każde „oczekiwane" zdanie jest hipotezą do sprawdzenia.

## 1. Wniosek

Zostały nam trzy problemy i żaden nie jest problemem rozmiaru modelu:

- **szum etykiet i zanieczyszczenie domen** w korpusie treningowym
  (angielski tekst wewnątrz `su`, `tl`, `sn`, `yo`, `ga` — stąd niska
  pewność dla `en`);
- **zmiana domeny** (FLORES to czysta proza, zgłoszenia i web już nie);
- **pary naprawdę nierozróżnialne** (`bs`/`hr`, `ms`/`id`, `nb`/`da`, `nn` vs `nb`).

Literatura 2025–2026 zbiega się do trzech dźwigni, w tej kolejności:
oczyścić lub przepisać etykiety nauczycielem, uczyć na miękkich celach
z dodatkiem kontrastowym, i mierzyć na benchmarku webowym zamiast FLORES.
Architektura jest na dalszym miejscu; dokładanie tych samych danych to
najsłabsza dźwignia.

## 2. Gdzie naprawdę jest v22

Fakty z `docs/experiments.md` i `docs/model-card.md`:

| Fakt | Wartość |
|---|---|
| Rozmiar / parametry | 8,7 MB, ok. 8,4 mln (99,7% to tablica 131 072 × 64) |
| FLORES devtest, pełne zdania | 99,27% trafności, 96,57% pokrycia, 99,995% precyzji odpowiedzi |
| FLORES devtest, ≤20 znaków | 91,24% trafności, 77,01% pokrycia |
| Public test (WiLI/MASSIVE) | 93,10% pokrycia, 99,77% precyzji |
| Public test, ≤3 słowa | 74,45% pokrycia |
| Pokrycie `en` (FLORES, pełne) | 64,7% |
| Pokrycie `ms` / `id` | 68,0% / 59,5% |
| Pokrycie `bs` / `hr` | 1,5% / 1,1% |
| Najczęstsze pomyłki | bs→hr 385, hr→bs 193, ms→id 85 |

Exp D (3× więcej danych) dał +1,86 pp na ≤20 znakach. Exp C pokazał, że
zmniejszanie tablicy kosztuje na krótkich tekstach, a zwiększenie liczby
kubełków pomaga na krótkich kosztem długich. Exp E pokazał, że polityka
pewności jest już blisko sufitu tego, co potrafi wyrazić jeden softmax.

Wniosek: łatwe zyski z wolumenu danych i kalibracji są w większości
wykorzystane. Została jakość danych i odporność na domenę.

## 3. Co mówi research

### 3.1 Zmiana domeny to prawdziwa bariera

**DIVERS-Bench** (Ojo, Kamel, Adelani, arXiv 2509.17768, wrzesień 2025)
sprawdza osiem systemów LID na FLORES, Bloom, TweetLID, SMOL i Common Voice.
Wszystkie sypią się poza domeną:

| Model | FLORES F1 | SMOL F1 | TweetLID F1 |
|---|---:|---:|---:|
| GlotLID | 93,3 | 64,6 | 71,8 |
| ConLID | 94,1 | 61,6 | 59,2 |
| fastText lid.176 | 85,6 | 42,4 | 71,1 |
| OpenLID | 86,8 | 46,1 | 67,2 |

Spadek o 30 punktów jest normalny. Nasze liczby z public testu i zgłoszeń
to mniejsza wersja tego samego zjawiska.

**CommonLID** (ACL 2026, `commoncrawl/CommonLID`, 109 odmian językowych,
ponad 350 tys. ręcznie oznaczonych linii z webu) pokazuje to samo na
ludzkich etykietach: najlepszy z ośmiu systemów ma **60,4 macro-F1** na
webie, przy 97–99 na FLORES i UDHR. Licencja jest **tylko do ewaluacji** —
nie wolno na tym trenować.

Ciekawy szczegół z ich budowy zbioru: przy czyszczeniu musieli odfiltrować
angielskie linie z korpusów innych języków, bo było ich „znacznie dużo".
To niezależne potwierdzenie naszego problemu z `en`.

**van der Goot, „Identifying Open Challenges in Language Identification"**
(ACL 2025) to najbardziej użyteczna praca benchmarkowa:

- zmiana domeny to najtrudniejszy wymiar, z dużą przewagą;
- liczba języków, skryptów i rodzin ma mały wpływ;
- 1000 przykładów na język i limit 100 znaków wystarczą do solidnego LID;
- większe modele wygrywają w domenie, **mniejsze są odporniejsze poza nią**.

Ten ostatni punkt jest dla nas ważny: mały model z haszowaniem to właściwa
rodzina dla tego produktu. Dźwignią jest cel uczenia i dane, nie skala.

### 3.2 Szum etykiet to pierwsza rzecz do naprawy

**GlotLID** (EMNLP 2023, v4 w 2024) opisuje dokładnie nasz tryb awarii:
„błędne metadane korpusu", „przeciekanie z języków wysokozasobowych",
„trudność w rozdzieleniu blisko spokrewnionych języków".

Ich reguła z v4 jest warta skopiowania: **etykieta zostaje tylko wtedy, gdy
działa na niezależnych benchmarkach**. Jeśli nie — jej dane są scalane z
etykietą, od której nie da się jej odróżnić, albo całość idzie do
`excluded/`. Tak zniknęło 179 etykiet z v3 (np. 27 odmian keczua scalono
do `que_Latn`).

**OpenLID-v3** (VarDial 2026, arXiv 2602.13139) zrobił to samo na kilku
grupach: 8 dialektów arabskiego scalili do `ara_Arab`, odmiany perskie do
`fas_Arab`, bambara i diula do jednej etykiety. Dodali też osobną klasę
`zxx_Zxxx` („to nie jest język") z danych GlotLID oznaczonych `und_*`
i `zxx_*`.

**CommonLID** i **„Quality at a Glance"** (Kreutzer et al., TACL 2022)
pokazują, że etykiety w dużych korpusach wielojęzycznych często nigdy nie
były weryfikowane: 87 z 205 zbadanych korpusów miało mniej niż 50%
użytecznych danych, 15 miało 0%.

**„Language ID in the Wild"** (Caswell et al., COLING 2020) to klasyczne
ostrzeżenie: 99% na zbalansowanym benchmarku nic nie znaczy na webie, bo
precyzja zależy od balansu klas. Ich dwie tanie metody nadal są aktualne:

- **spójność dokumentu** — klasyfikuj zdania, weź większość w dokumencie,
  zostaw tylko zdania zgodne z większością;
- **filtrowanie listą słów** — zostaw zdanie, jeśli zawiera choć jedno
  słowo charakterystyczne dla języka i nieobecne u większego sąsiada.

**Confident learning / cleanlab** to narzędzie do wersji nadzorowanej:
potrzebujesz prawdopodobieństw spoza próby dla każdego wiersza treningu,
a `find_label_issues` rankinguje prawdopodobne pomyłki.

### 3.3 Miękkie cele i destylacja

Destylacja mocnego nauczyciela do małego studenta o kształcie fastText jest
dobrze udokumentowana akurat dla LID:

- **ICASSP 2025, mowa**: destylacja zespołu nauczycieli 200M+ parametrów do
  studenta **poniżej 10% ich rozmiaru** pobiła nauczyciela 140M o **13%
  względnie**; z decoupled KD zysk sięgał **50% względnie** na językach
  trudnych i niskowolumenowych (FLEURS).
- Wyniki dla klasyfikacji tekstu w ogólności mówią to samo: miękkie etykiety
  z zespołu biją twarde, zwłaszcza na ogonie klas.

Nasz model to dosłownie architektura, której używają ConLID i fastText, więc
zamiana celu to mała zmiana w `train_model.py`: `CrossEntropyLoss` na twardych
celach plus człon KL do top-k prawdopodobieństw nauczyciela.

### 3.4 ConLID — co dokładnie zrobili

**ConLID** (Foroutan et al., EACL 2026, arXiv 2506.15304) dodaje nadzorowaną
kontrastywność (SCL) do zwykłej entropii krzyżowej:

- ten sam enkoder (n-gramy znakowe + słowa, średnia), potem głowica CE
  **i** głowica SCL na wektorze po poolingu;
- **pamięć podręczna (memory bank)**, bo partia treningowa nie pomieści
  2099 klas;
- trudne negatywy wybierane po tym samym skrypcie i tej samej domenie,
  z łagodzeniem warunków po kolei.

Wynik: **+3,23 pp poza domeną** dla języków niskowolumenowych, do **+5,4 pp**
dla języków z kilkoma domenami treningowymi.

**Najważniejszy szczegół z pełnego tekstu:** samo SCL **bez pamięci
podręcznej nie daje istotnej poprawy**. Dopiero memory bank (u nich 2048
przykładów, minimum 1024 negatywów w twardym wyborze) zmienia wynik.
Reszta hiperparametrów: temperatura 0,1, learning rate 1e-3, partia 128,
jedna epoka, Adam, 100 tys. wierszy na język.

To ważne, bo najłatwiej „dodać SCL" i zobaczyć brak efektu.

### 3.5 Trudne pary: co nie działa

Trzy wyniki są przeciwne oczywistym pomysłom:

- **OpenLID-v3** wytrenował **modele hierarchiczne** (najpierw grupa, potem
  język) dla grup skandynawskiej, BCMS, arabskiej i perskiej i **nie
  znalazł istotnej różnicy** na FLORES+ ani UDHR. Ich wniosek: model nie
  jest wysycony pojemnością, więc trzeba lepszych danych dla grupy.
- Ten sam zespół pokazał, że **ensemble** OpenLID-v3 z GlotLID podnosi
  precyzję, ale **obniża pokrycie** (na ich podzbiorze FastSpell: precyzja
  95,2 → 97,1, recall 90,3 → 87,8). To samo widzieliśmy w Exp E.
- **FastSpell** (LREC-COLING 2024) łączy fastText ze słownikami Hunspell
  jako drugą opinię. BCMS to nie rozwiązuje: F1 0,370 dla `bs`, 0,541 dla
  `hr`, 0,493 dla `sr`, przy 0,983 dla makrojęzyka `hbs`.

Twarda liczba z OpenLID-v3, która ucina dyskusję o `bs`: na tweetach
**precyzja dla bośniackiego wynosi 37,2%** przy progu 0,5 (recall 76,2%).
Nawet najlepszy system myli się tam w dwóch przypadkach na trzy. To nie
jest błąd naszego modelu, to granica danych.

### 3.6 Tekst romanizowany (ważne dla produktu)

**Benton et al., EMNLP 2025** pokazują, że dla języków normalnie pisanych
innym skryptem trening na **syntetycznych wariantach z naturalną zmiennością
pisowni** bije zarówno zebrany tekst romanizowany, jak i większy model:
F1 74,7 → 85,4 na samej syntetyce, 88,2 z oboma, na 20 językach Indii.

Jeśli użytkownicy piszą hindi/urdu/bengalski łacinką, nasz zestaw etykiet
nie ma na to odpowiedzi. To luka produktowa, nie tylko modelowa.

### 3.7 Tanie rzeczy

- **GlotScript** (LREC-COLING 2024, MIT, `pip install GlotScript`) zwraca
  rozkład skryptów ISO 15924 dla tekstu, wszystkie 161 skryptów Unicode.
  Działa deterministycznie i za darmo, zarówno do czyszczenia, jak i jako
  dodatkowa cecha.
- **Lingua** (Apache-2.0, 75 języków) ma dokładnie ten sam pomysł na cechy
  co my — n-gramy znakowe 1–5 — plus deterministyczny filtr skryptu przed
  modelem statystycznym i tryb wykrywania wielu języków. Dla niemieckiego
  raportują 74,2% na pojedynczych słowach, 99,7% na zdaniach. Dobry punkt
  odniesienia i kandydat na „drugą opinię" bez trenowania.
- **Model soups** (Wortsman et al., ICML 2022): uśrednianie wag kilku
  treningów z tego samego startu. Zero dodatkowego kosztu inferencji,
  w przeciwieństwie do zespołu logitów z v21.
- **LiteLID** (EMNLP 2026 Findings, arXiv 2609.05099): dodanie do treningu
  **pojedynczych słów** (rozbitych z pełnych zdań) poprawia predykcję
  krótkich fragmentów i **nie psuje długich**. U nich: 125 etykiet, dim 256,
  2 mln kubełków, n-gramy 2–5, lr 0,8, jedna epoka, słowa występujące
  częściej niż 1000 razy odrzucane z 50% szansą. Nasze 30% krótkich
  przykładów to prefiksy zdań, nie izolowane słowa — to inna rzecz.

## 4. Plan eksperymentów

Kolejność ma znaczenie: jedna zmiana na krok, mierzona przeciw poprzedniemu.
FLORES **dev** do wyboru checkpointu, devtest i nowe benchmarki tylko do
raportowania.

**Reguła seedów (dodana 2026-12-04).** Każdy dotychczasowy eksperyment to
jeden seed. McNemar i bootstrap mierzą szum próbki, nie treningu. Sama
przebudowa korpusu dała +0,07 pp na pełnych zdaniach bez zmiany kodu
(Exp F, A vs v22), więc efekty rzędu 0,1–0,3 pp wymagają **drugiego seeda
kontroli** (np. `--seed 43`) albo dwóch seedów wariantu. Bez tego nie
przypiszemy zysku zmianie, którą testujemy.

**Stan planu (2026-12-03):**

| Krok | Co to jest | Stan |
|---|---|---|
| E0.1 | audyt szumu etykiet | **wdrożone**: `tools/audit_label_noise.py`, `docs/label-noise-audit.md` |
| E0.2 | benchmark webowy (CommonLID, DIVERS-Bench) | **wdrożone 2026-12-08**: `tools/evaluate_commonlid.py`, Exp J: v23 95,65% trafności / 93,27% macro na 350 463 liniach, 57 etykiet (po poprawce aliasów makrojęzyków) |
| E0.3 | diagnostyka kolizji (częstościowa) | przeformułowane: diagnostyka pod E2.2, nie bramka E2.1 |
| E1.0 | izolowane słowa | **wdrożone i zmierzone**: +2,28 pp ≤20 vs kontrola, bez strat na długich; B bije v22 na każdym slice |
| E1.1 | czyszczenie etykiet regułami | **reguła wdrożona 2026-12-08** (`tools/clean_english.py`): 17 wierszy do usunięcia z próby 20 tys.; za mało, by ruszyć metryki |
| E1.2 | miękkie cele / destylacja | **sprawdzone 2026-12-09, odrzucone w tej konfiguracji** (Exp L): −0,19 pp pełne, −0,49 pp ≤20, istotnie gorzej na każdym slice; najlepsza epoka pierwsza |
| E1.3 | loss kontrastowy (ConLID) | **sprawdzone, odrzucone w tej konfiguracji**: −0,12 pp devtest, −0,17 pp public |
| E2.1 | 262k × 64 | pytanie otwarte; wymaga drugiego seeda kontroli |
| E2.2–E2.4 | osobne tablice, dane, romanizacja | **E2.2 odrzucone 2026-12-09** (Exp K): −0,06 pp pełne (p=0,014), wszędzie płasko lub gorzej, +25% parametrów embeddingu. E2.3: builder gotowy, ale po filtrze licencji prawie duplikuje `prepared_v3` |
| E3.1–E3.3 | seedy/soup, skrypt, spójność dokumentu | opisane; tanie |

E1.2 i E1.3 mają metodę, koszt i ryzyko, ale nie mają jeszcze specyfikacji
na poziomie kodu (które pliki, jakie flagi, jakie kryterium porażki).


### Etap 0 — diagnostyka (bez trenowania, ok. 1 dzień)

**E0.1 Audyt rozbieżności z nauczycielem.**
`tools/audit_label_noise.py` (wdrożone 2026-12-03, `docs/label-noise-audit.md`).
Oceń warstwową próbkę korpusu (np. 200 wierszy na język, 20 tys. wierszy)
GlotLID v4 i naszym v22, potem policz:

- ile wierszy nauczyciel widzi jako inną etykietę;
- ile z nich nauczyciel jest pewny (p > 0,9) i się nie zgadza;
- rozbicie na języki i skrypty.

To wejście do E1.1. Pierwszy przebieg (2026-12-03) na odbudowanym wycinku
12 języków × 300 wierszy z tych samych źródeł dał: 46,0% `agree`,
52,3% `uncertain`, 0,97% `disagree_ambiguous`, 0,61% `disagree_supported`,
0,08% `disagree_unsupported`. Niepewność szła za długością: 69% wierszy
≤20 znaków vs 41% >100. Pewne rozbieżności skupiły się w `sn` (6), `tl` (5)
i `ga` (3) i były angielskimi liniami newsowymi albo artefaktami Wikipedii
pod tymi etykietami. `ms`/`id` i `bs`/`hr` zniknęły do `disagree_ambiguous`
po zadeklarowaniu par. To wycinek, nie korpus v22 — `--cap 300` zmienia mix
domen, więc reguły E1.1 ustalać dopiero po audycie `data/prepared_v3/train.csv`.

**Audyt pełnego v3 (2026-12-04).** 20 000 wierszy (200/język): 73,89% agree,
25,30% uncertain, 0,36% supported, 0,31% unsupported, 0,13% ambiguous.
Pewność nauczyciela rośnie z długością: 56,6% dla ≤20 znaków, 84,0% dla >100.
Pewne rozbieżności to głównie bliskie języki: `sn`→`en` 10, `gl`→`pt` 3,
`lb`→`de` 3, `tn`→`en` 3, `tt`→`ru` 3, `yo`→`en` 3. Angielski jako pewna
odpowiedź nauczyciela: 31/20 000 (0,16%) — jest, ale mało. Największy
pojedynczy bucket: `bo`→`dzo_Tibt` 25 (12,5% tybetańskiego) — do weryfikacji
pełnym GlotLID, bo dzongkha i tybetański dzielą skrypt. Audyt wykrył też
błąd mapowania: `om`→tylko `hae_Latn`, a korpus jest głównie `gaz_Latn`;
`hy` brakowało `hyw_Armn`. Oba są makrojęzykami i już mają swoje odmiany —
wcześniejsze 76,5% „szumu" dla `om` to była mapa, nie dane.

Zastrzeżenie: nauczyciel nie jest prawdą, zwłaszcza na `bs`/`hr` i
`nb`/`nno`. Rozbieżność to **podejrzenie**, nie etykieta. Mapowanie
naszych kodów ISO 639-1 na etykiety 639-3 + skrypt trzeba opisać
i zacommitować, tak jak zrobiliście z lid218e.

**E0.2 Dodać benchmark webowy.**
CommonLID (licencja tylko do ewaluacji) ograniczony do naszych 100 kodów
plus zestawy DIVERS-Bench, których wolno użyć. Raportuj macro-F1 i F1 na
język, tym samym bootstrapem i testem McNemara, którego już używacie.
Bez tego nie odróżnimy poprawy od dopasowania do FLORES.

**E0.3 Diagnostyka kolizji (nie bramka dla E2.1).**
Przy 131k i 262k kubełków tablica jest przepełniona w obu wariantach, więc
spis nie rozstrzygnie, czy większa tablica pomoże — to pokaże dopiero trening.
E0.3 ma sens jako materiał do decyzji o E2.2, w trzech wymiarach:
kolizje **ważone częstością** cech (nie sama liczba), udział kolizji
słowo↔n-gram oraz czy zderzają się cechy odróżniające `bs` od `hr`.

### Etap 1 — jakość danych i cel (oczekiwane największe zyski)

**E1.0 Izolowane słowa (najtańsze).**
Wdrożone 2026-12-03: `train_model.py --word-row-share S` (oraz
`--word-row-min-chars`) dokłada po jednym izolowanym słowie dla losowego
udziału S wierszy treningu, zachowując etykietę. Walidacja nigdy nie jest
augmentowana, a klucz cache'u zawiera tę opcję. Mierz osobno na ≤20 znakach
i na >100 znakach — literatura mówi, że długie się nie pogorszą, ale to
trzeba potwierdzić u nas. Koszt: jeden retrain.

**Punkt odniesienia (zmierzony 2026-12-03, v22 bez zmian).**
FLORES dev, surowa trafność: pełne 99,25; ≤20 91,28; 21–50 98,33;
51–100 99,17; >100 99,34. Public test: surowa 98,00; pokrycie 93,10;
precyzja odpowiedzi 99,77; 409 błędów.

**Przebieg A/B.** Ten sam kod, dane i wybór epoki; jedyna różnica to
`--word-row-share`. A (kontrola) bez flagi, B (E1.0) z `--word-row-share 1.0`.
Udział 1.0 jest świadomy: LiteLID dokładał słowa na pełną skalę, a mniejszy
udział grozi fałszywym „brak efektu". Jeżeli 1.0 pogorszy >100 znaków,
następny przebieg to 0.3. Epoka wybierana na FLORES dev; devtest i public
test raportowane raz na checkpoint. Checkpointy treningowe nie mają polityki
akceptacji, więc porównujemy surową trafność, nie „accepted precision".

**Wynik (2026-12-04; pełny opis w `docs/experiments.md`, Exp F).**
B: best epoch 5, dev macro F1 97,48 (A: 96,87). FLORES devtest, B − A:
pełne −0,01 pp (p=0,72), ≤20 **+2,28 pp** (+2,14..+2,44; p=3e-206),
21–50 +0,14 (p=2e-5), 51–100 +0,02 (p=0,28), >100 −0,01 (p=0,69).
B − v22: pełne +0,07 (p=0,002), ≤20 +2,06, 21–50 +0,25, 51–100 +0,08,
>100 +0,07 — istotnie lepszy na każdym przedziale. Public test: A 98,04,
B 98,24 (377 więcej poprawnych), v22 98,00 surowo przy 93,10% pokrycia.
Koszt: +14,3 mln wierszy, epoka bez zmian (~17 min), RSS 3,8 GB. Jeden seed;
1.0 to jedyny testowany udział.

**Kalibracja kandydata.** int8 + polityka akceptacji (temperatura 0,944;
cross-fitting wybrał global+margin, inaczej niż v22). FLORES devtest:
≤20 znaków pokrycie **81,64%** przy precyzji 99,66% (v22: 77,01 / 99,50),
pełne 96,70 / 99,99 (v22: 96,57 / 99,995). Public test: 395 błędów przy
pokryciu 93,06% (v22: 409 przy 93,10%). Eksport `.npz` 8,3 MB, zgodny
z `.pt` na 300 tekstach (0 różnic).

**E1.1 Czyszczenie i przepisywanie etykiet nauczycielem.**
Na podstawie E0.1 zbuduj oczyszczony korpus według jawnych reguł:

- wyrzuć wiersze, gdzie nauczyciel jest pewny (p > 0,9), jego etykieta jest
  inna **i** nasz model też nie zgadza się z podaną etykietą;
- zostaw wiersze, gdzie nauczyciel i etykieta się zgadzają;
- niepewne rozbieżności zostaw, ale z mniejszą wagą;
- opcjonalnie dodaj top-1 nauczyciela jako drugi miękki cel.

Potem retrain konfiguracji Exp D bez innych zmian i porównanie na FLORES
dev, CommonLID i public test. Raportuj, ile wierszy usunęła każda reguła.

Ryzyko: nadmierne czyszczenie wytnie legalny kod mieszany i zapożyczenia,
a błędy nauczyciela (`nb`/`nno`) wejdą do naszego modelu. Przed commitem
obejrzyj ręcznie po 200 wierszy na język.

**E1.2 Destylacja na miękkich celach.**
Te same dane, nowy cel: `CE(twarda etykieta) + λ · KL(top-k nauczyciela ||
student)` z temperaturą. Nauczycielem może być GlotLID v4 ograniczony do
naszych 100 etykiet albo zespół 2–3 seedów naszego modelu (self-distillation,
styl „noisy student"). To zmiana z najmocniejszym dowodem w LID i zwykle
poprawia też kalibrację, co pomaga polityce akceptacji.

**E1.3 Nadzorowana kontrastywność (ConLID).**
Głowica SCL na wektorze po poolingu, **z pamięcią podręczną** i trudnymi
negatywami po skrypcie i domenie. Bez pamięci podręcznej efektu nie będzie
(tak wynika z ich ablacji), więc nie ma sensu liczyć na tanią wersję.
To największa zmiana kodu z trójki, więc dopiero po E1.1/E1.2, żeby efekt
dał się przypisać. Kryterium sukcesu to wynik poza domeną (CommonLID,
public test, zgłoszenia), nie FLORES.

**Wynik (2026-12-04, pełny opis w `docs/experiments.md`, Exp G).**
B + SCL (waga 1,0; τ 0,1; pamięć 2048; dim 64; lr 0,003): best epoch 5,
dev F1 97,43 (B: 97,48). Devtest C − B: pełne **−0,12 pp** (p=6e-8),
≤20 −0,06 (p=0,31), 21–50 −0,07 (p=0,036), 51–100 −0,12, >100 −0,11.
Public test: C 98,07% / 3662 błędy, B 98,24% / 3332. Żaden slice nie wygrywa.

### Lekcje z E1.3

1. **To nie był problem danych.** Korpus ma 150k wierszy na język i cztery
   domeny. Zysk ConLID pochodzi z języków ograniczonych do jednej domeny
   (często Biblii); u nas nie ma z czego go wyciągnąć.
2. **Cele konkurują o te same 64 wymiary.** SCL spada (0,98 → 0,91), ale CE
   rośnie (0,40 → 0,44). Klasyfikator oddaje trafność na rzecz klastrowania.
   ConLID trenuje enkoder 256-wymiarowy; przy 100 klasach i 64 wymiarach
   przestrzeń jest ciasna.
3. **Waga 1,0 przy lr 0,003 jest za mocna.** ConLID używał lr 1e-3 i jednej
   epoki. Nasz SCL ma gradient porównywalny z CE, więc nie jest dodatkiem,
   tylko drugim celem.
4. **Metryka wyboru nie była winna.** C przegrał wszędzie, także na public
   teście, więc nie jest to efekt „dev nie nagradza SCL".
5. **Wniosek na przyszłość:** jeśli wracamy do SCL, to jako osobny eksperyment
   ze `--embedding-dim 128` (lub 256) **albo** `--scl-weight 0.1`, jedna
   zmienna na raz. Taniej jest jednak szukać zysku w E1.2 (destylacja), bo
   E1.0 dało +2,28 pp, a E1.3 dało −0,12.

### Etap 2 — pojemność i cechy (dopiero po Etapie 1)

**E2.1 Więcej kubełków przy pełnej szerokości, w int8 — pytanie otwarte.**
Exp C testował 262k × **32** (8,41 mln parametrów, tyle samo co Exp A), na
`prepared_v2`, przed Exp D i E1.0. E2.1 to 262k × **64** (16,8 mln), czyli
inna hipoteza: spadek na długich mógł pochodzić z szerokości 32, nie z
liczby kubełków. Dlatego: przepis v23 + `--buckets 262144`, na
`prepared_v3`, plus drugi seed kontroli v23. Oceniać surowo **i** po int8
z kalibracją, bo produktem jest model skalibrowany. Int8 262k × 64 to
~17 MB (rachunek, nie pomiar).

**E2.2 Osobne tablice dla słów i n-gramów.**
Exp C już to oznaczył jako niesprawdzone: dziś hasz słowa i hasz n-gramu
znakowego dzielą jedną tablicę, więc się zderzają. Rozdziel je (albo przynajmniej
daj słowom własną przestrzeń nazw) i zmierz najpierw na ≤20 znakach.

**E2.3 Dane celowane na trudne pary — decyzja podjęta: NIE (2026-12-04).**
Produkt nie musi rozdzielać `bs` od `hr`. Zamiana `bs`↔`hr` jest wynikiem
grupowym, nie dwoma niezależnymi błędami; etykiety w API zostają bez zmian.
E2.3 (dane BCMS, licencja) schodzi z kolejki. Zostaje tanie zadanie:
raportować metrykę grupową `bs`+`hr` obok per-język.


`bs`/`hr` w FLORES to tłumaczenia tych samych zdań na dwie normy jednego
języka policentrycznego; sufit jest niski (lid218e: F1 0,596 dla `bs`,
0,734 dla `hr`). `nb`/`da` mają już 0,991, więc nie są słabym ogniwem.
Zanim wydamy czas i pieniądze na licencję: czy produkt **musi** odróżniać
`bs` od `hr`? Jeśli nie, wspólna grupa albo top-2 są tańsze niż dane.
Dopiero jeśli musi — OpenLID-v3 i FastSpell mają zestawy dla tych grup.
**Decyzja licencyjna przed użyciem**: OpenLID jest GPL-3.0, GlotLID jest
Apache-2.0 z notices, a destylacja nauczyciela do naszych wag może mieć
warunki do odnotowania w `MODEL_LICENSE.md`. To decyzja właściciela.

**E2.4 Augmentacja romanizacji (tylko jeśli produkt tego potrzebuje).**
Wygeneruj syntetyczne warianty łacińskie dla `hi`, `ur`, `bn`, `ta`, `te`,
`ml`, `kn`, `gu`, `pa`, `or`, `ne`, `si` ze zmiennością pisowni, jak
w Benton et al. Nie dodawaj nowej etykiety — naucz istniejącą rozpoznawać
zapis łaciński.

### Etap 3 — darmowe lub prawie darmowe

**E3.1 Trzy seedy + model soup.** Wytrenuj finalną konfigurację trzy razy,
uśrednij wagi, sprawdź, że wynik na dev jest nie gorszy niż najlepszy seed.
Daje to model z mniejszą wariancją i bez dodatkowego kosztu inferencji.
Przy okazji dostajecie liczbę wariancji seeda, której teraz brakuje w docs.

**E3.2 Cecha skryptu.** Dodaj jeden haszowany token skryptu (albo mały
wektor rozkładu skryptów) z GlotScript. Najtaniej pomaga na krótkich
tekstach i przy `ja`/`zh`; mierz osobno na ≤20 znakach i na CJK.

**E3.3 Spójność dokumentu.** Jeśli builder korpusu nadal ma dokument
źródłowy dla wiersza, zastosuj filtr większościowy Caswella. Tanio i celuje
dokładnie w szum webowy.

## 5. Czego nie robić

- **Modeli hierarchicznych dla `bs`/`hr`.** OpenLID-v3 sprawdził dokładnie
  to na tej samej grupie i nie dostał istotnej różnicy. Nasz wynik z marginesem
  w Exp E wskazuje w tę samą stronę.
- **Drugiego modelu w zespole.** Doświadczenie v21 i OpenLID-v3 pokazują
  precyzję w górę, pokrycie w dół i 2× koszt inferencji. Model soup daje
  większość redukcji wariancji za darmo.
- **Kolejnego 3× danych.** Exp D wybrał już zysk z wolumenu; sufit jest
  w domenie, a wolumen tego nie naprawia (van der Goot 2025, DIVERS-Bench).
- **Spell-checkera jako drugiej opinii (FastSpell).** BCMS się nie rozdziela
  (F1 0,37–0,54), a dochodzi ciężka zależność.
- **Trenowania na CommonLID.** Licencja jest tylko do ewaluacji.

## 6. Koszt i kolejność

| Krok | Obliczenia | Czas (4 rdzenie) | Główne ryzyko |
|---|---|---|---|
| E0.1 audyt | 20 tys. wierszy × 2 modele | poniżej 1 h | mapowanie 639-1 → 639-3 + skrypt |
| E0.2 benchmark | 100 tys. linii × 1 model | poniżej 1 h | licencja i przecięcie języków |
| E1.0 izolowane słowa | 3 epoki | ok. 2–3 h | może zaszkodzić długim tekstom |
| E1.1 czyszczenie + retrain | 3 epoki | ok. 2–3 h | nadczyszczenie, błąd nauczyciela |
| E1.2 miękkie cele | 3 epoki | ok. 2–3 h | najpierw trzeba zapisać prawdopodobieństwa |
| E1.3 SCL + pamięć | 3 epoki | ok. 3–4 h | nowy kod, pamięć podręczna |
| E2.1 / E2.2 | po 3 epoki | po 2–3 h | może wchodzić w interakcję z E1 |
| E3.1 seedy | 3 × 3 epoki | ok. 6–9 h | brak |

Przebieg nauczyciela po wszystkich 14,9 mln wierszy to jedyny duży job:
fastText na GlotLID v4 robi ok. 10 tys. linii/s na rdzeń (ok. 43 tys. z małym
modelem), więc pełny przebieg to 25–40 minut na jednym rdzeniu, mniej z
workerami. Prawdopodobieństwa top-k zapisz raz i użyj ich w E1.1 i E1.2.

## 7. Decyzje dla właściciela

1. **Licencje.** Czy możemy użyć GlotLID (Apache-2.0) jako nauczyciela do
   przepisywania/destylacji, a danych OpenLID-v3 (model GPL-3.0, dane
   otwarte) dla BCMS i norweskiego? To wpływa na `MODEL_LICENSE.md`
   i `THIRD_PARTY_NOTICES.md`.
2. **Zakres produktu dla romanizacji.** Czy użytkownicy piszą językami
   Indii łacinką? Jeśli tak, E2.4 idzie w górę.
3. **Polityka `bs`/`hr`.** Trzymamy dwie etykiety, które i tak są prawie
   zawsze wycofywane (pokrycie 1,5% i 1,1%), czy scalamy je w jedną
   i mówimy o tym wprost? Research mówi, że to decyzja o danych i produkcie,
   nie o modelu. Nie zmieniam tego sam.
4. **Polityka `nn`.** Exp E pokazał, że waga negatywów to decyzja produktowa.
   Miękkie cele z E1.2 pokażą nakładanie się `nb`/`nno` jeszcze wyraźniej,
   więc po E1.2 trzeba tę politykę sprawdzić ponownie.

## 8. Ryzyko: benchmark vs produkt

Publiczna wersja po angielsku z cytowaniami: `docs/evaluation-validity.md`.

Trzy rzeczy rosną w tym porządku i wszystkie dotyczą tego, że optymalizujemy
FLORES, a nie produkt:

1. **Devtest FLORES zużywa się na poziomie projektu.** A–G było na nim
   oceniane, a decyzja o v23 opierała się na devtest. To zamienia zbiór
   raportowy w pośredni zbiór selekcyjny. Do decyzji o kolejnym wydaniu
   potrzebny jest zbiór, którego nikt jeszcze nie oglądał.
2. **Slice ≤20 to nie prawdziwe krótkie teksty.** To prefiksy zdań FLORES
   ucięte do granicy słowa (`tools/evaluate_flores.py`). Prawdziwe wiadomości
   mają inne słownictwo, skróty i błędy.
3. **Jedyna ewaluacja produktowa to 84 tickety napisane przez AI i
   niezweryfikowane przez człowieka.** Przy 99,34% na pełnych zdaniach
   300–500 prawdziwych, oznaczonych zgłoszeń dałoby więcej informacji niż
   kolejne +0,2 pp na FLORES.

**Wniosek.** Przed E2.1 warto zebrać nowy, niezależny zbiór produktowy
(prawdziwe zgłoszenia, 300–500, ręcznie oznaczone) i trzymać go poza
selekcją. To nowa pozycja P1 w planie; jej koszt jest ludzki, nie obliczeniowy.

## 9. Zrewidowana kolejność (2026-12-04)

1. **Seed kontroli v23** (`--seed 43`, ~2 h) — daje wariancję między treningami,
   bez której nie ocenimy E2.1.
2. **E0.3 w wersji częstościowej** (diagnostyka, równolegle) — materiał pod E2.2.
3. **E2.1** (262k × 64) na dwóch seedach, surowo i po kalibracji.
4. **E1.2** (destylacja) — jawnie w kolejce jako tańsza dźwignia treści.
5. **`bs`/`hr`: zdecydowane** — produkt nie rozdziela; E2.3 zdjęte z kolejki,
   dodać metrykę grupową `bs`+`hr`.
6. **P1** (prawdziwe zgłoszenia) — niezależny zbiór do decyzji o wydaniu.

## 10. Źródła

Pełne teksty pobrane lokalnie Firecrawlem 2026-12-03 (HTML arXiv / GitHub):

- Ojo, Kamel, Adelani. *DIVERS-Bench*. arXiv 2509.17768, 2025.
- Ortiz Suarez et al. *CommonLID*. ACL 2026, arXiv 2601.18026;
  `huggingface.co/datasets/commoncrawl/CommonLID` (tylko ewaluacja).
- van der Goot. *Identifying Open Challenges in Language Identification*.
  ACL 2025, `aclanthology.org/2025.acl-long.891`.
- Foroutan, Saydaliev, Kim, Bosselut. *ConLID*. EACL 2026,
  arXiv 2506.15304; `github.com/epfl-nlp/ConLID`.
- Kargaran, Imani, Yvon, Schütze. *GlotLID*. Findings of EMNLP 2023,
  arXiv 2310.16248; reguła selekcji etykiet: `languages-v4.md` w repo.
- Fedorova et al. *OpenLID-v3*. VarDial 2026, arXiv 2602.13139;
  `github.com/hplt-project/openlid`.
- Radoła et al. *Improving LID for Code-Switched Utterances with ILP*
  (LiteLID). Findings of EMNLP 2026, arXiv 2609.05099.
- Bañón et al. *FastSpell*. LREC-COLING 2024,
  `aclanthology.org/2024.lrec-main.626`.
- Benton, Gutkin, Kirov, Roark. *Improving Informally Romanized Language
  Identification*. EMNLP 2025, `aclanthology.org/2025.emnlp-main.117`.
- Caswell et al. *Language ID in the Wild*. COLING 2020,
  `aclanthology.org/2020.coling-main.579`.
- Kreutzer et al. *Quality at a Glance*. TACL 2022, arXiv 2103.12028.
- Kargaran, Yvon, Schütze. *GlotScript*. LREC-COLING 2024, arXiv 2309.13320.
- ICASSP 2025. *Knowledge distillation from ensemble for LID*,
  DOI 10.1109/ICASSP49660.2025.10887729.
- Wortsman et al. *Model soups*. ICML 2022,
  `proceedings.mlr.press/v162/wortsman22a`.
- Northcutt et al. *Confident Learning*; `docs.cleanlab.ai`.
- Pemistahl. *Lingua* (75 języków, n-gramy 1–5 + filtr skryptu), Apache-2.0.
