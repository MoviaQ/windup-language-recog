# Strumień 1: systemy LID, narzędzia i benchmarki (stan 2023-2026)

Data zestawienia: 2026-12-09. Wszystkie liczby pochodzą z dokumentów wymienionych w sekcji 5; tagi `[S#]` wskazują źródło. Rozróżniam **zmierzone** (liczba z publikacji) od **spekulacji** (wyraźnie oznaczonej).

Uwaga o metrykach: liczby `macro-F1`, `micro-F1` i `accuracy` nie są wymienne, a różne papiery normalizują etykiety inaczej (ISO 639-1 vs 639-3, z skryptem lub bez). Tam, gdzie to ważne, podaję, co dokładnie mierzono.

## 1. Najważniejsze wnioski

1. **LID nie jest rozwiązany poza czystym tekstem.** GlotLID v4, najlepszy z ośmiu modeli testowanych w CommonLID, osiąga 60,4 macro-F1 na CommonLID (ręcznie oznaczony web, 109 odmian językowych) i 94,2 na FLORES+ `[S23]`. Ta sama kolejność w DIVERS-Bench: GlotLID 93,3 F1 na FLORES, 64,6 na SMOL, 71,8 na TweetLID `[S22]`.
2. **fastText lid.176 pozostaje szybkim punktem odniesienia, ale ma tylko 176 języków i 126 MB (wersja lekka: 917 kB)** `[S7]`. Na FLORES w DIVERS-Bench ma 85,6 F1 `[S22]`, a w CommonLID 80,3 macro-F1 (92,2 na 182 pokrytych językach) `[S23]`.
3. **Największy postęp 2024-2026 to kuratorstwo etykiet i trening na krótkich fragmentach, nie nowa architektura.** GlotLID v4 ma 2060 etykiet: 179 etykiet v3 usunięto, 137 dodano; trening przycina linię do losowego fragmentu 5-40 znaków z p=0,15 i normalizuje linię z p=0,15 `[S1]`.
4. **OpenLID-v3 (VarDial 2026) pokazał, że FLORES i UDHR nie mierzą różnicy między bliskimi językami.** Na norweskim: GlotLID Bokmål F1 79,07 vs OpenLID-v3 71,90; ensemble z GlotLID podniósł precyzję, ale obciął pokrycie `[S6]`.
5. **Krótkie teksty to główna oś porażki.** LiteLID (125 języków łacińskich, fastText dim 256, 2M kubełków) poprawił F1 o 0,14 pp na sekwencjach 6-10 znaków samym dodaniem izolowanych słów do treningu `[S11]`. GlotLID v4 zrobił to samo przez losowe fragmenty (random spans) `[S1]`. TinyLD przekracza 95% przy ~24 znakach, langdetect i CLD dopiero przy ~48 `[S14]`.
6. **Pewność fastText/GlotLID nie jest wiarygodnym progiem.** SLIDE: nie ma jednego progu, który konsekwentnie poprawia wyniki; najlepiej używać tych modeli jako single-label `[S25]`. Google wprost deprecjonuje pola `confidence` i `isReliable` w detect API v2 `[S18]`.
7. **Code-switching: pełne trafienie jest bliskie zeru.** Najlepszy wynik full match to 16,0 (OpenLID na eu-es); większość par ma <1 `[S22]`. Modele z softmaxem nie są do tego zbudowane.
8. **Blisko spokrewnione języki wciąż przegrywają.** AWS wprost wymienia id/ms oraz bs/hr/sr jako trudne `[S20]`; OpenLID-v3 mierzy norweski `[S6]`; SLIDE mierzy skandynawskie: GlotLID exact-match 93,4 vs SLIDE-base 96,4 `[S25]`.
9. **Klasa „to nie język / nie wiem" (zxx/und) staje się standardem.** GlotLID ma etykiety `zxx` i `und`, OpenLID-v3 dodał `zxx_Zxxx`, CLD3 zwraca `und`, lingua zwraca `None` `[S1, S6, S9, S12]`.
10. **Dla nas: architektura nie jest wąskim gardłem.** CLD3 to ta sama rodzina co nasz model (hashowane n-gramy → średnia → warstwa ReLU → softmax) i obsługuje 107 języków `[S9]`; GlotLID v4 small ma 131 MB przy 2060 etykietach `[S1]`. Wąskim gardłem są dane, etykiety i odporność na długość/domenę `[S24, S25]`.

## 2. Szczegóły

### 2.1 fastText lid.176 i NLLB lid218e

fastText udostępnia dwa modele 176 języków: `lid.176.bin` (126 MB, nieco dokładniejszy) i `lid.176.ftz` (917 kB, skwantyzowany). Trening: Wikipedia, Tatoeba, SETimes; licencja modeli CC-BY-SA 3.0 `[S7]`. Architektura to płytki klasyfikator liniowy na uśrednionych embeddingach słów i n-gramów znakowych - bez warstwy „nieznany język": model zawsze zwróci jedną z 176 etykiet.

`lid218e.bin` z projektu NLLB ma 218 etykiet w formacie ISO 639-3 + skrypt (np. `eng_Latn`), waży 1,2 GB (dokładnie 1 176 355 829 B) i jest na licencji CC-BY-NC-4.0 `[S7, S8]`. Karta na HF mówi o wykrywaniu 217 języków - rozbieżność z nazwą „218" i dokumentacją fastText `[S7, S8]`. W papierze NLLB model osiągnął micro-F1 99,4 / 98,8 / 98,5 na przecięciu 51 / 78 / 95 etykiet z CLD3, LangId i LangDetect; FPR 0,0084 / 0,0133 / 0,0134; dla porównania CLD3: 98,2 / 97,7 / 97,0, LangId: 98,6 / 92,0 / 75,8, LangDetect: 97,3 / 64,4 / 53,1 `[S8]`. Niezależna ewaluacja CommonLID daje temu samemu modelowi tylko 80,3 macro-F1 na FLORES+ (92,2 na 182 pokrytych językach) `[S23]` - różnica wynika z micro vs macro i z normalizacji etykiet (sekcja 4).

### 2.2 GlotLID (v1 → v4)

- **v1** (EMNLP 2023): 1665 języków, korpus GlotLID-C 1832 języków, przewaga nad CLD3, FT176, OpenLID i NLLB przy bilansie F1/FPR `[S2]`.
- **v2**: 1802 kody ISO 639-3 (1847 z skryptem); dla 1626 języków F1 0,996 i FPR 0,0002 na teście własnym `[S1]`.
- **v3** (NeurIPS 2024): 2114 etykiet z skryptem (2102 łącznie), usunięcie makrojęzyków, dodanie serii `zxx`/`und` `[S1, S3]`.
- **v4** (stan obecny): 2060 etykiet (1900 kodów ISO 639-3 + serie `zxx`/`und`), 783 MB (782 808 607 B; w naszych notatkach 747 to MiB), softmax, dim 96, 2M kubełków, n-gramy znakowe 2-5, wordNgrams 1, 2 epoki, lr 0,8, minCount 20 000, upsample korpusu alpha 0,3 `[S1]`.

Kluczowa zmiana v4: etykieta zostaje tylko wtedy, gdy działa na niezależnych benchmarkach; inaczej jej dane są scalane z etykietą nierozróżnialną albo przenoszone do `excluded/`. Przykład: 27 odmian keczua scalono do `que_Latn` `[S1]`. Model `v4_small` ma dim 16 i hierarchical softmax, 131 MB, jest ~4× szybszy (ok. 43 tys. linii/s vs 10 tys.) i mniej dokładny głównie między bliskimi językami; `v4.ftz` ma 101 MB (99,8% tych samych top-1), `v4_small.ftz` 35 MB (99,5%) `[S1]`.

Metodologia GlotLID: F1 i FPR zamiast accuracy, bo klasy są niezbalansowane; FPR rzędu 1% przy częstości bazowej 1% daje korpus w połowie zaszumiony `[S2]`.

### 2.3 OpenLID (v1 → v3)

- **v1** (ACL 2023): fastText na ręcznie audytowanym, otwartym zbiorze 201 języków; macro-F1 0,93 i FPR 0,033 na FLORES-200* `[S4]`.
- **v2**: 200 odmian, licencja GPL-3.0; fastText dim 256, bucket 1M, n-gramy 2-5, wordNgrams 1, softmax, 2 epoki, lr 0,8, minCount 1000 `[S5]`.
- **v3** (VarDial 2026): 194 języki + klasa `zxx_Zxxx`, GPL-3.0 `[S6]`. Zmiany: dodano `frp_Latn`, `lat_Latn`, `srp_Latn`; scalono dialekty arabskie do `ara_Arab`, perskie do `fas_Arab`, `dyu` do `bam`; dodano dane GlotLID i Wikipedii. Autorzy pokazują, że połowa „bośniackiego" w HPLT 3.0 to serbski zapisany łaciną, a 31% próbek „occitan" w UDHR OpenLID-v2 klasyfikował jako liguryjski `[S6]`.

W niezależnych testach: FLORES+ macro-F1 83,5 (90,4 na 193 pokrytych) `[S23]`; DIVERS-Bench: FLORES 86,8, SMOL 46,1, TweetLID 67,2 `[S22]`.

### 2.4 ConLID, LiteLID, UniLID, MixLID

**ConLID** (EACL 2026): supervised contrastive learning + CE, hard negative mining z informacją o domenie; 2099 języków; +3,2 pp na danych out-of-domain dla języków niskoresursowych i +5,4 pp dla języków z różnymi domenami `[S10]`. Model na HF ma 0,3 mld parametrów i 1,15 GB (safetensors), licencja MIT `[S13]`. W DIVERS-Bench ConLID prowadzi na FLORES (94,1), ale spada do 61,6 na SMOL i 59,2 na TweetLID `[S22]` - widać, że „OOD" w treningu nie usuwa problemu domeny.

**LiteLID** (2026): reprodukcja GlotLID na 125 językach łacińskich, fastText dim 256, 2M kubełków, n-gramy 2-5, trening na zdaniach i na słowach wyciętych ze zdań. Dodał 1 mln przykładów słownych na język. Efekt: o 0,14 pp wyższy F1 niż GlotLID na sekwencjach 6-10 znaków, bez różnicy na dłuższych `[S11]`. Co ciekawe, `model_v2.ftz` waży 2,31 GB `[S11]` - mniej etykiet nie znaczy mniej parametrów.

**ILP4LID** (Findings EMNLP 2026): MaskLID sformułowany jako Integer Linear Program; exact match na code-switchingu wzrósł z 0,54 do 0,71 dzięki lepszemu backbone'owi (LiteLID-v2) i ograniczeniom interpretowalnym `[S11]`.

**UniLID** (2026): generatywne podejście - dla każdego języka szacowana jest unigramowa dystrybucja tokenów (UnigramLM), predykcja to argmax prawdopodobieństwa. Osiąga 69% przy 5 oznaczonych próbkach na język i 89% przy 25; nowe języki można dodawać bez retreningu `[S27]`.

**MixLID** (2026): token-level LID na 111 kombinacji język-skrypt, backbone mmBERT-small, 114-klasowa głowa. Na ACS: 93,23% accuracy i 88,78 macro-F1; na CodeMixBench: 94,50 i 87,29 `[S28]`.

**Romanizacja** (EMNLP 2025): dla tekstów w nieformalnej łacinie (np. hindi/urdu) najlepsze wyniki daje syntetyzowanie wariantów pisowni przez modele romanizacji i trening lekkich modeli liniowych, a nie większych transformerów; najlepszy system obniżył błąd o ponad 60% względem poprzedniego SOTA `[S29]`.

### 2.5 CLD3 / gcld3

CLD3 to model neuronowy Google'a na 107 języków: n-gramy znakowe hashowane do małego zakresu ID, ułamki wystąpień, embeddingi, średnia ważona, konkatenacja, warstwa ReLU i softmax `[S9]`. To niemal nasz przepis. Licencja Apache-2.0; repozytorium zarchiwizowane w 2023 (ostatni push 2023-05-24) `[S9]`. Pythonowe bindowanie `gcld3` zwraca m.in. `probability` i `is_reliable`; w przykładowych wynikach pojawia się też etykieta `und` `[S9]`. W 2026 pojawił się fork `cld3-py` 3.1.0 z wheelami dla Pythona 3.10-3.14 `[S9]`.

Wyniki: CommonLID FLORES+ 28,1 macro-F1 łącznie (71,5 na 78 pokrytych językach), CommonLID 34,3 / 66,2 `[S23]`; przepustowość ok. 2026 próbek/s `[S23]`.

### 2.6 lingua, whatlang, tinyld, franc, langdetect, langid.py

- **lingua** (Rust + Python): 75 języków, Naive Bayes + reguły, bez sieci neuronowych i słowników; wykrywa też języki w tekście mieszanym; zwraca `None`, gdy nie jest pewna. Licencja Apache-2.0, wersja 1.8.0 z 2026-03-09 `[S12]`. Przykład niemieckiego: 89,23% średnio, 73,9% dla pojedynczych słów. Tryb wysokiej dokładności jest wolny: 3,12 s vs 2,04 s (tryb niskiej dokładności) na 3000 tekstów × 75 języków; w trybie niskiej dokładności trafność dla <120 znaków mocno spada `[S12]`.
- **whatlang** (Rust): 70 języków, model trigramowy, rozpoznaje skrypt, zwraca `confidence` i `is_reliable`; licencja MIT; pochodny od franc `[S13]`. W benchmarkach wolniejszy od Whichlang i CLD2 `[S13]`.
- **tinyld** (JS): 62 języki (24 w wersji web), MIT, 580 kB (light 68 kB, heavy 2 MB) `[S14]`. Na własnym benchmarku 98,52% (64 języki); próg 95% osiąga przy ~24 znakach, langdetect i CLD przy ~48 `[S14]`.
- **franc** (JS): dystrybucja trigramów, MIT; 187 języków (`franc`), 82 (`franc-min`), 403 (`franc-all`) wg benchmarku TinyLD; tam 74,26% / 70,39% / 66,71% `[S14]`. W CommonLID: FLORES+ 61,9 / 80,4, CommonLID 39,3 / 61,3 `[S23]`.
- **langdetect** (Python): port Google language-detection, 55 języków, MIT `[S15]`. **Wynik jest niedeterministyczny** dla krótkich/niejednoznacznych tekstów, dopóki nie ustawi się `DetectorFactory.seed = 0` `[S15]`.
- **langid.py**: 97 języków, licencja BSD, jeden plik `.py`, multinomial Naive Bayes na n-gramach bajtowych z selekcją cech po information gain; obsługuje ograniczenie zbioru etykiet i serwer WSGI `[S16]`. W papierze z 2012: 0,886-0,992 accuracy w zależności od zbioru `[S16]`.

W publicznym harnessie Omneity (normalizacja do ISO 639-3 + skrypt, jeden wynik na model × benchmark): CommonLID macro-F1 - GlotLID 0,663, CLD2 0,563, NLLB 0,544, OpenLID-v2 0,529, fastText-176 0,446, franc 0,391, langid 0,349, langdetect 0,270 `[S26]`. Te same modele na FLORES devtest: GlotLID 0,955, OpenLID-v2 0,851, NLLB 0,832, franc-all 0,603, CLD2 0,520, fastText-176 0,375, langid 0,283, langdetect 0,152 `[S26]`.

### 2.7 LibreTranslate

LibreTranslate (AGPL-3.0) wystawia `POST /detect` zwracające listę `{language, confidence}` z confidence w skali 0-100 `[S17]`. W kodzie `detect.py`: `langdetect` z `seed = 0`; dla tekstów krótszych niż 20 znaków używany jest `lexilang`; gdy langdetect zawiedzie, zwracany jest `en` z confidence 0 `[S17]`. To konkretny przykład produktu MT, który dla bardzo krótkich tekstów po cichu zakłada angielski.

### 2.8 Chmura: Google, Azure, AWS, DeepL

- **Google Cloud Translation**: `detectLanguage` (v2/v3) zwraca język i confidence; dokumentacja v2 mówi, że `isReliable` i `confidence` są przestarzałe i nie należy na nich opierać decyzji `[S18]`.
- **Azure**: Translator `/detect` zwraca `language`, `score`, `alternatives[]`, `isTranslationSupported`, `isTransliterationSupported`; limit 100 elementów i 50 tys. znaków; dłuższy tekst = lepsza detekcja `[S19]`. Language Detection obsługuje ponad 100 języków w podstawowym skrypcie, wykrywa skrypt dla wejść ≥12 znaków i zwraca `unknown`, gdy język nie jest rozpoznany `[S19]`.
- **AWS Comprehend**: `DetectDominantLanguage` wymaga min. 20 znaków, przyjmuje do 100 KB, obsługuje ~100 języków i zwraca wynik pewności dla każdego języka; nie obsługuje detekcji fonetycznej i może mylić id/ms oraz bs/hr/sr `[S20]`.
- **DeepL**: nie ma osobnego publicznego endpointu detekcji w tłumaczeniu - gdy pominie się `source_lang`, język jest wykrywany, a odpowiedź zawiera `detected_source_language`; istnieje też osobne **beta** API „Detect Language" (opt-in), które zwraca `detection_status` (`success`, `insufficient_confidence`, `no_language_detected`) `[S21]`.
- Dla żadnego z tych produktów nie znalazłem publicznej architektury ani rozmiaru modelu `[S18-S21]`.

### 2.9 Benchmarki i ich krytyka

**DIVERS-Bench** (2025): 8 modeli LID na 5 monolingwalnych zbiorach (FLORES, Bloom, TweetLID, SMOL, Common Voice) i 10 parach code-switching `[S22]`. Główne liczby (macro-F1, pełny zbiór etykiet): GlotLID 93,3/90,3/71,8/69,3/64,6 (FLORES/Bloom/TweetLID/CV/SMOL), ConLID 94,1/87,2/59,2/84,3/61,6, fastText 85,6/70,5/71,1/72,7/42,4, OpenLID 86,8/70,5/67,2/71,3/46,1 `[S22]`. Na code-switchingu full match: maksimum 16,0 (OpenLID, eu-es), większość par <1 `[S22]`.

**CommonLID** (ACL 2026): 373 230 ręcznie oznaczonych linii webu, 109 odmian językowych (78 klas ma ≥100 linii), średnia długość 215,5 znaku, 80+ anotatorów `[S23]`. Wyniki macro-F1 (cały zbiór / tylko pokryte języki): GlotLID 60,4 / 68,6 (96 języków), fastText 49,3 / 72,6 (74), OpenLID-v2 47,4 / 68,0 (76), CLD3 34,3 / 66,2 (55), franc 39,3 / 61,3 (70); na FLORES+ GlotLID 94,2 / 96,5 (204) `[S23]`. Na wspólnych 76 językach: GlotLID 91,6 F1, CLD2 84,7, OpenLID 78,5, fastText 77,7, CLD3 61,6 `[S23]`. GPT-5 osiąga 70,3 F1 tam, gdzie GlotLID 90,0 `[S23]`.

**SLIDE** (2025): wieloetykietowy benchmark skandynawski (nb/nn/da/sv + „other"). Exact-match: SLIDE-base 96,4, GlotLID 93,4, NLLB-218 91,6, OpenLID 90,2, fastText-176 77,7 `[S25]`. Czas: GlotLID 0,51 ms/próbka, fastText 0,01 ms, SLIDE-base 38,41 ms `[S25]`. Wniosek autorów: confidence scores są niewiarygodne i nie ma progu, który konsekwentnie poprawia wyniki `[S25]`.

**van der Goot, ACL 2025**: systematyczny benchmark 5 architektur (Textcat, NB, fastText, LSTM, GLOT500). Najtrudniejsza jest zmiana domeny; liczba języków, skryptów i rodzin ma mały wpływ; 1000 instancji na język i max 100 znaków wystarcza do solidnego LID; mniejsze modele są bardziej odporne poza domeną; finalny model na 2034 językach osiągnął 94,41% `[S24]`.

## 3. Co z tego wynika dla naszego projektu

Kolejność wg zysku do kosztu. Każdy eksperyment ma kryterium porażki, żeby nie zostać z niejednoznacznym wynikiem.

**E1. Zewnętrzna ewaluacja webowa (CommonLID + podzbiór DIVERS-Bench).** Koszt: 1-2 dni, zero treningu. Uruchomić v23 na CommonLID, zmapować etykiety do naszych 100 kodów, policzyć macro-F1 i pokrycie na wspólnych językach oraz precyzję przy naszym progu akceptacji, z podziałem na długość. Oczekiwany efekt (spekulacja): spadek rzędu 30 pp względem FLORES, podobny do GlotLID `[S22, S23]`; różnica do GlotLID pokaże, czy jesteśmy w tej samej klasie. Ryzyko: licencja CommonLID na HF to „other" `[S23]` - przed użyciem przeczytać warunki; może być za mało wspólnych języków. Kryterium porażki: <30 wspólnych języków albo różnica między modelami mniejsza niż szum.

**E2. Krzywe reliability dla par bs/hr, ms/id, nb/nn + próg per para.** Koszt: godziny. Na istniejących predykcjach sprawdzić, czy dla pary trafność istotnie spada wraz z marginesem top1-top2. Jeśli tak, dopasować osobny margin floor dla pary; jeśli nie, próg nic nie da i trzeba scalić etykiety albo dobrać dane. Oczekiwany efekt (spekulacja): przy małym marginesie trafność ~50%, czyli próg może zamienić błędy w `und` bez straty pokrycia na łatwych przykładach. Ryzyko: mało przykładów (nb/nn w FLORES). Kryterium porażki: brak separacji krzywej od płaskiej.

**E3. Augmentacja treningu krótkimi fragmentami i normalizowanymi liniami (jak GlotLID v4).** Koszt: jeden trening. W każdym przykładzie z p=0,15 przyciąć do losowych 5-40 znaków, z p=0,15 znormalizować (lowercase, bez interpunkcji i cyfr), zachowując oryginał. Oczekiwany efekt: +1-2 pp na ≤20 znakach - poprzednio 3× więcej danych dało +1,86 pp, a augmentacja jest znacznie tańsza niż 3× danych. Ryzyko: pogorszenie długich tekstów i kalibracji. Pomiar: FLORES ≤20 / 21-50 / >100 znaków + CommonLID, paired bootstrap. Kryterium porażki: <+0,3 pp na ≤20 znakach albo >0,2 pp spadku na >100.

**E4. Trenowana klasa `zxx`/`und` zamiast samego progu.** Koszt: 1-2 treningi. Dodać klasę z próbkami: kod, URL-e, losowe znaki, uszkodzone kodowanie, tekst w językach spoza naszej setki; predykcja tej klasy = odpowiedź `und`. Uzasadnienie: GlotLID ma `zxx`/`und`, OpenLID-v3 dodał `zxx_Zxxx`, CLD3 ma `und` `[S1, S6, S9]`. Oczekiwany efekt: lepsze pokrycie na webie i „śmieciach" przy tej samej precyzji. Ryzyko: klasa `zxx` przechwyci krótkie teksty niskoresursowe. Pomiar: precyzja/odrzucenie na CommonLID i na zbiorze śmieci oraz recall per język. Kryterium porażki: spadek recall o >1 pp na dowolnym języku bez wzrostu precyzji.

**E5. Kalibracja per-język z shrinkage, na start dla `en`.** Koszt: mały, post-hoc, bez retreningu. Dodać bias/temperaturę per etykieta estymowane na held-out z hierarchicznym prior. Uzasadnienie: znany problem zaniżonej pewności dla `en`; SLIDE i Google ostrzegają, że surowe prawdopodobieństwa nie są wiarygodne `[S18, S25]`. Oczekiwany efekt: +5-10 pp pokrycia `en` przy tej samej precyzji (spekulacja). Ryzyko: overfit do FLORES i pogorszenie niskoresursowych. Kryterium porażki: >1 pp spadku precyzji na jakimkolwiek innym języku.

**E6 (niski priorytet). Bramka dopuszczalnego skryptu.** Tani post-filter: jeśli top-1 ma skrypt nieobecny w wejściu, odrzucić. Uzasadnienie: GlotLID v2 dodał etykiety skryptowe, OpenLID-v3 dodał `srp_Latn` `[S1, S6]`. Najpierw jednak zmierzyć, jaki odsetek błędów to niezgodność skryptu - jeśli mały, bramka nic nie da.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (licencja CommonLID).** Notatka w repo mówi „tylko do ewaluacji", papier opisuje licencję jako „open, permissive", a metadane HF mówią `other` `[S23]`. Nie rozstrzygnąłem tego; przed treningiem trzeba przeczytać warunki.
- **SPRZECZNOŚĆ (fastText na FLORES).** DIVERS-Bench: 85,6 F1 `[S22]`; CommonLID: 80,3 macro-F1 `[S23]`; Omneity: 0,375 macro-F1 `[S26]`. To nie jest sprzeczność co do modelu, tylko co do protokołu: inne zbiory etykiet, normalizacja i scope. **Nie porównuj liczb między harnessami.**
- **SPRZECZNOŚĆ (NLLB lid218e).** Papier NLLB: 98,5 micro-F1 na 95 etykietach `[S8]`; CommonLID: 80,3 macro-F1 `[S23]`. Ta sama przyczyna: micro vs macro i normalizacja etykiet.
- **Rozrzut GlotLID na FLORES:** 94,2 `[S23]`, 93,3 `[S22]`, 95,5 `[S26]` - ok. 2 pp różnicy między harnessami. Każdy wynik ±1-2 pp między paperami traktować jako szum protokołu.
- **Liczby języków w DIVERS-Bench nie są liczbami modeli.** Tabela podaje LangDetect 24 języki `[S22]`, podczas gdy oficjalna lista ma 55 `[S15]`; to pokrycie zbioru ewaluacyjnego, nie modelu.
- **Rozmiar GlotLID v4:** 783 MB `[S1]` vs 747 MB w naszych notatkach - to MiB vs MB, nie rozbieżność.
- **Brakujące dane:** nie znalazłem publicznych architektur i rozmiarów chmurowych LID `[S18-S21]` ani hiperparametrów fastText lid.176; DeepL detect jest w becie `[S21]`; brak wspólnego protokołu mapowania etykiet w literaturze - to główne źródło „sprzeczności" liczbowych.
- **Zgodność, nie sprzeczność:** OpenLID-v3 potwierdza, że ensemble podnosi precyzję i obniża pokrycie `[S6]` - to samo zaobserwowaliśmy w odrzuconym eksperymencie z agreement gate.

## 5. Źródła

- **[S1]** GlotLID GitHub (README, languages-v4.md) oraz karta `cis-lmu/glotlid` na Hugging Face. Kargaran i in., 2023-2026. https://github.com/cisnlp/GlotLID , https://huggingface.co/cis-lmu/glotlid
- **[S2]** *GlotLID: Language Identification for Low-Resource Languages*. Kargaran, Imani, Yvon, Schütze. Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410
- **[S3]** *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages*. Kargaran i in. NeurIPS 2024 (Datasets and Benchmarks). https://proceedings.neurips.cc/paper_files/paper/2024/file/1e6057620ed314b0020b3a30284b0f83-Paper-Datasets_and_Benchmarks_Track.pdf
- **[S4]** *An Open Dataset and Model for Language Identification*. Burchell, Birch, Bogoychev, Heafield. ACL 2023 (short). https://aclanthology.org/2023.acl-short.75.pdf
- **[S5]** Karta modelu `laurievb/OpenLID-v2` na Hugging Face. Burchell i in., 2024. https://huggingface.co/laurievb/OpenLID-v2
- **[S6]** *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report*. Fedorova, Arefyev, Buljan, Helcl, Oepen, Rønningstad, Scherrer. VarDial 2026 (arXiv 2602.13139) + repo HPLT. https://arxiv.org/abs/2602.13139 , https://github.com/hplt-project/openlid
- **[S7]** *fastText: Language identification* (dokumentacja modeli lid.176 i lid218e). Facebook Research. https://github.com/facebookresearch/fastText/blob/main/docs/language-identification.md
- **[S8]** *No Language Left Behind: Scaling Human-Centered Machine Translation*. Costa-jussà i in. Nature 2022 / 2024 (PMC11208141) oraz karta `facebook/fasttext-language-identification`. https://pmc.ncbi.nlm.nih.gov/articles/PMC11208141 , https://huggingface.co/facebook/fasttext-language-identification
- **[S9]** CLD3 / gcld3. Google, 2016-2023 (repo zarchiwizowane) oraz fork `cld3-py` 3.1.0 (2026). https://github.com/google/cld3 , https://pypi.org/project/cld3-py
- **[S10]** *ConLID: Supervised Contrastive Learning for Low-Resource Language Identification*. Foroutan, Saydaliev, Kim, Bosselut. EACL 2026 (arXiv 2506.15304). https://arxiv.org/abs/2506.15304
- **[S11]** Karta `paruwka/LiteLID` (Radoła, 2026) oraz *Improving Language Identification for Code-Switched Utterances with Integer Linear Programming*. Radoła i in. Findings EMNLP 2026 (arXiv 2609.05099). https://huggingface.co/paruwka/LiteLID , https://arxiv.org/abs/2609.05099
- **[S12]** Lingua (Rust/Python), docs.rs 1.8.0 i lib.rs. Stahl, 2026. https://docs.rs/lingua/latest/lingua/ , https://lib.rs/crates/lingua
- **[S13]** Whatlang-rs (README). Potapov, 2026. https://github.com/greyblake/whatlang-rs
- **[S14]** TinyLD benchmark (`docs/benchmark.md`). komodojp, 2021. https://github.com/komodojp/tinyld/blob/develop/docs/benchmark.md
- **[S15]** langdetect (README, PyPI 1.0.9). Mimino666, 2019. https://github.com/Mimino666/langdetect , https://pypi.org/project/langdetect
- **[S16]** langid.py (README) + *langid.py: An Off-the-shelf Language Identification Tool*. Lui, Baldwin. ACL 2012 System Demonstrations. https://github.com/saffsd/langid.py , https://aclanthology.org/P12-3005
- **[S17]** LibreTranslate: `libretranslate/detect.py` i dokumentacja `/detect`. AGPL-3.0, 2026. https://github.com/LibreTranslate/LibreTranslate , https://docs.libretranslate.com/api/operations/detect
- **[S18]** Google Cloud Translation: *Detecting languages* oraz referencja `detect` v2. Google, 2025-2026. https://cloud.google.com/translate/docs/detect-language , https://docs.cloud.google.com/translate/docs/reference/rest/v2/detect
- **[S19]** Azure: *Translator Detect Method* i *Language Detection* (obsługa języków). Microsoft, 2026. https://learn.microsoft.com/en-us/Azure/ai-services/translator/text-translation/reference/v3/detect , https://learn.microsoft.com/en-us/azure/ai-services/language-service/language-detection/language-support
- **[S20]** *Dominant language - Amazon Comprehend*. AWS, 2026. https://docs.aws.amazon.com/comprehend/latest/dg/how-languages.html
- **[S21]** DeepL: *Language detection* i referencja API (Detect Language, beta). DeepL, 2026. https://developers.deepl.com/docs/best-practices/language-detection , https://developers.deepl.com/llms-full.txt
- **[S22]** *DIVERS-Bench: Evaluating Language Identification Across Domain Shifts and Code-Switching*. Ojo, Kamel, Adelani. arXiv 2509.17768, 2025. https://arxiv.org/html/2509.17768
- **[S23]** *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data*. Ortiz Suarez, Burchell i in. ACL 2026 (arXiv 2601.18026). https://arxiv.org/html/2601.18026v2
- **[S24]** *Identifying Open Challenges in Language Identification*. van der Goot. ACL 2025. https://aclanthology.org/2025.acl-long.891.pdf
- **[S25]** *Multi-label Scandinavian Language Identification (SLIDE)*. 2025 (arXiv 2502.06692; ACL workshop 2025). https://arxiv.org/pdf/2502.06692
- **[S26]** LID Benchmark: 18 modeli × 8 benchmarków. Omneity Labs (Omar Kamali), 2026. https://huggingface.co/datasets/omneity-labs/lid-benchmark
- **[S27]** *What Language is This? Ask Your Tokenizer* (UniLID). Meister, Yavuz, Lesci, Pimentel. arXiv 2602.17655, 2026. https://arxiv.org/html/2602.17655v3
- **[S28]** *MixLID: Token-Level Language Identification in Mixed-Language Text*. Hong i in. arXiv 2610.16601, 2026. https://arxiv.org/html/2610.16601v1
- **[S29]** *Improving Informally Romanized Language Identification*. EMNLP 2025. https://aclanthology.org/2025.emnlp-main.117.pdf
