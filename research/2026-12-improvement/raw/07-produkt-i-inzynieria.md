# 07 - Produkt, API i inżynieria lokalnej biblioteki LID

Data: 2026-12-09. Zakres: API i UX biblioteki do rozpoznawania języka (LID), wdrożenia produkcyjne, wydajność inferencji na CPU, pakowanie, testowanie, obserwowalność, licencje. Metoda: lektura dokumentacji i blogów inżynierskich; liczby tylko ze źródeł, własne wnioski oznaczone jako wnioski. Źródła numerowane [n] na końcu.

## 1. Najważniejsze wnioski

1. **Dojrzałe API LID zwraca wynik strukturalny, nie etykietę**: top-k z prawdopodobieństwami, jawny `unknown`/`und` i często `is_reliable`. CLD3 ma `Result{language, probability, is_reliable, proportion, byte_ranges}` i dzieli tekst po skrypcie [7]; Azure zwraca confidence, skrypt i ISO 15924 [16]; DeepL ma cztery statusy wyniku zamiast udawać, że zawsze coś wykrył [17].

2. **Największa różnica między bibliotekami nie wychodzi na czystym zbiorze, tylko w brudnej domenie.** W niezależnym benchmarku fastText miał 98,27% na Tatoeba, ale 80,16% na OpenSubtitles; CLD3 87,11% vs 73,08%; langdetect 92,45% vs 79,48% [4]. Wniosek: benchmark z czystych zdań nie jest dowodem jakości w zgłoszeniach supportu.

3. **Krótki tekst i literówki łamią nie tylko etykietę, ale i pewność.** Fin.ai pokazuje, że fastText dawał 95% dla `Comment ça va?`, ale 68% po usunięciu cedille (`Comment ca va?`), a `im julia` klasyfikował jako niemiecki z 99% pewności [36]. Sam próg confidence nie wystarcza - potrzebny jest abstain i sensowny fallback.

4. **Confidence nie jest porównywalne między językami.** GlotLID wprost pisze, że 0,6 może być dużo dla pary bliskich języków, a 0,9 może nie wystarczyć dla innej pary [8]. CLD3 ma osobny próg niezawodności dla chorwackiego i bośniackiego [7]. Lingua dodaje `minimum_relative_distance`, bo sama etykieta nie mówi, jak blisko jest drugi kandydat [9].

5. **Mieszany tekst i skrypt to osobny przypadek produktowy.** CLD3 dzieli wejście po skrypcie i zwraca spans w bajtach [7]; Lingua zwraca `DetectionResult` z indeksami początku i końca fragmentów [9]; Azure zwraca predominant language i skrypt, a przy mieszanym tekście obniża confidence [16]; X/Twitter używał etykiety `und` dla tekstów mieszanych lub niejednoznacznych [5].

6. **Wydajność LID na CPU zależy bardziej od narzutu języka i alokacji niż od liczby mnożeń.** W tym samym benchmarku fastText (C++) miał 0,0089 ms/zdanie i ok. 112 tys. zdań/s przy 136 MB RSS; CLD3 0,057 ms i 1,52 MB; langdetect (Python) 4,27 ms i 69 MB; pycld2 0,0038 ms i 0,24 MB [4]. Quickwit odrzucił Whatlang (~10 MB/s) przy indeksowaniu >20 MB/s i napisał Whichlang w Rust, osiągając >100 MB/s [12].

7. **Int8 i ONNX Runtime to nie darmowe przyspieszenie.** ONNX Runtime sam ostrzega, że na starym sprzęcie bez instrukcji int8 można dostać gorszy czas niż float32, a kwantyzacja dynamiczna ma dodatkowy narzut na każde przejście [23]. Dla małego MLP narzut sesji i wątków może przewyższyć zysk; trzeba zmierzyć, nie założyć.

8. **NumPy zwalnia GIL w wielu operacjach, więc wątki mogą dawać realną równoległość**, ale trzeba unikać przepełnienia wątkami BLAS i współdzielenia mutowanych tablic [24][25]. Dla naszej wielkości modelu (8,3 MB, 131k kubełków, 64D, MLP 128, 100 logitów) wąskim gardłem będzie raczej Python, haszowanie i alokacje niż sama macierz.

9. **Minimalny profesjonalny pakiet to: wheel + sdist, entry point CLI, SPDX license, model jako dane pakietu i publikacja przez trusted publishing.** Wheel to ZIP z dokładnie tym, co się instaluje; dla czystego Pythona jeden wheel działa wszędzie, ale nadal warto publikować sdist i wheel [27]. PyPI zaleca OIDC z krótkotrwałym tokenem (15 min) zamiast długożyjącego API tokena [28]. CLI powinno mieć `--help`, `--json`, obsługę `-` jako stdin, kody wyjścia i logi na stderr [29].

10. **Licencja wag to osobna sprawa od licencji kodu.** fastText jest MIT jako kod, ale modele `lid.176.*` są na CC-BY-SA 3.0 [2][3]. GlotLID jest Apache-2.0 z dodatkowym notice o danych treningowych [8]. LibreTranslate jest AGPLv3 [19]. Model card musi to mówić wprost, razem z ograniczeniami per język [33].

## 2. Szczegóły

### 2.1 Czego użytkownicy oczekują od API LID

Przegląd LID [34] pokazuje, że to problem badany od ponad 50 lat, z powtarzalnymi trudnościami: krótki tekst, mieszanie języków, skrypt i brak danych dla języków o niskich zasobach.

Must-have, wynikające z porównania publicznych API:

- **Jedno wywołanie dla jednego tekstu i wynik złożony**: etykieta, score/confidence, top-k. AWS Comprehend zwraca tablicę `{LanguageCode, Score}` posortowaną malejąco [14]; Azure zwraca `detectedLanguage` z `confidenceScore` [16]; fastText ma `predict(text, k)` [8]; Lingua ma `compute_language_confidence_values` [9].
- **Jawny brak decyzji**: `unknown`, `und` albo status. CLD3 zwraca `kUnknown` poniżej minimalnej liczby bajtów [7]; DeepL ma cztery statusy wyniku [17]; Azure zwraca `(Unknown)` np. dla samej liczby [16].
- **Batch zachowujący kolejność**: DeepL przyjmuje do 50 tekstów w jednym żądaniu i gwarantuje tę samą kolejność odpowiedzi [17]; Azure ma `documents[]` z `id` [16]; GlotLID pokazuje `predict([...])` szybsze niż pojedynczo [8].
- **Udokumentowane limity i polityka obcinania**: AWS Comprehend przyjmuje do 100 KB tekstu [14]; CLD3 ma `kMaxNumInputBytesToConsider` i przy długim tekście konkatenuje równomiernie rozłożone fragmenty [7]; Azure asynchroniczne wyniki trzyma 24 h [16].
- **Stabilny słownik kodów**: BCP-47/ISO 639-1/639-3 plus lista obsługiwanych języków. CLD3 rozróżnia warianty skryptu (`hi-Latn`, `ja-Latn`, `zh-Latn`) [6]; DeepL ma listę kodów BCP-47 [17].
- **Tryb lokalny/offline i brak niespodziewanej sieci**: Firefox używa CLD2 lokalnie [21]; LibreTranslate reklamuje się jako "Offline Capable" [19]; Huawei oferuje on-device language detection, ale jego dokumentacji nie udało się zweryfikować - patrz luki.
- **Detektor wielokrotnego użytku i thread-safe**: Lingua gwarantuje bezpieczeństwo wątkowe i współdzielenie modeli [9]; ONNX Runtime ma własne pule wątków [22].
- **Błędy jako wartości, nie wyjątki tam, gdzie wynik jest przewidywalny**: rozróżnienie "za krótkie", "nieobsługiwany język", "niejednoznaczne", "błąd wewnętrzny" (DeepL, CLD3).

Nice-to-have:

- **Spany i języki mieszane**: CLD3 `byte_ranges`, Lingua `DetectionResult`, Azure predominant + skrypt.
- **Detekcja skryptu**: Azure ISO 15924, CLD3 podział po skrypcie.
- **Ograniczenie zbioru języków**: GlotLID `CustomLID(languages=..., mode='before'|'after')` [8]; Lingua builder z listą języków [9].
- **Hint kraju/locale**: Azure `countryHint` (domyślnie "US", stosowany tylko przy confidence < 0,8) [16].
- **Async/batch**: Azure async [16].
- **Cache**: Grab cache'ował tłumaczenia przed wywołaniem modelu i zewnętrznego serwisu [35].
- **Wersja modelu w odpowiedzi**: Azure `modelVersion` [16].
- **Semantyka rate limitów**: LibreTranslate zwraca 429 [18]; DeepL każe retry'ować 429 i 5xx z backoffem, ale nie 400 ani 456 (wyczerpany limit konta) [17].

### 2.2 Co robią konkurenci

**Google CLD3 (C++)**: model embeddingów n-gramów znakowych, średnia ważona frakcjami, warstwa ReLU i softmax [6]. Publiczne API ma progi niezawodności, min/max bajtów, top-N, spans i proporcje [7]. Próg niezawodności zoptymalizowano na fragmentach Wikipedii: precision 0,9760, recall 0,9624, F1 0,9692 [7]. Repozytorium zarchiwizowano w czerwcu 2024 [6]. To ważne: archiwizacja GitHub nie przesądza, czy kod nadal jest w Chrome - CLD3 był projektowany do Chrome [6].

**Meta fastText (C++)**: 176 języków, dwa modele - 126 MB dokładniejszy i 917 kB skwantyzowany [2]. Blog chwalił się "<1MB pamięci" i tysiącami dokumentów/s [1]; niezależny pomiar pokazał 136 MB RSS dla pełnego i 3,53 MB dla skwantyzowanego [4]. Kompresja to product quantization plus feature selection [1].

**Twitter/X**: nie publikował modelu, ale metodologię ewaluacji. Zbudował 120 575 ręcznie oznaczonych tweetów w 70 językach, z potrójną zgodą trzech detektorów dla ~2/3 danych [5]. Precyzja angielskiego 99% w realnym strumieniu, ale 70% na zbiorze zorientowanym na recall - bo model over-triggeruje na mniejszym języku [5]. To najlepsza lekcja o różnicy między metryką a światem.

**Mozilla/Firefox**: CLD2 lokalnie, bez modeli pobieranych do LID; tłumaczenie Bergamot/WASM wymaga SSE4.1 [21]. MDN opisuje przeglądarkowe API `LanguageDetector` z `detect()` zwracającym listę `{detectedLanguage, confidence}`, `availability()`, `expectedInputLanguages`, `inputQuota`, `destroy()` [20]. To pokazuje kierunek: prosty, asynchroniczny kontrakt, jawne zasoby i zniszczenie instancji.

**Huawei**: dokumentacja on-device language detection istnieje w wyszukiwarce, ale nie udało mi się jej odczytać (strony nie zwróciły treści). Nie raportuję szczegółów jako sprawdzonych - patrz luki.

**AWS Comprehend**: pojedynczy `Text`, odpowiedź posortowana lista języków ze score, 100 KB limitu, błędy 400/500 [14].

**Azure Language**: >100 języków, skrypt ISO 15924, `countryHint`, confidence 0-1, async, kontener Docker on-prem [15][16]. Kontener jest ważny dla klientów, którzy nie chcą wysyłać tekstu do chmury [15].

**DeepL**: detection jako beta, opt-in, batch do 50 tekstów, statusy, tylko języki obsługiwane przez tłumaczenie, tylko pierwszy kandydat, brak formatów dokumentów [17]. To przykład API "wystarczająco dobrego do tłumaczenia", nie uniwersalnego LID.

**LibreTranslate**: `POST /detect` z `q`, zwraca tablicę detekcji; błędy 400/403/429/500 [18]. AGPLv3, offline capable [19].

**Lingua (Rust/Python)**: 75 języków, modele FST około 300 MB dla wszystkich, "few dozen MB" w runtime, WASM ~288 MB [9][10]. Oferuje mixed-language spans, confidence, parallel batch, single-language mode, low/high accuracy. W benchmarku autora na 2000 zdań w 16 wspólnych językach: Whichlang 4,47 ms, CLD2 23,92 ms, Lingua high-accuracy wszystkie języki 3,1243 s (wielowątkowo 407,69 ms) [10].

**GlotLID (fastText-based)**: v4 ma 2060 etykiet, 96 wymiarów, 783 MB; wersja small 16D z hierarchical softmax ma 131 MB i jest ~4x szybsza; skwantyzowana v4 to 101 MB przy 99,8% zgodności top-1 [8]. Apache-2.0 plus notice. Ma `und`/`zxx`, ograniczanie zbioru języków i MaskLID do code-switching [8].

**Whichlang (Rust)**: 16 języków, logistic regression na 2-4 gramach + kodach Unicode, 4096 kubełków, hashing trick, >100 MB/s, MIT [12][13]. Powstał w dwa dni, bo Whatlang był za wolny [12].

**langdetect (Python)**: port z Javy z 2014, 55 języków, niedeterministyczny bez `DetectorFactory.seed = 0`, ostatnie wydanie 2021 [11].

### 2.3 Typowe błędy integracji

1. **Używanie locale urządzenia zamiast języka tekstu.** Grab wprost pisze, że ustawienie języka telefonu nie wskazywało języka wiadomości - kierowca z angielskim UI pisał po indonezyjsku [35].
2. **Traktowanie confidence jak prawdopodobieństwa porównywalnego między językami.** GlotLID ostrzega, że progi są różne dla różnych par [8]; CLD3 ma inny próg dla hr/bs [7].
3. **Zbyt agresywny próg → abstain → fallback do złego domyślnego języka.** Fin.ai pokazuje przypadki, gdzie model nie przekroczył progu i padał na inny język niż wypowiedź użytkownika [36].
4. **Ewaluacja na czystych danych.** Tatoeba vs OpenSubtitles: spadek 18-23 pp dla fastText i CLD3 [4].
5. **Ignorowanie skryptu i transliteracji.** Użytkownik pisze hindi łaciną, kazachski cyrylicą lub perso-arabskim; Azure dodaje detekcję skryptu właśnie po to [16], GlotLID zaleca GlotScript [8], Fin.ai wymienia script mismatch jako źródło błędów [36].
6. **Zakładanie, że tekst ma jeden język.** Azure przy mieszanym tekście zwraca predominant z niższym score [16]; X używał `und` [5]; CLD3 dzieli po skrypcie [7].
7. **Niedeterminizm.** langdetect bez seeda może dać różne wyniki dla krótkiego tekstu [11].
8. **Ciche obcinanie długiego wejścia.** CLD3 bierze pierwsze N bajtów; AWS ma 100 KB; użytkownik musi wiedzieć, co się stało [7][14].
9. **Retry na błędach, których nie wolno retry'ować.** DeepL: retry 429/5xx, nigdy 456/400 [17].
10. **Ładowanie modelu per żądanie.** Lingua ma eager loading dla serwerów, by uniknąć nieprzewidywalnego latency; ONNX Runtime ma własną pulę wątków per sesja [9][22].
11. **Nieograniczony batch.** Większy batch nie zawsze jest szybszy - rośnie pamięć i pogarsza się p99; trzeba mieć limit.
12. **Porównywanie bibliotek o różnym pokryciu języków.** Autor benchmarku sam ostrzega, że aggregated accuracy na różnych podzbiorach to porównywanie jabłek do gruszek [4].

### 2.4 Wydajność inferencji: NumPy, C, ONNX, Rust, int8, GIL

**Co mówią dane.** Najmniejszy model nie zawsze jest najszybszy: pycld2 (0,24 MB) miał 0,0038 ms, CLD3 (1,52 MB) 0,057 ms, a langdetect (69 MB) 4,27 ms [4]. Różnica nie wynika z rozmiaru modelu, lecz z implementacji: C++ kontra Python z profilami języków. Whichlang w Rust pobił Whatlang ~10x dzięki hashing trick i liczeniu dot product on the fly, bez budowania pełnego wektora cech [12].

**NumPy.** Wiele operacji NumPy zwalnia GIL, więc `ThreadPoolExecutor` może dać realną równoległość, jeśli każdy wątek ma własne tablice lub tylko czyta współdzielone [24]. Mutowanie współdzielonej tablicy w dwóch wątkach to co najmniej niespójny wynik, a w skrajnym przypadku crash interpretera [24]. Przy mnożeniu macierzy BLAS może sam tworzyć wątki; jeśli zewnętrzna pula już zajmuje wszystkie rdzenie, powstaje oversubscription i wydajność spada - rozwiązaniem jest ograniczenie wątków BLAS np. przez `threadpoolctl` [25]. Free-threaded Python jest wspierany eksperymentalnie od NumPy 2.1/CPython 3.13, a jako wspierana funkcja Pythona 3.14 [24][25].

**ONNX Runtime.** Domyślne `intra_op_num_threads=0` oznacza liczbę fizycznych rdzeni; spinning jest domyślnie włączony, co daje szybciej, ale pali CPU [22]. Dla małych modeli często lepszy jest 1 wątek i wyłączony spinning. Kwantyzacja: dynamiczna liczy parametry aktywacji w locie (większa dokładność, dodatkowy koszt), statyczna wymaga kalibracji [23]. Domyślnie zalecane S8S8 + QDQ; U8U8 tylko gdy spada dokładność [23]. Na starym sprzęcie int8 może być wolniejszy [23]. To argument za benchmarkiem, nie za ślepym przejściem na ONNX.

**Int8 w naszym modelu.** Wagi int8 zmniejszają pamięć i pasmo, ale NumPy i tak wykona mnożenie w float32 po dekwantyzacji. Prawdziwe przyspieszenie int8 wymaga instrukcji VNNI/dot-product - ONNX wymienia x86-64 z VNNI, GPU z Tensor Core i Arm z dot-product [23]. Wniosek: int8 u nas dziś bardziej pomaga pamięci niż czasowi; zysk czasowy trzeba zmierzyć na konkretnym CPU.

**Rust/C.** Jeśli kiedyś trzeba będzie >1 mln tekstów/s albo profil wąskim gardłem będzie haszowanie, sensowna jest ścieżka rozszerzenia natywnego (Rust + PyO3 jak Lingua [10]) albo Wasm. Ale to zwiększa koszt utrzymania i łamie prostotę "pip install + numpy". Najpierw mikrobenchmark, potem decyzja.

### 2.5 Batch i streaming

**Batch.** Kontrakt powinien być taki: wejście N tekstów, wyjście N wyników w tej samej kolejności, każdy wynik niezależny (także błąd per element). DeepL robi to dla maks. 50 tekstów [17]; GlotLID pokazuje, że batch jest szybszy [8]; nasze `predict_many` już grupuje po `batch_size=128`, ale zwraca `[result for result in results if result is not None]` - jeśli jakikolwiek wynik zostałby `None`, lista skróci się i klient nie zauważy przesunięcia. To trzeba zamienić na jawny błąd lub wynik per element.

**Streaming.** W tekście nie ma tyle publicznych danych co w mowie. Sensowny projekt (wniosek, nie zmierzona prawda): dzielić po zdaniach/akapitach z zakładką ogona, emitować język dopiero po dwóch zgodnych fragmentach (histereza), a przy niezgodności emitować `und` lub span. CLD3 i Lingua pokazują, że spans są naturalnym modelem dla mieszanego tekstu [7][9]. Z AWS Transcribe można wziąć tylko ogólną lekcję: streaming wymaga minimalnej długości dowodu (dla mowy 1 s) i inaczej obsługuje krótkie fragmenty [źródło w wyszukiwaniu, nie pełny tekst - nie cytuję liczby jako sprawdzonej].

### 2.6 Testowanie deterministyczne

- **Seed i kolejność inicjalizacji.** Google zaleca deterministyczne seedowanie RNG, stałą kolejność inicjalizacji komponentów, uśrednianie kilku przebiegów i wersjonowanie kodu oraz parametrów [30]. langdetect pokazuje praktyczny przykład: `DetectorFactory.seed = 0` przed pierwszym wywołaniem [11].
- **Golden predictions.** Dla stałego korpusu (po 20 tekstów na język, plus krótkie, mieszane, puste, emoji, URL, numer) zapisać etykietę, top-k i confidence z dokładnością do tolerancji. Przy int8 i stałym CPU wynik powinien być powtarzalny; jeśli nie jest, to bug, nie "flaky test".
- **Property-based testing.** Hypothesis pozwala opisać własności, nie przykłady: `encode` nigdy nie zwraca NaN/Inf, kształt zgadza się z liczbą tekstów, czyszczenie tekstu jest idempotentne, batch daje ten sam wynik co pojedyncze wywołania, top-k sumuje się do <= 1, pusty tekst daje `und` [31].
- **Metamorficzne.** Kolejność w batchu nie zmienia wyników; cache hit = cache miss; obcięcie do tego samego prefiksu daje ten sam wynik; dodanie białych znaków/emoji nie zmienia języka.
- **Regresje per język, nie tylko średnia.** Średnia macro-F1 może wzrosnąć, a jeden język spaść o 10 pp. Raport ma pokazywać deltę per język i per bucket długości.
- **Integracyjne.** `pip install` wheel w czystym venv, import bez torch, obecność `model.npz`, CLI z stdin/JSON, błąd na uszkodzonym modelu, zachowanie przy braku pliku.
- **Wydajnościowe.** Próg na p99 i RSS, mierzony kilka razy; pojedynczy przebieg przy małych różnicach jest szumem.

### 2.7 Pakowanie pip/wheel i CLI UX

**Pakowanie.** `[project]` w `pyproject.toml` to metadane (nazwa, wersja, zależności, `requires-python`, licencja SPDX, readme, URL-e), `[project.scripts]` tworzy entry point CLI [26]. Wheel to ZIP z dokładnie tym, co ma być zainstalowane, plus `RECORD` z hashami; dla czystego Pythona jeden `py3-none-any` wheel działa wszędzie, ale i tak należy publikować sdist i wheel [27]. Do wheela nie powinno się pakować testów ani dokumentacji [27]. Model `model.npz` musi być danymi pakietu (np. `package-data`), a kod powinien go znajdować przez `importlib.resources`, nie przez ścieżkę względną do `__file__`.

**Publikacja.** PyPI Trusted Publishing używa OIDC i krótkotrwałego tokena (15 min) zamiast długożyjącego API tokena; to eliminuje sekret w CI [28]. Pipeline: `python -m build` → `twine check` → instalacja wheela w czystym venv → test smoke → publikacja tylko z taga.

**CLI.** Zgodnie z CLI Guidelines: `--help` i `-h` w każdym miejscu, zwięzła pomoc domyślna, przykłady na początku, `--json` dla maszyn, `-` jako stdin/stdout, logi na stderr, kody wyjścia 0/niezero, brak animacji i kolorów gdy nie TTY, `NO_COLOR`, prompty tylko gdy stdin jest TTY, `--no-input` [29]. Nasz obecny CLI ma tylko `train` i `predict <text>` [lokalne]; brakuje `predict -`, `--json`, batch z pliku i `--top-k`.

### 2.8 Obserwowalność

AWS Well-Architected zaleca monitorowanie jakości danych wejściowych, jakości modelu, dryfu danych i konceptu, biasu, wyjaśnialności oraz lineage modelu (wersja modelu, dane treningowe, hyperparametry), a przed wdrożeniem shadow testing nowej wersji [32]. Dla LID minimalny zestaw metryk to:

- rozkład przewidywanych języków i odsetek `und` (abstain rate),
- histogram confidence i marginesu top1-top2,
- buckety długości wejścia i skryptu,
- cache hit rate,
- p50/p95/p99 latency, RSS, błędy per typ,
- wersja modelu i wersja słownika języków,
- metryka biznesowa: routing accuracy, fallback rate, human override rate.

Alert nie powinien być na samą wartość, ale na zmianę względem referencji (np. wzrost udziału `und` o 5 pp w 15 min, spadek średniego confidence). Prywatność: domyślnie nie logować surowego tekstu, tylko jego hash, długość i wynik; pełny tekst tylko opt-in i z retencją.

### 2.9 Prywatność, offline, edge

LID widzi surowy tekst użytkownika, często wrażliwy (zgłoszenia, czat, dokumenty). Dlatego:

- **Local-first**: brak sieci i telemetrii domyślnie, jasna deklaracja w README i model card. Firefox używa CLD2 lokalnie [21]; LibreTranslate podkreśla offline [19]; Huawei ma on-device, ale dokumentacji nie udało się zweryfikować - patrz luki.
- **Brak logowania tekstu**: domyślnie hash/truncate; jeśli klient chce debugować, niech sam włączy.
- **Kontener/on-prem**: Azure oferuje Docker dla klientów z wymogami compliance [15]. Jeśli nasza biblioteka kiedyś dostanie serwer, powinien działać tak samo lokalnie.
- **Edge**: 8,3 MB modelu i ~56 MB RSS [dane projektu] to dobry profil na urządzenia; ale WASM ma inne ograniczenia (Lingua WASM ~288 MB dla 75 języków pokazuje, że rozmiar modeli ma znaczenie) [10]. MDN pokazuje, że przeglądarki już eksponują LID jako API z `inputQuota` i `destroy()` [20].
- **Brak zaskoczeń**: żadnego pobierania modeli z sieci przy pierwszym wywołaniu, żadnego "phone home".

### 2.10 Licencje i modele biznesowe

- **Kod vs wagi**: fastText kod MIT [3], wagi CC-BY-SA 3.0 [2]; GlotLID Apache-2.0 plus notice [8]; CLD3 Apache-2.0 [6]; Lingua Apache-2.0 [10]; Whichlang MIT [13]; LibreTranslate AGPLv3 [19]; langdetect na PyPI "Apache Software License (MIT)" [11] - niejednoznaczność sama w sobie jest ryzykiem.
- **Modele biznesowe**: płatne API w chmurze (AWS, Azure, DeepL) [14][16][17]; biblioteka OSS jako element większego produktu (fastText, CLD3, Lingua); otwartoźródłowy serwer z hostowanym API i kluczami (LibreTranslate) [19]; wagi na licencji share-alike, co utrudnia embedding komercyjny (fastText).
- **Dla nas**: kod i wagi mają osobne pliki licencji (`LICENSE`, `MODEL_LICENSE.md`). Trzeba jasno powiedzieć, co wolno z wagami, i nie obiecywać "MIT" całości, jeśli wagi są na innych warunkach.

### 2.11 Model cards

Mitchell i in. proponują sekcje: Model Details (wersja, typ, licencja, kontakt), Intended Use (primary, users, out-of-scope), Factors (grupy, instrumentacja, środowisko), Metrics (miary, progi decyzyjne, niepewność), Evaluation Data, Training Data, Quantitative Analyses (unitary i intersectional), Ethical Considerations, Caveats and Recommendations [33]. Dla LID "grupy" to języki i skrypty, "factors" to długość, domena, skrypt, mieszanie; "metrics" to precision/recall/F1 per język, FPR, kalibracja, opóźnienie i pamięć. GlotLID, CLD3, fastText i Lingua pokazują dobre części tego wzorca: listę języków, licencję, sposób ewaluacji i ograniczenia [8][6][2][10]. Brakuje zwykle per-language F1 i jawnych konfuzji (np. portugalski vs hiszpański w Whichlang [12]).

## 3. Wnioski dla projektu

Poniżej uszeregowane od najlepszego stosunku zysku do kosztu. "Dane projektu" oznacza kontekst z opisu, nie mój pomiar.

1. **API: dodać top-k + score + `und_reason` do `predict_details` (i lekkie `predict_topk`).**
   - Efekt: klient widzi, czy `und` to brak tekstu, za krótki tekst, konflikt skryptu czy niska pewność; może routować inaczej.
   - Koszt: mały - softmax już jest liczony w `predict_details`.
   - Ryzyko: ujawnienie score'ów, które nie są kalibrowane między językami; trzeba dokumentować.
   - Metryka: odsetek decyzji z powodem, spadek "nie wiem dlaczego und" w 30 zgłoszeniach, latency delta.
   - Kryterium porażki: p99 rośnie >5% albo powód nie zmienia żadnej decyzji w 30 przypadkach.

2. **API: `allowed_languages` / `languages=` w `predict`, `predict_many`, `predict_details`.**
   - Efekt: w routingu supportu zbiór języków jest znany; maskowanie logitów przed argmax poprawia trafność i usuwa bezsensowne klasy.
   - Koszt: mały; decyzja `before` vs `after` i renormalizacji prawdopodobieństw.
   - Ryzyko: użytkownik poda zły zbiór i model nie będzie mógł powiedzieć "to jednak inny język"; potrzebny `und` poza zbiorem.
   - Metryka: accuracy na scenariuszach z ograniczonym zbiorem vs bez ograniczenia; odsetek `und`.
   - Kryterium porażki: brak poprawy na 3 scenariuszach albo wzrost `und` >10 pp.

3. **CLI i batch: `predict -` (stdin), `--json`, `--jsonl`, `--top-k`, `--batch-size`, wiele plików.**
   - Efekt: biblioteka staje się używalna w potokach i skryptach; dziś CLI przyjmuje tylko jeden argument tekstowy [lokalne].
   - Koszt: mały (argparse + istniejące `predict_many`).
   - Ryzyko: format wyjścia trzeba ustabilizować i wersjonować.
   - Metryka: przepustowość linii/s, pamięć dla 1 mln linii, liczba błędów parsowania.
   - Kryterium porażki: RSS rośnie liniowo z liczbą linii albo JSON nie przechodzi walidacji schematu.

4. **`predict_many`: kontrakt N-wejść/N-wyjść i błędy per element.**
   - Efekt: naprawia obecne `[result for result in results if result is not None]`, które może po cichu skrócić listę; klient dostaje jednoznaczne mapowanie.
   - Koszt: mały.
   - Ryzyko: zmiana zachowania API; potrzebna wersja semver.
   - Metryka: liczba zwróconych wyników == liczba wejść w 100% testów; zero cichych `None`.
   - Kryterium porażki: jakikolwiek test pokaże niezgodność długości.

5. **Testy deterministyczne i property-based.**
   - Efekt: mniej regresji przy zmianie modelu; udokumentowane zachowanie na pustym, krótkim, mieszanym tekście.
   - Koszt: średni (1-2 dni).
   - Ryzyko: testy staną się zbyt sztywne i będą blokować legalne ulepszenia modelu; golden trzeba wersjonować razem z modelem.
   - Metryka: liczba flaky testów na 100 przebiegów; pokrycie gałęzi encode/acceptance.
   - Kryterium porażki: jakikolwiek test niedeterministyczny przy stałym seedzie.

6. **Pakowanie: `pyproject.toml`, wheel + sdist, entry point, trusted publishing.**
   - Efekt: `pip install` z PyPI i `windup-lang` w PATH; brak zależności od repo.
   - Koszt: mały/średni (CI, tag, wersjonowanie).
   - Ryzyko: model nie trafi do wheela albo ścieżka `__file__` padnie po instalacji.
   - Metryka: instalacja w czystym venv + smoke test przechodzi na macOS/Linux/Windows; rozmiar wheela.
   - Kryterium porażki: import działa tylko z katalogu repo.

7. **Obserwowalność: metryki, `und` rate, histogram confidence, latency, cache hit.**
   - Efekt: można wykryć dryf i regresję po wdrożeniu; dziś nie ma tego w bibliotece.
   - Koszt: średni; najlepiej jako opcjonalny hook, bez obowiązkowej zależności.
   - Ryzyko: logowanie tekstu i naruszenie prywatności; domyślnie tylko agregaty.
   - Metryka: czas wykrycia injectowanego dryfu (10% tekstów w innym języku), overhead <2%.
   - Kryterium porażki: alert nie odpala albo overhead >5%.

8. **Spans/script API: segmenty po skrypcie/zdaniu z `unknown` i minimalną długością.**
   - Efekt: obsługa mieszanych zgłoszeń; lepszy `predict_guarded_ticket`; odpowiedź na realne pytanie "ta wiadomość ma dwa języki".
   - Koszt: średni (nowa logika segmentacji, testy).
   - Ryzyko: fałszywe cięcia w monolingwalnym tekście (szczególnie krótkie fragmenty); trzeba wysokiego progu.
   - Metryka: odsetek zgłoszeń, gdzie segmenty różnią się od whole; precision/recall na ręcznie oznaczonych 100 mieszanych i 100 monolingwalnych.
   - Kryterium porażki: >10% fałszywych cięć na monolingwalnych albo brak wzrostu recall mieszanych.

9. **Mikrobenchmark NumPy vs ONNX Runtime vs ścieżka natywna.**
   - Efekt: decyzja oparta na liczbach, nie modzie; może się okazać, że NumPy jest wystarczający.
   - Koszt: średni (eksport ONNX, testy akceptacyjne, pomiary na 1 CPU i N CPU, batch 1/32/128/1024).
   - Ryzyko: ONNX wprowadzi nową zależność i problem z wersjonowaniem; int8 może pogorszyć dokładność.
   - Metryka: p50/p99, RSS, sentences/s, delta accuracy vs `model.npz`.
   - Kryterium porażki: ONNX nie jest >=20% szybszy przy batch 1 albo >=2x przy batch 128 bez spadku dokładności.

10. **Model card i licencje: uzupełnić per-language F1, domeny, kalibrację, konfuzje, "not for", pochodzenie danych.**
    - Efekt: zaufanie i zgodność; klient wie, czy model nadaje się do jego języka i domeny.
    - Koszt: mały/średni.
    - Ryzyko: ujawnienie słabości może obniżyć sprzedaż, ale brak jest gorszy przy due diligence.
    - Metryka: kompletność sekcji wg [33]; liczba języków z F1 i FPR.
    - Kryterium porażki: model card nie odpowiada na pytanie "dla jakiego języka to nie działa" albo nie mówi, co wolno z wagami.

Kolejność wdrożenia: 1, 2, 4, 3, 5, 6, potem 7, 8, 9, 10. Punkty 1-2 dają najwięcej produktowo; 4-5 chronią przed regresją; 6 daje dystrybucję; 7-9 są ważne, ale droższe i bardziej ryzykowne.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (AWS Comprehend).** Dokumentacja opisuje `Text` jako "must contain at least 20 characters", a w tabeli parametrów podaje "Length Constraints: Minimum length of 1" [14]. Klient nie wie, czy 5-znakowy tekst przejdzie. Rekomendacja: przyjąć ostrzejszy limit 20 i zwracać jawny błąd, ale to wymaga potwierdzenia u dostawcy.
- **SPRZECZNOŚĆ (pamięć fastText).** Blog fastText deklaruje "<1MB of memory" [1], dokumentacja podaje 917 kB dla `lid.176.ftz` [2], a niezależny pomiar pokazuje 3,53 MB RSS dla skwantyzowanego i 136 MB dla pełnego modelu [4]. To niekoniecznie błąd: 917 kB to rozmiar pliku, a RSS obejmuje proces i struktury. Ale marketingowe "memory" myli.
- **SPRZECZNOŚĆ (langdetect).** PyPI oznacza projekt jako "Production/Stable", a jednocześnie dokumentacja mówi, że algorytm jest niedeterministyczny i trzeba ustawić seed [11]. Ostatnie wydanie: 2021.
- **SPRZECZNOŚĆ (Lingua "most accurate").** To twierdzenie autora na własnym benchmarku [10]; Fin.ai na własnej domenie zmierzył Lingua macro-F1 80,14, praktycznie tyle samo co fastText 80,15, a BERT-family ~88-90 [36]. "Najdokładniejszy" zależy od danych i zestawu języków.
- **SPRZECZNOŚĆ (CLD3 archived).** Repozytorium zarchiwizowano w 2024 [6], ale CLD3/CLD2 nadal może być w produktach (Firefox używa CLD2 [21]). Status repo nie równa się statusowi wdrożenia.
- **SPRZECZNOŚĆ (int8).** "Kwantyzacja przyspiesza" versus dokumentacja ONNX: na starym sprzęcie bywa wolniej, a narzut kwantyzacji może przewyższyć zysk [23]. Zależy od CPU i modelu.
- **LUKA (Huawei).** Dokumentacja on-device language detection nie zwróciła treści; nie weryfikuję jej funkcji, rozmiarów ani licencji.
- **LUKA (streaming tekstu).** Publiczne materiały dotyczą głównie streamingu mowy (AWS Transcribe, ASR). Projekt strumieniowego LID dla tekstu jest w tym raporcie wnioskiem inżynierskim, nie zmierzonym faktem.
- **LUKA (ceny).** Nie podaję cen AWS/Azure/DeepL, bo strony cenowe są dynamiczne i nie były przedmiotem lektury; podaję modele biznesowe bez liczb.
- **OGRANICZENIE metodologiczne.** Wszystkie benchmarki pochodzą z innych maszyn i czasów; liczby służą do rzędów wielkości i porównania strategii, nie do obiecywania naszego p99.

## 5. Źródła

1. Grave, E. "Language identification" (blog fastText), Meta/Facebook AI, 2017. https://fasttext.cc/blog/2017/10/02/blog-post.html
2. Meta AI. "Language identification" (dokumentacja fastText), 2017-2022. https://fasttext.cc/docs/en/language-identification.html
3. Facebook Research. "fastText" (README, licencja MIT kodu), 2016-2024. https://github.com/facebookresearch/fastText
4. Kostełac, M. "Comparison of language identification models" (survey), modelpredict, 2021. https://modelpredict.com/language-identification-survey
5. X Engineering. "Evaluating language identification performance", X/Twitter, 2015. https://blog.x.com/en/engineering/evaluating-language-identification-performance
6. Google. "Compact Language Detector v3 (CLD3)" (README), 2016-2024, archiwum 2024. https://github.com/google/cld3
7. Google. `nnet_language_identifier.h` (CLD3), 2016. https://raw.githubusercontent.com/google/cld3/master/src/nnet_language_identifier.h
8. Kargaran, A. H., Imani, A., Yvon, F., Schütze, H. "GlotLID: Language Identification for Low-Resource Languages" (README; EMNLP 2023). https://github.com/cisnlp/GlotLID
9. Pemistahl, P. "lingua" (dokumentacja Rust, v1.8.0). https://docs.rs/lingua/latest
10. Pemistahl, P. "lingua-rs" (README, Apache-2.0, benchmarki). https://github.com/pemistahl/lingua-rs
11. Danilak, M. "langdetect 1.0.9" (PyPI), 2021. https://pypi.org/project/langdetect/
12. Masurel, P. "Whichlang: A fast language detection library for Rust", Quickwit, 2023. https://quickwit.io/blog/whichlang-language-detection-library
13. Quickwit. "Whichlang" (README, MIT), 2023. https://github.com/quickwit-oss/whichlang
14. Amazon Web Services. "DetectDominantLanguage" (API Reference, Amazon Comprehend). https://docs.aws.amazon.com/comprehend/latest/dg/API_DetectDominantLanguage.html
15. Microsoft. "What is language detection in Azure Language?", Microsoft Learn, aktualizacja 2026. https://learn.microsoft.com/en-us/azure/ai-services/language-service/language-detection/overview
16. Microsoft. "How to perform language detection", Microsoft Learn, aktualizacja 2026. https://learn.microsoft.com/en-us/azure/ai-services/language-service/language-detection/how-to/call-api
17. DeepL. "Detect Language" (API reference, beta), DeepL SE. https://developers.deepl.com/api-reference/detect-language/detect-language-beta
18. LibreTranslate. "Detect Language of Text" (API reference). https://docs.libretranslate.com/api/operations/detect
19. LibreTranslate. Strona projektu (AGPLv3, "Offline Capable"). https://libretranslate.com/
20. MDN Web Docs. "LanguageDetector" (Web API), Mozilla, 2025. https://developer.mozilla.org/en-US/docs/Web/API/LanguageDetector
21. Mozilla. "Overview of Translations", Firefox Source Docs. https://firefox-source-docs.mozilla.org/toolkit/components/translations/resources/01_overview.html
22. ONNX Runtime. "Thread management", Microsoft. https://onnxruntime.ai/docs/performance/tune-performance/threading.html
23. ONNX Runtime. "Quantize ONNX models", Microsoft. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
24. NumPy Developers. "Thread Safety", NumPy Reference. https://numpy.org/doc/stable/reference/thread_safety.html
25. NumPy Developers. "Writing Performant NumPy Code with Multi-Core CPUs", NumPy User Guide. https://numpy.org/devdocs/user/basics.performant_code.html
26. Python Packaging Authority. "Writing your pyproject.toml", Python Packaging User Guide. https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
27. Python Packaging Authority. "Package Formats", Python Packaging User Guide. https://packaging.python.org/en/latest/discussions/package-formats/
28. Python Package Index. "Publishing to PyPI with a Trusted Publisher", PyPI Docs. https://docs.pypi.org/trusted-publishers/
29. Prasad, A., Firshman, B., Tashian, C., Parish, E. "Command Line Interface Guidelines", clig.dev. https://clig.dev/
30. Google. "Production ML systems: Deployment testing", Machine Learning Crash Course. https://developers.google.com/machine-learning/crash-course/production-ml-systems/deployment-testing
31. Hypothesis. "Welcome to Hypothesis!" (dokumentacja property-based testing). https://hypothesis.readthedocs.io/en/latest/
32. Amazon Web Services. "MLOPS06-BP02 Enable model observability and tracking", Well-Architected Machine Learning Lens. https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/mlops06-bp02.html
33. Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., Gebru, T. "Model Cards for Model Reporting", FAT* 2019. https://arxiv.org/abs/1810.03993
34. Jauhiainen, T., Lui, M., Zampieri, M., Baldwin, T., Lindén, K. "Automatic Language Identification in Texts: A Survey", JAIR 2019 (arXiv 2018). https://arxiv.org/abs/1804.08186
35. Grab Engineering. "How we improved translation experience with cost efficiency", Grab, 2024. https://engineering.grab.com/improved-translation-experience-with-cost-efficiency
36. Patel, D. "Building a Better Language Detection Model for Fin", Fin.ai, 2025. https://fin.ai/research/building-a-better-language-detection-model-for-fin
