# W2-06 - Specyfikacja produktu i plan pomiarów wydajności

Data: 2026-12-09. Autor: subagent W2-6. Zakres: realne API i UX konkurentów, skargi użytkowników, mikrobenchmarki, projekt API biblioteki i CLI, obserwowalność, prywatność, pakowanie.

Oznaczenia liczb: `[n]` = źródło z sekcji 5; **zmierzone** = mój pomiar w tej sesji (Apple M2 Pro, arm64, 12 logical CPU, macOS, Python 3.13.0, numpy 2.5.5; jedna seria, bez pinowania CPU); **spekulacja** = jawnie oznaczone przypuszczenie, nie fakt.

## 1. Wnioski

1. **Dojrzałe API LID zwraca wynik strukturalny, a "nie wiem" jest osobną wartością.** CLD3 ma `Result{language, probability, is_reliable, proportion, byte_ranges}` i `kUnknown = "und"` [1], lingua zwraca `None` albo `Language` [4], DeepL ma statusy zamiast udawania trafienia [17]. fastText zawsze zwraca etykietę - dla pustego tekstu też, co potwierdza issue #1100 [14]. Wind-Up musi mieć `und` z powodem, nie wyjątek i nie losową etykietę.

2. **Najczęstszy błąd integracji to puste lub bezliterowe wejście.** `langdetect` rzuca `LangDetectException: No features in text` dla `""`, `" "`, `"123"` (zmierzone; powtarzane na Stack Overflow [9], issue #44 [8]). CLD3 z `min_num_bytes=0` zwraca dla pustego tekstu `ja` z probability 0,7838 i `is_reliable=True` (zmierzone) [2]. fastText zwraca jakąś etykietę [14]. Wniosek: treść -> wartość `und`, wyjątek tylko dla błędu programisty.

3. **Krótki tekst jest główną osią porażki, a pewność nie ratuje sytuacji.** CLD3: `"Hello"` -> `sr` 0,8307 reliable (zmierzone; to samo w issue #31 [4]); `langdetect`: `"Hello world"` -> `nl` (#108 [8]); fastText: `"PROJECT TAGGING CRITERIA"` -> `ko` 0,068 (#1181 [14]); nasz model: `"Hello"` -> `my`, `"Hello world"` -> `und` z best `my` 0,07 (zmierzone). Sam próg confidence nie wystarcza - potrzebny margin i jawny powód.

4. **Confidence nie jest porównywalne między językami ani dobrze skalibrowane.** Użytkownicy pytają o kalibrację wprost (lingua #266 [6]), Google deprecjonuje `confidence` i `isReliable` w Translation detect v2 [16], a CLD3 uznaje za "reliable" śmieciowy wynik dla `"Hello"` (zmierzone). API ma eksponować `margin`, `top_k`, `calibrated` i dokumentować, że score to nie prawdopodobieństwo poprawności.

5. **Bezpieczeństwo wątkowe to realne źródło awarii.** CLD3 issue #42: access violation w konstruktorze `NNetLanguageIdentifier` przy pracy z wątków; obejście - globalny lock [4]. lingua deklaruje pełną thread safety [4], a NumPy ostrzega, że współdzielona mutowana tablica może co najmniej dać niespójny wynik, a w skrajnym przypadku wywalić interpreter [20]. Projekt: wagi tylko do odczytu, stan per wywołanie, lock wyłącznie na cache.

6. **Instalacja jest częścią UX.** `gcld3` nie zbudował się na Pythonie 3.13 w tej sesji (zmierzone), a GitHub/Stack Overflow pełne są zgłoszeń o Windows, macOS M2, Colab i brakach wheeli (#90, #92, #83, SO [10]) [4]. Fork `cld3-py` 3.1.0 istnieje [3]. Dla Wind-Up czysty wheel `py3-none-any` + numpy to przewaga konkurencyjna, nie detal.

7. **Wydajność: wąskim gardłem jest kodowanie, nie sieć.** Zmierzone: encode zajmuje 77% czasu (43 znaki), 81% (147 znaków), 84% (800 znaków); przy batchu 128 - 87%, a MLP tylko 13%. Syntetyczny MLP o naszych kształtach (64->128->100) w ONNX Runtime: przy N=1 brak zysku (5,2 vs 5,1 us), przy N=128 ORT jest 2,3x wolniejszy na 1 wątku (63,2 vs 27,8 us; domyślne wątki 37,1 us). ONNX nie jest dźwignią; dźwignią jest hashowanie/native encode.

8. **Jednorazowe CLI jest zdominowane przez start, nie inferencję.** Zmierzone: import 56,2 ms, ładowanie modelu 37,1 ms, pierwsza predykcja 46,0 ms; rozgrzana predykcja 0,06-2,4 ms zależnie od długości. Stąd CLI musi mieć tryb strumieniowy (`--jsonl`) i nie może ładować modelu per linia.

9. **Batch musi mieć kontrakt N-wejść/N-wyjść.** Obecny `predict_many` filtruje `None` (`[result for result in results if result is not None]`) i przerywa cały batch wyjątkiem przy jednym bezliterowym elemencie (zmierzone: `predict_many(["Hello", "", "Bonjour"])` -> `ValueError`). fastText przyjmuje listę tekstów [12], lingua ma metody równoległe [4], DeepL limit 50 tekstów [17].

10. **Zakres i spany to osobny przypadek produktowy.** lingua zwraca `DetectionResult(start_index, end_index, word_count, language)` [4], CLD3 ma `byte_ranges` w C++, ale binding Pythona ich nie eksponuje (issue #25 [4]; potwierdzone w `pybind_ext.cc` [2]). To nice-to-have na v2, nie must-have v1.

## 2. Matryca konkurencji i szczegóły

### 2.1 Matryca funkcji

Legenda: M = must-have dla Wind-Up v1, N = nice-to-have, S = celowo pomijamy.

| Funkcja | fastText | lingua 2.2 | CLD3 | langdetect | Chmura / DeepL | Wind-Up |
|---|---|---|---|---|---|---|
| Etykieta dla 1 tekstu | tak | tak/None | tak/und | tak/wyjątek | tak | **M** |
| top-k + score | `k`, `threshold` | `confidence_values` | `FindTopNMostFreqLangs` | `detect_langs` | Azure `alternatives[]` | **M** |
| Jawny unknown | brak | `None` | `und` | wyjątek | DeepL statusy | **M**: `und` + `und_reason` |
| Margin top1-top2 | brak | brak (jest relative distance) | brak (jest `is_reliable`) | brak | brak | **M**: `margin` |
| Kalibracja / acceptance | brak | `minimum_relative_distance` | `is_reliable` | brak | brak | **M**: `calibrated`, próg + margin floor |
| Batch N-in/N-out | lista tekstów | metody równoległe | brak (pętla) | brak | DeepL 50, Azure documents[] | **M** |
| allowed_languages | brak | builder z listą języków | brak | brak (prośby #71, #84 [8]) | Azure `countryHint` (nie to samo) | **M** |
| Thread safety | brak deklaracji | deklarowana [4] | problemy (#42 [4]) | brak deklaracji | n/d | **M** |
| Wersja modelu w wyniku | brak | brak | brak | brak | Azure `modelVersion` | **M** |
| Limit długości | MAX_LINE_SIZE tokenów [12] | brak twardego | 10 000 bajtów [1] | 10 000 znaków [7] | AWS 100 KB | **M** |
| Spans / mixed text | brak | `DetectionResult` | `byte_ranges` (C++ only) | brak | Azure predominant | **N** (v2) |
| Skrypt | brak | brak | podział po skrypcie | brak | Azure ISO 15924 | **N** (v2) |
| Async API | brak | brak (parallel sync) | brak | brak | Azure async, MDN async | **S** (dokumentujemy executor) |
| Serwer HTTP / endpoint | brak | brak | brak | brak | tak | **S** (inny produkt) |
| Streaming LID | brak | spans | skrypt spans | brak | DeepL batche | **N** (CLI JSONL w v1) |
| Transliteracja / hint kraju | brak | brak | brak | brak | Azure/Translator | **S** |
| Pobieranie modelu z sieci | model osobno | model w pakiecie | model w pakiecie | profile w pakiecie | n/d | **S** (offline) |
| Telemetria domyślnie | brak | brak | brak | brak | n/d | **S** |

### 2.2 fastText (Meta)

Sygnatury z dokumentacji Pythona [12]:

```python
import fasttext

model = fasttext.load_model("lid.176.ftz")
labels, probs = model.predict("Bonjour tout le monde")  # (('__label__fr',), array([0.98]))
labels, probs = model.predict(["tekst 1", "tekst 2"], k=3)  # batch
labels, probs = model.predict(text, k=1, threshold=0.5)  # odrzuca etykiety poniżej progu
```

- Brak klasy "unknown": zawsze jest jakaś etykieta z 176 (modele `lid.176.*`) [13].
- `threshold` może wyciąć wszystko - wtedy wraca pusta krotka, którą klient musi obsłużyć.
- Nowa linia jest separatorem linii, a tokenizacja dzieli tylko po ASCII whitespace [12]. Wiadomość z `\n` trzeba skleić przed predykcją - inaczej część tekstu jest traktowana jak nowy dokument.
- Pusty tekst / OOV: zwraca etykietę, nie błąd (#1100 [14]).
- Liczne skargi: interpunkcja zmienia wynik `fr` -> `en` (#495 [14]), brak języków (#1088), stary model (#1323), chiński bez granic słów (#1045), `sh` spoza ISO (#964) [14].

### 2.3 lingua 2.2.0 (Rust + Python)

Sygnatury sprawdzone w zainstalowanym pakiecie [4]:

```python
from lingua import Language, LanguageDetectorBuilder

detector = (
    LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.POLISH)
    .with_minimum_relative_distance(0.9)
    .with_preloaded_language_models()
    .build()
)
detector.detect_language_of(text)  # Language | None
detector.detect_multiple_languages_of(text)  # list[DetectionResult(start_index, end_index, word_count, language)]
detector.compute_language_confidence_values(text)  # list[ConfidenceValue(language, value)] malejąco
detector.compute_language_confidence(text, Language.ENGLISH)  # float
detector.detect_languages_in_parallel_of(texts)  # list[Language | None]
detector.detect_multiple_languages_in_parallel_of(texts)
detector.compute_language_confidence_values_in_parallel(texts)
detector.unload_language_models()
```

- `None` zamiast wyjątku dla `""`, `" "`, `"123"` (zmierzone).
- Builder: `from_all_languages`, `from_iso_codes_639_1/3`, `with_low_accuracy_mode`, `with_preloaded_language_models`, `with_minimum_relative_distance` [4].
- Thread-safe wg README; modele współdzielone między instancjami [4].
- Wersja 2.2.0 wymaga Pythona >= 3.12 (METADATA [4]).
- Pamięć: zgłoszone 1,8 GB bez preload i 2,6 GB z preload dla wszystkich języków (2022 [5]); `unload_language_models()` nie oddaje pamięci systemowi (#258 [6]).
- Skargi: gorsza trafność od fastText na krótkich tekstach łacińskich (#267 [6]), spany gubią końcowe znaki (#247 [6]), pytanie o kalibrację (#266 [6]).
- Pułapka `allowed_languages`: z tylko EN+DE tekst `"Bonjour le monde"` został sklasyfikowany jako GERMAN (zmierzone). Ograniczenie zbioru usuwa kandydatów, ale nie dodaje wiedzy - wynik musi móc powiedzieć `und`.

### 2.4 CLD3 / gcld3 / cld3-py

Binding Pythona [2]:

```python
import gcld3

detector = gcld3.NNetLanguageIdentifier(min_num_bytes=0, max_num_bytes=1000)
result = detector.FindLanguage(text)
# Result(language='en', probability=0.97, is_reliable=True, proportion=1.0)
results = detector.FindTopNMostFreqLangs(text, num_langs=3)
# [Result(...), Result(language='und', probability=0.0, ...), ...]
```

Stałe z nagłówka i źródła C++ [1], potwierdzone lokalnie przez binding [2]:

| Stała | Wartość |
|---|---|
| `kUnknown` | `"und"` |
| `kMinNumBytesToConsider` (domyślny konstruktor) | 140 |
| `kMaxNumBytesToConsider` | 700 |
| `kMaxNumInputBytesToConsider` | 10 000 |
| `kReliabilityThreshold` | 0,7 |
| `kReliabilityHrBsThreshold` | 0,5 |

- Domyślny konstruktor dla krótkiego tekstu zwraca `und` (zmierzone: `"Hello"` -> `und`, `"x"*140` -> `und`). To bezpieczne, ale nieużyteczne dla czatu.
- `min_num_bytes=0` daje pewne siebie bzdury: `""` -> `ja` 0,7838 reliable; `"Hello"` -> `sr` 0,8307 reliable (zmierzone). Dwa tryby tej samej biblioteki mają przeciwne wady.
- `byte_ranges` istnieje w C++, ale nie w bindingu Pythona (#25 [4]).
- Problemy z instalacją na Windows/macOS/Colab (#90, #92, #83, SO [10]) [4]; projekt zarchiwizowany (#94) [4].
- `FindTopNMostFreqLangs` dopełnia listę wpisami `und` z proportion 0 (zmierzone).

### 2.5 langdetect (Python)

```python
from langdetect import detect, detect_langs, DetectorFactory

DetectorFactory.seed = 0  # bez tego wynik niedeterministyczny
detect(text)  # "pl" albo LangDetectException
detect_langs(text)  # [pl:0.99, en:0.005, ...] (lista Language(lang, prob))
```

- 55 języków, port z 2014, ostatnie wydanie 2021 [7].
- Domyślny limit tekstu: 10 000 znaków (`set_max_text_length` [7]).
- Wyjątek dla pustego/bezliterowego tekstu; użytkownicy muszą go łapać w każdym wierszu tabeli [9].
- Niedeterminizm na krótkim tekście, np. wielkie litery `~95% en, ~5% de` (#120 [8]).
- Skargi na trafność: `"Hello world"` -> `nl` (#108), `"I love you"` -> `sk` (#105), `"no"` -> Tagalog (#59) [8].

### 2.6 API przeglądarkowe (MDN)

```js
const detector = await LanguageDetector.create({ expectedInputLanguages: ["en-US", "zh"] });
const results = await detector.detect(text);   // [{detectedLanguage, confidence}, ...] malejąco
await detector.measureInputUsage(text);
detector.inputQuota;
detector.destroy();
```

Źródło: MDN [15]. Wzorzec dla nas: jawny limit wejścia (`inputQuota`), asynchroniczność na poziomie API i `destroy()` zamiast wycieku zasobów. W Pythonie odpowiednikiem `destroy()` jest kontekst menedżera (`with LanguageDetector(...) as d:`) - nice-to-have.

### 2.7 Chmura i LibreTranslate (po fali 1)

Z raportu 07 fali 1 (źródła tam zweryfikowane): Azure Language zwraca `detectedLanguage{name, iso6391Name, confidenceScore}`, skrypt ISO 15924 dla >= 12 znaków, `documents[]` z `id`, limit 100 dokumentów / 50 000 znaków, asynchroniczne wyniki 24 h [16]; Azure Translator dodatkowo `alternatives[]`, `isTranslationSupported`, `isTransliterationSupported`; AWS Comprehend przyjmuje 100 KB i zwraca `Languages[{LanguageCode, Score}]`; DeepL detect (beta) przyjmuje do 50 tekstów i zwraca `detection_status`; Google Translation v2 ma `confidence` i `isReliable` oznaczone jako przestarzałe; LibreTranslate `POST /detect {q}` zwraca `[{language, confidence 0-100}]` i dla krótkich tekstów potrafi wrócić `en` z confidence 0 [18].

Wspólny wzorzec chmury: wejście wielo-elementowe z `id`, wynik uporządkowany, limit rozmiaru, jawny status. Wspólna luka: ujawnianie `confidence` bez gwarancji, że jest kalibrowane.

### 2.8 Na co narzekają użytkownicy (sprawdzone zgłoszenia i dyskusje)

| Motyw | Dowody |
|---|---|
| Puste / bezliterowe wejście | langdetect #44, #12; SO "No features in text" (kilka pytań) [8][9]; fastText #1100 [14]; CLD3 pusty string z min=0 (zmierzone) [2] |
| Krótki tekst i pojedyncze słowa | CLD3 #31 [4]; langdetect #108, #110 [8]; lingua #267 [6]; nasz `"Hello"` -> `my` (zmierzone) |
| Bliskie języki / mylone | `nb/da`, `bs/hr` (fala 1); CLD3 `"Hello"` -> `sr` (zmierzone) [2] |
| Niedeterminizm | langdetect #120 [8]; brak seeda jest domyślny |
| Pamięć | lingua #51, #258 [5][6]; fastText: 136 MB RSS (fala 1) vs 917 kB pliku [13] |
| Instalacja / brak wheeli | CLD3 #90, #92, #83 [4]; SO gcld3 Windows [10]; moja nieudana budowa gcld3 na 3.13 |
| Współbieżność | CLD3 #42 [4] |
| Brak spanów | CLD3 #25 [4]; lingua #247 [6] |
| Kalibracja / pewność | lingua #266 [6]; Google deprecacja confidence [16] |
| Zbyt mało języków | fastText #1088, #964 [14]; CLD3 #93 (zh-Hant), #96 [4] |

### 2.9 Najczęstsze błędy integracji (wnioski)

1. Wywołanie detektora na pustych komórkach tabeli bez walidacji wejścia (langdetect).
2. Traktowanie `confidence` jak prawdopodobieństwa poprawności i porównywanie go między językami.
3. Używanie `is_reliable` jako gwarancji - CLD3 dla `"Hello"` daje `True` (zmierzone).
4. Przekazywanie tekstu z `\n` do fastText bez sklejenia linii.
5. Ignorowanie `None` / `und` / pustej krotki i wpadanie w `TypeError`/`NoneType` (SO [11]).
6. Brak seeda w langdetect i niestabilne testy.
7. Instalacja gcld3 ze źródeł na nowym Pythonie i brak protobufa [4].
8. Ograniczenie zbioru języków bez `und` - model zawsze wybierze coś z listy (lingua: francuski jako niemiecki, zmierzone) [4].
9. Współdzielenie jednej instancji detektora bez sprawdzenia thread safety (CLD3).
10. Ładowanie modelu per żądanie zamiast raz na proces.

## 3. Specyfikacja API i plan benchmarków

### 3.1 Format wyniku

```json
{
  "schema_version": 1,
  "language": "und",
  "best_language": "my",
  "confidence": 0.0701,
  "margin": 0.0089,
  "uncertain": true,
  "calibrated": true,
  "und_reason": "low_margin",
  "top_k": [
    {"language": "my", "score": 0.0701},
    {"language": "yo", "score": 0.0611},
    {"language": "en", "score": 0.0568}
  ],
  "allowed_languages": null,
  "truncated": false,
  "model_version": "v23"
}
```

Reguły:

- Klucze istniejące dziś (`language`, `best_language`, `confidence`, `margin`, `uncertain`, `calibrated`) nie zmieniają nazw ani znaczenia. Nowe klucze są dodawane.
- `language` to etykieta z `languages` albo `"und"`. `best_language` to zawsze konkretna etykieta (nawet przy `und`), żeby dało się debugować.
- `confidence` = softmax po temperaturze dla najlepszej etykiety; `margin` = top1 - top2. Oba w `[0, 1]`. Dokumentacja musi mówić, że nie są porównywalne między językami.
- `top_k` posortowane malejąco, remisy rozstrzygane kodem języka rosnąco (determinizm). Suma score <= 1.
- `und_reason` przyjmuje wyłącznie wartości z enuma:

```python
UndReason = Literal[
    "empty_text",
    "no_letters",
    "too_short",
    "member_disagreement",
    "ambiguous_word",
    "language_not_allowed",
    "low_margin",
    "low_confidence",
    "guard_veto",
]
```

Kolejność pierwszeństwa (normatywna): `empty_text` > `no_letters` > `too_short` > `member_disagreement` > `ambiguous_word` > `language_not_allowed` > `low_margin` > `low_confidence`. `guard_veto` występuje tylko w wyniku guarded i zastępuje powód, gdy weto jest przyczyną. `language_not_allowed` tylko wtedy, gdy top-1 bez maski jest poza zbiorem allowed.

### 3.2 Sygnatury Pythona

```python
class LanguageDetector:
    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        allowed_languages: Collection[str] | None = None,
        min_letters: int = 1,
        cache_size: int = 1000,
    ) -> None: ...

    @property
    def languages(self) -> tuple[str, ...]: ...
    @property
    def model_version(self) -> str: ...

    def predict(self, text: str) -> str: ...
    def predict_many(self, texts: Sequence[str], batch_size: int = 128) -> list[str]: ...

    def predict_details(
        self,
        text: str,
        *,
        top_k: int = 1,
        allowed_languages: Collection[str] | None = None,
    ) -> Detection: ...
    def predict_many_details(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 128,
        top_k: int = 1,
        allowed_languages: Collection[str] | None = None,
    ) -> list[Detection]: ...

    def predict_ticket(
        self,
        title: str,
        description: str = "",
        *,
        allow_uncertain: bool = False,
    ) -> str: ...
    def predict_ticket_details(
        self,
        title: str,
        description: str = "",
        *,
        top_k: int = 1,
        allowed_languages: Collection[str] | None = None,
    ) -> Detection: ...

    def predict_guarded_ticket(
        self,
        title: str,
        description: str = "",
        *,
        cutoff: float = 0.65,
    ) -> str: ...
    def predict_guarded_ticket_details(
        self,
        title: str,
        description: str = "",
        *,
        cutoff: float = 0.65,
        top_k: int = 1,
    ) -> GuardedDetection: ...

    def clear_cache(self) -> None: ...
    def __enter__(self) -> "LanguageDetector": ...
    def __exit__(self, *exc) -> None: ...
```

```python
from typing import TypedDict


class Candidate(TypedDict):
    language: str
    score: float


class Detection(TypedDict):
    schema_version: int
    language: str  # etykieta albo "und"
    best_language: str
    confidence: float
    margin: float
    uncertain: bool
    calibrated: bool
    und_reason: UndReason | None
    top_k: list[Candidate]
    allowed_languages: list[str] | None
    truncated: bool
    model_version: str


class GuardedDetection(Detection):
    guard: "GuardInfo"


class GuardInfo(TypedDict):
    cutoff: float
    vetoed: bool
    sentences_scored: int
    veto: "VetoInfo | None"


class VetoInfo(TypedDict):
    start: int  # offset w przygotowanym tekście, nie w oryginale
    end: int
    language: str
    confidence: float  # bez zwracania treści zdania
```

### 3.3 Semantyka

**Treść vs błąd.** Każdy `str` jest poprawnym wejściem. Pusty, biały, cyfry, emoji, URL - zwracają `und` z powodem. Wyjątki są tylko dla błędów programisty i zasobów:

| Sytuacja | Zachowanie |
|---|---|
| `text` nie jest `str` (np. `bytes`, `None`) | `TypeError` |
| `batch_size < 1`, `top_k < 1`, `cutoff` poza `(0, 1)` | `ValueError` |
| nieznany kod w `allowed_languages` | `UnsupportedLanguageError(ValueError)` |
| brak/uszkodzony model | `ModelLoadError(RuntimeError)` |
| błąd wewnętrzny | propaguje |

Hierarchia: `LanguageDetectorError(Exception)`; `ModelLoadError(LanguageDetectorError)`; `UnsupportedLanguageError(LanguageDetectorError, ValueError)`.

To jest zmiana zachowania: dziś `predict("")` i `predict_many(["", ...])` rzucają `ValueError` (zmierzone). Wersja 0.y.z pozwala to zmienić; changelog musi to opisać. `predict_ticket(..., allow_uncertain=True)` już dziś zwraca `und` dla bezliterowego tekstu.

**Kontrakt batcha.** `len(output) == len(input)` zawsze; kolejność zachowana; `[]` -> `[]`; duplikaty dozwolone; każdy element niezależny; walidacja typów całej listy przed jakąkolwiek predykcją; brak `None` w wyniku. `texts` musi być `Sequence[str]` (nie generator) w v1. `predict` i `predict_many` stosują tylko `und` strukturalny (`empty_text`, `no_letters`, `too_short`); pełną politykę akceptacji stosuje `predict_details`.

**allowed_languages.** Walidacja podzbioru `self.languages`; duplikaty usuwane; pusty zbiór -> `ValueError`. Maskowanie logitów przed softmax (`-inf` poza zbiorem), renormalizacja, `top_k` tylko z dozwolonych. Wynik nigdy nie jest spoza zbioru. Dokumentacja musi ostrzegać: ograniczenie nie dodaje wiedzy, a zbyt wąski zbiór wymusza błędną odpowiedź, jeśli `und` nie przejdzie akceptacji.

**top_k.** `1 <= top_k <= len(dozwolonych etykiet)`; inaczej `ValueError`. W `predict_details` domyślnie 1, więc obecny kształt wyniku się nie zmienia; CLI domyślnie pokazuje 3 w trybie `--explain`/JSON.

**Thread safety.** Po `__init__` wagi są immutable. Jedyne mutowane struktury to cache (lock) i leniwe słowniki (lock). Zwracane `dict`y są świeże - klient może je mutować. `predict_many` nie tworzy wątków w v1. Dokumentacja podaje `threadpoolctl.threadpool_limits(1)` dla serwerów, bo BLAS może przepełnić wątki [20][21].

**Cache.** Dziś cache trzyma surowe teksty w pamięci (`dict[str, str]`, 1000 wpisów). Zmiana: klucz = `blake2b(text)`, LRU z limitem, `cache_size=0` wyłącza. To zmniejsza retencję danych użytkownika w pamięci.

**Wersjonowanie.** Pakiet wg SemVer [26]. `schema_version` w wyniku rośnie tylko przy zmianie łamiącej JSON. `model_version` jest niezależny od wersji pakietu. Deprecacje: jedno minor wydanie z `DeprecationWarning`, usunięcie dopiero w kolejnym major. CLI `--version` drukuje wersję pakietu i modelu.

**Determinizm.** Te same wejścia i model dają identyczne wyniki w tym samym środowisku; brak losowości w inferencji. Test golden musi to sprawdzać.

**Limity.** Domyślnie bez twardego limitu znaków, ale `encoding_options.max_length` już obcina cechy (2000 znaków, sprawdzone w kodzie). Wynik ma `truncated: bool` (dodać), a dokumentacja mówi, że etykieta dotyczy pierwszych `max_length` znaków. Dla CLI limit wejścia to 10 MB na element (ochrona pamięci).

### 3.4 predict_ticket i guarded

- `predict_ticket` zachowuje obecne zachowanie: wybór źródła żądania, normalizacja, `und` przy `allow_uncertain=True`.
- `predict_ticket_details` stosuje acceptance do oczyszczonego tekstu i zwraca ten sam `Detection`.
- `predict_guarded_ticket` zachowuje sygnaturę i wynik `str`. Nowa wersja `_details` zwraca `guard.veto` z offsetem i pewnością, ale nigdy treści zdania (prywatność).
- Guard nie może zmienić wyniku zaakceptowanego całego biletu na język spoza `allowed_languages`.

### 3.5 CLI

```
windup-lang --version
windup-lang predict [TEXT ...] [--input PATH ...] [--model PATH]
                    [--json | --jsonl] [--top-k K] [--batch-size N]
                    [--allowed-languages en,pl,...] [--min-letters N]
                    [--ticket] [--title T] [--description D]
                    [--fail-on-und] [--explain]
```

Wejście:

- `TEXT ...` - każdy argument to jeden element.
- `-` - stdin; bez `--jsonl` cały strumień to jeden tekst, z `--jsonl` jedna linia = jeden element.
- `--input PATH` (wielokrotne) - pliki; bez `--jsonl` cały plik to jeden element, z `--jsonl` linia = element.
- Mieszanie źródeł dozwolone; przetwarzanie w kolejności argumentów.
- UTF-8 strict; błąd dekodowania -> komunikat i exit 1.
- `--jsonl` przetwarza strumieniowo, linia po linii, stała pamięć (wymóg dla 1 mln linii).

Wyjście:

- Domyślnie: jedna linia na wynik, sama etykieta (`pl` albo `und`).
- `--explain`: `pl\tbest=pl\tscore=0.93\tmargin=0.41\treason=-`.
- `--json`: jeden dokument JSON - obiekt przy 1 wyniku, lista przy wielu.
- `--jsonl`: jeden obiekt `Detection` na linię, bez tablicy (format JSON Lines [31]).
- Logi i błędy na stderr, nigdy na stdout.

Kody wyjścia:

| Kod | Znaczenie |
|---|---|
| 0 | sukces (także `und`) |
| 1 | błąd działania: model, IO, dekodowanie |
| 2 | błąd użycia (argparse) |
| 3 | `--fail-on-und` i co najmniej jeden `und` |

Dodatkowo: `NO_COLOR` respektowane, brak kolorów gdy nie TTY, brak promptów (biblioteka nic nie pobiera), `SIGPIPE` obsłużony cicho, `--help` z przykładami [19].

### 3.6 Obserwowalność i prywatność

Metryki (opcjonalny hook, bez zależności w base install). Preferujemy histogramy zamiast summary, bo kwantyle z summary nie agregują się między instancjami [30]:

| Metryka | Typ | Etykiety | Uwaga |
|---|---|---|---|
| `windup_lid_requests_total` | counter | `method`, `outcome` | outcome: ok/und/error |
| `windup_lid_und_total` | counter | `reason` | bez języka |
| `windup_lid_latency_seconds` | histogram | `method`, `batch_size` | p50/p95/p99 z kubłów |
| `windup_lid_text_bytes` | histogram | brak | rozkład długości |
| `windup_lid_top1_confidence` | histogram | brak | dryf kalibracji |
| `windup_lid_margin` | histogram | brak | |
| `windup_lid_cache_hits_total` | counter | `hit` | hit/miss |
| `windup_lid_model_info` | gauge | `model_version`, `schema_version` | zawsze 1 |

Zasady: żadnych etykiet z tekstem; język jako etykieta metryki jest opcjonalny (100 wartości = niska kardynalność, ale może ujawniać pochodzenie użytkownika). Domyślnie metryki są wyłączone; włączane jawnie przez integratora.

Logi: domyślnie tylko zdarzenia błędów. Format JSON, pola: `event`, `model_version`, `language`, `und_reason`, `chars`, `duration_ms`, `input_sha256` (pełny hash, nie skrót - skrót 8 znaków da się złamać słownikiem dla krótkich tekstów). Nie logować tekstu. Debug z tekstem tylko przez jawną zmienną środowiskową, z obcięciem do 64 znaków. OWASP: usuwać/maskować PII, logi strukturalne, limitować rozmiar wejścia [24].

Dryf: tygodniowe okno, rozkłady przewidywanych języków, `und` rate, buckety długości i skryptu, histogram confidence. PSI jako metryka (progi 0,1 / 0,25 to konwencja, nie udowodniony fakt - trzeba potwierdzić na naszych danych):

```
PSI = sum_i (p_i - q_i) * ln(p_i / q_i)
```

Dodatkowo test KS dla confidence i długości, oraz nocna ewaluacja golden set: alert gdy top-1 agreement per język spadnie > 1 pp albo `und` rate wzrośnie o > 5 pp względem mediany z 7 dni. Alerty na zmianę, nie na samą wartość.

### 3.7 Pakowanie

Docelowy layout (dzisiejsze płaskie moduły opakowane, stare importy zostają jako aliasy):

```
src/windup_lang/__init__.py
src/windup_lang/detector.py        # z language_detector.py
src/windup_lang/cli.py
src/windup_lang/data/__init__.py
src/windup_lang/data/model.npz
src/windup_lang/data/languages.json
tests/
```

`pyproject.toml` (minimum):

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "windup-lang"
version = "0.2.0"
requires-python = ">=3.10"
dependencies = ["numpy>=1.24", "ftfy>=6"]
license = "MIT"
license-files = ["LICENSE", "MODEL_LICENSE.md"]

[project.scripts]
windup-lang = "windup_lang.cli:main"

[project.optional-dependencies]
bench = ["pyperf", "psutil", "threadpoolctl"]
test = ["pytest", "hypothesis"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
"windup_lang.data" = ["*.npz", "*.json"]
```

Model czytany przez `importlib.resources` [32], nie przez `__file__`:

```python
from importlib.resources import files

with files("windup_lang.data").joinpath("model.npz").open("rb") as f:
    meta, model = load_model(f)
```

(Jeśli `load_model` wymaga ścieżki, użyć `as_file()`.) Wheel `py3-none-any` z modelem w środku to jedna instalacja na każdym systemie - bez kompilatora, bez pobierania modelu [25].

Publikacja: tag `v*` -> build (`python -m build`), `twine check`, instalacja wheela w czystym venv, smoke test, dopiero potem publish. PyPI Trusted Publishing przez OIDC, uprawnienie `id-token: write`, bez długożyciowego tokena [27].

### 3.8 Plan mikrobenchmarków

Sprzęt do pomiarów: Apple M2 Pro (ta maszyna) do baseline'u; decyzje wydajnościowe wymagają dodatkowo co najmniej jednego x86-64 Linux z VNNI (bo tam int8/ONNX może wyglądać inaczej [22]).

| Etap | Backend | Batch | Długości (znaki) | Wątki | Cache | Cel |
|---|---|---|---|---|---|---|
| A0 | numpy | 1 | 5 / 50 / 500 | 1 | cold | import, load, first call |
| A1 | numpy | 1 / 32 / 128 / 1024 | 5 / 50 / 500 / 2000 | 1 | warm | p50/p95/p99, texts/s |
| A2 | numpy | 128 | 120 | 1 / N / 2N | warm | skalowanie, oversubscription |
| A3 | numpy | 1 / 128 | 5 / 2000 | 1 | warm | stabilność p99 (100 tys. próbek) |
| B1 | ONNX Runtime | 1 / 128 | 50 / 500 | 1 / default | warm | tylko jeśli udział sieci w A1 > 25% |
| B2 | native encode (prototyp) | 1 / 128 | 50 / 500 | 1 | warm | tylko jeśli udział encode w A1 > 60% |

Protokół:

- Rozgrzewka: >= 1000 wywołań lub 0,5 s na komórkę.
- Minimum 10 000 próbek na komórkę dla p99 (ogon to ~100 obserwacji); dla p99,9 - 100 000. To arytmetyka, nie gwarancja dokładności.
- 5 niezależnych procesów na komórkę; raportujemy medianę p50/p95/p99 oraz rozrzut między procesami. Różnica jest istotna tylko wtedy, gdy zakresy z powtórzeń się nie pokrywają.
- Zamknięta pętla dla latency pojedynczego wywołania; otwarta (Poisson) dla ogona przy zadanym QPS. Przy zamkniętej pętli korygować coordinated omission (`recordValueWithExpectedInterval` w HdrHistogram) [22].
- Zapisywać surowe próbki (albo HdrHistogram) do pliku JSON z metadanymi: commit, SHA-256 modelu, CPU, OS, Python, numpy, BLAS, data. pyperf daje gotowy format i kalibrację [23].
- Pamięć: osobny proces na konfigurację. Trzy liczby: RSS po imporcie, RSS po załadowaniu modelu, peak `ru_maxrss`. Plus RSS po 100 tys. wywołań (wyciek). `ru_maxrss` na Linuksie jest w KiB [28], na macOS jest w bajtach (zmierzone: psutil rss 17,7 MB vs ru_maxrss 18,3 MB); nie mieszać bez normalizacji. Bieżący RSS: `/proc/<pid>/status` `VmRSS` na Linuksie (kB; man page ostrzega, że niedokładny) [29], `psutil` na macOS.
- Izolacja: zasilanie, brak innych obciążeń, pinowanie CPU na Linuksie (`taskset`), na macOS tylko porównania względne w tej samej serii.
- Nie mierzyć: GPU, wielu procesów, dokumentów > 10 tys. znaków (i tak obcinane), pojedynczych warstw sieci bez kontekstu end-to-end.

### 3.9 Progi decyzyjne

**Kiedy ONNX ma sens.** Gdy spełnione jest co najmniej jedno: (a) udział sieci w czasie end-to-end jest > 25% (u nas 13-23% - zmierzone), (b) potrzebne są wyspecjalizowane kernele int8/VNNI na dużym batchu [21], (c) jeden runtime ma obsłużyć wiele platform (web, mobilka), (d) model rośnie tak, że utrzymanie własnych kerneli numpy przestaje się opłacać. **Kiedy narzut przewyższa zysk:** mały MLP, batch 1, kodowanie w Pythonie dominuje, a ORT dokłada własną pulę wątków, która konkuruje z pulą aplikacji [21]. Wtedy zostajemy przy numpy.

| Decyzja | Próg akceptacji | Próg odrzucenia | Stan dziś |
|---|---|---|---|
| ONNX Runtime zamiast numpy | p50 >= 20% lepiej przy batchu 1 i 128; p99 nie gorszy > 10%; 100% zgodności top-1 na golden; RSS nie gorszy > 20 MB | którykolwiek warunek nie spełniony | ODRZUCONE na syntetycznym MLP: N=1 remis, N=128 ORT 2,3x wolniejszy (1 wątek) [zmierzone] |
| Native extension do encode | >= 2x p50 na 120 znakach przy batchu 1 i <= 2 tygodnie utrzymania | < 1,5x | POTENCJAŁ: encode to 81% czasu; limit Amdahla 5,3x [zmierzone] |
| Domyślny batch | najmniejszy batch z przepustowością w granicach 5% maksimum | gorszy p99 lub RSS bez zysku | 128 daje 5 184 /s, 1024 daje 5 857 /s (13% więcej) - 128 nie spełnia 5% [zmierzone] |
| Wątki (`n_jobs` lub BLAS) | p99 >= 20% lepiej i CPU-time/text nie gorszy > 20% | brak zysku | DO ZMIERZENIA |
| Nowy model | macro-F1 nie niższy; żaden język nie traci > 1 pp; p99 i RSS nie gorsze > 10% | którykolwiek warunek | DO ZMIERZENIA |
| CI gate | p50 regresja > 20% albo RSS > 15% przez 3 kolejne przebiegi | pojedynczy przebieg nie alarmuje | DO WDROŻENIA |

### 3.10 Baseline zmierzony dziś

| Miara | Wartość |
|---|---|
| `predict_details` 5 znaków | p50 0,060 ms; p95 0,066; p99 0,097 |
| 20 znaków | 0,125 / 0,142 / 0,191 ms |
| 43 znaki | 0,172 / 0,192 / 0,250 ms |
| 147 znaków | 0,479 / 0,543 / 0,655 ms |
| 800 znaków | 2,399 / 2,626 / 3,302 ms |
| `predict_many` 32 / 128 / 1024 | 2 945 / 5 184 / 5 857 tekstów/s |
| peak RSS w procesie benchmarku | 83,4 MB (`ru_maxrss`) |
| import / load / pierwsza predykcja | 56,2 / 37,1 / 46,0 ms |

To jedna seria na jednej maszynie - służy do rzędów wielkości i do kalibracji progów, nie do obietnic SLA. Deklarowane w kontekście projektu ~0,19 ms i ~56 MB RSS mieści się w tym obrazie jako mediana typowego zdania i RSS po starcie, ale pojedyncza liczba ukrywa zależność od długości i szczyt pamięci.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (DeepL statusy).** Raport 07 fali 1 mówi o "czterech statusach wyniku", a raport 01 wymienia trzy: `success`, `insufficient_confidence`, `no_language_detected` [17]. Nie weryfikowałem pełnej dokumentacji DeepL; przed publikacją matrycy trzeba ustalić liczbę statusów.
- **SPRZECZNOŚĆ (RSS projektu vs pomiar).** Projekt deklaruje ~56 MB, mój przebieg dał peak 83,4 MB. To może być peak vs steady (benchmark alokuje tablice), ale bez wspólnego protokołu pomiaru obie liczby są nieporównywalne. Rekomendacja: ustalić jeden harness i podawać trzy liczby (import, po załadowaniu, peak).
- **SPRZECZNOŚĆ (CLD3 krótki tekst).** Domyślny konstruktor zwraca `und` dla `"Hello"`, a `min_num_bytes=0` zwraca `sr` 0,83 `reliable=True` (zmierzone). Ten sam model, przeciwne wady - zależy od progu minimalnej długości, który użytkownik ustawia sam [2].
- **SPRZECZNOŚĆ (lingua "najdokładniejsza").** Twierdzenie autora i benchmark własny [4] vs zgłoszenie #267, że fastText wygrywa na krótkich tekstach łacińskich [6]. "Najdokładniejsza" zależy od zestawu języków i domeny.
- **SPRZECZNOŚĆ (pamięć lingua).** README mówi o dziesiątkach MB w runtime, użytkownik zgłosił 1,8-2,6 GB dla wszystkich języków [5], a autor potwierdza duże modele i problem z oddawaniem pamięci [6]. To różne konfiguracje (subsets vs all), ale liczby trzeba podawać z konfiguracją.
- **SPRZECZNOŚĆ (fastText pamięć).** Marketing "< 1 MB" vs 917 kB pliku [13] vs 136 MB RSS pełnego modelu (fala 1). Rozmiar pliku to nie RSS.
- **SPRZECZNOŚĆ (ONNX "szybszy").** Dokumentacja ONNX sama ostrzega, że na starym sprzęcie int8 może być wolniejszy, a kwantyzacja ma narzut [22]; mój pomiar na M2 pokazuje wolniejszy ORT przy batchu 128 [zmierzone]. Zależy od modelu, batcha i CPU.
- **SPRZECZNOŚĆ (langdetect "Production/Stable").** Klasyfikator PyPI vs niedeterminizm (#120) i ostatnie wydanie 2021 [7][8].
- **LUKA (chmura).** Brak publicznych rozmiarów i architektur modeli Azure/AWS/DeepL (fala 1).
- **LUKA (nasz ONNX).** Test był syntetycznym MLP o kształtach 64->128->100, nie pełnym eksportem naszego modelu. Do ostatecznego odrzucenia ONNX trzeba jednego prawdziwego eksportu i pomiaru end-to-end.
- **LUKA (spans).** Nie mamy danych, jak nasz model zachowuje się na tekstach mieszanych; to wymaga nowego zbioru ewaluacyjnego.
- **LUKA (WASM).** Nie sprawdzałem działania modelu w przeglądarce; nie obiecuję liczb.

## 5. Źródła

1. Google. *CLD3* - repozytorium i `src/nnet_language_identifier.h/.cc` (2016-2024, archiwum). https://github.com/google/cld3
2. Google. *gcld3 3.0.13* - binding Pythona (`gcld3/pybind_ext.cc`). https://pypi.org/project/gcld3/
3. *cld3-py 3.1.0* - fork z wheelami dla Pythona 3.10-3.14 (2026). https://pypi.org/project/cld3-py/
4. CLD3 issues #25, #31, #42, #83, #90, #92, #93, #94, #96 - zgłoszenia użytkowników. https://github.com/google/cld3/issues/31
5. Stahl, P. M. *lingua-language-detector 2.2.0* - README/METADATA (2026). https://pypi.org/project/lingua-language-detector/
6. Stahl, P. M. *lingua-py* - dyskusje i issues #51, #247, #258, #266, #267. https://github.com/pemistahl/lingua-py/issues/258 (oraz .../discussions/51)
7. Danilak, M. *langdetect 1.0.9* - README i kod (2021). https://pypi.org/project/langdetect/
8. *langdetect* issues #12, #44, #59, #71, #84, #105, #108, #110, #120. https://github.com/Mimino666/langdetect/issues/44
9. Stack Overflow. *Error using langdetect in python: "No features in text"* (2016). https://stackoverflow.com/questions/40783383
10. Stack Overflow. *Python gcld3 installation on Windows 11* (2023). https://stackoverflow.com/questions/77359968
11. Stack Overflow. *TypeError: 'NoneType' object is not subscriptable in Flask when using FastText model* (2020). https://stackoverflow.com/questions/65190382
12. Facebook Research. *fastText - Python module* (2022). https://fasttext.cc/docs/en/python-module.html
13. Facebook Research. *fastText - Language identification* (2017-2022). https://fasttext.cc/docs/en/language-identification.html
14. *fastText* issues #495, #964, #1045, #1088, #1100, #1181, #1323. https://github.com/facebookresearch/fastText/issues/1100
15. MDN Web Docs. *LanguageDetector* (Mozilla, 2025). https://developer.mozilla.org/en-US/docs/Web/API/LanguageDetector
16. Chmura LID: Microsoft. *How to perform language detection* (Azure Language, 2026); Amazon Web Services. *DetectDominantLanguage* (Comprehend); Google. *Detecting languages* (Cloud Translation). https://learn.microsoft.com/en-us/azure/ai-services/language-service/language-detection/how-to/call-api , https://docs.aws.amazon.com/comprehend/latest/dg/API_DetectDominantLanguage.html , https://cloud.google.com/translate/docs/detect-language
17. DeepL. *Detect Language* (API reference, beta). https://developers.deepl.com/api-reference/detect-language/detect-language-beta
18. LibreTranslate. *Detect Language of Text* (API reference). https://docs.libretranslate.com/api/operations/detect
19. Prasad, A., Firshman, B., Tashian, C., Parish, E. *Command Line Interface Guidelines*. https://clig.dev/
20. NumPy Developers. *Thread Safety* i *Writing Performant NumPy Code with Multi-Core CPUs*. https://numpy.org/doc/stable/reference/thread_safety.html , https://numpy.org/devdocs/user/basics.performant_code.html
21. ONNX Runtime. *Thread management* i *Quantize ONNX models* (Microsoft). https://onnxruntime.ai/docs/performance/tune-performance/threading.html , https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
22. HdrHistogram. *README* - HDR histogram i corrected recording (coordinated omission). https://github.com/HdrHistogram/HdrHistogram
23. Python Software Foundation. *pyperf* - README. https://github.com/psf/pyperf
24. OWASP. *Logging Cheat Sheet*. https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html
25. Python Packaging Authority. *Writing your pyproject.toml* i *Package Formats*. https://packaging.python.org/en/latest/guides/writing-pyproject-toml/ , https://packaging.python.org/en/latest/discussions/package-formats/
26. Preston-Werner, T. *Semantic Versioning 2.0.0*. https://semver.org/
27. Python Package Index. *Publishing to PyPI with a Trusted Publisher*. https://docs.pypi.org/trusted-publishers/
28. Linux man-pages. *getrusage(2)* - `ru_maxrss` w KiB na Linuksie. https://man7.org/linux/man-pages/man2/getrusage.2.html
29. Linux man-pages. *proc_pid_status(5)* - `VmRSS`. https://man7.org/linux/man-pages/man5/proc_pid_status.5.html ; Python *resource* - `getrusage`. https://docs.python.org/3/library/resource.html
30. Prometheus Authors. *Histograms and summaries*. https://prometheus.io/docs/practices/histograms/
31. Ward, I. *JSON Lines*. https://jsonlines.org/
32. Python Software Foundation. *importlib.resources*. https://docs.python.org/3/library/importlib.resources.html
