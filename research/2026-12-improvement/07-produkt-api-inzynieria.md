# 07 - Produkt, API i inżynieria

> Synteza raportów `raw/07-produkt-i-inzynieria.md` i `raw/w2-06-produkt-api-spec.md`,
> z pomiarami wykonanymi na tej maszynie (Apple M2 Pro, arm64, macOS, Python 3.13,
> numpy 2.5.5; jedna seria, bez pinowania CPU - rzędy wielkości, nie SLA).

## 1. Krótka odpowiedź

1. **Dojrzałe API LID zwraca wynik strukturalny, a „nie wiem" jest osobną
   wartością.** CLD3 ma `Result{language, probability, is_reliable, proportion,
   byte_ranges}` i `kUnknown = "und"`; lingua zwraca `None` albo `Language`;
   DeepL ma statusy zamiast udawania trafienia. fastText zawsze zwraca etykietę -
   dla pustego tekstu też (issue #1100).
2. **Najczęstszy błąd integracji to puste lub bezliterowe wejście.**
   `langdetect` rzuca `LangDetectException` dla `""`, `" "`, `"123"`;
   CLD3 z `min_num_bytes=0` zwraca dla pustego tekstu `ja` 0,7838
   `is_reliable=True`; fastText zwraca jakąś etykietę. Wniosek: treść ma
   zwracać `und` z powodem, a wyjątek ma być tylko dla błędu programisty.
3. **Krótki tekst to główna oś porażki, a pewność nie ratuje sytuacji.**
   CLD3: `"Hello"` → `sr` 0,8307 reliable; langdetect: `"Hello world"` → `nl`;
   nasz model: `"Hello"` → `my`, `"Hello world"` → `und` z best `my` 0,07.
4. **Confidence nie jest porównywalne między językami ani dobrze
   skalibrowane.** Google deprecjonuje `confidence` i `isReliable` w detect v2;
   CLD3 uznaje śmieciowy wynik za „reliable". API ma eksponować `margin`,
   `top_k`, `calibrated` i dokumentować, że score to nie prawdopodobieństwo
   poprawności.
5. **Bezpieczeństwo wątkowe to realne źródło awarii.** CLD3 issue #42: access
   violation w konstruktorze przy pracy z wątków; obejście - globalny lock.
   NumPy ostrzega, że współdzielona mutowana tablica może dać niespójny wynik
   albo wywalić interpreter. Projekt: wagi tylko do odczytu, stan per wywołanie,
   lock wyłącznie na cache.
6. **Instalacja jest częścią UX.** `gcld3` nie zbudowało się na Pythonie 3.13
   w tej sesji; zgłoszenia o Windows, macOS M2, Colab i brakach wheeli są
   liczne. Dla Wind-Up czysty wheel `py3-none-any` + numpy to przewaga
   konkurencyjna, nie detal.
7. **Wąskim gardłem wydajności jest kodowanie, nie sieć.** Encode zajmuje
   77% czasu (43 znaki), 81% (147), 84% (800), a przy batchu 128 - 87%;
   MLP tylko 13%. To ustala priorytet: optymalizuj hashowanie/encode, nie sieć.
8. **ONNX Runtime nie jest dźwignią dla naszego MLP.** Na syntetycznym MLP
   o naszych kształtach: przy N=1 remis (5,2 vs 5,1 µs), przy N=128 ORT był
   2,3× wolniejszy na jednym wątku (63,2 vs 27,8 µs; domyślne wątki 37,1 µs).
   PEŁNY eksport naszego modelu nie został jeszcze zmierzony - to jedyna
   otwarta część werdyktu.
9. **Jednorazowe CLI jest zdominowane przez start, nie inferencję.**
   Import 56,2 ms, ładowanie modelu 37,1 ms, pierwsza predykcja 46,0 ms;
   rozgrzana predykcja 0,06-2,4 ms zależnie od długości. Dlatego CLI musi mieć
   tryb strumieniowy (`--jsonl`) i nie może ładować modelu per linia.
10. **Batch musi mieć kontrakt N-wejść/N-wyjść.** Obecny `predict_many`
    filtruje `None` i przy jednym bezliterowym elemencie rzuca wyjątek
    (zmierzone: `predict_many(["Hello", "", "Bonjour"])` → `ValueError`).

## 2. Matryca konkurencji (skrót)

Legenda: M = must-have v1, N = nice-to-have, S = celowo pomijamy.

| Funkcja | fastText | lingua 2.2 | CLD3 | langdetect | Chmura/DeepL | Wind-Up |
|---|---|---|---|---|---|---|
| Etykieta dla 1 tekstu | tak | tak/None | tak/und | tak/wyjątek | tak | **M** |
| top-k + score | `k`, `threshold` | `confidence_values` | `FindTopN...` | `detect_langs` | Azure `alternatives[]` | **M** |
| Jawny unknown | brak | `None` | `und` | wyjątek | DeepL statusy | **M**: `und` + `und_reason` |
| Margin top1-top2 | brak | relative distance | `is_reliable` | brak | brak | **M** |
| Kalibracja/acceptance | brak | `minimum_relative_distance` | `is_reliable` | brak | brak | **M** |
| Batch N-in/N-out | lista tekstów | metody równoległe | pętla | brak | DeepL 50, Azure `documents[]` | **M** |
| allowed_languages | brak | builder z listą | brak | brak | Azure `countryHint` (nie to samo) | **M** |
| Thread safety | brak deklaracji | deklarowana | problemy (#42) | brak deklaracji | n/d | **M** |
| Wersja modelu w wyniku | brak | brak | brak | brak | Azure `modelVersion` | **M** |
| Limit długości | `MAX_LINE_SIZE` | brak twardego | 10 000 B | 10 000 znaków | AWS 100 KB | **M** |
| Spans / mixed text | brak | `DetectionResult` | `byte_ranges` (C++ only) | brak | Azure predominant | **N** (v2) |
| Skrypt | brak | brak | podział po skrypcie | brak | Azure ISO 15924 | **N** (v2) |
| Async API | brak | parallel sync | brak | brak | Azure async | **S** (dokumentujemy executor) |
| Serwer HTTP | brak | brak | brak | brak | tak | **S** (inny produkt) |
| Streaming LID | brak | spans | skrypt spans | brak | DeepL batche | **N** (CLI JSONL v1) |
| Pobieranie modelu z sieci | model osobno | w pakiecie | w pakiecie | profile w pakiecie | n/d | **S** (offline) |
| Telemetria domyślnie | brak | brak | brak | brak | n/d | **S** |

## 3. Zmierzony baseline wydajności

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

Deklarowane w dokumentacji ~0,19 ms i ~56 MB RSS mieści się w tym obrazie jako
mediana typowego zdania i RSS po starcie, ale pojedyncza liczba ukrywa
zależność od długości i szczyt pamięci. **Rekomendacja:** ustalić jeden harness
i podawać trzy liczby (po imporcie, po załadowaniu modelu, peak) z konfiguracją.

## 4. Format wyniku i API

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
- Klucze istniejące dziś (`language`, `best_language`, `confidence`, `margin`,
  `uncertain`, `calibrated`) nie zmieniają nazw ani znaczenia; nowe są dodawane.
- `language` to etykieta z `languages` albo `"und"`. `best_language` to zawsze
  konkretna etykieta (także przy `und`), żeby dało się debugować.
- `confidence` = softmax po temperaturze dla najlepszej etykiety;
  `margin` = top1 - top2. Oba w [0, 1]. Dokumentacja: **nie są porównywalne
  między językami**.
- `top_k` posortowane malejąco, remisy po kodzie języka rosnąco (determinizm),
  suma score ≤ 1.
- `und_reason` tylko z enuma: `empty_text`, `no_letters`, `too_short`,
  `member_disagreement`, `ambiguous_word`, `language_not_allowed`, `low_margin`,
  `low_confidence`, `guard_veto`. Kolejność pierwszeństwa jest normatywna;
  `guard_veto` tylko w wyniku guarded.

**Sygnatury v1:**

```python
class LanguageDetector:
    def __init__(self, model_path=None, *, allowed_languages=None,
                 min_letters=1, cache_size=1000): ...
    @property
    def languages(self) -> tuple[str, ...]: ...
    @property
    def model_version(self) -> str: ...
    def predict(self, text: str) -> str: ...
    def predict_many(self, texts: Sequence[str], batch_size: int = 128) -> list[str]: ...
    def predict_details(self, text: str, *, top_k: int = 1,
                        allowed_languages=None) -> Detection: ...
    def predict_many_details(self, texts, *, batch_size=128, top_k=1,
                             allowed_languages=None) -> list[Detection]: ...
    def predict_ticket(self, title, description="", *, allow_uncertain=False) -> str: ...
    def predict_ticket_details(self, title, description="", *, top_k=1,
                               allowed_languages=None) -> Detection: ...
    def predict_guarded_ticket(self, title, description="", *, cutoff=0.65) -> str: ...
    def predict_guarded_ticket_details(self, title, description="", *, cutoff=0.65,
                                       top_k=1) -> GuardedDetection: ...
    def clear_cache(self) -> None: ...
    def __enter__(self) -> "LanguageDetector": ...
    def __exit__(self, *exc) -> None: ...
```

**Semantyka treści vs błędu.**

| Sytuacja | Zachowanie |
|---|---|
| `text` nie jest `str` | `TypeError` |
| `batch_size < 1`, `top_k < 1`, `cutoff` poza (0,1) | `ValueError` |
| nieznany kod w `allowed_languages` | `UnsupportedLanguageError(ValueError)` |
| brak/uszkodzony model | `ModelLoadError(RuntimeError)` |
| pusty, cyfry, emoji, URL | `und` z powodem |

To zmiana zachowania (dziś `predict("")` rzuca `ValueError`), więc changelog
musi ją opisać. Wersja 0.y.z na to pozwala.

**Batch:** `len(output) == len(input)` zawsze; kolejność zachowana; `[]` → `[]`;
duplikaty dozwolone; każdy element niezależny; walidacja typów całej listy
przed jakąkolwiek predykcją; brak `None` w wyniku; generator odrzucony w v1.

**allowed_languages:** walidacja podzbioru `self.languages`; maskowanie logitów
przed softmax (`-inf` poza zbiorem), renormalizacja, `top_k` tylko z dozwolonych.
Dokumentacja musi ostrzegać: ograniczenie nie dodaje wiedzy, a zbyt wąski zbiór
wymusza błędną odpowiedź, jeśli `und` nie przejdzie akceptacji (lingua z EN+DE
sklasyfikowała francuski jako niemiecki).

**Thread safety:** po `__init__` wagi immutable; mutowany jest tylko cache
(lock) i leniwe słowniki (lock); zwracane dicty są świeże. `predict_many` nie
tworzy wątków w v1. Dla serwerów dokumentacja podaje
`threadpoolctl.threadpool_limits(1)`, bo BLAS może przepełnić wątki.

**Cache i prywatność:** dziś cache trzyma surowe teksty (`dict[str, str]`, 1000
wpisów). Zmiana: klucz `blake2b(text)`, LRU z limitem, `cache_size=0` wyłącza -
mniejsza retencja danych użytkownika w pamięci.

**Limity:** `encoding_options.max_length` już obcina cechy (2000 znaków);
wynik ma dostać `truncated: bool`, a dokumentacja ma mówić, że etykieta dotyczy
pierwszych `max_length` znaków. CLI: 10 MB na element (ochrona pamięci).

## 5. CLI

```
windup-lang --version
windup-lang predict [TEXT ...] [--input PATH ...] [--model PATH]
                    [--json | --jsonl] [--top-k K] [--batch-size N]
                    [--allowed-languages en,pl,...] [--min-letters N]
                    [--ticket] [--title T] [--description D]
                    [--fail-on-und] [--explain]
```

- `-` = stdin; bez `--jsonl` cały strumień to jeden tekst, z `--jsonl` linia =
  element. `--input` wielokrotne. UTF-8 strict.
- `--jsonl` przetwarza strumieniowo, linia po linii, stała pamięć (wymóg dla
  1 mln linii).
- Wyjście: domyślnie sama etykieta na linię; `--explain` daje
  `pl\tbest=pl\tscore=0.93\tmargin=0.41\treason=-`; `--json` jeden dokument;
  `--jsonl` jeden `Detection` na linię.
- Logi i błędy na stderr, nigdy na stdout.
- Kody wyjścia: 0 sukces (także `und`), 1 błąd działania (model, IO,
  dekodowanie), 2 błąd użycia (argparse), 3 `--fail-on-und` i co najmniej
  jeden `und`.
- `NO_COLOR`, brak kolorów poza TTY, brak promptów, `SIGPIPE` cicho,
  `--help` z przykładami (clig.dev).

## 6. Obserwowalność i prywatność

Metryki (opcjonalny hook, bez zależności w base install; histogramy zamiast
summary, bo kwantyle z summary się nie agregują):
`windup_lid_requests_total{method,outcome}`,
`windup_lid_und_total{reason}`,
`windup_lid_latency_seconds{method,batch_size}` (histogram),
`windup_lid_text_bytes`, `windup_lid_top1_confidence`, `windup_lid_margin`,
`windup_lid_cache_hits_total{hit}`,
`windup_lid_model_info{model_version,schema_version}`.

Zasady: żadnych etykiet z tekstem; język jako etykieta metryki jest opcjonalny
(100 wartości to niska kardynalność, ale może ujawniać pochodzenie użytkownika);
metryki domyślnie wyłączone.

Logi: domyślnie tylko błędy; JSON z polami `event`, `model_version`, `language`,
`und_reason`, `chars`, `duration_ms`, `input_sha256` (pełny hash - skrót 8 znaków
da się złamać słownikiem dla krótkich tekstów). Nie logować tekstu; debug
z tekstem tylko przez jawną zmienną środowiskową, obcięty do 64 znaków.

Dryf: tygodniowe okno, rozkład przewidywanych języków, `und` rate, buckety
długości i skryptu, histogram confidence; PSI (progi 0,1/0,25 to konwencja,
nie udowodniony fakt), test KS; nocna ewaluacja golden set z alertem na zmianę
(top-1 agreement spada >1 pp per język albo `und` rate rośnie o >5 pp względem
mediany z 7 dni).

## 7. Pakowanie

Docelowy layout: `src/windup_lang/` z `detector.py`, `cli.py`,
`data/model.npz`, `data/languages.json`; stare importy zostają jako aliasy.

`pyproject.toml` (minimum): `[project] name="windup-lang"`, `requires-python
>=3.10`, `dependencies=["numpy>=1.24","ftfy>=6"]`, `license="MIT"`,
`[project.scripts] windup-lang="windup_lang.cli:main"`, package-data z `*.npz`
i `*.json`. Model czytany przez `importlib.resources`, nie przez `__file__`.
Wheel `py3-none-any` z modelem w środku = jedna instalacja na każdym systemie,
bez kompilatora i bez pobierania modelu. Publikacja: tag `v*` → `python -m build`
→ `twine check` → instalacja w czystym venv → smoke test → PyPI Trusted
Publishing (OIDC, bez długożyciowego tokena).

## 8. Plan mikrobenchmarków i progi decyzyjne

Protokół: rozgrzewka ≥1000 wywołań lub 0,5 s; ≥10 000 próbek na komórkę dla
p99 (100 000 dla p99,9); 5 niezależnych procesów; raport mediany p50/p95/p99
i rozrzutu między procesami; różnica istotna tylko gdy zakresy z powtórzeń się
nie pokrywają; zamknięta pętla dla pojedynczego wywołania, otwarta (Poisson)
dla ogona; korekta coordinated omission; surowe próbki/HdrHistogram do JSON
z metadanymi (commit, SHA-256 modelu, CPU, OS, Python, numpy, BLAS);
pamięć: trzy liczby (po imporcie, po załadowaniu, peak) + RSS po 100 tys.
wywołań.

| Decyzja | Próg akceptacji | Próg odrzucenia | Stan |
|---|---|---|---|
| ONNX zamiast numpy | p50 ≥20% lepiej przy batch 1 i 128; p99 nie gorszy >10%; 100% zgodności top-1; RSS nie gorszy >20 MB | którykolwiek warunek | ODRZUCONE na syntetycznym MLP; brak pełnego eksportu |
| Native encode | ≥2× p50 na 120 znakach przy batch 1; ≤2 tygodnie utrzymania | <1,5× | POTENCJAŁ: encode to 81-87% czasu; limit Amdahla 5,3× |
| Domyślny batch | najmniejszy batch w granicach 5% maks. przepustowości | gorszy p99/RSS bez zysku | 128 daje 5184/s, 1024 daje 5857/s (13% więcej) |
| Wątki/BLAS | p99 ≥20% lepiej i CPU-time/text nie gorszy >20% | brak zysku | DO ZMIERZENIA |
| Nowy model | macro-F1 nie niższy; żaden język nie traci >1 pp; p99/RSS nie gorsze >10% | którykolwiek warunek | DO ZMIERZENIA |
| CI gate | p50 regresja >20% albo RSS >15% przez 3 kolejne przebiegi | pojedynczy przebieg nie alarmuje | DO WDROŻENIA |

## 9. Kolejność wdrożenia

1. `predict_many` N-in/N-out + `und` zamiast wyjątku (0,5-1 dnia).
2. `top_k`, `margin`, `und_reason` w `predict_details` (mały).
3. `allowed_languages` (mały; decyzja przed/po maskowaniu i renormalizacji).
4. CLI: stdin, `--json/--jsonl`, `--top-k`, `--batch-size`, wiele plików.
5. Testy deterministyczne, golden predictions, property-based (Hypothesis:
   brak NaN/Inf, kształt zgodny z liczbą tekstów, idempotentne czyszczenie,
   batch = pojedyncze wywołania, top-k sumuje się ≤1, pusty tekst → `und`).
6. Pakowanie pip/wheel + trusted publishing.
7. Obserwowalność jako opcjonalny hook.
8. Spans/skrypt dopiero po zebraniu danych o tekstach mieszanych.
9. Mikrobenchmark ONNX vs numpy vs native - pełny eksport, nie syntetyk.
10. Model card: per-language F1, domeny, kalibracja, konfuzje, „not for",
    pochodzenie danych.

## 10. Sprzeczności

- **DeepL statusy:** raport 07 mówi o czterech statusach, raport 01 wymienia
  trzy (`success`, `insufficient_confidence`, `no_language_detected`). Przed
  publikacją matrycy trzeba to ustalić.
- **RSS:** projekt deklaruje ~56 MB, benchmark dał peak 83,4 MB. To może być
  peak vs steady - bez wspólnego protokołu liczby są nieporównywalne.
- **CLD3 krótki tekst:** domyślny konstruktor zwraca `und` dla `"Hello"`,
  a `min_num_bytes=0` zwraca `sr` 0,83 reliable. Ten sam model, przeciwne wady.
- **lingua „najdokładniejsza":** twierdzenie autora i własny benchmark vs
  zgłoszenie #267, że fastText wygrywa na krótkich tekstach łacińskich.
- **Pamięć lingua:** README „dziesiątki MB" vs zgłoszone 1,8-2,6 GB dla
  wszystkich języków. Różne konfiguracje (subsets vs all).
- **fastText pamięć:** marketing „<1 MB" vs 917 kB pliku vs 136 MB RSS
  pełnego modelu. Rozmiar pliku to nie RSS.
- **ONNX „szybszy":** dokumentacja sama ostrzega, że int8 na starym sprzęcie
  bywa wolniejszy; nasz pomiar na M2 pokazał wolniejszy ORT przy batchu 128.

## 11. Luki

- Brak publicznych rozmiarów i architektur modeli Azure/AWS/DeepL.
- Nasz test ONNX był syntetycznym MLP, nie pełnym eksportem modelu.
- Brak danych, jak nasz model zachowuje się na tekstach mieszanych (spans).
- Nie sprawdzono WASM/ przeglądarki.

## 12. Źródła (wybrane, sprawdzone)

1. Google. *CLD3.* https://github.com/google/cld3
2. Google. *gcld3.* https://pypi.org/project/gcld3/
3. Pemistahl. *lingua.* https://docs.rs/lingua/latest
4. Mimino666. *langdetect.* https://pypi.org/project/langdetect/
5. Facebook Research. *fastText Python module.* https://fasttext.cc/docs/en/python-module.html
6. Meta. *fastText Language identification.* https://fasttext.cc/docs/en/language-identification.html
7. MDN. *LanguageDetector.* https://developer.mozilla.org/en-US/docs/Web/API/LanguageDetector
8. ONNX Runtime. *Thread management.* https://onnxruntime.ai/docs/performance/tune-performance/threading.html
9. NumPy. *Thread Safety.* https://numpy.org/doc/stable/reference/thread_safety.html
10. clig.dev. *Command Line Interface Guidelines.* https://clig.dev/
11. Python Packaging Authority. *Writing your pyproject.toml.* https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
12. PyPI. *Trusted Publishers.* https://docs.pypi.org/trusted-publishers/
13. DeepL. *Detect Language API.* https://developers.deepl.com/api-reference/detect-language/detect-language-beta
14. Microsoft. *Azure Language detection.* https://learn.microsoft.com/en-us/azure/ai-services/language-service/language-detection/how-to/call-api
15. AWS. *DetectDominantLanguage.* https://docs.aws.amazon.com/comprehend/latest/dg/API_DetectDominantLanguage.html
