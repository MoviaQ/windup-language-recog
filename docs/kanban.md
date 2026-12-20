# Kanban — cały kierunek A: miarka + API + „nie wiem” + portfolio

> Projekt open source / portfolio. Nie sprzedaż.
> Hasło: **model jest dobry — pokaż to uczciwie, napraw drzwi (API)
> i spraw, żeby „nie wiem” nie było codzienną frustracją.**
>
> Źródła tego pliku: `research/2026-12-improvement/` (syntezy 00–10, plan 08,
> red team 09, korekta CommonLingua w 10), `docs/experiments.md` (A–O),
> `docs/en-es-status.md`, synteza: [kierunek-2026-12-synteza.md](kierunek-2026-12-synteza.md).

## Jak używać

- Zrobione → `- [x]` + data + commit + dowód (komenda i wynik) w PR.
- Jedno zadanie = jeden mały PR/commit. Nie łącz zadań.
- „Gotowe” = jest test i widać wynik. Kod bez dowodu = niegotowe.
- „W toku” = max 2 zadania naraz.
- **[D]** = najpierw decyzja Macieja (sekcja Decyzje na dole).
- Kolejność etapów ma znaczenie: 0 i UND przed każdym treningiem (M),
  bo bez miarki nie wiadomo, czy trening pomógł.

Wysiłek: **S** ≤1 h · **M** kilka godzin · **L** 1–3 dni · **XL** tydzień+ (z treningiem).

---

## Plan v24 — następca v23 (2026-12-15)

> Plan oparty na diagnozie kodu po v23, eksperymentach A–R (`docs/experiments.md`),
> audycie polityki `und` A1–A5 (`docs/acceptance-experiments.md`) i researchu 00–10.
> Zasada: każda zmiana z efektem <0,3 pp wymaga **2 seedów**; `devtest` czytamy raz na wydanie.

- [x] **V24.1 (kod)** Etap 1 — Higiena optymalizacji: harmonogram LR (cosine + warmup) + fix `ReduceLROnPlateau` + AdamW (dense-only decay) + SWA / model soup (M) — **2026-12-15, PR #16 (`d438d86`)**
  - Kod wdrożony: `training_schedule.py`, flagi `--lr-schedule`, `--warmup-epochs`, `--min-lr-ratio`, `--weight-decay`, `--swa-epochs` w `train_model.py`, narzędzie `tools/average_checkpoints.py`, wspólny `require_single_fp32_checkpoint` w `torch_models.py`.
  - Do wykonania na maszynie z `data/prepared_v3` i `reports/flores_dev.csv`: 2 seedy (`42`, `43`) z `--lr-schedule cosine --warmup-epochs 0.5 --min-lr-ratio 0.05 --swa-epochs 3` + porównanie z v23 i model soup.
  - Odrzuć, jeśli na 2 seedach nie redukuje rozrzutu albo traci >0,1 pp na FLORES/CommonLID.
- [x] **V24.2 (kod)** Etap 2 — Krótkie teksty i web `en`/`es`: domknięcie dziury 2–3 słów + czyste `add_word_rows` (L, łączy M1/M3/M4) — **2026-12-15, PR #17 (`decebc2`)**
  - Kod wdrożony: `text_augmentation.py` (dynamiczne spany 5–40 znaków z bezpiecznym cięciem znaków łączących + `strip_punctuation_and_digits` zachowujący `L*`/`M*` i wewnętrzne apostrofy), `dataset_utils.py` (`--word-row-min-dominance`, `--word-row-max-freq`), `train_model.py` (`_BatchJob`, `augmentation_seed`, `word_row_seed` w kluczu cache’u).
  - Odrzuć, jeśli po treningu na `prepared_v3` da <+0,5 pp na FLORES ≤20 / krótkim CommonLID `en`/`es` albo >0,2 pp straty na >100.
- [x] **V24.3 (kod)** Etap 3 — Zbalansowane próbkowanie epokowe dla wzbogaconych danych `en`/`es` (L) — **2026-12-15, PR #19 (`7e92b98`)**
  - Kod wdrożony: `training_sampling.py` (dwuetapowy `TemperatureSampler`, działa powyżej limitu `2^24` kategorii w `torch.multinomial`), flagi `--sampling-alpha 0.0` i `--epoch-rows` w `train_model.py`.
  - Do wykonania: 2-seedowy trening na `data/prepared_v3_enes` (dane nie są w repo; trzeba je zbudować lub skopiować).
  - Odrzuć, jeśli `en`/`es` na CommonLID nie rośnie ≥+1,0 pp bez spadku >0,1 pp na FLORES.
  - **Wynik 2026-12-16 (Exp S w [experiments.md](experiments.md)):** kryterium niespełnione, `en` −2,5 pp, `es` −3,9 pp na CommonLID, ale etap nie został zbadany osobno (zmieniły się też etapy 1–2 i korpus `enes`). Trwa ablacja bez `--sampling-alpha` (`reports/v24b/night_ablate.sh`).
- [x] **V24.4 (kod)** Etap 4 — Audyt score’ów niepewności `und` (AUGRC) i OOD warstwami T1–T4 (M, łączy U2/U9) — **2026-12-15, PR #20 (`2d71535`)**
  - Kod wdrożony: `tools/audit_uncertainty.py` (AUGRC, AURC, NAURC, AUROC_f, OOD) z testami `tests/test_audit_uncertainty.py`; raport dla v23: [uncertainty-audit-v23.md](uncertainty-audit-v23.md).
  - Do wykonania: powtórzyć audyt na wagach v24 (FLORES dev, CommonLID, OOD T1–T4).
- [x] **V24.5 (API + pakowanie + checklist)** Etap 5 — API v24, CLI, pakowanie i checklist wydania (M, łączy U6/A1–A6/A8/P6) — **2026-12-15, PR #18 (`eaa6004`)**
  - Kod wdrożony: `und_reason` i `reasons` w `predict_details`, `predict_many` N-in=N-out (`und` dla bezliterowych, leniwe batchowanie, spójny `tools/evaluate_commonlid.py`), `top_k` i `allowed_languages` (bez omijania skalibrowanych progów polityki, z `language_not_allowed`), hashowany klucz cache, `resolve_default_model`, CLI `--json`/`--jsonl`/`--input`/`-`/`--top-k`/`--allowed-languages`, `pyproject.toml` (`share/windup-language-recog`) oraz [release-checklist.md](release-checklist.md).
  - Finalne wydanie `model.npz` v24: kod V24.1–V24.5 jest na `main`; zostaje trening (2 seedy) i kroki z [release-checklist.md](release-checklist.md). **Wagi v24 są wytrenowane (seed 42/43, dev macro F1 97,55/97,52), ale niewydane: wyniki mieszane vs v23 (patrz Exp S). Kroki release-checklist wykonane do eksportu i ewaluacji jednorazowych; `model.npz` nadal v23.**

---

## Etap 0 — Miarka: ewaluacja, statystyka, benchmarki (dok. 06, 08 E-0)

- [ ] **0.1** Zamrozić devtest jako „raport-only” (S)
  Dopisz zasadę do `docs/evaluation-validity.md`: wybór epoki/modelu tylko na dev.
  Gotowe, gdy zasada zapisana; żaden nowy eksperyment nie wybiera na devtest.
- [ ] **0.2** CommonLID z pełnymi metrykami (M)
  Macro all/covered, przedziały ufności bootstrapem, macierz pomyłek, pokrycie
  i precyzję z polityką `und`. Gotowe, gdy w README/docs jest jedno uczciwe
  zdanie: nasze 95,65% (raw accuracy, 57 etykiet) ≠ 60,4 macro-F1 z papieru.
- [ ] **0.3** Kontrakt etykiet `data/label-contract-100.json` (S/M)
  Każdy kod: znaczenie (ISO 639-3/skrypt), aliasy kodów makrojęzykowych, polityka dla par
  bliskich. Raporty strict + grouped (m.in. `bs`+`hr` jako `hbs`).
  Gotowe, gdy >2% pozycji bez mapowania = 0 albo jawna decyzja wpisana w pliku.
- [ ] **0.4** Skrypt MDE (minimum detectable effect) w `tools/` (S)
  Dla danego n liczy najmniejszą różnicę, którą da się wykryć (80% mocy).
  Gotowe, gdy liczy z kodu: n=1012 → ~1,9 pp; n=84 → ~9,2 pp.
- [ ] **0.5** Protokół statystyczny w jednym miejscu (S)
  Dopisz do `docs/evaluation-validity.md`: bootstrap + McNemar + korekta Holm/BH
  przy wielu testach, P(A>B), reguła „efekt <0,3 pp → drugi seed”.
  Gotowe, gdy każdy przyszły eksperyment cytuje ten protokół i ma kryterium porażki z góry.
- [ ] **0.6** Dekontaminacja benchmarków (M)
  Shingle/near-dup: FLORES, UDHR, CommonLID, WiLI, MASSIVE vs korpus treningowy.
  Gotowe, gdy raport z liczbą trafień; >5% dopasowań → kwarantanna tych pozycji.
- [ ] **0.7** Porządek w benchmarkach (S)
  UDHR → oznaczyć „legacy”; prefiksy FLORES przestać nazywać „krótkimi wiadomościami”.
  Gotowe, gdy grep po docs nie znajduje tych sformułowań jako faktów.
- [ ] **0.8** Dodatkowe benchmarki diagnostyczne — tylko jeśli licencja pozwala (M, opcjonalne)
  DIVERS-Bench (SMOL/TweetLID), CHALIS (pary kuzynów) jako diagnostyka, nie cel.
  Gotowe, gdy: każdy dodany zbiór ma wpis o licencji i jest używany wyłącznie do oceny.
- [ ] **0.9** Audyt klasy szumu `zxx`/`und` w treningu (S, zero treningu)
  Ile linii `zxx`/`und` jest w korpusie, jaki mają FPR/precyzję.
  Gotowe, gdy liczba i werdykt „jawna klasa szumu: tak/nie” są zapisane (rozstrzyga U8).

## Etap UND — „nie wiem” mimo wysokiej pewności: kalibracja i odmowy (dok. 05)

Kontekst z kodu (`language_detector.py:204-258`, `predict_details`): wynik to `und`,
gdy pewność < próg **albo** margines top1−top2 < podłoga dla długości tekstu
**albo** słowo niejednoznaczne. W polityce v22 próg globalny po dopasowaniu wynosił
0,974; v23 używa „global + margines” (dokładne wartości są w `model.npz` — odczytaj
je w U1). Pewność 0,90 jest więc odrzucana, a użytkownik nie widzi powodu.

- [x] **U1** (2026-12-14, `tools/diagnose_und.py`, wynik: [und-diagnosis.md](und-diagnosis.md)) Diagnoza odmów + odczyt polityki z `model.npz` (S)
  Policz na dev/CommonLID: ile `und` ma pewność ≥0,80 / ≥0,90 / ≥0,95;
  rozbij odmowy na powody (próg / margines / słowo). Wypisz faktyczne progi v23.
  Gotowe, gdy tabela istnieje — to jest dowód, czy problem jest duży, czy mały.
- [ ] **U2** Audyt score’ów pewności (M)
  Na zamrożonych logitach porównaj: MSP (pewność top1), margines, entropię, energy.
  Metryki: AUGRC (główna), AURC, risk@coverage, per długość tekstu.
  Gotowe, gdy wiadomo, który score najlepiej wybiera trafne odpowiedzi przy zadnym pokryciu.
  (Uwaga z researchu: temperatura poprawia ECE, ale nie ranking selekcyjny.)
- [ ] **U3** Krzywe ryzyko–pokrycie (S/M)
  Dla progów 0,50–0,99: pokrycie vs odsetek błędnych przyjętych odpowiedzi,
  osobno ≤20 i >100 znaków. Gotowe, gdy cena każdego progu jest w tabeli.
- [ ] **U4 [D]** Decyzja o celu polityki (S)
  Wybierz i zapisz liczbę docelową (np. „błędnych <0,5% przyjętych odpowiedzi”)
  albo „ważniejsze odpowiadać często”. Gotowe, gdy decyzja jest w sekcji Decyzje z datą.
- [ ] **U5** Kandydaci polityki na walidacji — nigdy na CommonLID (M)
  Porównaj: (a) sam próg globalny, (b) próg+margines (obecna), (c) progi per język/długość
  ze shrinkage, (d) korekta priora „traffic” (log p + α·log prior — pomiar na v23, zero treningu).
  Gotowe, gdy tabela U3 dla każdego kandydata + wybrany jeden z uzasadnieniem.
- [ ] **U6** `und_reason` w `predict_details` (S)
  Powód z zamkniętej listy: `empty_text`, `no_letters`, `too_short`, `low_confidence`,
  `low_margin`, `ambiguous_word`, `language_not_allowed`, `guard_veto`.
  Istniejące klucze bez zmian. Gotowe, gdy test pokazuje poprawny powód dla każdego przypadku z U1.
- [ ] **U7** Testy polityki (S)
  Granice progów/podłóg, pusty tekst, jedno słowo, tekst bez liter.
  Gotowe, gdy `python -m unittest discover` przechodzi, w tym batch = pojedyncze wywołania.
- [ ] **U8** Ablacja klasy `und` jako treningowej — dopiero po U1–U5 (XL, opcjonalna)
  5 wariantów: sam próg / głowa binarna / 101 klas / 101+próg / DAC.
  Gotowe, gdy decyzja na liczbach (odrzuć bez +5 pp TPR@1%FPR albo przy spadku macro-F1 >0,3 pp).
  Warunek startu: U2/U5 pokazują, że sam próg nie wystarcza.
- [ ] **U9** OOD warstwami T1–T4 (M)
  Kuzyni (języki spoza setki, bliskie kody), dalekie języki, śmieci (HTML/kod/emoji),
  web. Metryki per warstwa: AUROC/AUPR/FPR95. Gotowe, gdy widać, czy `und` działa
  jako detektor „to nie jest żaden z naszych języków”, czy tylko jako „niska pewność”.
- [ ] **U10** Wyjaśnienie `und` w docs (S)
  README + model card: 3–4 zdania i przykład liczbowy (pewność 0,90, drugi język 0,08
  → niski margines → `und`). Gotowe, gdy osoba spoza projektu rozumie powód bez pytania autora.

## Etap A — API, CLI, pakowanie, wydajność (dok. 07)

- [ ] **A1** `predict_many`: N wejść = N wyjść, `und` zamiast wyjątku (S)
  Dziś (`language_detector.py:188-202`) filtruje `None` i rzuca na pustym tekście.
  Gotowe, gdy `predict_many(["Hello", "", "Bonjour"])` zwraca 3 wyniki, kolejność zachowana.
- [ ] **A2** `top_k` + `margin` w `predict_details` (S/M)
  Lista kandydatów; suma ≤1; deterministyczne remisy (po kodzie języka).
  Gotowe, gdy testy pokrywają kolejność i sumę.
- [ ] **A3** `allowed_languages` (S/M)
  Maskowanie logitów przed softmax; `und`, gdy top-1 poza dozwolonym zbiorem;
  nieznany kod → błąd walidacji. Gotowe, gdy testy + ostrzeżenie w docs
  („zbyt wąski zbiór wymusza odpowiedź”).
- [ ] **A4** CLI v1 (M)
  stdin `-`, `--json`, `--jsonl` (strumieniowo), `--top-k`, `--batch-size`, wiele plików,
  kody wyjścia 0/1/2/3, błędy na stderr. Gotowe, gdy przykład z README działa po skopiowaniu.
- [ ] **A5** Kontrakt błędów (S)
  Treść (pusty/bezliterowy) → `und` z powodem; błąd programisty (zły typ, zły kod) → wyjątek.
  Gotowe, gdy tabela zachowań jest w docs i pokryta testami. (Zmiana zachowania → CHANGELOG.)
- [ ] **A6** Pakiet pip: `pyproject.toml` + wheel (M)
  Model jako package-data, odczyt przez `importlib.resources`, entry point `windup-lang`.
  Gotowe, gdy w czystym venv: instalacja + jedno zapytanie działa bez klonowania repo.
  Dopiero po stabilnym A1–A2.
- [ ] **A7** Testy kontraktu (M)
  Golden predictions wersjonowane z modelem, property-based (batch = pojedyncze wywołania,
  brak NaN, kształt wyniku, pusty → `und`). Gotowe, gdy suite przechodzi na czystej instalacji.
- [ ] **A8** Prywatność cache i limity (S/M)
  Klucz cache = hash tekstu (nie surowy tekst), limit rozmiaru, `truncated` w wyniku.
  Gotowe, gdy docs mówią, że etykieta dotyczy pierwszych N znaków.
- [ ] **A9** Benchmark wydajności jednym protokołem (M)
  p50/p95/p99 per długość, batch 1/128/1024, RSS po imporcie / po ładowaniu / szczyt.
  Gotowe, gdy jedna tabela zastępuje obecne sprzeczne liczby (0,19 ms vs 0,58 ms; 56 vs 83 MB).
- [ ] **A10** Mikrobenchmark ONNX vs numpy — pełny eksport (M, opcjonalny)
  Poprzedni pomiar był na syntetycznym MLP. Gotowe, gdy werdykt „ONNX tak/nie”
  opiera się na pełnym modelu (próg: ≥20% lepszy p50 przy batch 1 i 128).
- [ ] **A11** Optymalizacja encode (L, tylko jeśli A9 pokaże potrzebę)
  Encode to 77–87% czasu, MLP ~13%. Cel: hashowanie, nie sieć.
  Gotowe, gdy pomiar A9 przed/po na tej samej maszynie; odrzuć przy <1,5× zysku.

## Etap P — Portfolio: pokazać, nie opowiadać

- [ ] **P1** „At a glance” w README (S)
  Każda liczba z datą, zbiorem i n. Gotowe, gdy nie ma liczby bez przypisu.
- [ ] **P2** Jedna komenda odtwarzająca główny wynik (S/M)
  Dokładna komenda benchmarku + oczekiwany fragment wyniku w README.
  Gotowe, gdy działa „na sucho” po skopiowaniu (zweryfikowane uruchomieniem).
- [ ] **P3** Demo ticketowe (S)
  Krótki, działający przykład `predict_guarded_ticket` z wyjaśnieniem strażnika.
  Gotowe, gdy przykład z README działa; wynik zgodny z zapisanym oczekiwaniem.
- [ ] **P4** Model card uzupełniona (S/M)
  Per-język F1, domeny, kalibracja, znane słabości (`bs`/`hr`, `yue`, krótkie en),
  sekcja „not for”. Gotowe, gdy model card nie przeczy innym docs (zob. 0.6).
- [ ] **P5** Kandydat E3.6 — drugi seed i decyzja (M/L)
  E3.6 dziś: web 95,82%, en 88,21%, es 91,58%; FLORES 99,21% (v23: 99,34%).
  Gotowe, gdy decyzja „wydajemy / nie” jest na 2 seedach + po kalibracji z etapu UND.
- [ ] **P6** Checklist wydania v24 (S)
  Kompresja int8 → fit polityki → eksport `.npz` → parytet `.pt` vs `.npz` → CHANGELOG.
  Gotowe, gdy checklist jest plikiem w repo i da się go wykonać krok po kroku.

## Etap D — Dane i licencje (dok. 04) — porządek bez treningu najpierw

- [ ] **DAN1** Macierz licencji per źródło (M)
  Dla każdego źródła OpenLID/MADLAD/m.in.: licencja, czy wolno komercyjnie, czy wolno
  redystrybuować wagi. Gotowe, gdy tabela w `docs/datasets.md` bez „nie wiadomo”
  przy źródłach używanych w bieżącym korpusie.
- [ ] **DAN2 [D]** Decyzje licencyjne właściciela (S)
  MT560/JW300 zostaje/wypada; HPLT jako fundament 188; share-alike wag; Biblia NC/ND.
  Gotowe, gdy odpowiedzi są w sekcji Decyzje (z datą). Bez tego nie ruszamy rebuildów.
- [ ] **DAN3** Audyt etykiet nauczycielem-konsensusem (M)
  GlotLID v4 + OpenLID-v3 + lid218e na próbce warstwowej korpusu.
  Gotowe, gdy: zgodność per język w raporcie; <70% zgodności = nie filtrujemy automatycznie.
  Uwaga: nauczyciel myli pary bliskie, więc nie mierzy własnego błędu (raportować przedział).
- [ ] **DAN4** Diagnoza pomyłek en/es w korpusach innych języków (S/M)
  Czy `gl`/`gn`/`qu` (pomyłki es) i `sw`/`ms`/`jv` (pomyłki en) mają angielski/hiszpański
  w swoim treningu? Dotychczasowy audyt: kontaminacja en to 0,27% próby — za mało, by tłumaczyć.
  Gotowe, gdy liczby per para istnieją; czyszczenie tylko, jeśli pokaże sygnał >1%.
- [ ] **DAN5** Spójność dokumentu + sufit tekstów religijnych (M, po DAN3)
  Cap religijny 20–25% tam, gdzie są alternatywy. Gotowe, gdy pomiar per domena przed/po.
- [ ] **DAN6** Dedup po etykiecie LID, nie przed nią (M)
  Gotowe, gdy kolejność w pipeline jest zapisana i policzony koszt (C4: 3,04% dokumentów).
- [ ] **DAN7** Pisownia wariantowa jako narzędzie (S)
  Wzorzec z `dyu` (ɛ→è, ɔ→ô, ɲ→ny naprawił F1 z ~0 do akceptowalnego):
  udokumentuj jako przepis dla innych języków z dwiema ortografiami.
  Gotowe, gdy przepis jest w `prepare_multidomain_data.py` + 1 zdanie w docs.
- [ ] **DAN8** Rebuild bez MT560/JW300 — tylko jeśli D2 tak zdecyduje (XL)
  Gotowe, gdy porównanie jakości przed/po na miarce z etapu 0 (nie na oko).

## Etap M — Model: eksperymenty w kolejności (dok. 02/03/08)

Zasady dla każdego: jedna zmiana, kryterium porażki zapisane przed startem,
2 seedy przy efekcie <0,3 pp, metryki: FLORES full i ≤20, CommonLID (tylko ocena),
per-język F1, pokrycie/precyzja po akceptacji.

- [ ] **M1** Augmentacja długości C1: prefiks vs losowy fragment (L)
  Ten sam budżet (30% cropów), cięcie do granicy słowa. Trzy niezależne źródła
  (GlotLID v4, LiteLID, MillID) wspierają obcięcia losowe co epokę.
  Odrzuć przy <+0,5 pp na ≤20 albo >0,2 pp straty na >100.
- [ ] **M2** Udział cropów 30% vs 15% (M) · Odrzuć zmianę, jeśli różnica <0,2 pp (zostaje 15%).
- [ ] **M3** Augmentacja normalizacją p=0,15 (M)
  Lowercase / bez interpunkcji i cyfr w losowych 15% linii, losowane co epokę.
  Odrzuć przy <+0,3 pp na ≤20 albo ECE gorszym o >0,01.
- [ ] **M4** Wiersze słowne: udział 1,0 vs 0,5 + cap częstości słów (M)
  Cel: utrzymać zysk Exp F (+2,28 pp na ≤20) przy połowie kosztu.
  Odrzuć 0,5, jeśli gorsze o >0,3 pp na ≤20.
- [ ] **M5** Balansowanie klas / logit adjustment (M)
  Oczekiwane: +0,5–2 pp macro-F1 na ogonie. Odrzuć, jeśli brak wzrostu minimum
  per-język F1 bez spadku top-1 >0,5 pp. (Pokrewne: E3.4 uniform weights = kandydat P5.)
- [ ] **M6** Uśrednianie checkpointów (SWA/soup) (M)
  Odrzuć przy zysku <0,1 pp na 2 seedach.
- [ ] **M7** Sweep pojemności B/d przy stałym rozmiarze ~8,4 MB (L)
  Konfiguracje: 65k×128, 131k×64 (obecna), 262k×32, 524k×16; 2 seedy.
  Odrzuć bez poprawy >0,3 pp na 2 seedach. Dopiero wynik M7 decyduje o M8.
- [ ] **M8** PQ M=16, b=8, norma osobno + retraining głowy (L, zamrożone do M7)
  Zmierzono na v23: 17 B/wiersz zamiast 68 B (3,9×), cosinus rekonstrukcji 0,9593.
  Odrzuć przy stracie >0,5 pp full lub >1,0 pp na krótkich/CommonLID.
- [ ] **M9** Hierarchia dla par mylonych — kroki w kolejności (M/L)
  Krok 0: kalibracja per para na istniejących logitach (zero treningu).
  Wariant A: binarny klasyfikator par (`bs`/`hr`, `ms`/`id`) na średnim embeddingu.
  Warianty B/C (głowa wewnątrzgrupowa / router+ekspert) tylko, jeśli A da ≥3 pp.
  Gotowe, gdy raport strict i grouped obok siebie (zob. 0.3).
- [ ] **M10** Języki mieszane bez retreningu (M)
  Tryb „top-k + iteracyjne maskowanie słów dominującego języka” (MaskLID-lite)
  + mały ręczny zbiór tekstów mieszanych. Gotowe, gdy pomiar FM/PM istnieje;
  nie obiecujemy detekcji miksu w v1 API.
- [ ] **M11** Romanizacja wariantami pisowni (L, tylko jeśli są użytkownicy) **[D]**
  Przepis z literatury: top-k romanizacji, próbkuj, trenuj na wariantach
  (74,7 → 85,4–88,2 F1). Odrzuć przy <+3 pp na romanizacji lub >0,5 pp straty na natywnym.
- [ ] **M12** Diakrytyki PL — diagnostyka i opcjonalna augmentacja (M)
  Stress test: tekst PL bez diakrytyków, prefiksy 10/20 znaków (literatura:
  10 znaków F1 49% bez diakrytyków vs 62% z). Gotowe, gdy policzone na v23/v24;
  augmentacja tylko, jeśli strata >5 pp.
- [ ] **M13** Cecha skryptu jako diagnostyka (S/M)
  Najpierw filtr skryptu w danych; cecha w modelu dopiero, jeśli diagnostyka
  pokaże lukę. Baity/byte-level poza planem (patrz „Nie robimy”).

## Etap 185 — tor eksperymentalny (nie główny cel)

- [ ] **185.1** Kalibracja + eksport int8 modelu 185 (M3 z roadmapy) (M)
  Gotowe, gdy raport pokrycia/precyzji i parytet `.pt` vs `.npz` są zapisane.
- [ ] **185.2** Karta ograniczeń 185 (S)
  `yue` (FLORES = pisany chiński, F1 ~0,03), `dyu` po naprawie pisowni vs dane MADLAD,
  `min_Arab` bez źródła, ogon `bs`/`hr`. Gotowe, gdy każdy słaby język ma 1 zdanie przyczyny.
- [ ] **185.3** Decyzja, co publikujemy: tylko 100 czy także 185 (eksperymentalny) **[D]** (S)
  Gotowe, gdy README mówi wprost, który model jest wydany, a który eksperymentem.
- [ ] **185.4** Porównanie 185 vs GlotLID na wspólnych 183 etykietach (S)
  Gotowe, gdy tabela ma obie liczby na tym samym zbiorze (−0,80 pp acc dziś).

## Decyzje Macieja [D]

- [ ] **D1 (U4)** Cel polityki `und`: odpowiadać często czy prawie nigdy się nie mylić? Liczba: ____ Data: ____
- [ ] **D2 (A3/U5)** en/es: zgoda na wymianę pokrycie↔precyzja (en 49,4%→70,4% przy 98,3%→97,3%)? ____
- [ ] **D3 (DAN2)** MT560/JW300: zostaje / wypada / opinia prawna? ______ HPLT fundamentem? ______
- [ ] **D4** `bs`/`hr`: dwie etykiety czy grupa `hbs` w raportach (i ewentualnie w API)? ______
- [ ] **D5** Licencja wag: share-alike (CC BY-SA) OK dla portfolio? ______ Czy romanizacja (M11) potrzebna? ______
- [ ] **D6 (185.3)** Publikować model 185 jako eksperymentalny, czy tylko 100? ______

## W toku (max 2)

- [ ] _(przenieś tutaj bieżące zadanie)_

## Świadomie NIE robimy (i co musiałoby się zmienić)

- **Nowa architektura byte-level (F)** — forum 5/25. Dowód „CommonLingua wygrywa”
  był błędny (po korekcie 0,5726 vs GlotLID 0,6037). Wraca tylko po recenzowanym pomiarze.
- **Destylacja** — odrzucona w Exp L (−0,19 pp). Wraca tylko przy wadze 0,05–0,1
  **albo** pokryciu nauczyciela 100% (jedna zmiana naraz).
- **Strata kontrastowa SCL** — odrzucona w Exp G (−0,12 pp). Wraca tylko przy d=128
  **albo** wadze 0,1 (jedna zmiana naraz).
- **Osobne kubełki słów** — odrzucone w Exp K (−0,06 pp, +25% parametrów).
  Wariant 65 536 niepróbowany; wraca tylko z nową hipotezą.
- **262k kubełków przy d=64** — odrzucone w Exp M (strata na długich i na `ms` −3,55 pp).
- **Trening na CommonLID / strojenie na devtest** — nigdy (licencja + uczciwość miarki).
- **int4 bez QAT, „lepsze MLP”, ensamble z bramką zgodności** — bez nowej hipotezy.
- **PQ** — zamrożony do wyniku M7 (sweep pojemności).

## Gotowe

- [x] _(format: ID zadanie — data — commit — komenda i wynik dowodu)_
