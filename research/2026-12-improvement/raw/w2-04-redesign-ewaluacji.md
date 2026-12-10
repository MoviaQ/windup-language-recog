# W2-4: Minimalny, wiarygodny zestaw ewaluacji i protokół decyzyjny

Data: 2026-12-09. Projekt: Wind-Up Language Recognition (windup-language-recog), model v23, 100 kodów, 8,3 MB. To pogłębienie fal 1: czytam `06-metodologia-ewaluacji.md`, `04-dane-i-jakosc-etykiet.md`, `01-sota-lid-systems.md` i lokalne `docs/`, weryfikuję liczby w kodzie i dokładam nowsze prace 2025-2026. Oznaczenia: **(zmierzone)** = liczba z publikacji lub z raportu repo; **(obliczone)** = prosta arytmetyka na podanych liczbach; **(spekulacja)** = mój wniosek bez pomiaru.

---

## 1. Wnioski

1. **95,65% na CommonLID nie jest porównywalne z 60,4 macro-F1 z papieru.** 95,65% to mikrotrafność top-1 na 350 463 liniach, których złota etykieta mapuje się na 57 z naszych 100 kodów **(zmierzone)**. 60,4 to macro-F1 GlotLID po wszystkich 109 odmianach, gdzie języki nieobsługiwane liczą się jako F1 = 0 **(zmierzone, CommonLID 2026, Tab. 1)**. Nasze macro-F1 po pokrytych to 85,01, ale to też inna liczba: „pokryte" u nas to 57 łatwiejszych etykiet, u GlotLID 96 odmian.
2. **Jedyny uczciwy wspólny grunt z papierem to tabela na wspólnych językach.** Papier podaje na 76 wspólnych odmianach: GlotLID 91,6 F1, CLD2 84,7, OpenLID-v2 78,5, fastText 77,7, CLD3 61,6 **(zmierzone)**. Nasz wynik trzeba policzyć na przecięciu naszych etykiet z tymi 76 i dopiero wtedy porównywać.
3. **Górna granica naszego macro-F1 „all" policzona z obecnych liczb to 44,5** (57 × 85,01 / 109), przy zerze dla 52 odmian, których nie obsługujemy **(obliczone, nie pomiar)**. To i tak optymistyczne, bo nie dolicza fałszywych trafień z linii nieobsługiwanych języków.
4. **Narzędzia raportują za mało.** `tools/evaluate_commonlid.py` liczy tylko trafność mikro, macro-accuracy i macro-F1 po złotych etykietach; brak FPR, ważonej F1, macierzy pomyłek, CI i testów. `tools/evaluate_flores.py` ma FPR i pary pomyłek, ale bootstrap domyślnie 1000 losowań i zero korekty na wielokrotność. `evaluate_public.py` to osobny harness treningowy (test publiczny, syntetyk, latencja).
5. **CI ≠ MDE.** Przy n = 1012 CI wokół trafności to ±1,3 pp, ale najmniejszy wykrywalny efekt przy 80% mocy to 1,9 pp (nieparowany) lub 0,9-2,8 pp (parowany, zależnie od odsetka niezgodnych par) **(obliczone)**. Przy 84 ticketach CI ±6,4 pp, a MDE 9,2 pp. Fala 1 w jednym miejscu nazywa CI „MDE" - to nie to samo.
6. **Dla decyzji 1 pp potrzeba ok. 1,6-3,9 tys. sparowanych pozycji; dla 0,3 pp ok. 17-44 tys.** Po korekcie Holm na 5 testów: ok. 2,3-5,8 tys. (1 pp) i 26-65 tys. (0,3 pp) **(obliczone)**. 84 tickety nie mogą rozstrzygnąć nic poniżej ok. 9 pp.
7. **Kontrakt etykiet musi być ISO 639-3 + skrypt, a API może zostać przy 639-1.** Mamy już 6 aliasów makrojęzyków w CommonLID (`msa→ms`, `ara→ar`, `swa→sw`, `mlg→mg`, `orm→om`, `est→et`), 3 warianty FLORES (`zho_Hant`, `prs_Arab`, `ckb_Arab`) i 8 dialektów arabskich zwijanych do `ar` w NLLB. Bez jawnej tabeli aliasów „100 kodów" znaczy różne rzeczy w różnych ewaluacjach.
8. **CommonLID nie ma pełnego IAA:** tylko 12,9% linii adnotowano przez więcej niż jedną osobę, a „real" disagreement to 2,3%, głównie arabskie continuum i pary makro/mikro **(zmierzone, CommonLID 2026, §4.2)**. Dla naszego zbioru produktowego: 2 adnotatorów + adjudykacja i α ≥ 0,8.
9. **0,49% exact-overlap z treningiem to dolna granica.** `tools/check_benchmark_overlap.py` sprawdza tylko dokładny `text_key`; CommonLID zawiera linie MADLAD-400, a nasz korpus używa MADLAD-400. Potrzebne są shingle i near-duplikaty; próg kwarantanny 5%.
10. **Minimalny zestaw:** zostawić FLORES dev (selekcja) i devtest (raport 1×), CommonLID (pełne 109 z macro all/cov), WiLI/MASSIVE, negatywy nynorsk i zbiór produktowy; dodać DIVERS-Bench SMOL/TweetLID oraz CHALIS; zdegradować UDHR, prefiksy jako „krótkie wiadomości" i 84 syntetyczne tickety.

---

## 2. Szczegóły i weryfikacja obecnych liczb w kodzie

### 2.1 Co dokładnie liczy `tools/evaluate_commonlid.py`

Kod (221 linii) robi kolejno:

1. Buduje odwrotną mapę etykiet: dla każdego z 100 kodów bierze etykiety GlotLID z `data/glotlid_labels.json`, obcina po `_` (skrypt) i zostawia pierwszy kod, który mapuje się na naszą etykietę. Potem dokłada 6 aliasów makrojęzyków. Linie z tagiem spoza mapy są pomijane i liczone w `skipped_tags`; linie bez liter - osobno.
2. Predykuje `predict_many` na oczyszczonym tekście (bez polityki akceptacji, chyba że `--acceptance`).
3. Dla każdego złotego kodu: `total` = liczba linii, `predicted_counts` = ile razy kod został przewidziany (globalnie), `correct` = trafienia. Stąd `recall = correct/total`, `precision = correct/predicted_counts`, `f1` harmoniczna, `accuracy` = recall.
4. `macro = średnia recall` (macro-accuracy, czyli balanced accuracy), `macro_f1 = średnia F1 po złotych kodach`, `overall = Σcorrect / len(rows)` (mikrotrafność).

Czego **nie** ma: FPR (fałszywie dodatnie na klasę), ważonej F1, pełnej macierzy pomyłek (tylko per-language P/R/F1), przedziałów ufności, bootstrapu, McNemara, podziału po długości lub skrypcie, liczby etykiet z F1 = 0. `macro_f1` liczy się tylko po kodach obecnych jako złote - kod przewidziany, ale nigdy nie będący złotem, nie wchodzi do średniej (jego FP obciąża precyzję innych).

### 2.2 Dlaczego 95,65% i 60,4 to inne liczby

Cztery niezależne powody:

- **Metryka.** 95,65% to mikrotrafność (suma trafień / liczba linii). 60,4 to macro-F1: średnia F1 po odmianach, tak samo waży `uzb` z 43 189 liniami i `ace` z jedną.
- **Populacja.** Nasze 350 463 linie to tylko te, których złota etykieta mapuje się na nasze kody (93,9% z 373 230 linii), ale zaledwie 57 z 109 odmian. 22 354 linie wypadły. Wiersze GlotLID w Tab. 1 liczą wszystkie 109 odmian, a niepokryte dostają zero.
- **Pokrycie.** GlotLID „covered" = 96 odmian, w tym niskoresursowe; nasze „covered" = 57, przeważnie dużych. Macro po węższym, łatwiejszym podzbiorze jest z definicji wyższe.
- **Normalizacja etykiet.** Papier parsuje etykiety przez `iso639`; według fali 1 obcina też warianty po `-`/`_` (np. `zh_Hant → zh`). Nasz kod mapuje przez GlotLID + aliasy makrojęzyków. To różne decyzje o tym, co jest jedną klasą.

Tabela pokazuje, co z czym wolno zestawiać:

| Liczba | Co to jest | Na czym | Porównywalne z 60,4? |
|---|---|---:|---|
| 95,65 | mikrotrafność top-1 | 350 463 linii, 57 etykiet | **nie** |
| 93,27 | macro-accuracy (średnia czułości) | 57 etykiet | **nie** |
| 85,01 | macro-F1 (średnia F1) | 57 etykiet | **nie wprost** |
| 60,4 | macro-F1 | 109 odmian, GlotLID, all | wzorzec |
| 68,6 | macro-F1 | 96 odmian, GlotLID, covered | **nie wprost** (inne 96) |
| 91,6 | F1 | 76 wspólnych odmian | **tak**, po policzeniu naszego na tych samych |

Do raportowania potrzebne są więc co najmniej: **macro-F1 all** (109 etykiet, zero dla nieobsługiwanych), **macro-F1 covered** (na przecięciu naszych etykiet ze zbiorem referencyjnym), **mikro-F1/trafność**, **ważona F1** (jeśli znamy ruch produktowy), **F1/precyzja/czułość/FPR per język**, **macierz pomyłek**, **coverage + accepted precision/recall**, **95% CI bootstrapem po liniach** (a jeśli dane mają identyfikator dokumentu/URL - po dokumentach) oraz **medianę, p10 i najgorsze 10 etykiet**.

### 2.3 Co liczy `evaluate_flores.py` i `evaluate_public.py`

`tools/evaluate_flores.py` (655 linii) na każdym slice liczy: trafność, macro precyzję/czułość/F1/FPR po złotych językach, wiersze per język (`support`, `precision`, `recall`, `f1`, `fpr`) i top-20 par pomyłek; dla naszego modelu dochodzi `abstention` (coverage, accepted precision, accepted errors). Porównanie sparowane liczy **różnicę trafności** (nie macro-F1), bootstrap **po zdaniach FLORES** (wszystkie prefiksy zdania trzymane razem; domyślnie 1000 losowań, seed 0) i McNemara z aproksymacją normalną i korektą ciągłości. Nie ma korekty na wielokrotność, nie ma per-językowej istotności, nie ma ważonej F1.

`evaluate_public.py` (161 linii) to inny harness: kalibruje temperaturę na `valid_short.csv`, ocenia `test_short.csv` (`score()` z `train_model.py` daje trafność, macro-recall, macro-F1 i per-language), liczy trafność na `synthetic.csv` i benchmark latencji. Również bez FPR, ważonej F1, macierzy pomyłek i CI.

### 2.4 Co jest zmierzone, a co tylko zapisane

Liczby z `docs/model-card.md` i Exp J pochodzą z lokalnych raportów w `reports/`, których nie ma w repozytorium, więc nie da się ich odtworzyć bez danych (CommonLID nie jest commitowany). Spójność wewnętrzna się zgadza: 350 463 × (1 − 0,9565) ≈ 15,2 tys. błędów, co odpowiada „15 240 raw errors" z Exp J, a po polityce akceptacji zostaje 1 084 zaakceptowanych błędów przy 86,39% pokrycia **(obliczone z liczb raportu)**. To potwierdza, że 95,65% to mikrotrafność na tym samym podzbiorze, ale nie zastępuje ponownego uruchomienia.

---

## 3. Konkretny protokół

### 3.1 Kontrakt etykiet

**Klucz kanoniczny w ewaluacji:** `iso639_3` + `iso15924` (skrypt), opcjonalnie `glottocode` i `variant`. **Kod produktowy** (nasze 100 kodów ISO 639-1) zostaje w API jako alias wyświetlany. Rekord ewaluacyjny wygląda tak:

```json
{"product": "ar", "iso639_3": "arb", "script": "Arab", "variant": null,
 "macrolanguage": "ara", "aliases": ["ara", "arb_Arab"], "policy": "merged"}
```

**Tabela aliasów** (jeden plik `data/label-contract-100.json`, wersjonowany razem z modelem) ma kolumny: `product`, `primary_639_3`, `script`, `aliases` (639-2/3, FLORES, GlotLID, fastText, NLLB), `macrolanguage`, `policy` (`merged` / `reported_separately` / `negative`). Najważniejsze wiersze wynikające z kodu:

| Produkt | Kanon | Aliasy / warianty | Polityka |
|---|---|---|---|
| ar | arb_Arab | ara, ara_Arab; acm, ajp, apc, ary, arz (dialekty) | merged, dialekty raportowane osobno |
| ms | zsm_Latn | msa, msa_Latn, zlm | merged z msa |
| sw | swh_Latn | swa, swa_Latn | merged z swa |
| om | gaz_Latn | orm, hae_Latn | merged z orm |
| mg | plt_Latn | mlg, plt_Latn | merged z mlg |
| et | est_Latn | est, ekk_Latn | merged; FLORES `est_Latn`, GlotLID `ekk_Latn` |
| fa | pes_Arab | fas, pes_Arab, prs_Arab | merged; `prs` osobno |
| ku | kmr_Latn | kur, kmr_Latn, ckb_Arab | merged; `ckb` osobno |
| zh | zho_Hans | zho, cmn, zho_Hant | merged; `Hant` zawsze osobno |
| sr | srp_Cyrl | srp, srp_Latn | merged; `Latn` osobno |
| nb | nob_Latn | no, nob | `nn` = negative, nie etykieta |
| bs/hr | hbs | bos_Latn, hrv_Latn, srp_Latn | grupa; raportować strict i grouped |
| sq | als_Latn | sqi, als (uwaga: ISO `als` to Tosk Albanian) | merged |
| qu | quy_Latn | que, quy | merged (jedyny plik FLORES) |
| az | azj_Latn | aze, azj_Latn, azb_Arab | merged; `azb` osobno |

**Zasady:**

- Nigdy nie obcinaj kodu po `-`/`_` po cichu. `zh_Hant → zh` to jawna decyzja z osobnym wierszem, nie skutek uboczny parsera.
- Zawsze raportuj dwie perspektywy: **strict** (639-3 + skrypt dokładnie) i **merged** (wariant/makro → produkt). Różnica między nimi jest miarą niejednoznaczności etykiety.
- Wariant arabski: `ar` = `arb_Arab` (MSA) jako domyślny; dialekty (`ary`, `arz`, `acm`, `ajp`, `apc`) wchodzą do `ar` tylko w merged i mają osobne wiersze. To ta sama decyzja, którą ISO 639-3 opisuje jako makrojęzyk: ponad 30 identyfikatorów odmian arabskiego wobec jednego `ar`/`ara` (SIL).
- `und` i `zxx` to legalne etykiety ewaluacyjne (ISO 639-3 definiuje `und` i `zxx`), nie „błąd". `nn` (nynorsk) to klasa negatywna, nie etykieta.
- Wszystko, czego nie umiemy zmapować, trafia do `outside` z oryginalnym tagiem i jest liczone - nigdy pomijane bez śladu.

### 3.2 Metryki - co raportować zawsze

| Metryka | Dlaczego | Uwaga |
|---|---|---|
| macro-F1 all | porównywalność z literaturą; kary za brak pokrycia | nieobsługiwane = F1 0 |
| macro-F1 covered | jakość na tym, co umiemy | podaj liczbę etykiet |
| micro-F1 / trafność | realny ruch na linii | zależy od rozkładu |
| weighted F1 | kompromis przy znanym ruchu produktowym | tylko gdy ruch znany |
| F1, P, R, FPR per język | najgorsze języki, nie średnia | zawsze z `support` |
| macierz pomyłek (top-20 par) | co poprawić: para czy cała klasa | para `ms/id`, `bs/hr`, arabskie |
| coverage + accepted precision/recall | produkt, nie tylko model | z polityką v23 |
| 95% CI bootstrapem | niepewność próbkowania | po dokumentach, min. 10^4 |
| mediana, p10, min F1, liczba F1 < 0,5 | rozkład, nie średnia | „macro 0,85" bywa mylące |

Formułę macro-F1 trzeba podać słownie: **średnia F1 po etykietach**, nie F1 ze średnich precyzji i czułości. Dwie formuły mogą różnić się nawet o 0,5 i zmienić ranking (Opitz i Burst 2019).

### 3.3 Protokół statystyczny

**Jednostka resamplingu.** FLORES: zdanie (wszystkie prefiksy razem) - już tak robi `evaluate_flores.py`. CommonLID: linia; jeśli dane mają URL/dokument - dokument. Zbiór produktowy: ticket. Nigdy prefiks osobno.

**Testy.** Predykcje per pozycja → McNemar na parach (binarne „dobrze/źle"; dokładny dwumianowy, gdy niezgodnych par < 25, inaczej normalny z korektą ciągłości) + sparowany bootstrap różnicy (10^4-10^5 losowań, ten sam seed dla obu systemów) → Δ i 95% CI.

**Wielokrotność.** Z góry zdefiniowana rodzina: 5 slice'ów FLORES × 1 porównanie → **Holm** (FWER). Per-język (100 testów) → **Benjamini-Hochberg** (FDR 0,05) i oznaczenie „exploratory". CommonLID: 3 metryki (all, covered, micro) → Holm.

**Moc (MDE).** Wzór dla sparowanej trafności: `MDE ≈ (z_{1−α/2} + z_{1−β}) · sqrt(π_d / n)`, gdzie `π_d` to odsetek par niezgodnych, przy α = 0,05 i mocy 80% (z = 2,8). Dla nieparowanej: `2,8 · sqrt(p(1−p)/n)`.

| n | π_d | MDE 80% | P(A>B) przy Δ = 0,3 pp |
|---:|---:|---:|---:|
| 84 | 0,05 | 6,84 pp | 0,55 |
| 84 | 0,10 | 9,67 pp | 0,53 |
| 1012 | 0,02 | 1,25 pp | **0,75** |
| 1012 | 0,05 | 1,97 pp | 0,67 |
| 4000 | 0,02 | 0,63 pp | 0,91 |
| 4000 | 0,05 | 0,99 pp | 0,80 |
| 10 000 | 0,02 | 0,40 pp | 0,98 |
| 50 000 | 0,02 | 0,18 pp | 1,00 |

**(obliczone)** Minimalne n dla jednego testu (α = 0,05, moc 80%):

| Cel | π_d = 0,02 | π_d = 0,05 | po Holm na 5 testów (0,02 / 0,05) |
|---|---:|---:|---:|
| 1 pp | 1 570 | 3 924 | 2 336 / 5 839 |
| 0,3 pp | 17 442 | 43 605 | 25 953 / 64 883 |

Dla nieparowanej trafności przy p = 0,95: 1 pp → 3 724 pozycje, 0,3 pp → 41 378. To liczby per porównanie; przy 100 językach każdy język osobno wymagałby tylu pozycji, więc decyzje 0,3 pp per język są praktycznie nieosiągalne.

**Reguła decyzyjna.** Zmianę uznajemy za poprawę tylko gdy **wszystkie** warunki zachodzą:

1. Δ macro-F1 > 0 na zadeklarowanym slice;
2. 95% CI różnicy nie zawiera 0;
3. p po Holm < 0,05;
4. **P(A>B) ≥ 0,75** (Bouthillier i in. 2021);
5. brak regresji > 0,5 pp na żadnym języku z `support ≥ 100` (albo zadeklarowany margines non-inferiority).

Jeśli CI zawiera 0, ale P(A>B) ≥ 0,75 - wynik jest **niekonkluzywny**, nie „poprawa". P(A>B) ≥ 0,75 to słabszy warunek niż 80% mocy: przy π_d = 0,02 i n = 1012 różnica 0,3 pp już daje P = 0,75, choć MDE wynosi 1,25 pp. Dlatego P(A>B) nie zastępuje analizy mocy - jest dodatkową bramką.

**Pre-registracja.** Przed eksperymentem zapisz: hipotezę, parę systemów, rodzinę slice'ów, metrykę, α, moc, planowaną liczbę odczytów. Devtest czytamy raz na release.

### 3.4 Zbiór produktowy (300-500 prawdziwych ticketów)

**Cel:** zewnętrzna trafność, nie drobne decyzje. Przy 400 ticketach CI wokół trafności to ±2,1 pp przy p = 0,95 (±2,9 pp przy p = 0,9) **(obliczone)**; jeśli 400 ticketów rozłoży się na 10 języków po 40, per-język CI to ±9-15 pp - zbiór nie wspiera twierdzeń per język.

**Źródła.** Prawdziwe zgłoszenia supportowe (tytuł + opis), czat i maile z ostatnich 12 miesięcy. Próbkowanie warstwowe po miesiącu i kanale, plus 10% celowego oversamplingu „trudnych" (≤20 znaków, mieszany skrypt, wiele języków). Zapisz wagi.

**Zgody i dane osobowe.** Korzystanie ze zgłoszeń do ewaluacji wymaga decyzji właściciela danych (DPA/ToS); to nie jest decyzja modelu. Nie wysyłaj ticketów do zewnętrznych modeli. Zanonimizuj przed adnotacją: imiona, e-maile, telefony, adresy, ID konta/zamówienia, URL-e, IP, numery kart → placeholdery typu `<EMAIL>`, `<ORDER_ID>`. Zachowaj treść językową, usuń resztę. Przegląd ręczny 100% pozycji po regexach; surowe tickety trzymaj osobno, za kontrolą dostępu.

**Adnotacja.** Minimum **2 niezależnych adnotatorów** (native lub biegły w danym języku) + **adjudykator**. Pilot na 30 pozycjach, adjudykacja pilota, poprawa instrukcji, potem pełny zbiór. Instrukcja (2-3 strony) musi rozstrzygać: język treści użytkownika (nie agenta), język dominujący, `mixed` = primary + secondary, `und` gdy tekst nie niesie języka (same nazwy, URL, kod), skrypt ma znaczenie (`sr_Latn` ≠ `sr_Cyrl`), `zh` Hans/Hant, `ar` dialekt gdy oczywisty inaczej `arb`, język spoza zbioru = `outside` z kodem 639-3, nie zgaduj po nazwisku/domenie.

**IAA.** Cohen κ parami + Krippendorff α (nominalna) po wszystkich adnotatorach; α obsługuje wielu koderów i braki danych (Artstein i Poesio 2008). Raportuj też surową zgodność i macierz niezgodności (które pary). Progi: α ≥ 0,8 akceptacja; 0,667-0,8 warunkowa; < 0,667 - popraw instrukcję i adnotuj ponownie. Przy 400 pozycjach i wysokiej zgodności błąd standardowy κ to ok. 0,015, czyli κ znamy na ±0,03 **(obliczone)**.

**Adjudykacja.** Trzeci adnotator rozstrzyga; każda niezgodność dostaje kategorię (`label_definition`, `macro_variant`, `mixed`, `typo`, `unclear`). To materiał do poprawy kontraktu etykiet, nie tylko do złotej etykiety.

**Przechowywanie.** Zbiór nie wchodzi do treningu ani do repo. Prywatny magazyn z listą dostępu, manifest z SHA-256, datasheet (pochodzenie, licencja, adnotatorzy, znane błędy), okres przechowywania uzgodniony z właścicielem danych.

**Co mówi literatura.** CommonLID przy wolontariuszach nie znalazł więcej niż jednego native speakera dla wielu języków i nie przeprowadził pełnego IAA; dysagreement koncentrował się w arabskim continuum i parach makro/mikro. Homan i in. (2026) pokazują, że 5-10 odpowiedzi na pozycję bywa za mało do rzetelnego testowania istotności. Sälevä i in. (2025) zalecają modelować zarówno wariancję modelu, jak i danych. Wniosek: dwa głosy to kompromis, a nie złoty standard - raportuj α i ograniczenia.

### 3.5 Kontaminacja

Trzy poziomy, wszystkie liczone względem `data/prepared_v3/train.csv` (lub aktualnego korpusu treningowego):

1. **Exact:** `text_key` z `dataset_utils.py` (casefold, NFKD bez diakrytyków, tylko litery, 384 znaki) - istniejący `tools/check_benchmark_overlap.py`. Na CommonLID wyszło 0,49% (1 765 linii).
2. **Shingle:** istniejący `ShingleIndex` z `prepare_multidomain_data.py` - 8 słów lub 30 znaków, próg 50%. Dziś używany dla FLORES i held-out przy budowie korpusu; rozszerzyć na CommonLID, UDHR, WiLI/MASSIVE.
3. **Near-duplicate:** MinHash LSH (np. `datasketch`) na 5-gramach słownych, Jaccard ≥ 0,8; albo ExactSubstr po sufiksach dla długich linii. MinHash łapie przestawione/ zamienione środki, których shingle nie złapie.

**Progi i akcje.** Exact > 0,5% albo shingle > 5% linii → zbiór do kwarantanny: usuń trafne linie, przelicz wynik oczyszczony i raportuj oba. Per język: > 10% linii trafionych → wyklucz ten język z benchmarku (z liczbą) albo oznacz go jako `contaminated`. Raport: tabela per benchmark (linie, exact %, shingle %, near-dup %, top języki).

Uwaga na fałszywe trafienia: krótkie n-gramy trafiają przypadkowo, więc dla krótkich linii wymagaj dopasowania całej linii lub długiego n-gramu (jak GlotLID: wszystkie word 4-gramy w jednym zdaniu treningu).

### 3.6 Benchmarki: zostawić, dodać, wyrzucić

| Zbiór | Domena | Jednostka | Metryka główna | Status |
|---|---|---|---|---|
| FLORES dev | formalna proza | zdanie | macro-F1, trafność | **zostaje: tylko selekcja** |
| FLORES devtest | formalna proza | zdanie + prefiksy | macro-F1, FPR, CI | **zostaje: raport 1× na release** |
| CommonLID | web | linia | macro-F1 all, covered, FPR, per-language | **zostaje: główny zewnętrzny** |
| WiLI/MASSIVE public test | krótkie wypowiedzi asystenta | tekst | trafność, macro-recall, coverage | **zostaje** |
| nynorsk negatives | nie-etykieta | linia | accepted rate | **zostaje** |
| Produktowy 300-500 | support | ticket | macro-F1, coverage, accepted precision | **dodać (priorytet)** |
| DIVERS-Bench SMOL/TweetLID | krótkie/social | linia | macro-F1 | **dodać, jeśli licencja** |
| CHALIS | cousin pairs + szum ortograficzny | zdanie | F1 per para | **dodać jako diagnostyk** |
| UDHR | prawniczy | linia | F1 | **zdegradować do legacy** |
| 84 syntetyczne tickety | produkt | ticket | trafność | **tylko smoke test** |
| Prefiksy jako „krótkie wiadomości" | - | - | - | **wycofać twierdzenie** |

**Dlaczego CHALIS:** to nowy (2026) zbiór par kuzynów (cs/sk, es/ca, pt/gl, da/no) + szum ortograficzny (transliteracja, brak diakrytyków, homoglify, slang). Bezpośrednio dotyka naszych par `bs/hr`, `ms/id`, `nb/nn` i wariantów `zh`. To diagnostyk małych próbek, nie benchmark produktowy.

**Raportowanie per język i najgorsze 10.** Dla każdego benchmarku tabela: etykieta, support, F1, P, R, FPR, coverage, accepted precision. Osobno: najgorsze 10 z support ≥ 100 (decyzje), najgorsze 10 bez progu (z support i flagą), mediana i p10 F1, liczba etykiet F1 < 0,5, liczba etykiet F1 = 0. Zawsze podawaj, czy liczba jest „all", „covered", czy na podzbiorze.

### 3.7 Kolejność zmian (zysk / koszt)

1. **Zamroź devtest** jako raport-only; jedna lektura na release. Koszt: 0 kodu, proces.
2. **CommonLID: pełne 109 + macro all/cov + FPR + per-language CI** (bootstrap 10^4). Koszt: 1 dzień.
3. **Kontrakt etykiet 100 kodów + tabela aliasów** jako `data/label-contract-100.json`; strict/merged w raportach. Koszt: 1 dzień.
4. **Skrypt mocy/MDE** (wzory z 3.3) dołączony do `tools/`. Koszt: 0,5 dnia.
5. **Dekontaminacja shingle/near-dup** wszystkich benchmarków; raport trafień. Koszt: 1-2 dni.
6. **Zbiór produktowy 300-500** z 2 adnotatorami i adjudykacją. Koszt: 2-4 tygodnie (ludzki).
7. **DIVERS-Bench SMOL/TweetLID + CHALIS** jako diagnostyki krótkich/trudnych. Koszt: 1-2 dni.
8. **Wycofanie twierdzeń** o UDHR, prefiksach i 84 ticketach z model card/PR. Koszt: 2 h.

---

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (CommonLID 95,65 vs 60,4).** Dokumentacja już ją zastrzega (`docs/model-card.md`, Exp J), ale obie liczby nadal bywają zestawiane. To różne metryki, różne populacje i różne pokrycie. Jedyny wspólny grunt: 76 wspólnych odmian z papieru; nasz wynik na tym przecięciu nie jest policzony.
- **SPRZECZNOŚĆ (licencja CommonLID).** Papier: „open, permissive license". Repo i Exp J: Common Crawl Terms of Use, tylko do ewaluacji. Fala 1: metadane HF mówią `other`. Do czasu rozstrzygnięcia: tylko ewaluacja, bez redystrybucji.
- **SPRZECZNOŚĆ (CI nazwane MDE).** Fala 1 podaje „MDE n=1012: ~1,3 pp; n=84: ~6,4 pp". To połowy szerokości CI (95%), nie MDE przy 80% mocy: dla n = 1012 to 1,92 pp (nieparowane), dla 84 - 9,17 pp. Przy porównaniach sparowanych MDE zależy od `π_d` (tab. w 3.3).
- **SPRZECZNOŚĆ (84 tickety jako „produkt").** Są napisane przez AI, bez IAA i bez prawdziwego użytkownika; 95% CI przy n = 84 to ±6,4 pp, a MDE 9,2 pp. To smoke test, nie dowód produktowy.
- **SPRZECZNOŚĆ (macro-F1).** Dwie formuły macro-F1 mogą różnić się o 0,5 (Opitz i Burst 2019). `evaluate_commonlid.py` liczy średnią F1; nie zweryfikowałem w kodzie papieru, którą formułę stosuje CommonLID - deklaracja w papierze mówi „macro-averaged F1", co zwykle znaczy średnią F1, ale to nie jest sprawdzone.
- **SPRZECZNOŚĆ (prefiksy a krótkie wiadomości).** `≤20` w FLORES to ucięte zdanie formalne, nie SMS/ticket; van der Goot (2025) popiera „100 znaków wystarcza do treningu", nie „prefiksy reprezentują produkt".
- **SPRZECZNOŚĆ (UDHR).** Bywa benchmarkiem i danymi treningowymi jednocześnie; CommonLID wprost ostrzega, że wyniki na nim są zawyżone.
- **LUKA (raporty).** `reports/` nie jest w repo, więc liczb z model card nie da się odtworzyć z repozytorium bez ponownego uruchomienia i danych.
- **LUKA (IAA).** Brak pełnego IAA w CommonLID (12,9% podwójnych adnotacji), brak IAA dla 84 ticketów, brak IAA dla zbioru produktowego.
- **LUKA (statystyka).** Zero korekty na wielokrotność w repo (`grep` po Holm/Bonferroni/Benjamini nie znajduje nic), bootstrap domyślnie 1000, brak per-językowych CI, brak ważonej F1.
- **LUKA (FPR poza FLORES).** `evaluate_commonlid.py` nie liczy FPR; FPR per język jest tylko w `evaluate_flores.py` i `evaluate_acceptance.py`.
- **LUKA (zbioru produktowego i realnych krótkich wiadomości) nie ma** - to nadal największa dziura, potwierdzona przez falę 1.

---

## 5. Źródła

### Sprawdzone w tej sesji (URL otwarty lub wyszukany z pełnym metadanymi)

1. Ortiz Suarez, P., Burchell, L., Arnett, C. i in. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data.* ACL 2026, s. 33063-33080. https://arxiv.org/abs/2601.18026 (DOI 10.18653/v1/2026.acl-long.1527)
2. Tichý, M., Libovický, J. (2026). *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios.* WAC-13, s. 1-7. https://aclanthology.org/2026.wac-1.1/
3. Basile, A., Sarvazyan, A. M., González, J. Á. (2026). *How Many Samples Do We Need? A Toolkit for Power-Aware Evaluation Design.* LREC 2026, s. 4507-4513. https://aclanthology.org/2026.lrec-1.353/
4. Sälevä, J., Ataman, D., Lignos, C. (2025). *Beyond statistical significance: Quantifying uncertainty and statistical variability in multilingual and multitask NLP evaluation.* IJCNLP-AACL 2025, s. 2304-2321. https://aclanthology.org/2025.ijcnlp-long.125/
5. Kreutzer, J., Briakou, E., Agrawal, S., Fadaee, M., Kocmi, T. (2025). *Déjà Vu: Multilingual LLM Evaluation through the Lens of Machine Translation Evaluation.* arXiv:2504.11829. https://arxiv.org/abs/2504.11829
6. Kotawala, A. (2026). *Resolution Diagnostics for Paired LLM Evaluation.* ICML 2026 Workshop on Hypothesis Testing; arXiv:2605.30315. https://arxiv.org/abs/2605.30315
7. Homan, C. M., Korn, F., Pandita, D., Welty, C. (2026). *How Many Ratings per Item are Necessary for Reliable Significance Testing?* Findings of EACL 2026, s. 4258-4273. https://aclanthology.org/2026.findings-eacl.223/
8. Artstein, R., Poesio, M. (2008). *Inter-Coder Agreement for Computational Linguistics.* Computational Linguistics 34(4), 555-596. https://aclanthology.org/J08-4004.pdf
9. van der Goot, R. (2025). *Identifying Open Challenges in Language Identification.* ACL 2025, s. 18207-18227. https://aclanthology.org/2025.acl-long.891/
10. Ojo, J., Kamel, Z., Adelani, D. I. (2025). *DIVERS-Bench: Evaluating Language Identification Across Domain Shifts and Code-Switching.* arXiv:2509.17768. https://arxiv.org/abs/2509.17768
11. Bouthillier, X., Delaunay, P., Bronzi, M. i in. (2021). *Accounting for Variance in Machine Learning Benchmarks.* MLSys 2021; arXiv:2103.03098. https://arxiv.org/abs/2103.03098
12. SIL International (2026). *ISO 639-3: Scope of Denotation.* https://iso639-3.sil.org/about/scope

### Z fal 1 (nie weryfikowałem ponownie w tej sesji; pełne metadane w `06`, `04`, `01`)

13. Goyal, N. i in. (2022). *The FLORES-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation.* TACL. https://arxiv.org/abs/2106.03193
14. Kargaran, A. H., Imani, A., Yvon, F., Schütze, H. (2023). *GlotLID: Language Identification for Low-Resource Languages.* Findings of EMNLP. https://arxiv.org/abs/2310.16248
15. Kargaran, A. H., Yvon, F., Schütze, H. (2024). *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages.* NeurIPS. https://arxiv.org/abs/2410.23825
16. Burchell, L., Birch, A., Bogoychev, N., Heafield, K. (2023). *An Open Dataset and Model for Language Identification.* ACL 2023 Short. https://aclanthology.org/2023.acl-short.75/
17. Fedorova, M., Arefyev, N., Buljan, M. i in. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report.* VarDial 2026. https://arxiv.org/abs/2602.13139
18. Caswell, I., Breiner, T., van Esch, D., Bapna, A. (2020). *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus.* COLING. https://aclanthology.org/2020.coling-main.579/
19. Kreutzer, J., Caswell, I., Wang, L. i in. (2022). *Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets.* TACL 10. https://aclanthology.org/2022.tacl-1.4/
20. Lee, K., Ippolito, D., Nystrom, A. i in. (2022). *Deduplicating Training Data Makes Language Models Better.* ACL. https://aclanthology.org/2022.acl-long.577/
21. Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., Roth, A. (2015). *The reusable holdout: Preserving validity in adaptive data analysis.* Science 349(6248). https://www.science.org/doi/10.1126/science.aaa9375
22. Dror, R., Baumer, G., Shlomov, S., Reichart, R. (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL. https://aclanthology.org/P18-1128/
23. Opitz, J., Burst, S. (2019). *Macro F1 and Macro F1.* arXiv:1911.03347. https://arxiv.org/abs/1911.03347
24. Opitz, J. (2024). *A Closer Look at Classification Evaluation Metrics and a Critical Reflection of Common Evaluation Practice.* TACL. https://aclanthology.org/2024.tacl-1.46/
25. Ahuja, S., Gumma, V., Sitaram, S. (2024). *Contamination Report for Multilingual Benchmarks.* arXiv:2410.16186. https://arxiv.org/abs/2410.16186
26. Berg-Kirkpatrick, T., Burkett, D., Klein, D. (2012). *An Empirical Investigation of Statistical Significance in NLP.* EMNLP. https://aclanthology.org/D12-1091/
27. Dietterich, T. G. (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation 10(7). https://doi.org/10.1162/089976698300017197
28. Gorman, K., Bedrick, S. (2019). *We Need to Talk about Standard Splits.* ACL. https://aclanthology.org/P19-1267/
29. Dodge, J., Gururangan, S., Card, D., Schwartz, R., Smith, N. A. (2019). *Show Your Work: Improved Reporting of Experimental Results.* EMNLP. https://arxiv.org/abs/1909.03004
30. Akhtar, M. i in. (2026). *When AI Benchmarks Plateau: A Systematic Study of Benchmark Saturation.* https://arxiv.org/abs/2602.16763

### Pliki repozytorium

31. `tools/evaluate_commonlid.py` - metryki CommonLID, aliasy makrojęzyków, brak FPR/CI.
32. `tools/evaluate_flores.py` - slice'e FLORES, macro P/R/F1/FPR, sparowany bootstrap po zdaniach, McNemar.
33. `evaluate_public.py` - kalibracja temperatury, test publiczny, syntetyk, latencja.
34. `tools/subset_macro_f1.py` - macro-F1 po grupie etykiet z raportu FLORES.
35. `tools/check_benchmark_overlap.py` - exact `text_key` overlap benchmarku z treningiem.
36. `prepare_multidomain_data.py` - `ShingleIndex` (8 słów / 30 znaków, próg 50%), `near_signatures` (40-znakowe prefiksy/sufiksy).
37. `language_detector.py`, `dataset_utils.py` - czyszczenie, `text_key`, `predict_details`, polityka `und`.
38. `data/languages.json`, `data/glotlid_labels.json`, `data/flores188_map.json` - zbiory etykiet i mapowania.
39. `docs/model-card.md`, `docs/experiments.md` (Exp J), `docs/evaluation-validity.md`, `docs/glotlid-comparison.md`, `docs/research-notes-2026-12.md`, `docs/benchmark.md`.
40. `research/2026-12-improvement/raw/06-metodologia-ewaluacji.md`, `04-dane-i-jakosc-etykiet.md`, `01-sota-lid-systems.md`.
