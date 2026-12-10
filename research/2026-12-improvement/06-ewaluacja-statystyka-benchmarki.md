# 06 - Ewaluacja, statystyka i benchmarki

> Synteza raportów `raw/06-metodologia-ewaluacji.md`, `raw/w2-04-redesign-ewaluacji.md`
> i `raw/w3-04-benchmarki-wykonalnosc.md`, z weryfikacją w kodzie repo.

## 1. Krótka odpowiedź

1. **FLORES mierzy wąski rejestr, nie „język w ogóle".** To 3001 zdań z 842
   artykułów Wikimedia przetłumaczonych z angielskiego. GlotLID ma na FLORES+
   94,2 macro-F1, a na CommonLID (web) 60,4 - spadek ~34 pp.
2. **Wysokie F1 na held-out nie przenosi się na produkt.** Modele LID
   raportowały >90% F1, ale human-judged dokładność na web-crawl dla wielu
   języków o małych zasobach wynosiła ~5%; mediana precyzji korpusu 5,5%,
   po poprawkach 71,2% (Caswell 2020).
3. **FLORES ma błędy referencji.** W Hausie skorygowano 63,4% zdań dev
   i 6,9% devtest; re-ewaluacja czterech języków dała jakość przekładu 40-76
   pkt wobec progu 90.
4. **Nasze 95,65% na CommonLID nie jest porównywalne z 60,4 macro-F1
   z papieru.** 95,65% to mikrotrafność top-1 na 350 463 liniach, których złota
   etykieta mapuje się na 57 z naszych 100 kodów. 60,4 to macro-F1 GlotLID po
   wszystkich 109 odmianach, gdzie nieobsługiwane liczą się jako F1 = 0.
   Jedyny uczciwy wspólny grunt to tabela papieru na 76 wspólnych odmianach
   (GlotLID 91,6 F1, CLD2 84,7, OpenLID-v2 78,5, fastText 77,7, CLD3 61,6) -
   nasz wynik na tym przecięciu nie jest jeszcze policzony.
5. **CI ≠ MDE.** Przy n=1012 CI wokół trafności to ±1,3 pp, ale najmniejszy
   wykrywalny efekt przy 80% mocy to 1,9 pp (nieparowany) lub 0,9-2,8 pp
   (parowany). Przy 84 ticketach CI ±6,4 pp, MDE 9,2 pp. 84 tickety nie
   rozstrzygną nic poniżej ~9 pp.
6. **Dla decyzji 1 pp potrzeba ok. 1,6-3,9 tys. sparowanych pozycji; dla
   0,3 pp ok. 17-44 tys.** Po korekcie Holm na 5 testów: 2,3-5,8 tys. i 26-65 tys.
7. **Devtest po wielu odczytach przestaje być testem.** Adaptacyjne użycie
   zbioru zawyża odsetek fałszywych odkryć (Dwork 2015). Trzeba zamrozić devtest
   jako raport 1× na release i przenieść selekcję na dev lub świeży zbiór.
8. **Bez korekty na wielokrotność 400 porównań da ~20 fałszywych dodatnich.**
   W ACL 2017 tylko 3 z 110 prac używających wielu zbiorów korygowało.
9. **Macro-F1 to dwie różne metryki.** Dwie formuły mogą różnić się nawet
   o 0,5 i zmienić ranking systemów (Opitz i Burst 2019). Zawsze podawaj wzór:
   średnia F1 po etykietach, nie F1 ze średnich precyzji i czułości.
10. **Benchmarki nie są równe pod względem użyteczności.** CommonLID jest
    jedynym szerokim, ręcznie anotowanym zbiorem webowym z sensownym pokryciem
    (56/100). UDHR ma 90/100, MASSIVE 51/100, CHALIS 12/100. WiLI ma 100/100,
    ale to Wikipedia z ODbL i wysokim ryzykiem kontaminacji - tylko do
    wewnętrznej regresji.

## 2. Co dziś liczą nasze narzędzia (zweryfikowane w kodzie)

**`tools/evaluate_commonlid.py`** (221 linii):
- mapuje etykiety GlotLID na nasze kody i dokłada 6 aliasów makrojęzyków
  (`msa→ms`, `ara→ar`, `swa→sw`, `mlg→mg`, `orm→om`, `est→et`);
- predykuje `predict_many` na oczyszczonym tekście;
- liczy `recall` (= accuracy per język), `precision`, `f1`, macro-accuracy
  (średnia recall) i macro-F1 (średnia F1 po złotych kodach) oraz mikrotrafność.
- **Czego nie ma:** FPR, ważonej F1, pełnej macierzy pomyłek, CI, bootstrapu,
  McNemara, podziału po długości/skrypcie, liczby etykiet z F1=0.

**`tools/evaluate_flores.py`** (655 linii): trafność, macro P/R/F1/FPR per język,
top-20 par pomyłek, abstencja (coverage, accepted precision/errors); porównanie
sparowane liczy różnicę **trafności** (nie macro-F1), bootstrap **po zdaniach**
(domyślnie 1000 losowań, seed 0) i McNemara. Brak korekty na wielokrotność,
brak per-językowej istotności, brak ważonej F1.

**`evaluate_public.py`** (161 linii): kalibruje temperaturę na `valid_short.csv`,
ocenia `test_short.csv` (trafność, macro-recall, macro-F1, per-language),
syntetyk i latencję. Bez FPR, ważonej F1, macierzy pomyłek i CI.

**Spójność liczb:** 350 463 × (1 - 0,9565) ≈ 15,2 tys. błędów, co odpowiada
„15 240 raw errors" z Exp J; po akceptacji zostaje 1 084 błędów przy 86,39%
pokrycia. To potwierdza, że 95,65% to mikrotrafność na tym samym podzbiorze -
ale nie zastępuje ponownego uruchomienia. `reports/` nie jest w repo, więc
liczb z model card nie da się odtworzyć bez danych.

## 3. Kontrakt etykiet

**Klucz kanoniczny w ewaluacji:** `iso639_3` + `iso15924` (skrypt), opcjonalnie
`glottocode` i `variant`. **Kod produktowy** (100 kodów ISO 639-1) zostaje
w API jako alias wyświetlany.

```json
{"product": "ar", "iso639_3": "arb", "script": "Arab", "variant": null,
 "macrolanguage": "ara", "aliases": ["ara", "arb_Arab"], "policy": "merged"}
```

Najważniejsze wiersze:

| Produkt | Kanon | Aliasy / warianty | Polityka |
|---|---|---|---|
| ar | arb_Arab | ara; acm, ajp, apc, ary, arz | merged, dialekty raportowane osobno |
| ms | zsm_Latn | msa, zlm | merged z msa |
| sw | swh_Latn | swa | merged |
| om | gaz_Latn | orm, hae_Latn | merged |
| mg | plt_Latn | mlg | merged |
| et | est_Latn | est, ekk_Latn | merged |
| fa | pes_Arab | fas, prs_Arab | merged; prs osobno |
| ku | kmr_Latn | kur, ckb_Arab | merged; ckb osobno |
| zh | zho_Hans | zho, cmn, zho_Hant | merged; Hant osobno |
| sr | srp_Cyrl | srp, srp_Latn | merged; Latn osobno |
| nb | nob_Latn | no, nob | nn = negative, nie etykieta |
| bs/hr | hbs | bos_Latn, hrv_Latn, srp_Latn | grupa; raportować strict i grouped |
| sq | als_Latn | sqi, als (uwaga: ISO als = Tosk Albanian) | merged |
| qu | quy_Latn | que, quy | merged |
| az | azj_Latn | aze, azb_Arab | merged; azb osobno |

**Zasady:**
- Nigdy nie obcinaj kodu po `-`/`_` po cichu. `zh_Hant → zh` to jawna decyzja.
- Zawsze raportuj **strict** (639-3 + skrypt dokładnie) i **merged** (wariant/
  makro → produkt). Różnica między nimi to miara niejednoznaczności etykiety.
- `und` i `zxx` to legalne etykiety ewaluacyjne, nie błąd. `nn` to klasa
  negatywna, nie etykieta.
- Wszystko, czego nie umiemy zmapować, trafia do `outside` z oryginalnym tagiem
  i jest liczone - nigdy pomijane bez śladu.

## 4. Metryki, które trzeba raportować zawsze

| Metryka | Dlaczego | Uwaga |
|---|---|---|
| macro-F1 all | porównywalność z literaturą | nieobsługiwane = F1 0 |
| macro-F1 covered | jakość na tym, co umiemy | podaj liczbę etykiet |
| micro-F1 / trafność | realny ruch na linii | zależy od rozkładu |
| weighted F1 | kompromis przy znanym ruchu | tylko gdy ruch znany |
| F1, P, R, FPR per język | najgorsze języki, nie średnia | zawsze z support |
| macierz pomyłek top-20 | co poprawić: parę czy klasę | ms/id, bs/hr, arabskie |
| coverage + accepted precision/recall | produkt, nie model | z polityką v23 |
| 95% CI bootstrapem | niepewność próbkowania | po dokumentach, min. 10^4 |
| mediana, p10, min F1, liczba F1<0,5 | rozkład, nie średnia | „macro 0,85" bywa mylące |

## 5. Protokół statystyczny

**Jednostka resamplingu.** FLORES: zdanie (wszystkie prefiksy razem) - już tak
robi `evaluate_flores.py`. CommonLID: linia; jeśli dane mają URL/dokument -
dokument. Zbiór produktowy: ticket. Nigdy prefiks osobno. Zdania z jednego
artykułu FLORES nie są niezależne (3,5 zdania na artykuł) - bootstrap po
zdaniach zaniża wariancję.

**Testy.** Predykcje per pozycja → McNemar na parach (dokładny dwumianowy przy
<25 niezgodnych parach, inaczej normalny z korektą ciągłości) + sparowany
bootstrap różnicy (10^4-10^5 losowań, ten sam seed dla obu systemów) → Δ i 95% CI.

**Wielokrotność.** Z góry zdefiniowana rodzina: 5 slice'ów FLORES × 1 porównanie
→ Holm (FWER). Per język (100 testów) → Benjamini-Hochberg (FDR 0,05),
oznaczone jako exploratory. CommonLID: 3 metryki (all, covered, micro) → Holm.

**Moc (MDE).** `MDE ≈ (z_{1-α/2} + z_{1-β}) · sqrt(π_d / n)`, gdzie `π_d` to
odsetek par niezgodnych; α=0,05, moc 80%.

| n | π_d | MDE 80% | P(A>B) przy Δ=0,3 pp |
|---:|---:|---:|---:|
| 84 | 0,05 | 6,84 pp | 0,55 |
| 84 | 0,10 | 9,67 pp | 0,53 |
| 1012 | 0,02 | 1,25 pp | 0,75 |
| 1012 | 0,05 | 1,97 pp | 0,67 |
| 4000 | 0,02 | 0,63 pp | 0,91 |
| 4000 | 0,05 | 0,99 pp | 0,80 |
| 10 000 | 0,02 | 0,40 pp | 0,98 |
| 50 000 | 0,02 | 0,18 pp | 1,00 |

Minimalne n dla jednego testu (α=0,05, moc 80%): 1 pp przy π_d=0,02 → 1570;
przy 0,05 → 3924. 0,3 pp → 17 442 / 43 605. Po Holm na 5 testów: 2336/5839
i 25 953/64 883.

**Reguła decyzyjna.** Zmianę uznajemy za poprawę tylko gdy **wszystkie**
warunki zachodzą:
1. Δ macro-F1 > 0 na zadeklarowanym slice;
2. 95% CI różnicy nie zawiera 0;
3. p po Holm < 0,05;
4. P(A>B) ≥ 0,75;
5. brak regresji >0,5 pp na żadnym języku z support ≥100 (albo zadeklarowany
   margines non-inferiority).

Jeśli CI zawiera 0, ale P(A>B) ≥ 0,75 - wynik jest **niekonkluzywny**, nie
„poprawa". P(A>B) nie zastępuje analizy mocy.

**Pre-registracja.** Przed eksperymentem zapisz: hipotezę, parę systemów,
rodzinę slice'ów, metrykę, α, moc, planowaną liczbę odczytów. Devtest raz
na release.

## 6. Zbiór produktowy (300-500 prawdziwych ticketów)

**Cel:** zewnętrzna trafność, nie drobne decyzje. Przy 400 ticketach CI wokół
trafności to ±2,1 pp (p=0,95); jeśli rozłożą się na 10 języków po 40,
per-język CI to ±9-15 pp - zbiór nie wspiera twierdzeń per język.

**Źródła.** Prawdziwe zgłoszenia (tytuł + opis), czat, maile z ostatnich
12 miesięcy; próbkowanie warstwowe po miesiącu i kanale + 10% oversamplingu
„trudnych" (≤20 znaków, mieszany skrypt, wiele języków); zapisane wagi.

**Zgody i PII.** To decyzja właściciela danych (DPA/ToS), nie modelu. Nie
wysyłać ticketów do zewnętrznych modeli. Anonimizować przed adnotacją:
imiona, e-maile, telefony, adresy, ID konta/zamówienia, URL-e, IP, karty →
placeholdery. Ręczny przegląd 100% po regexach. Surowce osobno, kontrola
dostępu.

**Adnotacja.** Minimum 2 niezależnych adnotatorów (native lub biegłych)
+ adjudykator. Pilot 30 pozycji → adjudykacja → poprawa instrukcji → pełny
zbiór. Instrukcja (2-3 strony) rozstrzyga: język treści użytkownika (nie
agenta), język dominujący, `mixed` = primary + secondary, `und` gdy brak
języka, skrypt ma znaczenie (`sr_Latn` ≠ `sr_Cyrl`), `zh` Hans/Hant,
`ar` dialekt gdy oczywisty, język spoza zbioru = `outside` z 639-3, nie
zgaduj po nazwisku/domenie.

**IAA.** Cohen κ parami + Krippendorff α (nominalna); próg α ≥ 0,8 akceptacja,
0,667-0,8 warunkowa, <0,667 - popraw instrukcję i adnotuj ponownie. Przy 400
pozycjach błąd standardowy κ ≈ 0,015, czyli κ znamy na ±0,03.

**Adjudykacja.** Każda niezgodność dostaje kategorię (`label_definition`,
`macro_variant`, `mixed`, `typo`, `unclear`) - to materiał do poprawy kontraktu
etykiet, nie tylko do złotej etykiety.

**Przechowywanie.** Zbiór nie wchodzi do treningu ani do repo. Prywatny
magazyn z listą dostępu, manifest SHA-256, datasheet, uzgodniony okres
przechowywania.

## 7. Kontaminacja

Trzy poziomy względem aktualnego korpusu treningowego:

1. **Exact:** `text_key` (casefold, NFKD bez diakrytyków, tylko litery,
   384 znaki) - istniejący `tools/check_benchmark_overlap.py`. Na CommonLID
   wyszło 0,49% (1765 linii) - to dolna granica, bo sprawdza tylko dokładny klucz.
2. **Shingle:** istniejący `ShingleIndex` (8 słów lub 30 znaków, próg 50%).
   Dziś dla FLORES i held-out; rozszerzyć na CommonLID, UDHR, WiLI/MASSIVE.
3. **Near-duplicate:** MinHash LSH na 5-gramach słownych, Jaccard ≥0,8; albo
   ExactSubstr po sufiksach dla długich linii.

**Progi i akcje.** Exact >0,5% albo shingle >5% linii → kwarantanna: usuń trafne
linie, przelicz oczyszczony wynik, raportuj oba. Per język: >10% trafionych →
wyklucz język z benchmarku albo oznacz `contaminated`. CommonLID zawiera linie
MADLAD-400, a nasz korpus używa MADLAD-400 - exact może być dolną granicą.

## 8. Benchmarki: zostawić, dodać, wyrzucić

| Zbiór | Domena | Metryka główna | Pokrycie naszych 100 | Status |
|---|---|---|---|---|
| FLORES dev | proza formalna | macro-F1 | - | **zostaje: tylko selekcja** |
| FLORES devtest | proza formalna | macro-F1, FPR, CI | - | **zostaje: raport 1× na release** |
| CommonLID | web | macro-F1 all/covered, FPR | **56/100** | **zostaje: główny zewnętrzny** |
| WiLI/MASSIVE public test | krótkie wypowiedzi | trafność, macro-recall, coverage | 100 / 51 | **zostaje** |
| nynorsk negatives | nie-etykieta | accepted rate | - | **zostaje** |
| Produktowy 300-500 | support | macro-F1, coverage, accepted precision | - | **dodać (priorytet)** |
| DIVERS-Bench SMOL/TweetLID | krótkie/social | macro-F1 | do sprawdzenia | **dodać, jeśli licencja** |
| DIVERS-CS | code-switching | full/partial match | - | **status wydania do potwierdzenia** (repo ma tylko README) |
| CHALIS | pary kuzynów + szum ortograficzny | F1 per para | **12/100** | **dodać jako diagnostyk** |
| UDHR-LID | prawniczy | F1 | **90/100** | **zdegradować do legacy** |
| 84 syntetyczne tickety | produkt | trafność | - | **tylko smoke test** |
| Prefiksy jako „krótkie wiadomości" | - | - | - | **wycofać twierdzenie** |

**Uwaga o licencjach:** CommonLID - Common Crawl ToU, tylko ewaluacja, HF
gated. WiLI - ODbL, Wikipedia, ryzyko kontaminacji. MASSIVE - CC BY 4.0.
UDHR - CC0. CHALIS - CC BY-NC 4.0. LinCE - brak deklaracji licencji.
SLIDE - sprzeczne deklaracje (MIT na HF vs Apache-2.0 na GitHubie). DIVERS-CS -
niejasny status wydania. Każdy zbiór przed użyciem: potwierdź warunki.

**Harness:** `commoncrawl/commonlid-eval` (Apache-2.0) obsługuje CommonLID,
UDHR, SMOL i CHALIS w jednym schemacie etykiet ISO 639-3 - sensowny punkt
startu i wspólny format raportów.

## 9. Kolejność zmian (zysk / koszt)

1. **Zamroź devtest** jako raport-only; jedna lektura na release (0 kodu).
2. **CommonLID: pełne 109 etykiet + macro all/covered + FPR + per-language
   CI** (bootstrap 10^4). 1 dzień.
3. **Kontrakt etykiet 100 kodów + tabela aliasów** jako
   `data/label-contract-100.json`; strict/merged w raportach. 1 dzień.
4. **Skrypt mocy/MDE** dołączony do `tools/`. 0,5 dnia.
5. **Decontaminacja shingle/near-dup** wszystkich benchmarków + raport trafień.
   1-2 dni.
6. **Zbiór produktowy 300-500** z 2 adnotatorami i adjudykacją. 2-4 tygodnie
   pracy ludzkiej.
7. **DIVERS-Bench SMOL/TweetLID + CHALIS** jako diagnostyki. 1-2 dni.
8. **Wycofanie twierdzeń** o UDHR, prefiksach i 84 ticketach z model card/PR.
   2 h.

## 10. Sprzeczności

- **CommonLID 95,65 vs 60,4:** dokumentacja już to zastrzega, ale liczby nadal
  bywają zestawiane. Różne metryki, populacje i pokrycie. Wspólny grunt:
  76 wspólnych odmian.
- **Licencja CommonLID:** papier „open, permissive" vs repo/Exp J „Common Crawl
  ToU, tylko ewaluacja" vs HF metadata `other`.
- **CI nazwane MDE:** fala 1 podała połowy szerokości CI (1,3 pp / 6,4 pp) jako
  MDE; przy 80% mocy MDE to 1,92 pp (n=1012) i 9,17 pp (n=84) dla
  nieparowanych.
- **84 tickety jako „produkt":** napisane przez AI, bez IAA i prawdziwego
  użytkownika; CI ±6,4 pp, MDE 9,2 pp. To smoke test.
- **Macro-F1:** dwie formuły różnią się o 0,5; `evaluate_commonlid.py` liczy
  średnią F1.
- **Prefiksy vs krótkie wiadomości:** `≤20` w FLORES to ucięte zdanie formalne.
- **UDHR:** benchmark i dane treningowe jednocześnie.
- **Model card vs evaluation-validity:** „No test data selected anything" vs
  „v23 release was chosen after seeing those numbers". Pierwsze dotyczy
  epoki/checkpointu, drugie decyzji o release - zdanie w model cardzie jest
  za mocne i wymaga doprecyzowania.

## 11. Luki

- `reports/` nie jest w repo - liczb z model card nie da się odtworzyć bez
  ponownego uruchomienia i danych.
- Brak IAA dla 84 ticketów i dla zbioru produktowego.
- Brak korekty na wielokrotność w kodzie (`grep` po Holm/Bonferroni/Benjamini
  nic nie znajduje), bootstrap domyślnie 1000, brak per-językowych CI,
  brak ważonej F1.
- Brak FPR poza FLORES (`evaluate_commonlid.py` go nie liczy).
- Brak realnych krótkich wiadomości i zbioru produktowego.

## 12. Źródła (wybrane, sprawdzone)

1. Goyal i in. *The FLORES-101 Evaluation Benchmark.* TACL 2022. https://arxiv.org/abs/2106.03193
2. Ortiz Suarez i in. *CommonLID.* ACL 2026. https://arxiv.org/abs/2601.18026
3. Ojo, Kamel, Adelani. *DIVERS-Bench.* 2025. https://arxiv.org/abs/2509.17768
4. van der Goot. *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891
5. Caswell i in. *Language ID in the Wild.* COLING 2020. https://aclanthology.org/2020.coling-main.579
6. Kreutzer i in. *Quality at a Glance.* TACL 2022. https://aclanthology.org/2022.tacl-1.4
7. Dwork i in. *The Reusable Holdout.* Science 2015. https://www.science.org/doi/10.1126/science.aaa9375
8. Bouthillier i in. *Accounting for Variance in ML Benchmarks.* MLSys 2021. https://arxiv.org/abs/2103.03098
9. Opitz, Burst. *Macro F1 and Macro F1.* 2019. https://arxiv.org/abs/1911.03347
10. Dror i in. *The Hitchhiker's Guide to Testing Statistical Significance in NLP.* ACL 2018. https://aclanthology.org/P18-1128
11. Berg-Kirkpatrick i in. *An Empirical Investigation of Statistical Significance in NLP.* EMNLP 2012. https://aclanthology.org/D12-1091
12. Tichý, Libovický. *CHALIS.* WAC 2026. https://aclanthology.org/2026.wac-1.1
13. Thoma. *WiLI-2018.* 2018. https://arxiv.org/abs/1801.07779
14. FitzGerald i in. *MASSIVE.* ACL 2023. https://aclanthology.org/2023.acl-long.235
15. Artstein, Poesio. *Inter-Coder Agreement for Computational Linguistics.* CL 2008. https://aclanthology.org/J08-4004
16. Akhtar i in. *When AI Benchmarks Plateau.* 2026. https://arxiv.org/abs/2602.16763
