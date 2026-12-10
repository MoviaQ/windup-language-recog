# W2-5 - Audyt danych, licencji i kolejności czyszczenia dla 100/188 języków

Data: 2026-12-09. Zakres: macierz licencyjna korpusów, kolejność operacji w pipeline, teacher-consensus, spójność dokumentu, decontaminacja, cap tekstów religijnych, confident learning, skalowanie do 188 języków. Liczby podaję ze źródłem; własne rekomendacje są oznaczone jako **REKOMENDACJA**, nie wynik pomiaru.

## 1. Wnioski

1. **Licencyjnie najczystszy fundament to HPLT + FineWeb-2 + OpenLID-v3.** HPLT 4.0 ma 194 języki i 436 TiB poolu, pakowanie na CC0 (HPLT, 2026). FineWeb-2: ok. 20 TB, 1870 podzbiorów język-skrypt, ODC-By 1.0 (Penedo et al., 2025). OpenLID-v3 deklaruje „permissive license of all its training data", ale model jest GPL-3.0 (Fedorova et al., 2026).
2. **JW300 i MT560 wyrzucić z fundamentu.** JW300 usunięto z OPUS po audycie prawnym, a jw.org zakazuje text and data mining (JW.org, 2026; van Gassen, 2026). MT560 deklaruje CC-BY 4.0, ale strona OPUS wymienia JW300 wśród źródeł (Gowda et al., 2021).
3. **MADLAD-400 ma sprzeczność licencji:** HF `odc-by` vs karta `CC-BY-4.0` (allenai, 2023). Obie permissive, ale to różne teksty prawne - potwierdzić przed użyciem.
4. **Kolejność: skrypt → tani LID + spójność dokumentu → teacher-consensus → dedup per język → decontaminacja → mapowanie etykiet → cap religijny → podział.** FineWeb-2 robi LID, potem dedup, potem filtry (Penedo et al., 2025); HPLT 4.0 adnotuje LID dwoma modelami, potem dedup, potem filtruje (HPLT, 2026).
5. **Dedup po LID, nie przed.** MinHash w datatrove (14 bucketów × 8 hashy) ma próg ok. 0,72 (datatrove, 2026), a klaster zachowuje „root" bez rankingu jakości - dedup przed LID może usunąć jedyną kopię zdania w języku o małych zasobach na rzecz kopii wysokozasobowej (datatrove, 2026).
6. **Spójność dokumentu ma potwierdzone progi:** GlotCC - ≥60% linii niezgodnych z etykietą dokumentu to LID-inconsistent, ≥10% niezgodnego skryptu to script-inconsistent (Kargaran et al., 2024). MADLAD usuwa dokumenty z `percent_questionable` > 20% i krótsze niż 5 zdań (Kudugunta et al., 2023); wersja clean ma 2,8 bln tokenów wobec 5,0 bln noisy (-44%) i 4,0 mld dokumentów wobec 7,8 mld (-49%) (Kudugunta et al., 2023).
7. **HPLT 2.0 pokazuje skalę czyszczenia:** 21 TB po deduplikacji → 15 TB cleaned, ok. -29% objętości (HPLT, 2025).
8. **Ensemble OpenLID-v3 + GlotLID w top-1 dał najniższy FPR i to nim zrobiono HPLT 4.0** (Fedorova et al., 2026). Top-3 był gorszy. Ensemble zmniejsza pokrycie: na ITDI usunął 45% próbek weneckich (Fedorova et al., 2026).
9. **Decontaminacja: kryterium word 4-gram działa.** GlotLID usuwał zdania UDHR, które miały wszystkie 4-gramy słowne w jednym zdaniu korpusu; dla 25 z 374 języków kontaminacja przekraczała 10% (Kargaran et al., 2023). GlotCC usuwa kontaminację UDHR/FLORES/GlotTest przed podziałem 0,8/0,1/0,1 (Kargaran et al., 2024).
10. **Cap religijny: brak opublikowanego optimum.** Zmierzone: 44,41% treści religijnych w GlotCC dla języków z ≤100 dokumentami i 0,06% dla 100-1000 (Kargaran et al., 2024); w MADLAD 141/498 języków miało znaczący udział Biblii, 37 - JW (Hutchinson, 2025). **REKOMENDACJA:** cap 20-25% linii na język, gdy są alternatywy; gdy religijne jest jedynym źródłem - zostawić, oznaczyć i raportować osobno.
11. **Confident learning ma sens tylko z prawdopodobieństwami out-of-sample per dokument i ludzkim audytem.** Nie znalazłem publikacji stosującej CL do LID; to eksperyment (Northcutt et al., 2021; raport 04).

## 2. Macierz licencyjna

Kolumna „komercyjnie" opisuje, co pozwala deklaracja licencji na **pakowanie danych** - nie rozstrzyga praw do tekstu źródłowego. „Do potwierdzenia" znaczy, że nie znalazłem wiarygodnego źródła.

| Korpus | Licencja (deklaracja) | Komercyjnie | Atrybucja | Share-alike | Znane źródła problemów | Rozmiar | Pokrycie języków |
|---|---|---|---|---|---|---|---|
| HPLT 2.0 / 4.0 | CC0-1.0 na pakowanie; „we do not own the text" | Tak (CC0), ale prawa do tekstu po stronie autorów | Nie wymaga jej CC0; dobra praktyka - tak | Nie | Tekst z Internet Archive/Common Crawl; takedown policy; HPLT 2.0: 191 języków wg karty, 193 na stronie wydania | 2.0: 21 TB dedup / 15 TB clean; 4.0: pool 436 TiB | 2.0: 191-193; 4.0: 194 |
| FineWeb-2 | ODC-By 1.0 + Common Crawl ToU | Tak, z obowiązkami ToU | Tak (ODC-By) | Nie | GlotLID bez weryfikacji native speakerów; błędy bliskich języków (bos/hrv); CC ToU | ok. 20 TB, 5 mld dokumentów | 1870 etykiet język-skrypt |
| OpenLID-v2 / v3 | Model: GPL-3.0. Dane: licencje per źródło; v2 „at minimum free use for research", v3 „permissive" | Zależy od źródła; GPL dotyczy kodu/modelu, nie danych wyjściowych | Tak, per źródło | Zależy od źródła (np. Wikipedia BY-SA) | Mieszany inwentarz źródeł; v3 dokłada podzbiory GlotLID i Wikipedię | v1: 121 mln zdań; v3: „almost all data" w repo (WIP) | v2: 189; v3: 194 + zxx |
| GlotCC | Tekst: Common Crawl ToU; metadane: CC0; pipeline: Apache-2.0; GlotLID: Apache-2.0 | Tak, z obowiązkami CC ToU | Wg CC ToU; metadane CC0 | Nie | Ogon religijny (44% w ≤100 dokumentów); LID-inconsistent; PII tylko e-mail/IP; brak dedup w pakiecie | 2 TB, 684,7 mln dokumentów | 1275 etykiet |
| GlotLID-C | Metadane CC0; treść: licencje per źródło, gated „for research" | Nie jako fundament produktu (research-only; część źródeł nie do redystrybucji) | Tak, per źródło | Zależy od źródła | Mieszane licencje; teksty religijne; brak redystrybucji części źródeł | 289 mln zdań / 40 GB (v3) | 1832 języki (v3), 1941 (v3.1) |
| MADLAD-400 | HF metadata: ODC-BY; karta: CC-BY-4.0 + CC ToU | Tak (obie permissive), z atrybucją | Tak | Nie | SPRZECZNOŚĆ dwóch licencji; audyt usunął 79 języków; Bible/JW w ogonie; „clean" nadal ma szum | 2,8 bln tokenów clean / 5,0 bln noisy | 419 języków |
| OSCAR 23.01 | Metadane CC0-1.0; treść: Common Crawl, bez praw OSCAR | Dostęp gated; **w 2026 zawieszony** | Nie (meta CC0) | Nie | LID na poziomie dokumentu (Kreutzer et al., 2022: 6,26% złego języka); gated/suspended; francuskie ograniczenia TDM | ok. 1,1 bln słów | 150+ języków |
| Wikipedia | CC BY-SA 4.0 | Tak | Tak | **Tak** | Błąd kodu „als"; templated data | Dumpy setek GB | setki edycji |
| Tatoeba | Domyślnie CC BY 2.0 FR, per zdanie; część CC0 | Tak | Tak | Nie | Brak gwarancji poprawności tłumaczeń | Miliony zdań | Setki języków (do sprawdzenia w dumpie) |
| MASSIVE | CC BY 4.0 | Tak | Tak | Nie | Tylko 51 (v1) / 52 (v1.1) języków; domena asystenta; tłumaczone z SLURP | 1 mln wypowiedzi | 51 (v1) / 52 (v1.1) |
| WiLI-2018 | ODbL 1.0 | Tak, z obowiązkami ODbL | Tak | **Tak (baza danych)** | Pochodzi z Wikipedii - wysokie ryzyko nakładki z treningiem; benchmark | 235 tys. akapitów | 235 |
| MT560 / JW300 | MT560: CC-BY 4.0 (deklaracja). JW300: zakaz TDM | MT560 nominalnie tak; **JW300 nie** | Tak | Nie | MT560 pakuje JW300 (strona OPUS); provenance części źródeł nieudokumentowana | 473,8 mln zdań | 560 (MT560), 343 (JW300) |
| Biblia / NT | Mieszane; „CC family mostly CC BY-NC-ND" (GlotLID sources); 1000Langs: Apache-2.0; część public domain | Zwykle **nie** (NC); zależy per tłumaczenie | Tak | Zależy (część BY-SA) | NC i ND; etyka pracy z tekstami sakralnymi; brak możliwości redystrybucji wersji zmodyfikowanej przy ND | Setki MB-ów do GB | Biblia to najczęściej tłumaczona książka - 2000+ języków |

Uwagi: **share-alike nie przenosi się automatycznie na wagi modelu** - czy model jest utworem pochodnym bazy CC BY-SA/ODbL, nie jest rozstrzygnięte (ryzyko prawne, nie fakt). **CC0/ODC-By na pakowanie nie daje praw do tekstu** - HPLT, GlotCC i OSCAR same piszą, że nie posiadają tekstu. Dla 188 języków HPLT i OpenLID-v3 (~194) mają pełny inwentarz, a FineWeb-2 i GlotCC szersze pokrycie z mniejszą kontrolą etykiet.

## 3. Pipeline krok po kroku

### 3.1 Kolejność operacji - co mówią źródła

- **FineWeb-2:** GlotLID na wszystkich dumpach (top-etykiety > 0,01) → próg pewności per język → globalny MinHash per język (14×8 hashy, 5-gramy) → pozostałe filtry per język → PII. Dedup jest u nich przed filtrowaniem, choć zwykle robi się go na końcu - żeby każdy eksperyment filtrowy widział finalny zbiór (Penedo et al., 2025).
- **HPLT 4.0:** adnotacja LID dwoma narzędziami (OpenLID-v3 i GlotLID v3), **bez progowania przed deduplikacją i filtrowaniem**, globalny dedup, potem filtrowanie i anotacje (HPLT, 2026). Porządek: LID jako adnotacja → dedup → filtr.
- **GlotCC:** LID na dokumencie i linii → quality warnings (w tym spójność dokumentu) → usunięcie zdań z warningami. Dedup nie jest częścią pipeline'u - GlotCC daje tylko hash py-tlsh (Kargaran et al., 2024).

Odpowiedzi na trzy pytania:

1. **Dedup przed czy po LID?** Po adnotacji LID i po wstępnym filtrze językowym, przed detektorem nauczycieli na resztce. To łączy HPLT 4.0 (dedup przed progami) i FineWeb-2 (dedup po LID). Argument techniczny: dedup jest drogi (HPLT 4.0: 10,3 PiB wejścia) i zachowuje dowolny „root" klastra, więc przy mieszanym językami wejściu może wyrzucić lepszą kopię. **REKOMENDACJA:** LID annotate → odrzuć zxx/und i skrypt niezgodny → dedup per język → teacher-consensus.
2. **Teacher-consensus przed czy po spójności dokumentu?** Po. Spójność dokumentu to jeden tani model (GlotLID) na linii i dokumencie; teacher-consensus to trzy modele i jest 3× droższy. Najpierw odrzucamy dokumenty, w których model sam sobie przeczy (≥60% linii), potem uruchamiamy konsensus na ocalałych. **REKOMENDACJA**, nie zmierzony wynik.
3. **Cap religijny przed czy po mapowaniu?** Po mapowaniu etykiet - cap dotyczy finalnej klasy; metadane domeny (URL, source) muszą być przypięte do linii wcześniej.

### 3.2 Tabela kroków

| # | Krok | Narzędzie | Próg | Oczekiwane usunięcie | Status liczby |
|---|---|---|---|---|---|
| 0 | Inwentarz i provenance | własny manifest: URL, źródło, licencja per linia | każda linia ma źródło i licencję | 0% | wymóg procesu |
| 1 | Normalizacja | NFC, ftfy, usuń boilerplate przed LID | - | mało | GlotLID/CommonLID praktyka |
| 2 | Skrypt | GlotScript-T/R | linia bez znaku oczekiwanego skryptu → odrzuć; dokument ≥10% niezgodny → flag | brak publikacji; zmierzyć | GlotCC próg 10% |
| 3 | Tani LID, linia + dokument | GlotLID v4 | próg per język, nie globalne 0,5 | FineWeb-2 dobiera próg co 5% usuwanego tekstu; przykład Swahili: 0,3 → ~65% | zmierzone przykłady |
| 4 | Spójność dokumentu | GlotCC: ≥60% linii; MADLAD: pct_questionable | ≥60% niezgodnych linii → odrzuć; >20% questionable → odrzuć; <5 zdań → odrzuć | MADLAD: -49% dok., -44% tok. (łącznie z filtrami) | zmierzone |
| 5 | zxx/und | GlotLID v4 | etykieta zxx/und → odrzuć (lub osobna klasa) | brak publikacji; zmierzyć | GlotLID ma 2060 etykiet |
| 6 | Teacher-consensus | GlotLID v4 + OpenLID-v3 + lid218e | 2 z 3 lub ważony głos; brak zgody → abstencja | brak ogólnej liczby; ensemble OpenLID+GlotLID usunął 45% próbek weneckich na ITDI | zmierzone wąsko |
| 7 | Dedup dokumentów | MinHash w datatrove | 14 bucketów × 8 hashy, 5-gramy, próg ~0,72 | C4: 3,04% dokumentów, RealNews: 13,63% | Lee et al. 2022 |
| 8 | Dedup dokładny | ExactSubstr (sufiks array) | 50 tokenów | C4: 7,18% tokenów | Lee et al. 2022 |
| 9 | Decontaminacja | word 4-gram + exact substring + MinHash | FLORES/UDHR: zero pełnych trafień; reszta: raport % | mało, ale krytyczne; UDHR: 25/374 języków >10% | GlotLID |
| 10 | Mapowanie etykiet | tabela ISO 639-3 + skrypt | każda etykieta ma mapowanie; brak → zxx/und lub wyklucz | - | kontrakt etykiet |
| 11 | Cap religijny i domenowy | metadane URL/źródła | 20-25% linii religijnych na język, gdy są alternatywy | brak optimum | **REKOMENDACJA** |
| 12 | Podział i miks | podział po dokumentach, nie po zdaniach | dev/devtest stale; kaggle | - | raport 06 |

Skumulowany efekt całego pipeline'u na dużych korpusach: MADLAD -44% tokenów, HPLT 2.0 -29% TB. To nie są liczby dla naszego korpusu (inna skala i inne filtry), tylko realnie dostępne punkty odniesienia.

### 3.3 Teacher-consensus: GlotLID v4 + OpenLID-v3 + lid218e

**Co wiadomo o każdym teacherze:**
- **GlotLID v4:** fastText, 2060 etykiet, 96 wymiarów, 783 MB (v4) / 101 MB (ftz), trenowany na losowych krótkich fragmentach i znormalizowanych liniach; karta twierdzi „markedly better on short text and calibrated" (cisnlp, 2026). Próg pewności różni się per język: 0,6 dla jednego języka to dużo, a 0,9 dla innego może być za mało (GlotLID, 2026).
- **OpenLID-v3:** fastText, 194 języki + zxx, trenowany m.in. na podzbiorach GlotLID uznanych za niehałaśliwe i na świeżej Wikipedii; scala 8 dialektów arabskiego w ara, pes/prs w fas, bam/dyu (Fedorova et al., 2026). HPLT zaleca próg softmax 0,5 (Fedorova et al., 2026).
- **lid218e (NLLB LID):** CC-BY-NC 4.0 (karta NLLB-200 podaje `cc-by-nc-4.0`). GlotCC na 20 losowych stronach języków niskich zasobów: GlotLID poprawny 13 razy tam, gdzie NLLB się mylił lub nie dawał etykiety; NLLB - 5 razy tam, gdzie GlotLID się mylił; 2 razy oba się myliły (Kargaran et al., 2024).

**Zgodność:** brak opublikowanej macierzy dla trzech modeli. Dowody wyrywkowe: OpenLID-v3 i GlotLID „always disagree" na BCMS z Twittera, a ensemble top-1 ma wtedy zerowe metryki; ensemble daje najniższy FPR, ale zmniejsza pokrycie (Fedorova et al., 2026). GlotLID i OpenLID mają skorelowane błędy (oba fastText, oba trenowały na Wikipedii/Tatoeba), więc konsensus 2 z 3 może potwierdzać wspólną pomyłkę.

**REKOMENDACJA decyzji (do przetestowania):**
- Normalizuj etykiety do ISO 639-3 + skrypt.
- Głos ważony wagą per język z ludzkiego audytu lub CommonLID/FLORES; bez wag - głos równy.
- 3 zgodne → akceptuj. 2 zgodne → akceptuj jako „medium"; jeśli trzeci to NLLB z wysokim prawdopodobieństwem innej klasy - do audytu. 0 zgodnych → abstencja.
- Nie używaj globalnego 0,5; kalibruj per język (FineWeb2: `max{0.3, min{0.9, Med(X) − σ(X)}}`).
- Kryterium porażki (raport 04): zgodność teacherów < 70% → nie filtruj automatycznie.

### 3.4 Spójność dokumentu: dokładnie, co robią MADLAD i GlotCC

**MADLAD-400** (Kudugunta et al., 2023):
- LID zdanie po zdaniu, etykieta dokumentu = majority.
- `percent_questionable` = odsetek zdań „questionable", gdzie questionable oznacza: (1) LID zdania ≠ LID dokumentu, (2) >50% tokenów z wielkiej litery (tylko dla ≥12 tokenów), (3) długość <20 lub >500 znaków, (4) >20% znaków z `[0-9{}+/()>]`, (5) cursed regex.
- Usuwa dokumenty z >20% questionable oraz <5 zdań.
- Skutek łączny: patrz Wnioski 6 (-44% tokenów, -49% dokumentów).

**GlotCC** (Kargaran et al., 2024):
- LID na dokumencie i na każdej linii.
- `inconsistent`: ≥60% linii nie zgadza się z etykietą dokumentu.
- `script-inconsistent`: ≥10% treści skryptu niezgodne z etykietą LID.
- Quality warnings (m.in. tiny, list case, technical characters, cursed regex, repetition, long word, lorem ipsum, policy) - usuwane zdania z warningami; wyjątki: short sentences, header, footer są ignorowane, a dla języków bez granic słowa zostawia się long word i repetition.
- GlotCC nie podaje, ile procent usunął przez same warningi.

### 3.5 Decontaminacja

**Narzędzia:**
- **Exact substring** (sufiks array, np. `deduplicate-text-datasets` + datatrove `ESDatasetToSequence/ESMergeSequences/ESRangeRemover`): znajduje dokładne powtórzenia; próg Lee et al. to 50 tokenów BPE (Lee et al., 2022).
- **MinHash** (datatrove, 14×8, 5-gramy, próg ~0,72): łapie near-duplikaty, nie dokładne.
- **Word n-gram overlap:** GlotLID uznaje zdanie testowe za obecne, gdy wszystkie jego 4-gramy słowne występują w jednym zdaniu treningu (Kargaran et al., 2023).

**Co robią inni:**
- GlotLID: usuwa zdania treningu powodujące kontaminację UDHR; 25/374 języków z >10% kontaminacji, głównie Wikipedia i Tatoeba (Kargaran et al., 2023).
- GlotCC: usuwa kontaminację UDHR/FLORES/GlotTest przed podziałem 0,8/0,1/0,1 (Kargaran et al., 2024).
- Llama-2: dopasowanie n-gramu >10 tokenów jako kontaminacja; OpenAI: 50-znakowy substring (praktyka opisana w survey o kontaminacji, 2024).
- CommonLID ostrzega, że UDHR bywa danymi treningowymi, więc wyniki na nim są zawyżone (Ortiz Suarez et al., 2026).

**REKOMENDACJA progów per zbiór ewaluacyjny:**

| Zbiór | Metoda | Próg decyzji |
|---|---|---|
| FLORES+ | exact substring po normalizacji + word 4-gram | zero pełnych trafień; jeśli >0% - usuń trafne zdania i raportuj liczbę |
| UDHR | word 4-gram (kryterium GlotLID) | zero trafień; jeśli >5% zdań z trafieniem - zbiór nie jest czysty |
| CommonLID | 50-znakowy substring + MinHash | nie da się w pełni oczyścić (web); raportuj % i nie traktuj wyniku jako niezależnego |
| WiLI | MinHash + exact | WiLI jest z Wikipedii - jeśli Wikipedia jest w treningu, % nakładki będzie wysoki; raportuj i rozważ wykluczenie |
| MASSIVE | exact po normalizacji + MinHash 0,9 | krótkie wypowiedzi → n-gramy dają fałszywe trafienia; usuwaj tylko exact/near-exact |

### 3.6 Cap na teksty religijne

**Zmierzone:** GlotCC ma 44,41% treści religijnych dla języków z ≤100 dokumentami i 0,06% dla 100-1000 dokumentów (Kargaran et al., 2024). MADLAD: 141/498 języków miało znaczący udział Biblii, 37 - JW, 2 - LDS (Hutchinson, 2025). GlotLID trenował głównie na Wikipedii, newsach i tekstach religijnych; niższy F1 na UDHR tłumaczy częściowo dominacja tekstów religijnych (Kargaran et al., 2024). Glot500 udostępnił publicznie głównie teksty nie-religijne (Imani et al., 2023). Taxi1500 zbudowano na Biblii dla 1504 języków, bo dla wielu to jedyne źródło (Ma et al., 2025).

**Ryzyko:** model uczy się rejestru modlitewnego i słownictwa tłumaczeń, nie języka wiadomości; ND zabrania redystrybucji zmodyfikowanej wersji; NC wyklucza produkt komercyjny; etyka pracy z tekstami sakralnymi bez konsultacji ze wspólnotą (Hutchinson, 2025).

**REKOMENDACJA (nie pomiar):** cap 20-25% linii religijnych na język, gdy istnieją źródła alternatywne; gdy religijne to jedyne źródło - zostaw, ale oznacz źródło i nie licz go do „web" w raporcie miksu. JW300 wyklucz całkowicie. Nie ma opublikowanego optimum, więc cap trzeba będzie skalibrować ewaluacją per domena (web, czat, formalna, religijna) - kryterium: brak spadku na CommonLID/krótkich wiadomościach.

### 3.7 Czy confident learning ma sens dla LID?

**Tak, ale jako narzędzie audytu, nie automatyczny cleaner.** Confident learning (CL) szacuje wspólny rozkład etykiet zaszumionych i prawdziwych i rankuje przykłady o największym prawdopodobieństwie błędu (Northcutt et al., 2021). Wymaga:
1. **Prawdopodobieństw out-of-sample** - k-fold CV po dokumentach albo model z innego korpusu; inaczej CL widzi etykietę zapamiętaną przez model.
2. **Macierzy szumu per para języków** - błędy są asymetryczne (eng→deu ≠ deu→eng), a klasy skrajnie niezbalansowane; rzadkie języki muszą mieć minimum przykładów w każdym foldzie, inaczej estymacja `Q` jest szumem. Praktyka: grupuj warianty bliskie (BCMS, nb/nn) albo użyj makrojęzyka.
3. **Progów per klasa**, nie globalnych.
4. **Audytu człowieka** top-500 „błędów" przez native speakera.
5. **Punktu odniesienia** - prosty ranking po marginesie `p(top1) - p(top2)` i próg per język; jeśli CL tego nie bije, nie warto.

**Stan literatury:** nie znalazłem publikacji stosującej CL/cleanlab do LID. To eksperyment (raport 04, poz. 8), nie standard.

### 3.8 Co się psuje przy 188 językach

- **Mapowanie inwentarzy.** GlotLID v4 ma 2060 etykiet, OpenLID-v3 194, HPLT 194, MADLAD 419, GlotCC 1275, FineWeb-2 1870. Plan 188 prawie pokrywa się z OpenLID/HPLT, ale etykiety planu nie muszą być tym samym co `lang_Script` w HPLT. Potrzebna jawna tabela ISO 639-3 + skrypt → klasa produktu.
- **Makrojęzyki i warianty.** OpenLID-v3 scala ara, fas, bam/dyu, ale zostawia BCMS - i tam F1 spada do 0,72-0,76 (GlotLID). Norweski ma F1 92-97 na czystych zbiorach, ale 40% „nynorsk" w FastSpell było też poprawnym bokmål (Fedorova et al., 2026).
- **Wiele skryptów na język.** Serbski łacinka/cyrylica, kurdyjski arabski/łaciński, mongolski cyrylica/mongolski, birmański Zawgyi/Unicode. HPLT przechowuje `lang_Script`; OpenLID ma po jednym wariancie. Bez decyzji „klasa na język czy na język-skrypt" model uczy się sprzecznych sygnałów.
- **Ogon.** Dla części z 188 języków HPLT/FineWeb-2 mają kilka tysięcy linii, a GlotCC tail jest w 44% religijny. MADLAD (419) pokrywa więcej, ale „clean" też ma szum.
- **Licencje.** Wraz ze spadkiem zasobów rośnie udział Biblii (NC/ND) i GlotLID-C (research-only) - najsłabsze języki mają najgorsze licencje.
- **Ewaluacja.** FLORES+ ponad 220 wariantów (225 w OpenLID-v3, 231 w raporcie 06 - różne wersje), WiLI 235, MASSIVE 51, CommonLID 109, UDHR 418. Dla części z 188 języków nie ma żadnego niezależnego testu.
- **Koszt.** Trzy teachery na setkach GB to 3× LID; GlotLID v4 robi ok. 12 tys. linii/s na rdzeniu x86, lid218e jest znacznie cięższy - najpierw filtr tanim modelem.
- **Klasy zxx/und.** Przy 188 językach „und" musi być osobną klasą, inaczej HTML/URL/logi trafią do najbliższego języka. GlotLID ma 157 etykiet und_<skrypt> i 3 zxx (Kargaran et al., 2024).

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ:** MADLAD-400 - metadane HF `odc-by` vs karta `CC-BY-4.0`. Do potwierdzenia u wydawcy przed użyciem.
- **SPRZECZNOŚĆ:** MT560 jest deklarowany jako CC-BY 4.0, ale pakiet OPUS jawnie dziękuje JW300, którego jw.org zakazuje wykorzystywać. Deklaracja licencji nie leczy naruszenia ToS u źródła (van Gassen, 2026).
- **SPRZECZNOŚĆ:** HPLT 2.0 - karta mówi „191 world languages", strona wydania „193 languages", D2.2 tabela 191. Różnica prawdopodobnie z liczenia wariantów językowo-skryptowych; do wyjaśnienia przed cytowaniem liczby.
- **SPRZECZNOŚĆ:** OpenLID-v2 karta: „open use for non-commercial purposes is covered by all licences", a OpenLID-v3 paper: „permissive license of all its training data". To nie to samo - „research use" nie jest „permissive". Dla produktu komercyjnego trzeba przejrzeć `licenses/` w repo.
- **LUKA:** brak opublikowanego optymalnego capu na teksty religijne; brak macierzy zgodności GlotLID v4 vs OpenLID-v3 vs lid218e (wiemy tylko, że GlotLID i OpenLID potrafią nie zgadzać się w 100% na BCMS, a GlotLID vs NLLB to 13:5 na 20 stronach); brak publikacji CL dla LID.
- **LUKA:** GlotCC nie raportuje, ile procent usunął przez warningi; HPLT 4.0 nie ma jeszcze finalnych sum (D3.2 pisze, że liczby będą uzupełnione).
- **LUKA:** per-źródłowe licencje OpenLID nie zostały sprawdzone; macierz dla OpenLID jest częściowa.

## 5. Źródła

1. HPLT (2025). *HPLT 2.0 cleaned dataset card.* https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned
2. HPLT (2025). *HPLT Datasets v2.0.* https://hplt-project.org/datasets/v2.0
3. HPLT (2025). *HPLT's Second Data Release.* Machine Translation Summit XX, s. 101-102. https://aclanthology.org/2025.mtsummit-2.21.pdf
4. HPLT (2025). *D2.2 Final Release of Monolingual [and Parallel] Data Sets.* https://hplt-project.org/HPLT_D2_2_Final_release_of_monolingual_and_parallel_data_sets.pdf
5. HPLT (2026). *D3.2 Clean and filtered data sets augmented with metadata.* https://hplt-project.org/HPLT_D3_2_Clean_and_filtered_data_sets_augmented_with_metadata.pdf
6. Penedo G., Kydlíček H., Sabolčec V., et al. (2025). *FineWeb2: One Pipeline to Scale Them All.* arXiv:2506.20920. https://arxiv.org/abs/2506.20920
7. Hugging Face (2025). *FineWeb-2 dataset card.* https://huggingface.co/datasets/HuggingFaceFW/fineweb-2
8. Burchell L., Birch A., Bogoychev N., Heafield K. (2023). *An Open Dataset and Model for Language Identification.* ACL 2023. https://aclanthology.org/2023.acl-short.75/
9. Burchell L. et al. (2023). *OpenLID-v2 dataset card.* https://huggingface.co/datasets/laurievb/OpenLID-v2
10. laurieburchell (2023). *open-lid-dataset.* https://github.com/laurieburchell/open-lid-dataset
11. Fedorova M., Arefyev N., Buljan M., Helcl J., Oepen S., Rønningstad E., Scherrer Y. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report.* VarDial 2026. https://arxiv.org/abs/2602.13139
12. HPLT (2026). *OpenLID-v3 model card.* https://huggingface.co/HPLT/OpenLID-v3
13. Kargaran A.H., Yvon F., Schütze H. (2024). *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages.* NeurIPS 2024. https://arxiv.org/abs/2410.23825
14. cisnlp (2024). *GlotCC repository.* https://github.com/cisnlp/GlotCC
15. Kargaran A.H., Imani A., Yvon F., Schütze H. (2023). *GlotLID: Language Identification for Low-Resource Languages.* Findings of EMNLP 2023. https://aclanthology.org/2023.findings-emnlp.410/
16. cisnlp (2026). *GlotLID README (v4).* https://github.com/cisnlp/GlotLID
17. cis-lmu (2026). *GlotLID model card (v4).* https://huggingface.co/cis-lmu/glotlid
18. cisnlp (2026). *GlotLID sources.md.* https://github.com/cisnlp/GlotLID/blob/main/sources.md
19. cis-lmu (2026). *glotlid-corpus (gated).* https://huggingface.co/datasets/cis-lmu/glotlid-corpus
20. Kudugunta S., Caswell I., Zhang B., et al. (2023). *MADLAD-400: A Multilingual And Document-Level Large Audited Dataset.* NeurIPS 2023. https://arxiv.org/abs/2309.04662
21. allenai (2023). *MADLAD-400 dataset card.* https://huggingface.co/datasets/allenai/MADLAD-400
22. OSCAR (2023). *OSCAR 23.01 dataset card.* https://huggingface.co/datasets/oscar-corpus/OSCAR-2301
23. Common Crawl Foundation (2024). *Terms of Use.* https://commoncrawl.org/terms-of-use
24. Tatoeba Association (2022). *Terms of Use.* https://tatoeba.org/en/terms_of_use
25. Tatoeba Association (2022). *Download sentences.* https://tatoeba.org/en/downloads
26. Amazon Science (2022). *MASSIVE dataset card.* https://huggingface.co/datasets/AmazonScience/massive
27. Thoma M. (2018). *WiLI-2018 - Wikipedia Language Identification database.* Zenodo. https://doi.org/10.5281/zenodo.841984
28. Gowda T., Zhang Z., Mattmann C., May J. (2021). *MT560 - A Many-to-English Machine Translation Dataset.* https://opus.nlpl.eu/legacy/MT560.php ; arXiv:2104.00290
29. Watch Tower (2026). *Terms of Use.* https://www.jw.org/en/terms-of-use/
30. van Gassen E.A.P. (2026). *Open but Incompatible: A License Compatibility Analysis of Corpora for Low-Resource African Languages.* RAIL 2026. https://arxiv.org/abs/2606.28867
31. Lee K., Ippolito D., Nystrom A., et al. (2022). *Deduplicating Training Data Makes Language Models Better.* ACL 2022. https://aclanthology.org/2022.acl-long.577/
32. Hugging Face (2026). *datatrove - MinHash deduplication source.* https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py
33. Hugging Face (2026). *datatrove - exact_substrings.py.* https://github.com/huggingface/datatrove/blob/main/examples/exact_substrings.py
34. Northcutt C.G., Jiang L., Chuang I.L. (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR. https://arxiv.org/abs/1911.00068
35. Hutchinson B. (2025). *Modeling the Sacred: Considerations when Using Religious Texts in Natural Language Processing.* arXiv:2404.14740. https://arxiv.org/abs/2404.14740
36. Imani A., Lin P., Kargaran A.H., et al. (2023). *Glot500: Scaling Multilingual Corpora and Language Models to 500 Languages.* ACL 2023. https://aclanthology.org/2023.acl-long.61.pdf
37. Ma C., Imani A., Ye H., Pei R., Asgari E., Schütze H. (2025). *Taxi1500: A Dataset for Multilingual Text Classification in 1500 Languages.* NAACL 2025 Short Papers. https://aclanthology.org/2025.naacl-short.36.pdf
38. Meta AI (2024). *NLLB-200 distilled 600M model card.* https://huggingface.co/facebook/nllb-200-distilled-600M
39. Ortiz Suarez P., Burchell L., Arnett C., et al. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data.* ACL 2026. https://arxiv.org/abs/2601.18026
40. Kreutzer J., Caswell I., Wang L., et al. (2022). *Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets.* TACL 10. https://aclanthology.org/2022.tacl-1.4/
41. Survey o kontaminacji (2024). *Unveiling the Spectrum of Data Contamination in Language Model: A Survey from Detection to Remediation.* Findings of ACL 2024. https://doi.org/10.18653/v1/2024.findings-acl.951
