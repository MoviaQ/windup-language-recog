# 08 - Plan działania: co zrobić z tym researchem

> Ten dokument scala 20 raportów źródłowych (`raw/`) w plan. Efekty są
> ekstrapolacją z literatury tam, gdzie nie mamy własnego pomiaru - każdy taki
> punkt jest oznaczony. Zasady z `AGENTS.md`: jedna zmiana na eksperyment,
> drugi seed przy efektach <0,3 pp, oddzielenie wyboru od raportowania.

## 1. Dziesięć zdań, które streszczają całość

1. **Nie mamy problemu z modelem. Mamy problem z dowodami, dane i produktem.**
   Nasza architektura jest tą samą rodziną co CLD3/fastText/GlotLID, a 8,3 MB
   to właściwa klasa rozmiaru dla 100 języków.
2. **Web jest prawdziwym światem, a FLORES tylko kontrolą.** GlotLID spada
   z 94,2 macro-F1 na FLORES+ do 60,4 na CommonLID; my mamy 95,65% raw na
   57 etykietach, ale nie policzyliśmy jeszcze uczciwego macro-F1 na wspólnych
   językach.
3. **Krótki tekst to nasza największa dźwignia.** Augmentacja długości i
   izolowane słowa mają najlepiej udokumentowane efekty; nasz Exp F
   (+2,28 pp na ≤20 znaków) jest już w tym kierunku.
4. **Ewaluacja musi być naprawiona przed kolejnymi treningami.** Devtest
   był czytany wielokrotnie, brakuje korekty na wielokrotność, CI, MDE,
   per-language FPR i prawdziwego zbioru produktowego.
5. **Kalibracja to nie selektywność.** Próg `und` trzeba oceniać AUGRC
   i risk@coverage, nie ECE; do tego warstwowy OOD, nie jedna AUROC.
6. **Dane mają udokumentowany szum.** JW300/MT560 to problem prawny,
   długi ogon jest religijny, a etykiety w mC4/OSCAR/HPLT 3.0 są mylone.
   Czyszczenie i decontaminacja to nie kosmetyka.
7. **Pojemność tabeli to pytanie otwarte, ale nie pierwsze.**
   PQ wygląda najlepiej (3,9× przy M=16), ale najpierw trzeba spłacić sweep
   B/d z dwoma seedami.
8. **Bliskie pary (bs/hr, ms/id, nb/nn) to decyzja o etykiecie, nie o modelu.**
   Raportuj strict i grouped; hierarchiczne podjednostki (LIMIT) mają sens
   jako tania warstwa dodatkowa.
9. **Produkt wymaga API z top-k, `und` i powodem, kontraktu batcha
   i pakowania pip.** To tania praca o wysokim zysku.
10. **Największe ryzyko to brak dowodu wartości produktowej.** Darmowe
    alternatywy pokrywają 75-2060 języków; naszą przewagą musi być mały,
    prywatny, szybki i mierzalnie dobry model - a tego ostatniego jeszcze
    nie udowodniliśmy na prawdziwych danych.

## 2. Jak czytać priorytety

Każda pozycja ma: **efekt** (ekstrapolacja lub pomiar), **koszt**,
**ryzyko** i **regułę decyzji**. Kolejność jest wg stosunku zysku do kosztu
i zależności (niektóre rzeczy muszą być zrobione przed innymi, bo inaczej
wynik będzie niemierzalny).

Zasady prowadzenia:
- jedna zmiana na przebieg;
- 2 seedy, gdy oczekiwany efekt <0,3 pp;
- FLORES dev do wyboru, devtest tylko do raportu (1× na release);
- każdy wynik z 95% CI i poprawką na wielokrotność, gdy testów jest wiele;
- każdy eksperyment z góry zapisanym kryterium porażki;
- nowy zbiór produktowy poza selekcją.

## 3. Etap 0 - higiena pomiaru (bez treningu, 1-2 tygodnie)

To musi się stać przed każdym kolejnym treningiem.

| # | Zadanie | Koszt | Efekt | Kryterium porażki |
|---|---|---|---|---|
| 0.1 | Zamrozić devtest jako raport-only; selekcja tylko na dev | 0 kodu | koniec selection bias | >1 odczyt bez decyzji |
| 0.2 | CommonLID: pełne 109 etykiet, macro all/covered, FPR, CI bootstrapem po liniach, macierz pomyłek | 1 dzień | uczciwa liczba zewnętrzna | brak wspólnych języków lub różnica < szum protokołu |
| 0.3 | Kontrakt etykiet `data/label-contract-100.json` (639-3 + skrypt, aliasy, polityka); raporty strict/merged | 1 dzień | koniec „100 kodów znaczy różne rzeczy" | >2% itemów bez mapowania bez decyzji |
| 0.4 | Skrypt mocy/MDE do `tools/`; każdy przyszły eksperyment z MDE | 0,5 dnia | koniec twierdzeń z 84 ticketów | eksperyment zaprojektowany na 1 pp przy n=84 |
| 0.5 | Decontaminacja shingle/near-dup FLORES/UDHR/CommonLID/WiLI/MASSIVE; raport trafień | 1-2 dni | wiemy, czy wynik jest zawyżony | >5% zdań z dopasowaniem → kwarantanna |
| 0.6 | Audyt score'ów: MSP, margin, RLog, entropia, energy na zamrożonych logitach; AUGRC/AURC/NAURC, risk@coverage, per długość | 1-2 dni | wybór bramki na podstawie danych | żaden score nie poprawia AUGRC o >2% na 2 benchmarkach |
| 0.7 | Klasa OOD warstwami T1-T4, T6; AUROC/AUPR/FPR95/TPR@1%FPR per warstwa | 2-3 dni | wiemy, czy `und` może być detektorem OOD | AUROC T1 <0,80 lub ≤ MSP |
| 0.8 | Poprawić dokumentację: model card „No test data selected anything", prefiksy jako „krótkie wiadomości", UDHR, 84 tickety | 2 h | koniec sprzeczności w repo | model card dalej przeczy evaluation-validity |

## 4. Etap 1 - szybkie wygrane w kodzie/API (1 tydzień)

| # | Zmiana | Plik | Efekt | Ryzyko |
|---|---|---|---|---|
| 1.1 | `predict_many` N-in/N-out, `und` zamiast wyjątku na bezliterowym tekście | `language_detector.py:188-202` | koniec cichego skracania i przerywania batcha | zmiana zachowania → semver minor + changelog |
| 1.2 | `top_k`, `margin`, `und_reason` w `predict_details` (istniejące klucze bez zmian) | `language_detector.py` | klient wie, dlaczego `und` | ujawnienie score'ów niekalibrowanych między językami → dokumentacja |
| 1.3 | `allowed_languages` z maskowaniem logitów przed softmax i `und`, gdy top-1 poza zbiorem | `language_detector.py` | routing po znanym zbiorze języków | zbyt wąski zbiór wymusza błędną odpowiedź |
| 1.4 | CLI: stdin `-`, `--json/--jsonl`, `--top-k`, `--batch-size`, wiele plików, kody wyjścia | `language_detector.py:main` | używalność w potokach | format wyjścia trzeba ustabilizować |
| 1.5 | Testy: golden predictions, property-based (Hypothesis), determinizm, batch = pojedyncze wywołania | `tests/` | ochrona przed regresjami | zbyt sztywne golden przy zmianie modelu → wersjonować razem z modelem |
| 1.6 | `pyproject.toml`, wheel/sdist, entry point, model jako package-data, `importlib.resources` | nowe | `pip install` z PyPI | model nie trafi do wheela lub ścieżka `__file__` padnie po instalacji |

Reguła: 1.1 i 1.2 przed 1.4; 1.6 dopiero gdy API jest stabilne.

## 5. Etap 2 - eksperymenty treningowe (w kolejności)

Każdy wiersz to osobny eksperyment A/B z 2 seedami, jeśli efekt <0,3 pp.
Metryki obowiązkowe: FLORES full i ≤20, public test, CommonLID (jeśli licencja
pozwala), per-language F1, pokrycie/precyzja po akceptacji.

| Prio | Eksperyment | Oczekiwany efekt (ekstrapolacja) | Koszt | Reguła decyzji |
|---|---|---|---|---|
| 1 | Augmentacja: pozycja cięcia (prefiks vs losowy span), udział cropów 30% vs 15% | +0,5-1,5 pp na ≤20 | 2-3 runy | odrzuć przy <+0,5 pp lub >0,2 pp straty na >100 |
| 2 | Augmentacja: normalizacja p=0,15 | +0,3-0,8 pp na ≤20 | 1 run | odrzuć przy <+0,3 pp lub ECE gorsze o >0,01 |
| 3 | Izolowane słowa: udział 1,0 vs 0,5 + cap częstości słów (LiteLID) | utrzymać zysk przy połowie kosztu; +0,2-0,5 pp | 2 runy | odrzuć, jeśli 0,5 gorsze o >0,3 pp na ≤20 |
| 4 | Balansowanie klas / logit adjustment | +0,5-2 pp macro-F1 na ogonie, top-1 0-0,5 pp w dół | 1-2 runy | odrzuć, jeśli brak wzrostu minimum F1 bez spadku top-1 >0,5 pp |
| 5 | Uśrednianie checkpointów (SWA/soup) | +0,2-0,8 pp | 2-3 treningi | odrzuć przy <0,1 pp na 2 seedach |
| 6 | Sweep B/d przy 8,4 MB: 65k×128, 131k×64, 262k×32, 524k×16 | płasko lub +0,5 pp | 4 treningi | odrzuć bez poprawy >0,3 pp na 2 seedach |
| 7 | Progi per-language/per-length z shrinkage (po 0.6 i 0.2) | lepszy worst-language coverage | 1 dzień | odrzuć przy <1% zysku held-out lub >2 pp spadku worst-language |
| 8 | Ablacja `und` jako klasy (5 armii: próg, głowa binarna, 101 klas, 101+próg, DAC) | nieznany; rozstrzyga hipotezę | 1-2 treningi | odrzuć bez +5 pp TPR@1%FPR lub przy spadku macro-F1 >0,3 pp |
| 9 | PQ M=16, b=8, norma osobno + retraining głowy | 3,9× mniejsza tabela; strata ≤0,3-0,5 pp | 4-6 h | odrzuć przy >0,5 pp full lub >1,0 pp ≤20/CommonLID |
| 10 | Hash embeddings k=2 | +0-0,5 pp (ekstrapolacja) | 2-3 dni | odrzuć przy <0,2 pp lub wolniejszej inferencji |
| 11 | Hierarchiczna podjednostka dla par mylonych (LIMIT-style) | −40-55% błędu na parach w literaturze | 2-4 dni | odrzuć, jeśli nie poprawia par przy stałym macro-F1 |
| 12 | Romanizacja z wariancją pisowni (jeśli produkt tego potrzebuje) | 74,7 → 85,4-88,2 F1 w literaturze | 3-5 dni + 1-2 treningi | odrzuć przy <+3 pp na romanizacji lub >0,5 pp straty na natywnym |

**Zależności:** 1-3 przed 8 (bo augmentacja zmienia kalibrację), 6 przed 9
(PQ ma sens dopiero, gdy wiemy, czy więcej B pomaga), 7 po 0.6 (score).

## 6. Etap 3 - dane i licencje (decyzje właściciela + audyt)

| # | Zadanie | Typ | Uwaga |
|---|---|---|---|
| 3.1 | Decyzja: MT560/JW300 zostają czy wypadają z korpusu v23 | **właściciel** | JW300 usunięte z OPUS po audycie prawnym; jw.org zakazuje TDM |
| 3.2 | Decyzja: HPLT (CC0 pakowanie) jako fundament 188 języków | **właściciel** | HPLT nie posiada tekstu |
| 3.3 | Decyzja: czy wagi mogą mieć share-alike (CC BY-SA) | **właściciel** | otwarte pytanie prawne |
| 3.4 | Decyzja: redystrybucja komercyjna a Biblia NC/ND i GlotLID-C research-only | **właściciel** | najgorsze licencje tam, gdzie najmniej danych |
| 3.5 | Audyt korpusu: teacher-consensus (GlotLID v4 + OpenLID-v3 + lid218e) na próbce warstwowej | techniczny | zgodność <70% → nie filtruj automatycznie |
| 3.6 | Spójność dokumentu + cap religijny 20-25% (gdy są alternatywy) | techniczny | brak optimum; mierzyć per domena |
| 3.7 | Dedup per język po LID, nie przed | techniczny | C4: 3,04% dokumentów, RealNews 13,63% |
| 3.8 | Confident learning tylko jeśli 3.5 da sygnał | techniczny | brak publikacji dla LID |
| 3.9 | Audyt licencji OpenLID per źródło | prawny | macierz częściowa |

## 7. Etap 4 - produkt i 188 języków (po 0-3)

- **Zbiór produktowy 300-500 prawdziwych ticketów** (2 adnotatorów +
  adjudykacja, α ≥ 0,8). To największa pojedyncza dziura; przy 400 ticketach
  CI ±2,1 pp, ale per język przy 40 przykładach ±9-15 pp. Wymaga zgody
  właściciela danych i anonimizacji.
- **Benchmarki dodatkowe:** DIVERS-Bench SMOL/TweetLID (jeśli licencja),
  CHALIS jako diagnostyk par kuzynów, harness `commoncrawl/commonlid-eval`.
  UDHR zdegradować do legacy, prefiksy przestać nazywać „krótkimi wiadomościami".
- **188 języków:** nie rozszerzać, dopóki 100 nie ma produktowego zbioru
  i uczciwego webowego benchmarku. Plan 188 ma już M1/M2 zmierzone, ale
  ewaluacja i licencje są wspólne.
- **Spans/mixed:** dopiero po zebraniu danych o tekstach mieszanych; w v1
  wystarczy top-k i `und`.

## 8. Czego nie robić (na podstawie dowodów)

- **Nie dokładać danych bez czyszczenia.** Exp D wybrał zysk z wolumenu;
  sufit jest w domenie, a wolumen tego nie naprawia.
- **Nie wracać do destylacji, SCL, osobnych tablic, 262k×32, ensemble
  z agreement gate bez nowej hipotezy.** Wszystkie zostały odrzucone
  w naszych konfiguracjach, a literatura nie daje nowego powodu.
- **Nie robić modeli hierarchicznych dla bs/hr.** OpenLID-v3 sprawdził to na
  tej samej grupie bez istotnej różnicy; FastSpell ma 0,983 dla `hbs`
  vs 0,37-0,54 indywidualnie.
- **Nie trenować na CommonLID.** Licencja tylko do ewaluacji.
- **Nie używać int4 bez QAT, binarnych embeddingów bez rescoringu, DenseNet
  ani „lepszego MLP".** Parametry poza tabelą to 0,25% modelu.
- **Nie ufać confidence jako prawdopodobieństwu poprawności** ani nie porównywać
  go między językami.
- **Nie twierdzić, że prefiksy FLORES mierzą krótkie wiadomości.**
- **Nie cytować „60 F1" i „95,65%" razem bez wyjaśnienia metryk.**

## 9. Decyzje dla właściciela

1. **Licencje danych:** MT560/JW300 w obecnym korpusie; HPLT jako fundament;
   share-alike wag; redystrybucja komercyjna.
2. **Polityka bs/hr:** trzymamy dwie etykiety z pokryciem 2,6%/5,6%, czy
   grupujemy `hbs`? (badania sugerują, że to decyzja produktowa, nie modelowa).
3. **Zakres romanizacji:** czy użytkownicy piszą językami Indii łacinką?
4. **Polityka nn:** waga negatywów to decyzja produktowa.
5. **Zgoda na użycie prawdziwych ticketów** do ewaluacji (DPA, anonimizacja).
6. **Czy inwestujemy w 188 języków przed domknięciem produktowego zbioru
   dla 100?**

## 10. Kamienie milowe i kryteria sukcesu

| Milestone | Zawartość | Kryterium ukończenia |
|---|---|---|
| **E-0** | higiena pomiaru | devtest zamrożony, CommonLID z pełnymi metrykami, kontrakt etykiet, MDE, decontaminacja, audyt score'ów, OOD |
| **E-1** | API v1 | top-k, `und_reason`, `allowed_languages`, batch N-in/N-out, CLI JSONL, wheel na PyPI |
| **E-2** | augmentacja | 2 z 3 komórek C1/C3/C4 dają ≥+0,5 pp na ≤20 bez straty na >100, na 2 seedach |
| **E-3** | pojemność | sweep B/d rozstrzygnięty; PQ ocenione |
| **E-4** | dane | teacher-consensus, spójność dokumentu, cap religijny, decontaminacja, decyzje licencyjne |
| **E-5** | produkt | 300-500 prawdziwych ticketów z IAA α≥0,8 i raport |
| **E-6** | 188 języków | wspólna ewaluacja na 188, decyzja o rozszerzeniu |

## 11. Ryzyka i wczesne sygnały

| Ryzyko | Wczesny sygnał | Tania mitigacja |
|---|---|---|
| Brak wartości produktowej | nikt nie używa poza demo; klienci wybierają GlotLID/fastText | zbiór produktowy, rozmowy z użytkownikami, porównanie kosztu/prywatności |
| Przeuczenie do FLORES | wynik webowy nie rośnie mimo wzrostu FLORES | CommonLID i produkt jako główne, FLORES tylko kontrola |
| Fałszywe bezpieczeństwo progu | wysoki `und` bez spadku błędów | AUGRC, risk@coverage, per-language coverage |
| Sufit szumu etykiet | 3-8% błędnych etykiet w testach; różnice 0,1 pp niepowtarzalne | audyt teacher-consensus, zgrupowane pary, więcej danych kolektywnych |
| Provenance/licencje | pytanie prawne o MT560/JW300 lub wagi | decyzja właściciela, dokumentacja |
| Zbyt szeroki zakres (188) | brak zakończonej ewaluacji dla 100 | nie rozszerzać przed E-5 |
| Mały rynek na „tiny offline LID" | brak płatnych klientów; darmowe alternatywy wystarczają | pozycjonowanie na prywatność/offline/latencję, mierzone przewagi |

## 12. Pierwszy tydzień, konkretnie

1. Dzień 1: zamrozić devtest (proces), uruchomić CommonLID z pełnymi metrykami.
2. Dzień 2: naprawić `predict_many`, dodać `top_k`/`und_reason` (testy + changelog).
3. Dzień 3: kontrakt etykiet + raport strict/merged.
4. Dzień 4: skrypt MDE + audyt score'ów (MSP, margin, RLog, entropia, energy).
5. Dzień 5: decontaminacja shingle/near-dup + poprawki dokumentacji.

Po tym tygodniu każdy kolejny trening ma uczciwą miarę i z góry zapisaną regułę decyzji.
