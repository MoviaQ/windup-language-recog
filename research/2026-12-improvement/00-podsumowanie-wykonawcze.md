# 00 - Podsumowanie wykonawcze

Data: 2026-12-09. Projekt: Wind-Up Language Recognition v23.

## Co to jest

Trzy fale researchu wykonane przez 20 subagentów: 8 strumieni szerokich,
7 pogłębiających i 5 domykających. Każdy raport źródłowy jest w `raw/`,
a dokumenty numerowane 01-09 to synteza. Nie trenowaliśmy nowych modeli -
to przegląd literatury, dokumentacji, kart modeli i repozytoriów, z
weryfikacją wybranych twierdzeń w kodzie projektu. Wszystkie liczby mają
źródło; własne wyliczenia są oznaczone.

## Dziesięć wniosków

1. **Nasza architektura jest w rodzinie, która wygrywa w tym rozmiarze.**
   CLD3 to prawie ten sam przepis (hashowane n-gramy → średnia → ReLU →
   softmax) na 107 językach; GlotLID to fastText na 2060 etykietach.
   8,3 MB to właściwa klasa dla 100 języków. Wąskim gardłem są dane,
   etykiety, domena i dowody produktowe.
2. **Web jest prawdziwym światem, FLORES tylko kontrolą.** GlotLID spada
   z 94,2 macro-F1 na FLORES+ do 60,4 na CommonLID. My mamy 95,65% raw na
   57 pokrytych etykietach - to inna statystyka niż 60,4 i nie wolno ich
   zestawiać. Uczciwy wspólny grunt to 76 wspólnych odmian z papieru.
3. **Krótki tekst to największa dźwignia jakości.** Najlepiej udokumentowany
   protokół to GlotLID v4 (losowy fragment 5-40 znaków p=0,15 + normalizacja
   p=0,15, co epokę) i izolowane słowa (LiteLID). Nasz Exp F (+2,28 pp na
   ≤20 znaków) jest zgodny z tym kierunkiem.
4. **Ewaluacja musi być naprawiona przed kolejnymi treningami.** Devtest był
   czytany wielokrotnie; brakuje korekty na wielokrotność, CI, MDE,
   per-language FPR i prawdziwego zbioru produktowego. Przy n=1012 CI to
   ±1,3 pp, ale MDE 1,9 pp; przy 84 ticketach CI ±6,4 pp, MDE 9,2 pp.
5. **Kalibracja to nie selektywność.** ECE poprawia się temperaturą, ale
   ranking selekcyjny nie. Główną metryką ma być AUGRC, pomocniczą AURC;
   OOD mierzyć warstwami (kuzyni, dalekie języki, śmieci, web), nie jedną
   AUROC. Klasa `und` jako treningowa nie ma dowodów - wymaga czystej ablacji.
6. **Dane mają udokumentowany szum i problemy licencyjne.** mC4 ma macro
   15,98% złego języka, OSCAR 6,26%; 15 z 205 audytowanych korpusów nie miało
   użytecznego tekstu; JW300 ma 70 błędnych kodów i zostało usunięte z OPUS
   po audycie prawnym. Licencyjny fundament to HPLT (CC0 na pakowanie) +
   FineWeb-2 (ODC-By) + OpenLID-v3. To decyzja właściciela, nie projektowa.
7. **Pojemność tabeli to pytanie otwarte, ale nie pierwsze.** Kolizje zależą
   od liczby kubełków B, nie od wymiaru d. PQ M=16, b=8 z osobną normą daje
   17 B/wiersz zamiast 68 B (3,9×) przy cosinusie rekonstrukcji 0,9593 i może
   zwiększyć B do ~493 tys. wierszy. Ale najpierw trzeba spłacić sweep B/d
   z dwoma seedami; OPQ u nas nie pomaga (0,05%).
8. **Bliskie pary to decyzja o etykiecie, nie o modelu.** BCMS: FastSpell
   0,37-0,54 indywidualnie vs 0,983 dla `hbs`; HPLT 3.0: 66-75% błędów LID dla bośniackiego. Raportować zawsze strict i grouped. LIMIT (hierarchiczne podjednostki) redukuje błąd o 40-55% w literaturze - tania warstwa dodatkowa.
9. **Produkt wymaga API z top-k, `und` i powodem, kontraktu batcha i pakowania pip.** Dojrzałe biblioteki zwracają wynik strukturalny; nasze `predict_many` filtruje `None` i przerywa batch na bezliterowym tekście. ONNX dla naszego MLP nie jest dźwignią (przy N=128 2,3× wolniej); wąskim gardłem jest encode (77-87% czasu).
10. **Największe ryzyko to brak dowodu wartości produktowej.** Darmowe alternatywy pokrywają 75-2060 języków. Naszą przewagą musi być mały, prywatny, szybki i mierzalnie dobry model - a tego ostatniego nie udowodniliśmy na prawdziwych danych. Bez zbioru 300-500 prawdziwych ticketów dalsze ulepszenia są niemierzalne.

## Co nowego względem tego, co już wiedzieliśmy

Najciekawsze rzeczy, których w repo nie było:

- **CommonLingua (2026):** 2,35 mln parametrów, byte-level CNN + attention;
  macro-F1 0,7879 na CommonLID vs GlotLID v3 0,6729 (karta modelu, nie
  recenzja). Podważa „bag n-gramów + MLP jest wystarczające", wzmacnia
  „pojemność nie jest wąskim gardłem".
- **Olaverse lid-lite-608 (2026):** fastText 128D, 37 MB int8, jawna klasa
  `zxx`, tryby „coverage" i „traffic"; 0,672 na 1-5 słowach vs GlotLID 0,486.
- **HPLT 3.0:** niezależny audyt bośniackiego - 66-75% błędów LID,
  segmentowo 16% poprawnie, 58% jako serbski.
- **LIMIT (EMNLP 2023):** mały klasyfikator-konflikt dla mylonych par
  redukuje błąd o 55% (MCS-350) i 40% (FLORES-200).
- **PQ na naszym modelu:** M=16 daje cosinus 0,9593, M=32 0,9968, M=8 0,8576;
  rozrzut norm 14,1× (nie 1000× jak w fastText); OPQ +0,05%.
- **AUGRC vs AURC:** AUGRC zmienia ranking top-3 na 5 z 6 zbiorów. To zmienia
  metrykę główną dla bramki `und`.
- **CI ≠ MDE:** dotąd w repo(u) bywały mylone; przy 84 ticketach MDE to 9,2 pp.
- **Licencje:** MT560 pakuje JW300; MADLAD-400 ma sprzeczne deklaracje;
  HPLT jest CC0 na pakowanie (ale bez praw do tekstu).
- **ONNX:** dla małego MLP nie daje zysku (przy N=128 jest wolniejszy).
- **`predict_many`:** potwierdzony cichy filtr `None` i przerywanie batcha.
- **Model card vs evaluation-validity:** potwierdzona sprzeczność o selekcję.

## Co zrobić w pierwszym tygodniu

1. Zamrozić devtest jako raport-only (proces, 0 kodu).
2. Uruchomić CommonLID z pełnymi metrykami: macro all/covered, FPR,
   per-language CI (bootstrap 10^4).
3. Naprawić `predict_many` (N-wejść/N-wyjść, `und` zamiast wyjątku) i dodać
   `top_k`/`und_reason`.
4. Dodać kontrakt etykiet `data/label-contract-100.json` i raporty
   strict/merged.
5. Dodać skrypt MDE i policzyć AUGRC/AURC dla istniejących score'ów.
6. Poprawić zdania w dokumentacji: model card o selekcji, prefiksy jako
   „krótkie wiadomości", UDHR, 84 tickety.

Pełny plan: dokument 08.

## Decyzje dla właściciela

1. MT560/JW300: zostają czy wypadają z korpusu?
2. HPLT jako fundament dla 188 języków?
3. Czy wagi mogą mieć share-alike (CC BY-SA)?
4. Redystrybucja komercyjna a Biblia NC/ND i GlotLID-C research-only?
5. bs/hr: dwie etykiety czy grupa `hbs`?
6. Czy inwestujemy w 188 języków przed domknięciem produktowego zbioru dla 100?
7. Zgoda na użycie prawdziwych ticketów do ewaluacji (DPA, anonimizacja).

## Ograniczenia tego researchu

- Nie uruchamialiśmy treningów; wszystkie „oczekiwane efekty" eksperymentów są
  ekstrapolacją z literatury, nie pomiarem na naszym modelu.
- Liczby z różnych harnessów nie są porównywalne (accuracy vs macro-F1,
  pełny zbiór vs pokryte etykiety, inne normalizacje).
- Część źródeł to karty modeli (CommonLingua, Olaverse, Polyglot Tagger) -
  hipotezy, nie recenzowane wyniki.
- Nie dało się odtworzyć liczb z `docs/model-card.md` bez danych i `reports/`,
  których nie ma w repozytorium.
- Kilka stron (m.in. dokumentacja Huawei) nie dało się odczytać; zapisano to
  jako lukę bez zgadywania.
- Research to przegląd, nie wyczerpanie internetu. Przeczytano i sprawdzono
  ponad 250 źródeł pierwotnych; „wszystko" w tym zadaniu znaczy „wszystkie
  znalezione istotne tropy w 20 obszarach", nie dosłownie każdy dokument.

## Jak czytać dokumenty

- `01` systemy LID i benchmarki - krajobraz i gdzie jesteśmy.
- `02` krótki tekst, mieszane języki, romanizacja, Słowianie - najbliższe
  produktowi.
- `03` architektura, trening, kompresja - co warto zmieniać w modelu.
- `04` dane, etykiety, licencje - co jest źródłem szumu i ryzyka prawnego.
- `05` kalibracja, abstencja, OOD - jak mierzyć „und".
- `06` ewaluacja, statystyka, benchmarki - jak nie oszukiwać samych siebie.
- `07` produkt, API, inżynieria - co wdrożyć.
- `08` plan działania - priorytety, eksperymenty, kamienie milowe.
- `09` ryzyka i sprzeczności - red team i lista wewnętrznych nieścisłości.
