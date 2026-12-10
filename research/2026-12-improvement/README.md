# Research: ulepszanie Wind-Up Language Recognition (grudzień 2026)

Cel: zebrać w jednym miejscu wszystko, co literatura, dokumentacje i praktyka
inżynierska mówią o ulepszaniu lokalnego, CPU-owego klasyfikatora języka (LID)
na 100 języków - i przełożyć to na konkretne, mierzalne decyzje dla tego repo.

## Jak powstał ten research

Trzy fale równoległych subagentów badawczych:

| Fala | Liczba strumieni | Zakres |
|---|---:|---|
| 1 | 8 | systemy LID i benchmarki; krótki tekst i języki mieszane; małe architektury i trening; dane i jakość etykiet; kalibracja i abstencja; metodologia ewaluacji; produkt i inżynieria; LLM-y jako nauczyciele LID |
| 2 | 7 | pogłębienie: augmentacja długości; tablica embeddingów; specyfikacja kalibracji/OOD; redesign ewaluacji; audyt danych i licencji; specyfikacja API; red team |
| 3 | 5 | przegląd kompletności 2026; dossier PQ; mapa rekomendacji na kod; wykonalność benchmarków; języki słowiańskie i polski |

Każdy subagent dostał kontekst projektu, listę rzeczy już sprawdzonych
i odrzuconych oraz własny obszar. Raporty źródłowe (20 plików) są w `raw/`.
Dokumenty 01-09 to synteza: łączą raporty, rozstrzygają sprzeczności i podają
kolejność działań. Wszystkie liczby mają źródło; własne wyliczenia są
oznaczone jako takie.

## Dokumenty

| Plik | Co zawiera |
|---|---|
| [00-podsumowanie-wykonawcze.md](00-podsumowanie-wykonawcze.md) | 10 wniosków, co nowego, pierwszy tydzień, decyzje właściciela, ograniczenia |
| [01-systemy-lid-i-benchmarki.md](01-systemy-lid-i-benchmarki.md) | Pejzaż modeli i bibliotek LID, benchmarki, gdzie jesteśmy |
| [02-krotki-tekst-mieszane-slowianskie.md](02-krotki-tekst-mieszane-slowianskie.md) | Krótki tekst, code-switching, romanizacja, polski i Słowianie |
| [03-architektura-trening-kompresja.md](03-architektura-trening-kompresja.md) | Hashing i kolizje, B/d, int8/QAT, PQ, uśrednianie wag, plan eksperymentów |
| [04-dane-etykiety-licencje.md](04-dane-etykiety-licencje.md) | Korpusy i licencje, udokumentowane błędy etykiet, pipeline czyszczenia, syntetyka |
| [05-kalibracja-abstencja-ood.md](05-kalibracja-abstencja-ood.md) | Score'y pewności, AURC/AUGRC, warstwy OOD, klasa `und`, progi per język, conformal |
| [06-ewaluacja-statystyka-benchmarki.md](06-ewaluacja-statystyka-benchmarki.md) | Co liczą nasze narzędzia, kontrakt etykiet, MDE, testy, zbiór produktowy, benchmarki |
| [07-produkt-api-inzynieria.md](07-produkt-api-inzynieria.md) | Matryca konkurencji, format wyniku, sygnatury API, CLI, pakowanie, benchmarki |
| [08-plan-dzialania.md](08-plan-dzialania.md) | Priorytety, eksperymenty, etapy, kamienie milowe, czego nie robić |
| [09-ryzyka-i-sprzecznosci.md](09-ryzyka-i-sprzecznosci.md) | Red team: 15 ryzyk, 8 założeń do testu, zebrane sprzeczności |
| [10-nowe-ustalenia-2026-12-10.md](10-nowe-ustalenia-2026-12-10.md) | Fala 4: korekta CommonLingua, hierarchia par, klasa szumu, byte-level/skrypt |

## Ograniczenia

- To research, nie pomiar nowego modelu: żaden eksperyment treningowy nie
  został tu wykonany. „Oczekiwany efekt" jest ekstrapolacją z literatury.
- Liczby z różnych prac i harnessów nie są porównywalne bez sprawdzenia
  metryki, zakresu etykiet i normalizacji (accuracy vs macro-F1, pełny zbiór
  vs pokryte języki).
- Część źródeł to karty modeli (CommonLingua, Olaverse, Polyglot Tagger) -
  nie recenzowane hipotezy.
- Liczb z `docs/model-card.md` nie da się odtworzyć z repo bez danych
  i katalogu `reports/`.
- Research to przegląd znalezionych tropów, nie wyczerpanie internetu.
  Ponad 250 źródeł pierwotnych sprawdzono w 20 obszarach; „wszystko"
  znaczy „wszystkie znalezione istotne tropy", nie dosłownie każdy dokument.
