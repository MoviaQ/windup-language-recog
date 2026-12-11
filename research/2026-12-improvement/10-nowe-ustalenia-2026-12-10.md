# 10 - Fala 4: nowe ustalenia (2026-12-10)

> Uzupełnienie do dokumentów 01-09. Cztery strumienie domykające luki wskazane
> w `w3-01-kompletnosc-2026.md`: małe modele LID (<5 mln parametrów), hierarchiczne
> rozstrzyganie mylonych par, klasa szumu i tryby progowania, byte-level/skrypt.
> Pełne raporty: `raw/w4-01..w4-04`.

## 1. Co się zmieniło

1. **CommonLingua nie jest tym, na co wyglądała.** Liczba 0,7879 z karty modelu
   powstała w innym pipeline (equivalence-class collapsing, porównanie z GlotLID
   v3), nie w oficjalnym harnessie CommonLID. W nim CommonLingua ma macro-F1
   **0,5726**, a GlotLID **0,6037**. To nadal dobry wynik dla 2,35 mln parametrów,
   ale nie przebija GlotLID i nie podważa wcześniejszych wniosków o pojemności.
2. **MillID tiny pokazuje, że nasza rodzina skaluje się dalej.** 2,9 mln
   parametrów, byte-level + haszowane 2-4 gramy w 4096 kubełkach, 1641 etykiet
   w 11 MB. Na wspólnych językach przegrywa z GlotLID (0,9513 vs 0,9846), ale
   samo zmieszczenie 1641 klas w 11 MB jest istotne dla planu 188 języków.
3. **Hierarchiczny softmax GlotLID to sztuczka szybkości, nie hierarchia
   językowa.** To drzewo Huffmana po częstości etykiet - inne narzędzie niż
   LIMIT (mały klasyfikator dla konkretnych par mylonych). Nie mylić ich
   w argumentacji.
4. **LIMIT i AfroScope są realne, ale zależne od danych.** LIMIT podnosi F1
   z 0,29 do 0,68 na językach z 9 jednostkami konfuzji przy ~1000 zdań na
   język; AfroScope daje +1,57 macro F1 na 30 mylonych językach, ale przy
   mocnym płaskim baseline hierarchia w CreoleMT daje tylko +0,50. Czyli
   hierarchia pomaga, gdy konfuzja jest naprawdę strukturalna i są dane.
5. **BCMS: grupę rozpoznać łatwo, strict podział trudno.** FastSpell `hbs`
   0,983 vs 0,37-0,54 indywidualnie; nasze grouped 96,28% vs strict 63,86%.
   DSL 2014 dawał 93,6% na długim, czystym tekście, ale na krótkich
   zgłoszeniach literatura nie daje dowodu na rozdzielenie.
6. **Klasa szumu nie jest darmowa.** GlotLID trenuje 15,7 mln linii `und_*`
   i 774 tys. `zxx_*`, ale precyzja `zxx_Latn` to 0,800 (v3) / 0,680 (v4);
   OpenLID-v3 `zxx_Zxxx` przejmuje liguryjski. Olaverse deklaruje F1 0,961
   bez publikacji. Czyli jawna klasa szumu ma mierzalny koszt i nie ma
   kontrolowanej ablacji, ile daje.
7. **„Traffic" vs „coverage" to zmiana priora, nie magia.** Olaverse robi
   `log p + α·log_prior_ratio`; to da się zmierzyć na v23 bez treningu.
   Deklarowana „web-weighted accuracy 0,954" jest częściowo okrężna.
8. **Bajty nie wygrywają z naszymi znakami.** Przy tym samym n dają 1,18-3,19×
   więcej cech (pomiar w raporcie), a główna zaleta bajtów - brak OOV - u nas
   już istnieje przez hashowanie. Skrypt ma sens jako filtr danych
   i diagnostyka; jeśli cecha, to osobny mały embedding po poolingu, nie
   hashowany token ISO 15924.

## 2. Co to zmienia w planie (dokument 08)

- **Nie zmienia E-0.** Audyt szumu dołącza jako pozycję 0.9: policzyć, ile linii
  z `zxx`/`und` jest w treningu, jakie mają FPR/precyzję i jak wygląda rozkład
  `und` w API. To zero treningu i rozstrzyga, czy K1 ma sens.
- **Kolejność dla mylonych par:** najpierw krok 0 (kalibracja per para na
  istniejących logitach), potem wariant A (binarny klasyfikator na średnim
  embeddingu φ), a warianty B (głowa wewnątrzgrupowa `hbs`) i C (router +
  ekspert grupy) dopiero jeśli A da ≥3 pp. To spójne z pozycją 11 w dokumencie 08.
- **Truncation augmentation** (losowe krótkie fragmenty w treningu) wchodzi
  jako ta sama komórka C1 z dokumentu 02 - trzy niezależne źródła ją wspierają:
  GlotLID v4, LiteLID i MillID. Zero zmian w inferencji.
- **Byte-level i cecha skryptu** zostają poza pierwszą turą: najpierw filtr
  skryptu w danych, potem - jeśli diagnostyka pokaże lukę - osobny embedding
  skryptu po poolingu.

## 3. Nowe pytania otwarte

- Czy `zxx` trenowany na 15,7 mln linii GlotLID da się odtworzyć na naszym
  korpusie i jaka jest jego precyzja na liguryjskim/bośniackim?
- Czy korekta priora (traffic) poprawia precyzję na CommonLID bez spadku
  pokrycia na FLORES? To pomiar na v23, nie trening.
- Czy binarny klasyfikator dla par bs/hr i ms/id poprawia strict F1, nie
  psując grouped? Jaki jest minimalny support, przy którym to działa?
- Czy MillID-owy przepis (byte-level + haszowane n-gramy) daje coś ponad
  nasze n-gramy znakowe przy 188 językach? Dopiero po E-5.

## 4. Ograniczenia

- To karty modeli (CommonLingua, Olaverse, MillID) i pojedyncze prace, nie
  replikacje. Liczby z różnych harnessów nie są porównywalne bez sprawdzenia
  protokołu - raport w4-01 robi to dla CommonLID.
- Nie trenowaliśmy żadnego wariantu: wszystkie „oczekiwane efekty" są
  ekstrapolacją.
- Część źródeł (MDPI, karty HF) nie jest recenzowana; raporty oznaczają to
  wprost.

## 5. Źródła

Zbiorczo: `raw/w4-01-male-modele-lid.md`, `raw/w4-02-hierarchiczne-mylone-pary.md`,
`raw/w4-03-klasa-szumu-progowanie.md`, `raw/w4-04-byte-level-i-skrypt.md` -
każdy z pełną listą sprawdzonych URL-i.
