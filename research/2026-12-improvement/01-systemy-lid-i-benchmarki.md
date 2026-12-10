# 01 - Systemy LID i benchmarki: gdzie naprawdę stoimy (grudzień 2026)

> Synteza raportów `raw/01-sota-lid-systems.md` i `raw/w3-01-kompletnosc-2026.md`.
> Liczby pochodzą ze źródeł; wszędzie, gdzie to możliwe, podaję, co dokładnie
> mierzono (accuracy vs macro-F1, pełny zbiór vs pokryte języki).

## 1. Krótka odpowiedź

1. **LID nie jest rozwiązany poza czystym tekstem.** Najlepszy otwarty model
   (GlotLID v4) ma 60,4 macro-F1 na ręcznie oznaczonym webie (CommonLID) i 94,2
   na FLORES+. Na DIVERS-Bench spada z 93,3 F1 na FLORES do 64,6 na SMOL i 71,8
   na TweetLID. To nie słabość jednego modelu - to stan całej dziedziny.
2. **Na webie wygrywa kuratorstwo danych, nie rozmiar.** Największe skoki
   2024-2026 to konsolidacja etykiet, trening na losowych krótkich fragmentach
   i czyszczenie źródeł - nie nowe architektury.
3. **Krótki tekst to główna oś porażki.** Dedykowany model znakowy na 10 znakach
   dostaje 91,4% (bi-LSTM), podczas gdy fastText dotrenowany 84,1%, a pretrained
   67,7%. Nasz model jest zaprojektowany właśnie pod ten reżim.
4. **Rodzina architektoniczna jest właściwa.** CLD3 - hashowane n-gramy,
   uśrednianie, ReLU, softmax - obsługuje 107 języków. GlotLID to wariant
   fastText z 2060 etykietami. Wąskim gardłem są dane, etykiety i odporność na
   domenę.
5. **Nowy sygnał 2026: mały model może wygrać na webie.** CommonLingua ma
   2,35 mln parametrów i raportuje macro-F1 0,7879 na CommonLID vs 0,6729 dla
   GlotLID v3. To karta modelu (nie recenzja), ale wzmacnia tezę „pojemność to
   nie wąskie gardło" i podważa „bag n-gramów + MLP jest wystarczające".
6. **Klastrowanie błędów ma sens: hierarchiczne podjednostki dla par mylonych.**
   LIMIT redukuje błąd o 55% na MCS-350 i 40% na FLORES-200, trenując mały
   klasyfikator tylko dla mylonych par (gudżarati/kutchi, amharski/tigrinya,
   mandaryński/yue). To tania alternatywa dla próg-per-para.

## 2. Pejzaż systemów

| System | Rozmiar | Liczba etykiet | Krótki tekst | Uwagi |
|---|---|---|---|---|
| fastText `lid.176.bin` | 126 MB | 176 | słaby (67,7% na 10 znakach pretrained) | brak klasy `und`, zawsze jakaś etykieta; CC-BY-SA 3.0 |
| fastText `lid.176.ftz` | 917 kB | 176 | ten sam model po PQ | pokazuje, że PQ wystarcza do 176 etykiet |
| GlotLID v4 | 783 MB (small 131 MB) | 2060 | poprawiony losowymi fragmentami 5-40 znaków | Apache-2.0 + notice; ma `zxx`/`und` |
| OpenLID-v3 | fastText | 194 + `zxx` | zbliżony do GlotLID | GPL-3.0; skonsolidowane dialekty |
| NLLB lid218e | 1,2 GB | 218 | dobry w micro-F1 | CC-BY-NC 4.0; micro vs macro rozjazd |
| CLD3 / gcld3 | 1,52 MB | 107 | słaby na bardzo krótkim | repo zarchiwizowane; `und`, spans, `is_reliable` |
| Lingua | 300 MB modeli (WASM ~288 MB) | 75 | dobry, ale wolny w trybie high-accuracy | Rust/Python, Apache-2.0; wykrywa języki mieszane |
| langdetect | 69 MB | 55 | niedeterministyczny bez seeda | port z Javy, ostatnie wydanie 2021 |
| Whatlang / Whichlang | mały | 70 / 16 | Whichlang >100 MB/s | Whichlang: hashing trick + logreg, MIT |
| CommonLingua (2026) | **2,35 mln parametrów** | 334 | **nie oceniany na bardzo krótkim** | byte-level CNN + attention; Apache-2.0 |
| Olaverse lid-lite-608 (2026) | 37 MB (int8) | 608 + `zxx` | **0,672 na 1-5 słowach** vs GlotLID 0,486 | fastText dim 128; tryby coverage/traffic |
| Olaverse lid-neural-608 (2026) | 140 mln | 608 + `zxx` | 0,867 acc / 0,862 macro-F1 | mmBERT-small |

Uwaga: liczby z różnych wierszy są mierzone na różnych zbiorach i nie wolno ich
stawiać obok siebie bez tego zastrzeżenia. To najczęstszy błąd w porównaniach LID.

## 3. Benchmarki i co naprawdę mierzą

**FLORES-200 / FLORES+.** 997 zdań dev i 1012 devtest na wariant językowo-skryptowy,
profesjonalne tłumaczenia z angielskiego. Wąski rejestr (Wikipedia/Wikinews/
Wikijunior/Wikivoyage), formalny, częściowo „translationese". Ma udokumentowane
błędy referencji: w Hausie skorygowano 63,4% zdań dev i 6,9% devtest; w innych
językach re-ewaluacja dała jakość przekładu 40-76 pkt wobec deklarowanego progu 90.
Nadaje się na kontrolowany test „długi, formalny tekst", nie na produkt.

**CommonLID (ACL 2026).** 373 230 ręcznie oznaczonych linii webu, 109 odmian
językowych, średnio 215,5 znaku, 80+ anotatorów; tylko 12,9% linii ma więcej niż
jedną anotację. To obecnie najlepszy publiczny pomiar „prawdziwego webu". Licencja
Common Crawl ToU, tylko ewaluacja, dostęp gated.

**DIVERS-Bench (2025).** 8 systemów na 5 domenach monolingwalnych + 10 par
code-switching. Pokazuje dwa różne problemy naraz: spadek domenowy (ConLID 94,1
FLORES → 61,6 SMOL) i katastrofę wykrywania miksu (full match max 16,0%).

**SLIDE (2025).** Wielojęzyczny benchmark skandynawski (nb/nn/da/sv + other).
Exact match: SLIDE-base 96,4, GlotLID 93,4, NLLB 91,6, OpenLID 90,2, fastText 77,7.
Wnioskiem autorów jest to, że confidence scores są niewiarygodne i nie ma progu,
który konsekwentnie poprawia wyniki.

**Inne.** UDHR-LID - gęsty, ale mały i bywa danymi treningowymi; WiLI-2018 -
Wikipedia, pełne pokrycie, ale ryzyko kontaminacji; MASSIVE - 51 języków krótkich
wypowiedzi asystenta; CHALIS - trudne przypadki, ale tylko 12/100 pokrycia;
Bhasha-Abhijnaanam - hinduskie języki natywne i romanizowane.

**Wspólny problem metryk.** GlotLID ma na FLORES 94,2 (CommonLID harness), 93,3
(DIVERS-Bench) i 95,5 (harness Omneity) - ok. 2 pp różnicy tylko z powodu
protokołu. NLLB lid218e ma 98,5 micro-F1 w papierze NLLB i 80,3 macro-F1 w
CommonLID. To nie sprzeczności modeli, tylko inne metryki i normalizacja etykiet.

## 4. Co zmieniło się w 2024-2026

- **Konsolidacja etykiet.** GlotLID v3 usunął 179 etykiet, których nie dało się
  odróżnić na niezależnych benchmarkach (np. 27 odmian keczua scalono do
  `que_Latn`). OpenLID-v3 scalił dialekty arabskie i perskie, dodał `zxx_Zxxx`.
  Wniosek: mniej etykiet, ale uczciwszych, bije więcej etykiet.
- **Trening na krótkich fragmentach.** GlotLID v4 przycina linię do losowych 5-40
  znaków z p=0,15 i normalizuje ją z p=0,15. To najbardziej udokumentowany
  protokół poprawy krótkiego tekstu.
- **Klasa „to nie język".** `zxx`/`und` stała się standardem: GlotLID, OpenLID-v3,
  CLD3, Olaverse. Ale nikt nie opublikował kontrolowanej ablacji, ile ta klasa
  naprawdę daje - to wciąż hipoteza.
- **Szanse dla małych modeli.** CommonLingua (2,35 mln parametrów) i Olaverse
  (fastText 128-wymiarowy, 37 MB int8) pokazują, że w tej skali da się być
  konkurencyjnym. Ich liczby są nie recenzowane i nie zastępują pomiaru.

## 5. Gdzie jest Wind-Up

Nasz model ma 8,4 mln parametrów, 99,75% w tabeli embeddingów, i jest
trenowany na 100 językach. Na FLORES mamy 99,33% pełne / 93,30% ≤20 znaków;
na webie CommonLID 95,65% raw na 57 pokrytych etykietach (nie macro-F1 na 109 -
to różne statystyki). Jesteśmy w rodzinie CLD3/fastText/GlotLID, z mniejszą
tabelą niż GlotLID, ale z treningiem nastawionym na krótkie teksty.

Trzy rzeczy, których nam brakuje względem najlepszych:

1. **Zmierzonej ewaluacji webowej na wspólnych językach.** Bez niej nie wiemy,
   czy nasze 95,65% to „ta sama klasa", czy artefakt podzbioru.
2. **Skatygorowanej klasy szumu** (`zxx`/`und`) i trybu „traffic vs coverage" -
   Olaverse pokazuje na kartach modeli, że to ma sens, ale to nie recenzja.
3. **Rozstrzygania par mylonych** jako osobnego zadania (LIMIT) zamiast tylko
   marginesu top-2.

## 6. Co z tego wynika (w kolejności zysku do kosztu)

1. **Uruchomić CommonLID harness na naszych 100 kodach i raportować oba widoki**
   (raw accuracy na pokrytych + macro-F1 na wszystkich wspólnych). To 1-2 dni,
   zero treningu. Kryterium porażki: brak wspólnych języków lub różnica do
   GlotLID mniejsza niż szum protokołu.
2. **Krzywe reliability dla par bs/hr, ms/id, nb/nn i decyzja próg vs scalenie**
   (godziny, bez treningu). Jeśli margines nie separuje, próg nic nie da.
3. **Klasa `zxx` jako kontrolowany eksperyment treningowy** (1-2 treningi), z
   pomiarem FPR na śmieciach, recall per język i `und` rate. Kryterium porażki:
   spadek recall o >1 pp bez wzrostu precyzji.
4. **Osobny mały klasyfikator-konflikt dla par mylonych** (LIMIT-style), dopiero
   po 1-2. Nie wymaga retreningu głównego modelu.
5. **Augmentacja losowymi fragmentami** - patrz dokument 02.

## 7. Sprzeczności i pułapki liczbowe

- **fastText na FLORES:** 85,6 F1 (DIVERS-Bench), 80,3 macro-F1 (CommonLID),
  0,375 macro-F1 (harness Omneity). Trzy protokoły, trzy liczby.
- **NLLB lid218e:** 98,5 micro-F1 w papierze vs 80,3 macro-F1 w CommonLID.
- **GlotLID:** 94,2 / 93,3 / 95,5 zależnie od harnessu.
- **Rozmiar GlotLID v4:** 783 MB vs 747 „MB" w naszych notatkach - to MiB vs MB.
- **Liczby języków w DIVERS-Bench** w tabelach to pokrycie zbioru ewaluacyjnego,
  nie liczba języków modelu (np. LangDetect 24 vs oficjalne 55).
- **CommonLID 60,4 vs nasze 95,65%** - różne statystyki i zakres etykiet;
  porównywalny jest tylko wspólny podzbiór języków.

Zasada na przyszłość: przy każdej liczbie LID podawaj zbiór, metrykę, zakres
etykiet i wersję modelu. Bez tego „model X ma 95%" nic nie znaczy.

## 8. Źródła (sprawdzone)

1. Kargaran i in. *GlotLID: Language Identification for Low-Resource Languages.* EMNLP Findings 2023. https://aclanthology.org/2023.findings-emnlp.410
2. cisnlp. *GlotLID v4 README.* 2026. https://github.com/cisnlp/GlotLID
3. Fedorova i in. *OpenLID-v3.* VarDial 2026. https://arxiv.org/abs/2602.13139
4. Burchell i in. *An Open Dataset and Model for Language Identification.* ACL 2023. https://aclanthology.org/2023.acl-short.75
5. Ortiz Suarez i in. *CommonLID.* ACL 2026. https://arxiv.org/abs/2601.18026
6. Ojo, Kamel, Adelani. *DIVERS-Bench.* arXiv 2509.17768. https://arxiv.org/abs/2509.17768
7. van der Goot. *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891
8. *SLIDE: Multi-label Scandinavian Language Identification.* arXiv 2502.06692. https://arxiv.org/abs/2502.06692
9. Google. *CLD3.* https://github.com/google/cld3
10. Pemistahl. *Lingua.* https://docs.rs/lingua/latest
11. PleIAs. *CommonLingua.* 2026. https://huggingface.co/PleIAs/CommonLingua
12. Olaverse. *lid-lite-608.* 2026. https://huggingface.co/olaverse/lid-lite-608
13. Oepen i in. *HPLT 3.0.* LREC 2026. https://arxiv.org/abs/2511.01066
14. Agarwal, Alam, Anastasopoulos. *LIMIT.* EMNLP 2023. https://aclanthology.org/2023.emnlp-main.895
15. Dent i in. *How Should We Model the Probability of a Language?* VarDial 2026. https://aclanthology.org/2026.vardial-1.18
16. Costa-jussà i in. *No Language Left Behind.* https://pmc.ncbi.nlm.nih.gov/articles/PMC11208141
17. Goyal i in. *The FLORES-101 Evaluation Benchmark.* TACL 2022. https://arxiv.org/abs/2106.03193
