# W4-4: Reprezentacja wejścia — bajty vs znaki vs subwordy, rola skryptu

Data: 2026-12-10. Kontekst: Wind-Up Language Recognition, model v23 na 100 języków, 8,3 MB int8 numpy, hashowane n-gramy znakowe 1–5 + całe słowa, 131 072 kubełków × 64 wymiary, ReLU 128, 100 logitów. FLORES devtest: 99,33% pełne zdania / 93,30% ≤20 znaków. Model nie ma jawnej cechy skryptu; skrypt jest tylko pośrednio w n-gramach.

## 1. Wnioski

1. **Bajty nie są darmowe poza łaciną.** UTF-8 ma 1–4 bajty na znak, więc przy tym samym n liczba cech rośnie: w naszym pomiarze n-gramy bajtowe 1–5 to 1,18× cech znakowych dla polskiego, 1,84× dla rosyjskiego, 2,66× dla hindi, 2,64× dla koreańskiego i 3,19× dla chińskiego (nasze obliczenie). ByT5 płaci ok. 1,2× więcej operacji i osiąga ok. 0,75× przepustowości sekwencji względem mT5 (Xue i in., 2022).
2. **Główna zaleta bajtów u nas istnieje.** Hashowane n-gramy znakowe nie mają OOV, więc argument „bajty obsłużą każdy język" nie daje nic nowego; zostaje odporność na uszkodzone kodowanie.
3. **Historyczna ablacja LID dała bajtom przewagę nad codepointami, ale na korpusach głównie łacińskich.** Baldwin i Lui (2010): „bytes outperform codepoints"; na WIKIPEDIA COS1NN 0,671 vs 0,625 macro F, SKEW1NN 0,729 vs 0,320, NB 0,442 vs 0,360. To dowód dla reprezentacji bajtowej, nie dla wielojęzycznego kosztu.
4. **Małe modele LID 2026 nie są czysto bajtowe.** CommonLingua (2,35 mln parametrów) to bajty + hashowane trigramy bajtów do 4096 kubełków; trigramy dały +1,2 pkt macro F1 ponad wersję bez nich. MillID tiny v1.5 (2,9 mln parametrów) czyta bajty UTF-8 z n-gramami znakowymi i skryptem, 4096 kubełków, 1641 etykiet język-skrypt (karty modeli, 2026). Hasze n-gramów, nie same bajty, robią robotę.
5. **Skrypt jest już prawie w całości zakodowany w n-gramach znakowych.** Jawna cecha skryptu to niska wariancja tego, co model widzi; może pomóc tylko tam, gdzie n-gramów jest mało (krótki tekst) albo gdzie tekst jest mieszany.
6. **GlotScript-T zwraca rozkład 161 skryptów ISO 15924; GlotScript-R obejmuje 8035 języków, z czego 7503 ma główny skrypt** (README, Kargaran i in., 2024). W czyszczeniu korpusów zgodność skryptu z metadanymi to średnio 0,947 dla OSCAR (118 języków) i 0,917 dla mC4 (107 języków); dla pięciu najgorszych języków spada do 0,823 i 0,566.
7. **Filtr skryptu jest sprawdzony produkcyjnie, ale jako filtr danych, nie klasyfikator.** GlotCC oznacza dokument jako `script-inconsistent`, gdy ≥10% treści nie zgadza się ze skryptem etykiety, i odrzuca go; GlotLID v3 używa GlotScript-T/R do filtrowania treningu i ograniczania etykiet dopuszczalnych dla danego skryptu (Kargaran i in., 2024). MADLAD odrzucał pary zdań z <50% oczekiwanego skryptu (za raportem 04).
8. **Skrypt nie rozdziela naszych głównych par mylonych.** bs/hr/sr, ms/id i nb/nn są w łacinie. CHALIS pokazuje też, że po transliteracji cyrylica→łacina FastText, OpenLID i GlotLID mają F1 0,00 dla bg, mk, ru i sr (Tichý i Libovický, 2026); twardy filtr skryptu pogorszyłby właśnie te przypadki.
9. **Nasza normalizacja ma odwróconą kolejność i nie jest neutralna.** `NFC` przed `lower()`: `İ` daje `i` + U+0307 (NFC tego nie skleja, zmierzone), a `I` daje `i`, nie `ı`. Casefold byłby gorszy dla LID: `ß`→`ss`, `ς`→`σ` (zmierzone). Wersaliki greckie tracą akcenty (`ΑΘΗΝΑ`→`αθηνα`), a `lower()` zachowuje final sigma.
10. **Jeden hashowany token skryptu utonie w średniej.** Przy ok. 390 cechach na linię (w2-02) jeden wektor to 1/391 ≈ 0,26% średniej; bez powtórzenia albo osobnego wejścia po poolingu nie zadziała.

## 2. Szczegóły

### 2.1 Byte-level: kiedy wygrywa, kiedy przegrywa

**ByT5 (Xue i in., 2022).** To mT5 na bajtach UTF-8 z 256-tokenową tablicą; przy tej samej liczbie parametrów więcej idzie w głębokość enkodera. Autorzy podsumowują, że ByT5 wygrywa z mT5, gdy model ma <1 mld parametrów, zadanie jest generatywne, wielojęzyczne z etykietami w języku docelowym, wrażliwe na pisownię, albo wejście jest zaszumione. Różnice są jednak zadaniowe: na XNLI mT5 był konsekwentnie lepszy we wszystkich rozmiarach, a per-językowo przewagę dostawały języki o niskim współczynniku kompresji SentencePiece (indonezyjski, wietnamski), podczas gdy tajski i telugu szły w stronę mT5. „Bajty są lepsze" zależy więc od języka i zadania, nie od samej reprezentacji.

**CANINE (Clark i in., 2022).** To enkoder znakowy (codepointy) z downsamplingiem r = 4 i głębokim transformerem. Biją mBERT o 5,7 F1 na TyDi QA przy mniejszej liczbie parametrów, ale NER bez n-gramów znakowych jest dużo gorszy: CoNLL 74,0 vs 87,8, MasakhaNER 65,5 vs 72,4; z dodanymi bezwokabularzowymi n-gramami znakowymi CoNLL wraca do 86,7, a MasakhaNER rośnie do 76,8 (Clark i in., 2022). Czyli nawet dedykowany model znakowy potrzebuje n-gramów i downsampleingu.

**Charformer (Tay i in., 2021).** GBST uczy latentne subwordy z bajtów end-to-end. Wynik: jakość na poziomie modeli subwordowych, 28–100% szybciej niż waniliowy byte-level i subword, 2× mniej pamięci i 10–93% szybciej niż baseline w rodzaju ByT5. To pokazuje, że surowe bajty są zbyt długie, dopóki nie doda się modułu kompresji sekwencji. Nasz model ma tylko worek n-gramów, więc nie mamy czym „skomponować" dłuższego kontekstu: przy n = 5 bajtach w Devanagari (3 bajty na znak) okno obejmuje ok. 1,7 znaku. Aby mieć kontekst 5 znaków, trzeba by n ≈ 15, czyli ok. 3× więcej cech.

**Byte-level BPE (Wang i in., 2019).** BBPE jest 8× mniejszy od BPE przy porównywalnej jakości tłumaczenia, a w multilingual sharing wypada lepiej niż BPE; czyste bajty nie biją znaków. Bajty to więc tani słownik, na którym trzeba zbudować coś większego.

**Nierówność kosztu:** Petrov i in. (2023) mierzą „tokenization premium" względem angielskiego. Dla ByT5 (UTF-8 bytes) birmański płaci 3,51×, dzongkha 3,64×, szan 3,94×, a chiński 0,89–0,93×; dla CANINE (UTF-32 codepoints) szan 1,42×, a chiński 0,31–0,34×. Byte-level nie usuwa nierówności, tylko przenosi ją na liczbę bajtów.

**Dla naszego modelu 8 MB:** parametry się nie zmieniają (tablica 131k × 64 pozostaje), zmienia się koszt cech i zasięg kontekstu. Nasz pomiar daje dla chińskiego 3,00 bajta na znak, więc na 2000 znaków mamy ok. 6000 bajtów i ok. 30 tys. n-gramów bajtowych 1–5 zamiast ok. 10 tys. znakowych. 3× więcej lookupów i gatherów w numpy na linię. Przy B = 131 072 i ok. 5,82 mld wystąpień na epokę (w2-02) bajty zwiększyłyby N/B dla tekstów niełacińskich o 2–3×, czyli pogłębiły kolizje.

### 2.2 GlotScript: co daje i jak go używać

**Co to jest.** GlotScript-R to tabela języków ISO 639-3 i ich poświadczonych systemów pisma w kodach ISO 15924, z podziałem na główne i pomocnicze (8035 języków, 7503 z głównym skryptem w README). GlotScript-T dla tekstu zwraca skrypt dominujący, jego udział i rozkład wszystkich skryptów; obsługuje 161 skryptów Unicode 15.0 (Kargaran i in., 2024). Ma też warianty per segment i per słowo oraz `script_covers` dla złożonych systemów pisma (`Jpan`, `Kore`, `Hans`/`Hant`). Kody specjalne: `Zyyy`, `Zinh`, `Zzzz`.

**Cztery zastosowania:**
1. **Filtr danych treningowych:** odrzuć linię bez znaku w głównym skrypcie etykiety, a dokument flaguj przy ≥10% niezgodnego skryptu (próg GlotCC); używaj skryptów głównych i pomocniczych z GlotScript-R.
2. **Ograniczenie etykiet przy wnioskowaniu:** maskuj logity języków niedopuszczalnych dla wykrytego rozkładu. Działa tylko przy dobrym pokryciu mapy; przy romanizacji zamienia błędną etykietę na pustą odpowiedź, nie na poprawną.
3. **Cecha:** dominujący skrypt jako ISO 15924 lub wektor udziałów (np. top-3 + reszta).
4. **Diagnostyka i ewaluacja:** rozbij błędy na „skrypt etykiety obecny" vs „nieobecny", raportuj warianty skryptowe osobno.

**Znane pułapki:**
- **Wspólny skrypt wielu języków.** `Arab` obsługuje ar, fa, ur, ps, ku, ug, ms-Arab; `Deva` obsługuje hi, ne, mr; `Latn` dziesiątki języków. Skrypt prawie nigdy nie identyfikuje języka sam.
- **Jawi/Pegon jako arabski.** NusaAksara (Adilazuarda i in., 2025) pokazuje, że modele LID klasyfikują tekst w piśmie Jawi (malajski) i Pegon (jawajski) jako arabski, bo to zmodyfikowany alfabet arabski. Filtr „etykieta musi mieć skrypt obecny" może wtedy odrzucić poprawny malajski/jawajski, jeśli ich głównym skryptem w GlotScript-R jest łacina.
- **Han unification.** zh, ja, yue dzielą `Hani`; Hiragana/Katakana pomagają japońskiemu, ale nie rozdzielą zh i ja w tekstach han.
- **Złożone systemy pisma.** Etykiety typu `jpn_Jpan`, `kor_Kore`, `zh_Hans/Hant` wymagają `script_covers`, a nie równości kodu.
- **`Zyyy` i krótkie teksty.** Domyślnie `sp` usuwa spacje, cyfry ASCII i interpunkcję; tekst złożony z URL-i, liczb i emoji może być w większości `Zyyy`.
- **Mieszany tekst i remisy.** Zwracany jest rozkład i flaga `tie`; sama etykieta dominująca gubi drugi język.
- **To nie jest LID.** Skrypt jest znacznie łatwiejszy niż język: na 261 korpusach 23 grup skryptowych mikro F wyniosło 0,9929 (autorzy niezweryfikowani, 2024, MDPI Data). Wysoka dokładność skryptu nie mówi nic o bs vs hr.

### 2.3 Ablacje: znaki vs bajty vs subwordy

**Bajty vs codepointy.** Jedyna znana mi kontrolowana ablacja dla LID to Baldwin i Lui (2010). Na trzech zbiorach (EUROGOV, TCL, WIKIPEDIA) bajty wygrywają ogólnie, najbardziej na TCL i WIKIPEDIA oraz dla modeli SKEW1NN i NB; autorzy konkludują, że jawna detekcja kodowania nie jest potrzebna, a reprezentacja bajtowa jest prostsza i dokładniejsza. Na WIKIPEDIA: COS1NN bajty 0,671 vs codepointy 0,625 macro F; SKEW1NN 0,729 vs 0,320; NB 0,442 vs 0,360. Ale zbiory są głównie łacińskie, a klasyfikatory proste.

**Znaki.** Współczesne mocne LID to przeważnie n-gramy znakowe: fastText/GlotLID/OpenLID na 2–5, CLD3 na 1–3, Lingua na 1–5 (za raportem 03). langid.py używa bajtowych n-gramów 1–4 (Lui i Baldwin, 2012), a klasyczny TextCat bajtowych 1–5 z 400 najczęstszych na język (Cavnar i Trenkle, 1994, za van der Goot, 2025). Bajty i znaki współistnieją więc w LID od lat.

**Subwordy.** Nie znalazłem kontrolowanej ablacji „char n-gramy vs BPE" dla LID. Transformerowe LID używają subwordów, ale to wynika z pretrenowanych enkoderów, nie z dowodu przewagi dla samego LID. van der Goot (2025): najlepszy subwordowy GLOT500 ma 5,59% błędu na 2034 językach przy 1000 wypowiedziach po 100 znaków, ale n-gramy wypadają relatywnie lepiej poza domeną. Dla nas subwordy to dodatkowy tokenizer i tablica, a średnia po BPE gubi drobny sygnał ortograficzny.

**Hashowane bajty 1–5 vs znaki.** Nie ma opublikowanej ablacji. Mechanicznie: na ASCII są identyczne; poza ASCII bajty dają 2–3× więcej cech (nasz pomiar), a przy stałym B zwiększają obciążenie kubełków. Aby wyrównać kontekst, dla pism wielobajtowych trzeba by podnieść n, co znów mnoży cechy. Na naszym budżecie to wymiana, nie zysk.

**Normalizacja: co psuje NFC/lowercase.**
- Nasz kod robi `NFC` przed `lower()`. `İ` (U+0130) po `lower()` daje `i` + U+0307, a `NFC` tego nie składa z powrotem (U+0130 jest wykluczony z kompozycji; zmierzone w Pythonie: `NFC('i\u0307') == 'i\u0307'`). `I` daje `i`, nie tureckie `ı`. Wikimedia w praktyce lowercase'uje `I` inaczej na wiki tureckich (Wikimedia Foundation, 2018), bo inaczej psuje tureckie słowa.
- **Niemiecki `ß`:** `lower()` zachowuje `ß` (dobre dla LID, bo to bardzo dyskryminująca litera niemiecka), ale `casefold()` daje `ss` i traci sygnał. `ẞ`→`ß` działa, ale `SS` w wersalikach nie da się odróżnić od `ß`.
- **Grecki:** `lower()` zachowuje final sigma (`ΟΔΥΣΣΕΥΣ`→`οδυσσευς`), `casefold()` scala `ς`→`σ`. Akcenty (tonos) są obecne tylko wtedy, gdy były w wejściu: wersaliki greckie ich nie mają, więc `ΑΘΗΝΑ`→`αθηνα`, a `Αθήνα`→`αθήνα`.
- **NFKC vs NFC:** NFKC zwija formy kompatybilności (ﬁ→fi, pełna szerokość→ASCII, ①→1). MillID używa NFKC (karta modelu, 2026), my NFC. To tania zmiana tylko na wejściu, ale model trenował na NFC, więc może pogorszyć.
- **Usuwanie diakrytyków** (nie nasz potok) jest szkodliwe: CHALIS pokazuje, że większość systemów zostaje >0,80 dla czeskiego, słowackiego i wietnamskiego, ale OpenLID na homoglifach angielskich spada do 0,54, a transliteracja daje 0,00 (Tichý i Libovický, 2026).

### 2.4 Skrypt jako cecha: co wiadomo

Są dowody produkcyjne: Apple budował osobne sieci bi-LSTM dla każdego skryptu i raportował redukcję błędów 15–60% oraz rozmiaru modelu 40–80% względem wcześniejszych rozwiązań (Apple ML, 2019). FastSpell grupuje bs/hr/sr/me w `hbs`, bo w jednym skrypcie i słowniku trudno je rozdzielić; w raporcie w3-05 odczytano F1 0,983 dla grupy wobec 0,370–0,541 dla pojedynczych kodów.

Ale to są dowody na **grupowanie/filtrowanie**, nie na to, że jeden token skryptu w worku n-gramów doda punkty. Skrypt jest funkcją znaków, a nasze n-gramy to znaki: `Д` już mówi „cyrylica". Jawna cecha wnosi co najwyżej stabilizację przy bardzo krótkich wejściach i przy miksach. W naszych własnych wynikach skryptowe warianty FLORES zawodzą dokładnie tam, gdzie brakuje danych w tym skrypcie: `min_Arab` 0,00, `taq_Tfng` 0,00 → 100% po dodaniu danych, `knc_Arab` 54% (docs/experiments.md). Żadna cecha skryptu nie zastąpi brakujących wierszy.

## 3. Ranking zmian dla nas

**1. Audyt normalizacji (bez treningu).**
Literatura: CHALIS, casing turecki/grecki/niemiecki (Wikimedia 2018; Microsoft Learn).
Efekt (ekstrapolacja): 0–0,3 pp ogólnie; realny zysk to poprawność tureckiego i spójność trening/wnioskowanie. Koszt: 0,5–1 dnia, bez treningu.
Ryzyko: dobranie wariantu do testu; FLORES jako dev, zaszumione zbiory mierzyć osobno.
Kryterium porażki: żaden wycinek (tr, el, de, tekst wersalikowy) nie zmienia się o >0,2 pp.

**2. GlotScript jako filtr danych i narzędzie ewaluacji, nie cecha modelu.**
Literatura: GlotCC ≥10% i GlotLID v3 (Kargaran i in., 2024).
Efekt (ekstrapolacja): brak zmiany FLORES, mniej błędnie oznaczonych wierszy treningu, jasne przypisanie błędów `min_Arab`/`taq_Tfng`/`knc_Arab`. Koszt: 1–2 dni.
Ryzyko: odrzucenie poprawnych wierszy romanizowanych i pomocniczych skryptów; GlotScript-R ma podział główny/pomocniczy, więc filtr musi być jawny.
Kryterium porażki: >2% wierszy odrzuconych dla któregokolwiek języka albo spadek pokrycia wariantów skryptowych.

**3. Osobny embedding skryptu przed MLP (dominujący skrypt + udział, 8–16 wymiarów), a nie token w worku.**
Literatura: Apple (2019), GlotScript (2024); bezpośredniej ablacji dla LID brak.
Efekt (ekstrapolacja): +0,1–0,3 pp na ≤20 znaków, +0,5–1,5 pp na homoglifach i tekstach mieszanych, ~0 na pełnych zdaniach FLORES. Koszt: 2–3 dni + 2 treningi (godziny CPU).
Uzasadnienie: token w worku to 0,26% średniej; wektor po poolingu trafia do MLP bez rozcieńczenia, a to ~1–2 tys. parametrów (0,02% budżetu).
Ryzyko: model nauczy się skrótu „Cyrl→ru" i pogorszy uk/bg/mk; przy mieszanym tekście udział skryptu jest szumem.
Kryterium porażki: <0,2 pp na ≤20 przy 2 seedach albo spadek >0,3 pp na pełnym FLORES lub na tekście romanizowanym.

**4. Pomocnicza gałąź hashowanych bajtów (np. bajty 2–4 w osobnym zakresie kubełków) dla tekstów uszkodzonych/OCR, bez zastępowania znaków.**
Literatura: ByT5 (szum), BBPE (wspólne fragmenty między pismami), Baldwin i Lui (2010).
Efekt (ekstrapolacja): +0,3–1,0 pp na mojibake/OCR, ~0 na czystym FLORES. Koszt: 3–5 dni + trening; 2–3× więcej cech na tekstach niełacińskich (nasz pomiar).
Ryzyko: większa złożoność, wolniejsze wnioskowanie, przeuczenie na szumie; przy B = 131k większe obciążenie kubełków.
Kryterium porażki: <0,3 pp na zaszumionym zbiorze albo >10% wzrostu opóźnienia.

**5. Pełne zastąpienie znaków przez bajty (1–5) — teraz odrzucić.**
Literatura: ByT5 (0,75× przepustowości), Charformer (potrzebny downsample), CommonLingua (hybryda z trigramami), Petrov (3,5–3,9× premium dla części pism).
Efekt: brak dowodu zysku przy naszym budżecie; koszt 2–3× na niełacińskich i utrata zasięgu kontekstu przy n = 5.
Kryterium powrotu: gdy czysto bajtowy wariant z równym budżetem cech pobije znakowy na zaszumionym i wielojęzycznym zbiorze w 2 seedach.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (bajty vs znaki).** Baldwin i Lui (2010) mierzą przewagę bajtów nad codepointami, a współczesne SOTA LID to przeważnie n-gramy znakowe (GlotLID, OpenLID, fastText, CLD3, Lingua). Możliwe wyjaśnienia: inne epoki i korpusy (głównie łacina), problem detekcji kodowania w 2010, proste klasyfikatory, brak wielojęzycznych testów. Nie ma nowoczesnej kontrolowanej ablacji.
- **SPRZECZNOŚĆ (byte-level „dla każdego języka").** ByT5 reklamuje uniwersalność, ale Petrov i in. (2023) mierzą 3,5–3,9× większy koszt sekwencji dla birmańskiego, dzongkha i szan; CANINE ma 1,42× dla szan, choć chiński jest tańszy (0,31–0,34×). Reprezentacja bajtowa nie usuwa nierówności.
- **SPRZECZNOŚĆ (skrypt „wysoka dokładność").** GlotScript-T jest dokładny jako identyfikator skryptu, ale liczby 0,947/0,917 to zgodność z metadanymi korpusu, nie błąd narzędzia; dla dolnych języków spada do 0,823/0,566. Wysoka dokładność skryptu nie przenosi się na rozróżnianie języków w tym samym skrypcie.
- **SPRZECZNOŚĆ (Jawi/Pegon).** Skrypt arabski jest obecny, a etykieta malajska/jawajska może być poprawna; filtr „skrypt etykiety obecny" zawodzi w obie strony, jeśli mapa skryptów nie ma wersji pomocniczej. NusaAksara pokazuje, że modele LID mylą te teksty z arabskim.
- **SPRZECZNOŚĆ (normalizacja).** Rada „NFC + lowercase" nie jest neutralna: NFC→lower może zostawić zdekomponowane sekwencje (`İ`), a casefold niszczy `ß` i final sigma. Nie ma jednej poprawnej kolejności bez decyzji językowej.
- **LUKA.** Brak opublikowanej ablacji „cecha skryptu vs brak" dla LID, brak kontrolowanej ablacji subword vs char n-gramy dla LID, brak nowoczesnego porównania bajty vs znaki na 100+ językach, brak ablacji hashowanych bajtów 1–5. CommonLingua i MillID to karty modeli, nie recenzowane prace.
- **LUKA.** Nie wiem, jak GlotScript-R traktuje nasze 100 etykiet w wersjach z pismem pomocniczym (np. `sr` Cyrl+Latn, `hi` Deva+Latn); to trzeba sprawdzić przed filtrem.

## 5. Źródła

1. Xue, L. i in. (2022). *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models.* TACL 10. https://aclanthology.org/2022.tacl-1.17.pdf
2. Clark, J. H. i in. (2022). *CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation.* TACL 10. https://aclanthology.org/2022.tacl-1.5
3. Tay, Y. i in. (2021). *Charformer: Fast Character Transformers via Gradient-based Subword Tokenization.* https://arxiv.org/abs/2106.12672
4. Wang, C., Cho, K., Gu, J. (2019). *Neural Machine Translation with Byte-Level Subwords.* AAAI 2020. https://arxiv.org/abs/1909.03341
5. Petrov, A. i in. (2023). *Language Model Tokenizers Introduce Unfairness Between Languages.* NeurIPS 2023. https://papers.neurips.cc/paper_files/paper/2023/file/74bb24dca8334adce292883b4b651eda-Paper-Conference.pdf
6. Baldwin, T., Lui, M. (2010). *Language Identification: The Long and the Short of the Matter.* NAACL 2010. https://aclanthology.org/N10-1027.pdf
7. Lui, M., Baldwin, T. (2012). *langid.py: An Off-the-shelf Language Identification Tool.* ACL 2012. https://aclanthology.org/P12-3005/
8. Kargaran, A. H., Yvon, F., Schütze, H. (2024). *GlotScript: A Resource and Tool for Low Resource Writing System Identification.* LREC-COLING 2024. https://aclanthology.org/2024.lrec-main.687.pdf (repo: https://github.com/cisnlp/GlotScript)
9. Kargaran, A. H., i in. (2024). *GlotCC: An Open Broad-Coverage CommonCrawl Corpus and Pipeline for Minority Languages.* NeurIPS 2024 Datasets & Benchmarks. https://arxiv.org/html/2410.23825
10. Adilazuarda, M. F., Wijanarko, M. I., Susanto, L., Nur'aini, K., Wijaya, D., Aji, A. F. (2025). *NusaAksara: A Multimodal and Multilingual Benchmark for Preserving Indonesian Indigenous Scripts.* ACL 2025. https://aclanthology.org/2025.acl-long.1377.pdf
11. Tichý, M., Libovický, J. (2026). *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios.* WAC-13. https://arxiv.org/html/2606.06088
12. Bañón, M., Ramírez-Sánchez, G., Zaragoza-Bernabeu, J., Ortiz Rojas, S. (2024). *FastSpell: The LangId Magic Spell.* LREC-COLING 2024. https://aclanthology.org/2024.lrec-main.626
13. PleIAs (2026). *CommonLingua: Byte-level Language Identification for 334 Languages.* Model card. https://huggingface.co/PleIAs/CommonLingua
14. Baobab Tech (2026). *MillID tiny v1.5.* Model card. https://huggingface.co/baobabtech/millid-tiny-v1.5
15. Apple Machine Learning Research (2019). *Language Identification from Very Short Strings.* https://machinelearning.apple.com/research/language-identification-from-very-short-strings
16. Wikimedia Foundation (2018). *The anatomy of search: Variation under nature.* https://wikimediafoundation.org/news/2018/09/13/anatomy-search-variation-under-nature/
17. Microsoft Learn. *Case mapping.* https://learn.microsoft.com/en-us/globalization/text/case-mapping
18. Autorzy niezweryfikowani (2024). *The Design of a Script Identification Algorithm and Its Application in Constructing a Text Language Identification Dataset.* Data 9(11):134. https://www.mdpi.com/2306-5729/9/11/134
19. van der Goot (2025). *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891.pdf

Uwaga: pozycje 13, 14 i 18 to karty modeli lub praca sprawdzona tylko przez wyszukiwarkę; traktuję je jako hipotezy, nie dowody. Liczby z raportów wewnętrznych (w2-02, w3-05, docs/experiments.md) są oznaczone w tekście jako „za raportem".
