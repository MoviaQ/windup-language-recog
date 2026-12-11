# W4-2: Hierarchiczne rozstrzyganie mylonych par w LID

Data: 2026-12-10. Zakres: LIMIT, AfroScope, hierarchiczny softmax i hierarchiczna klasyfikacja, grupowanie po macierzy pomyłek, dwustopniowe LID i kalibracja per para. Kontekst projektu: model v23, 100 języków, 131 072 kubełków × 64D, ReLU 128, 8,3 MB int8.

## 1. Wnioski

1. **Hierarchiczny softmax GlotLID v4 small to nie hierarchiczna klasyfikacja językowa.** fastText buduje drzewo Huffmana po etykietach według częstości i przewiduje iloczyn binarnych decyzji sigmoid na ścieżce (`O(h log k)` zamiast `O(hk)`) [fastText docs]. GlotLID v4 small ma dim 16 i ten loss, 131 MB, jest ok. 4× szybszy (ok. 43 tys. vs 10 tys. linii/s według repo; 46 458 vs 12 012 na x86 według fastText-turbo) i mniej dokładny „mostly between closely related languages” [GlotLID repo]. Drzewo nie koduje żadnej grupy językowej - to artefakt częstości etykiet. To odpowiedź na pytanie „czy to to samo co LIMIT”: nie.

2. **LIMIT: dokładny protokół.** Root to franc, najlepszy macro F1 (0,18 na 355+ językach; pozostałe: CLD3 0,11, langid.py 0,09, fastText 0,10, HeLI-OTS 0,13) [Agarwal 2023]. Na próbce treningu MCS-350 liczą macierz pomyłek i hit ratio dla par; klastry z konfuzją > 0,7 dają 9 jednostek po 2-3 języki. Podjednostka to fastText dim 100, lr 0,5, negative sampling, do 1000 zdań na język w treningu i 100 zdań na język w teście. Średni F1 języków z tych jednostek rośnie 0,29 → 0,68 (redukcja błędu 55%), a na FLORES-200 0,77 → 0,86 (40%) na 11 z 21 języków.

3. **LIMIT bije pojedynczy duży model, ale nie zawsze model grupowy.** fastText wytrenowany na wszystkich 350+ językach (`multi`) dostaje 0,56 na MCS-350 i 0,70 na FLORES; hierarchia „najpierw grupa” 0,47 i 0,73; LIMIT 0,68 i 0,86 [Agarwal 2023, Table 7]. Podpis tabeli mówi, że grupa przegrywa z `multi` na obu zbiorach, ale na FLORES tabela daje grupie 0,73 > 0,70. To rozjazd tabeli z tekstem, nie mój pomiar.

4. **AfroScope: drugi etap z własnym embeddingiem.** AfroScope-Data ma 640 języków i 5 952 575 zdań treningu [Kwon 2026]. Grupy konfuzji: języki z F1 < 90 na wszystkich zbiorach ewaluacyjnych, dla każdego top-3 mylone etykiety - 13 grup i 30 języków. `AfroScope-Mirror` to Mirror-BERT (kontrastywny, bez nadzoru) na embeddingach Serengeti_AF: 1 epoka, batch 200, lr 2e-5, max 50 tokenów, InfoNCE τ = 0,04, agregacja CLS, span mask 5. Routing wchodzi tylko, gdy predykcja bazowa jest w grupie i pewność < τ (0,75/0,85/0,95). Zysk: +1,57 macro F1 na tych 30 językach; w tabeli przykładowej średnio +0,19/+0,33/+0,54 przy τ 0,75/0,85/0,95. Na zewnętrznych zbiorach Serengeti_AF+Mirror: +2,40 FLORES+, +3,28 UDHR, +2,47 MAFAND, ale CommonLID 96,51 → 95,47 i MCS-350 74,56 → 74,57 w renderowanej tabeli, gdy tekst twierdzi, że poprawa jest na wszystkich siedmiu zbiorach.

5. **Hierarchia nie zawsze pomaga, gdy model bazowy jest mocny.** W WMT 2026 CreoleMT: płaski TF-IDF + LinearSVC ma 87,04 macro F1; najlepsza hierarchia (data-driven combined, soft routing) 87,54 (+0,50); hierarchia ekspercka z twardym routingiem 81,43 (−5,61); GlotLID 59,30 na tym samym zadaniu [Ayasi 2026]. Miękki routing bije twardy. Cztery pary to 52% błędów, jedenaście par ponad 75%.

6. **Klasyczne hierarchie LID są stare, ale działały inaczej niż LIMIT.** System NRC w DSL dzielił zadanie na grupę i język w grupie; w grupie A (bs/hr/sr) trenował one-vs-all SVM i kalibrował wyniki mieszaniną Gaussa [Goutte 2014]. Hasimu i Silamu (2018) zbudowali czterostopniową hierarchię (skrypt → grupa → podobna grupa → język) na 97 językach i raportują macro F1 0,9799 - bez płaskiego baseline'u w abstrakcie, więc to nie dowód zysku. Bekker i in. (2016) klastrowali wiersze i kolumny macierzy pomyłek i zmieniali funkcję kosztu treningu (LID mowy). Nowością LIMIT nie jest hierarchia, tylko to, że definiuje ją z pomyłek konkretnego modelu.

7. **Kalibracja per para to najtańsza dźwignia.** McLaren i in. (2017) na LRE09 (mowa) kalibrowali osobno podzbiór spokrewnionych języków: Cmin spadł 4,36 → 3,31, a EER 4,45 → 3,33 (25,2% redukcji relatywnej). Skalibrowany UniLID (progi marginesu per język) podniósł held-out macro F1 z 0,916 do 0,949, a dla języków z < 500 próbek z 0,596 do 0,781 [Meister 2026]. Dla tekstowego LID nie znalazłem kontrolowanego badania kalibracji per para - to luka.

8. **BCMS: grupa łatwa, podział trudny.** FastSpell: `hbs` 0,983, a pojedyncze bs/hr/sr 0,37-0,54 [Bañón 2024, wg W3-5]. Nasz v23: bs 71,3%, hr 73,0% raw; pokrycie akceptacji 2,6%/5,6%; grupowo 63,86% raw → 96,28% [model card]. HPLT 3.0 (audyt ręczny): błąd LID bośniackiego 66-75%, segmentowo 16% jako bośniacki i 58% jako serbski, przy błędzie chorwackiego 6-12% i serbskiego 0-6% [Oepen 2026, wg W3-1]. DSL 2014: najlepszy system 93,6% na grupie BCMS na gazetach, a najlepszy człowiek 25% na 12 zdaniach [Zampieri 2014, wg W3-5]. Wniosek: strict bs/hr jest osiągalny przy długim, czystym, redakcyjnym tekście i praktycznie nie na krótkich zgłoszeniach.

9. **Czy to działa, gdy model główny jest mały?** Tak, ale właśnie dlatego LIMIT wygląda tak dobrze: root franc to model trigramowy z F1 0,18, więc jest dużo do odzyskania. Przy mocnych bazach zyski kurczą się do +0,5 do +1,6 macro F1 na podzbiorze konfuzyjnym (AfroScope, CreoleMT). Nasz model jest mocny na FLORES (99,33% pełne, 93,30% ≤ 20 znaków), więc realny zysk jest przy parami mylonych i krótkim tekście, nie w globalnej metryce.

10. **Najpierw dane, potem model.** LIMIT potrzebował ok. 1000 zdań na język; AfroScope zbudował 640-językowy zbiór przed Mirror; HPLT pokazuje, że etykiety webowe bośniackiego są w większości złe; nasze pokrycie bs/hr to 2,6%/5,6%, bo model jest niepewny. Bez czystego, dokumentowego, wieloźródłowego zbioru dla pary klasyfikator parowy nauczy się źródła i szumu etykiet.

## 2. Szczegóły metod

### 2.1 LIMIT

LIMIT (Agarwal, Alam, Anastasopoulos, EMNLP 2023) zaczyna od wyboru roota o szerokim pokryciu i najlepszym macro F1 na MCS-350 - wygrywa franc (0,18); pozostałe: CLD3 (0,11), langid.py (0,09), fastText (0,10), HeLI-OTS (0,13). To ważne: root pokrywa tylko ok. 30% języków (105/356), a mimo to jest najlepszy.

Potem liczą macierz pomyłek roota na próbce treningu MCS-350. Dla każdego języka testowego dzielą liczbę predykcji przez liczbę przykładów, dostając hit ratio pary, np. (gudżarati, kutchi) = udział zdań kutchi rozpoznanych jako gudżarati. Dziewięć klastrów z ratio > 0,7 to m.in. gudżarati/kutchi/bhilori, amharski/tigrinya/silt'e, mandaryński/kantoński, konkani/telugu.

Dla każdego klastra trenują „lean fastText”: dim embeddingu 100, lr 0,5, loss negative sampling, do 1000 zdań na język. Test to 100 losowych zdań z opowieści na język. W głównym tekście nie ma dokładnego wzoru łączenia priora roota z posterioru jednostki; opis mówi tylko, że jednostka dostaje predykcję roota jako prior i zwraca posterior.

Wynik 55% redukcji błędu liczę z 0,29 i 0,68: 1 − (1−0,68)/(1−0,29) = 0,55. To średnia po językach z 9 jednostek (Table 7), nie po wszystkich 355+ językach - abstrakt tego nie precyzuje, co jest realnym ryzykiem nadinterpretacji. Publikacja nie pokazuje też per-językowej regresji poza klastrami. Routing ogranicza zasięg zmian, ale gdy root pomyli język spoza klastra z językiem klastra, jednostka może zmienić predykcję na trzecią etykietę.

### 2.2 AfroScope

AfroScope (Kwon, Elmadany, Abdul-Mageed, 2026) to najpierw dane: 640 języków afrykańskich, 8 rodzin, 7 skryptów, 8 domen; trening 5,95 mln zdań, dev 463 875, test 232 563. Bazowe modele (Serengeti, AfroLID, Cheetah) są dotrenowywane na tych danych; modele AfroScope prowadzą na 5 z 7 benchmarków zewnętrznych, a warianty +Mirror poprawiają większość wyników, ale nie wszystkie.

Grupy konfuzji budują z F1 < 90 na wszystkich zbiorach ewaluacyjnych i top-3 pomyłek: 13 grup, 30 języków. Mirror to lekki model kontrastywny Mirror-BERT na embeddingach najlepszego modelu (Serengeti_AF), trenowany 1 epokę. Routing jest warunkowy: (a) predykcja w grupie, (b) pewność < τ. Mirror nie jest więc odpalany dla każdego wejścia.

Zysk +1,57 macro F1 jest liczony na 30 językach konfuzyjnych, nie na całym teście; zewnętrzne benchmarki w Table 2 mają szersze pokrycie. Na zewnętrznych benchmarkach zyski są nierówne: duże na UDHR i MAFAND, małe lub ujemne na CommonLID i MCS-350. Autorzy sami piszą, że niektóre języki tracą (niq −0,10, kbp −0,14), bo routing dodaje złożoności, gdy base już jest dobry.

### 2.3 Hierarchiczny softmax a hierarchiczna klasyfikacja

To dwa różne pojęcia o tej samej nazwie:

- **Hierarchiczny softmax (fastText, GlotLID v4 small)** to faktoryzacja warstwy wyjściowej. Drzewo jest Huffmana, zbudowane z częstości etykiet; liście to etykiety, węzły wewnętrzne to klasyfikatory binarne. Prawdopodobieństwo etykiety to iloczyn sigmoid na ścieżce. Zysk: szybkość treningu i inferencji. Nie ma tu pojęcia „najpierw język, potem wariant” ani wiedzy lingwistycznej.
- **Hierarchiczna klasyfikacja LID** to podział przestrzeni etykiet: grupa → język → wariant. Może być ekspercka (rodzina, skrypt) albo data-driven (z macierzy pomyłek). Zysk: dokładność lub pokrycie, kosztem złożoności.

GlotLID v4 i v4 small różnią się jednocześnie wymiarem (96 vs 16) i lossem (softmax vs HS), więc różnicy między nimi nie da się przypisać samemu HS. To nie jest eksperyment izolujący.

### 2.4 Grupowanie po macierzy pomyłek

Cztery warianty, które znalazłem:

- LIMIT: próg hit ratio > 0,7, klastry 2-3 etykiet, bez minimalnego supportu w publikacji.
- PALI (Ahmadi, Agarwal, Anastasopoulos, VarDial 2023): ten sam schemat dla pism perso-arabskich; root fastText, trzy klastry (kurdyjski południowy/centralny/północny + gorani; perski/gilaki/mazanderani/azerski/paszto; urdu/kaszmirski/pendżabski/sindhi/saraiki), ekspert fastText na klaster; istotność Z-testem na poziomie 99% dla wszystkich poziomów szumu. Uwaga: to ta sama grupa autorów co LIMIT, więc nie jest niezależna replikacja.
- AfroScope: F1 < 90 i top-3 pomyłek, 13 grup.
- Bekker i in. (2016): współklastrowanie wierszy i kolumn macierzy pomyłek oraz zmodyfikowany koszt, który karze mylenie wewnątrz klastra bardziej niż między klastrami; CreoleMT (2026) robi aglomeracyjne klastrowanie na połączonej odległości konfuzji i reprezentacji.

Wspólny problem: klaster zależy od danych i progu. Bez minimalnego supportu para może trafić do klastra z szumu, a po zmianie korpusu klaster się rozpada. W naszym przypadku bs/hr ma tysiące przykładów, ale nb/nn tylko przez `nn.csv`, a dialekty arabskie nie mają osobnych etykiet.

### 2.5 Kalibracja per język i per para

McLaren i in. (2017) pokazują, że kalibracja dla podzbioru spokrewnionych języków bije globalną: EER 3,33% vs 4,45%, Cmin 3,31 vs 4,36 na LRE09. UniLID kalibruje próg marginesu per język i zyskuje najwięcej na językach z małą liczbą danych. Nasza polityka akceptacji v23 to globalny cutoff pewności plus per-length margin floor top-2; per-language cutoffy istnieją w kodzie, ale nie zostały wybrane. Dla pary bs/hr naturalnym rozszerzeniem jest akceptacja na poziomie grupy: przyjąć, gdy prawdopodobieństwo `hbs` jest wysokie, a podział wewnątrz grupy zostawić jako niepewny.

## 3. Projekt wariantów dla nas

Założenia: główna sieć zamrożona. φ to średni embedding 64D przed ReLU; hidden to 128D po ReLU. Ewaluacja na istniejących narzędziach: `tools/evaluate_flores.py`, `tools/report_group_metric.py`, `tools/fit_acceptance.py`, `tools/evaluate_acceptance.py`, `tools/subset_macro_f1.py`, `tools/compare_predictions.py`.

**Krok 0 (godziny, bez nowego modelu): kalibracja per para + akceptacja grupowa.** Dopasować osobny cutoff/margin dla bs/hr na held-out z `fit_acceptance.py` i zmierzyć pokrycie przy stałej precyzji grupowej. Kryterium porażki: brak wzrostu pokrycia `hbs` przy tej samej precyzji grupowej.

| | A. Binarny klasyfikator na φ | B. Group softmax nad hbs | C. Hierarchia grupa → wariant |
|---|---|---|---|
| Co trenować | Regresja logistyczna L2 (64→2) na zamrożonym φ; druga ręka z logitami base jako cechą | Nowa 3-4-klasowa głowa (bs/hr/sr_Latn/sr_Cyrl) na φ; brama grupowa z p(bs)+p(hr)+p(sr) base | Router (grupa + margines < τ) i ekspert MLP na [φ, hidden, logity grupy] → etykieta grupy albo „zostaw” |
| Dane | Zbalansowane bs/hr z wielu źródeł: Wikipedia bs/hr, ParlaSent/SETimes, bsWaC/hrWaC; cap 30% na źródło; dedup wobec devtest; podział po dokumentach | Jak A, plus sr (cyrylica i łacina), zbalansowane | Jak A/B; dla nb/nn ekspert tylko raportowy (`nn` nie jest etykietą); dla `ar` tylko raportowy |
| Walidacja | Leave-one-source-out, po dokumentach; slice ≤20/21-50/50+; druga domena (tickety) | To samo; grouped vs strict | To samo + udział routowanych i ich trafność; AURC routera |
| Metryki | Pair macro F1, worst-language F1, balanced acc; global 100-class macro F1; coverage/precision | Strict F1 per język, grouped F1, group precision/recall, coverage przy stałej precision | Per-pair F1, macro F1, worst-language, pokrycie/precyzja, routed share, delta per język |
| Oczekiwany efekt (ekstrapolacja) | +5-15 pp na parze dla długiego czystego tekstu, ~0 na ≤20; globalnie +0,0-0,2 pp | Strict +2-5 pp; główny zysk to pokrycie hbs przy precyzji grupowej (dziś 2,6%/5,6%) | +2-5 pp na parze, globalnie +0,1-0,3 pp; najlepszy upper bound z trzech |
| Koszt | 2-3 dni (80% danych) | 3-4 dni | 4-6 dni |
| Kryterium porażki | < 3 pp nad zamrożonym modelem na held-out dokumentach, zysk tylko w źródle treningowym, lub spadek > 0,2 pp na języku spoza pary | Grouped accuracy < 96,28% lub strict +<2 pp lub wzrost pokrycia < 5 pp | Routed share < 10% przy sensownej precyzji, ekspert ≤ 50% na „both valid”, lub globalny macro F1 nie rośnie |

**Kolejność.** Najpierw krok 0, potem A wyłącznie na bs/hr z leave-one-source-out. Jeśli A da ≥ 3 pp, rozszerzyć na ms/id i zrobić C (z B jako bramą grupową). Jeśli A da < 3 pp, nie trenować B/C - to znaczy, że φ nie niesie sygnału dla pary i trzeba najpierw poprawić dane albo cechy (np. 128D hidden). nb/nn zostaje przy abstencji, bo `nn` nie jest etykietą; dialekty arabskie są tylko raportowaniem.

**Dlaczego nie B od razu.** Samo renormalizowanie istniejącego softmaxu po grupie nie zmienia argmax wewnątrz grupy - to tylko przekształcenie prawdopodobieństw. Żeby B cokolwiek dało, trzeba wytrenować nową głowę wewnątrzgrupową. To jest cała różnica między „group softmax jako kosmetyka” a „group softmax jako drugi klasyfikator”.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ (LIMIT, tekst vs tabela).** Podpis Table 7 mówi, że hierarchia grupowa przegrywa z modelem `multi` na obu zbiorach; liczby w tabeli dają grupie 0,47 vs 0,56 na MCS-350, ale 0,73 vs 0,70 na FLORES. Możliwe, że kolumny są w innym porządku, niż zakładam; nie rozstrzygnąłem tego bez PDF-a.
- **SPRZECZNOŚĆ (AfroScope, tekst vs tabela).** Tekst: „+Mirror improves over its base model on all seven evaluation sets”. Renderowana Table 2: CommonLID 96,51 → 95,47 (−1,04), MCS-350 74,56 → 74,57 (+0,01), SmolSent 85,06 → 85,07. Albo to błąd ekstrakcji HTML, albo błąd w tekście.
- **NIEJASNOŚĆ (LIMIT, zakres 55%).** Abstrakt podaje 0,71 → 0,32 bez informacji, że to podzbiór języków z jednostek; Table 7 liczy średnią tylko po nich. Test 100 zdań na język daje szerokie przedziały ufności - dla accuracy 0,68 i n=100 to ok. ±9 pp. Nie traktować 55% jako globalnej poprawy na MCS-350.
- **SPRZECZNOŚĆ pozorna (BCMS).** 93,6% (DSL 2014, długie gazety), 25% (człowiek, 12 zdań), 0,983 `hbs` (FastSpell), 0,37-0,54 pojedynczo, 66-75% błędu bośniackiego (HPLT 3.0), nasze 96,28% grouped vs 63,86% raw. To nie sprzeczność, tylko różne zadania: grupa vs strict, długi vs krótki tekst, czysta redakcja vs web. Uczciwie raportować oba poziomy.
- **LUKA (silny root, krótki tekst).** Nie znalazłem kontrolowanego eksperymentu „hierarchia vs płaski model” przy mocnym rootcie i na tekście < 20 znaków. Najbliżej jest CreoleMT (+0,50 macro F1), ale to inne Creole i inne dane.
- **LUKA („group softmax” jako termin).** Nie znalazłem pracy LID używającej dokładnie tego terminu; najbliższe są klasyfikatory hierarchiczne i zmodyfikowany koszt klastrowy (Bekker 2016). Nie udawać, że to ustalona metoda w LID.
- **LUKA (kalibracja per para dla tekstu).** McLaren jest z mowy, UniLID kalibruje per język, nie per para. Nie ma kontrolowanego badania „kalibracja per para vs globalna” dla tekstowego LID.
- **LUKA (AfroScope).** Mirror jest kontrastywny i bez nadzoru - nie gwarantuje rozdzielenia konkretnej pary; publikacja nie podaje liczby zdań per język użytych do treningu Mirror. Zyski są średnią po 30 językach, z jawnymi spadkami pojedynczych etykiet.
- **UWAGA (PALI).** To replika tego samego pomysłu przez tę samą grupę autorów co LIMIT; potwierdza wykonalność, nie niezależność metody.

## 5. Źródła

1. Agarwal, M., Alam, M. M. I., Anastasopoulos, A. (2023). *LIMIT: Language Identification, Misidentification, and Translation using Hierarchical Models in 350+ Languages*. EMNLP. https://aclanthology.org/2023.emnlp-main.895/
2. Kwon, S. Y., Elmadany, A., Abdul-Mageed, M. (2026). *AfroScope: A Framework for Studying the Linguistic Landscape of Africa*. arXiv 2601.13346. https://arxiv.org/abs/2601.13346
3. Ahmadi, S., Agarwal, M., Anastasopoulos, A. (2023). *PALI: A Language Identification Benchmark for Perso-Arabic Scripts*. VarDial. https://aclanthology.org/2023.vardial-1.8/
4. Ayasi, A. (2026). *HT WMT 2026 CreoleMT System Description: Learning Hierarchies for Low-Resource Creole Language Identification*. WMT. https://aclanthology.org/2026.wmt-main.185/
5. Goutte, C., Léger, S., Carpuat, M. (2014). *The NRC System for Discriminating Similar Languages*. VarDial. https://doi.org/10.3115/v1/w14-5316
6. Hasimu, M., Silamu, W. (2018). *On Hierarchical Text Language-Identification Algorithms*. Algorithms 11(4):39. https://www.mdpi.com/1999-4893/11/4/39
7. Bekker, A. J., Opher, I., Lapidot, I., Goldberger, J. (2016). *Intra-cluster training strategy for deep learning with applications to language identification*. IEEE MLSP. https://doi.org/10.1109/MLSP.2016.7738896
8. McLaren, M., Ferrer, L., Castan, D., Lawson, A. (2017). *Calibration Approaches for Language Detection*. Interspeech. https://www.isca-archive.org/interspeech_2017/mclaren17_interspeech.pdf
9. Meister, C., Yavuz, S., Lesci, A. G., Pimentel, T. (2026). *What Language is This? Ask Your Tokenizer*. arXiv 2602.17655. https://arxiv.org/abs/2602.17655
10. Kargaran, A. H., Imani, A., Yvon, F., Schütze, H. (2023). *GlotLID: Language Identification for Low-Resource Languages*. Findings of EMNLP. https://aclanthology.org/2023.findings-emnlp.410/ ; repo: https://github.com/cisnlp/GlotLID
11. Joulin, A., Grave, E., Bojanowski, P., Mikolov, T. (2016). *Bag of Tricks for Efficient Text Classification*. EACL 2017. https://aclanthology.org/E17-2068.pdf ; dokumentacja fastText: https://fasttext.cc/docs/en/supervised-tutorial.html
12. Oepen, S., Burchell, L., Fedorova, M. i in. (2026). *HPLT 3.0: Very Large-Scale Multilingual Resources for LLMs and MT*. LREC. https://arxiv.org/abs/2511.01066
13. Zampieri, M. i in. (2014). *A Report on the DSL Shared Task 2014*. VarDial. https://aclanthology.org/W14-5307.pdf
14. Bañón, M. i in. (2024). *FastSpell: The LangId Magic Spell*. LREC-COLING. https://aclanthology.org/2024.lrec-main.626.pdf
15. Tiedemann, J., Ljubešić, N. (2012). *Efficient Discrimination Between Closely Related Languages*. COLING. https://aclanthology.org/C12-1160.pdf
16. Ljubešić, N., Klubička, F. (2014). *{bs,hr,sr}WaC - Web Corpora of Bosnian, Croatian and Serbian*. WaC-9. https://aclanthology.org/W14-0405.pdf
17. Fedorova, M. i in. (2026). *OpenLID-v3: Improving the Precision of Closely Related Language Identification - An Experience Report*. VarDial. https://arxiv.org/abs/2602.13139
18. Tichý, M., Libovický, J. (2026). *CHALIS: A Challenge Dataset for Language Identification in Difficult Scenarios*. WaC. https://aclanthology.org/2026.wac-1.1.pdf
