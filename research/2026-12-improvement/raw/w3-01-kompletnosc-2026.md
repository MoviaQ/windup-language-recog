# W3-1: Przegląd kompletności raportów fal 1-2

Data: 2026-12-09. Przeczytałem 01, 02, 03, 05, 06 i w2-01..w2-04; pozostałe raporty przeszedłem grepem pod kątem duplikatów. Szukałem w arXiv, ACL Anthology, HF, GitHub i blogach firmowych. Poniżej 17 pozycji, których w raportach nie ma (albo są tylko częściowo). Liczby podaję wyłącznie ze źródła; karty modeli są nie recenzowane.

## 1. Brakujące pozycje

**1. CommonLingua: Byte-level Language Identification for 334 Languages** - PleIAs (z GSMA), 2026. https://huggingface.co/PleIAs/CommonLingua
- Co wnosi: 2,35 mln parametrów, byte-level: 3 warstwy Conv1D (k=15) + attention z RoPE + SwiGLU, wymiar 256, do 512 bajtów wejścia. 334 języki, Apache-2.0, dane z Common Corpus. Trigramy bajtów przez rolling hash do 4096 kubełków; ablacja: +1,2 macro F1 względem wersji bez trigramów. Na CommonLID (własna normalizacja): macro F1 0,7879 vs GlotLID v3 0,6729, OpenLID v2 0,6390, fastText-218 0,6590. 44 teksty/s na CPU (1 wątek, fp32), 114 w bf16.
- Czego nie ma w raportach: żadnego modelu LID poniżej 3 mln parametrów porównanego na webie; 01 i w2-02 kończą na CLD3, GlotLID i fastText. Nie ma też ablacji „byte-level + hashowane trigramy” jako alternatywy dla char n-gramów 1-5.
- Czy zmienia wniosek: **tak (częściowo)**. Wzmacnia „pojemność nie jest wąskim gardłem” - nasz model ma 8,4M parametrów, 3,5× więcej. Podważa natomiast mocniejszą tezę, że obecna rodzina „bag n-gramów + MLP” jest wystarczająca: 2,35M model z konwolucją i attention raportuje +11,5 macro F1 nad 600M fastText. To jednak karta modelu, GlotLID v3 (nie v4), inna normalizacja etykiet i 376 tys. akapitów zamiast 109 odmian z papieru CommonLID - tych liczb nie wolno zestawiać wprost z 60,4. Karta wprost mówi, że modelu nie oceniano na bardzo krótkim tekście.
- Istotność: **wysoka**.

**2. lid-lite-608 i lid-neural-608** - Olaverse, 2026. https://huggingface.co/olaverse/lid-lite-608 , https://huggingface.co/olaverse/lid-neural-608
- Co wnosi: 608 języków (567 kodów ISO 639-3, 36 skryptów) plus jawna klasa szumu `zxx_Zxxx`. lid-lite to fastText dim=128, char n-gramy 1-5 + bigramy słów, skwantyzowany do 37 MB, ok. 6800 tekstów/s na jednym wątku CPU; lid-neural to dostrojony mmBERT-small, 140 mln parametrów. Dwa tryby: „coverage” (wszystkie języki równo) i „traffic” (kalibrowany do realnej częstości; deklarowane 0,954 web-weighted accuracy). Na wejściach 1-5 słów: 0,672 (lite) vs 0,486 (GlotLID) vs 0,218 (fastText); F1 klasy szumu 0,961; neural 0,867 acc / 0,862 macro-F1 vs GlotLID 0,783/0,795.
- Czego nie ma: raporty traktują `zxx` jako hipotezę (E4 w 01, E8 w 05 i w2-03) i proponują progi per język, ale nie mają ani jednego zmierzonego F1 dla klasy szumu ani rozróżnienia „coverage vs traffic”. Nie ma też modeli z 2026 r. o 600+ etykietach.
- Czy zmienia wniosek: **tak dla priorytetów, nie dla faktów**. Jeśli te liczby się potwierdzą, tryb „traffic” jest dokładnie tym, czego brakuje naszemu jednemu globalnemu progowi, a trenowana klasa szumu ma mierzalny sens. Wszystko pochodzi z kart modeli (test 240 tys. próbek, skład nieznany), więc to hipoteza do naszego E8, nie dowód.
- Istotność: **wysoka**.

**3. HPLT 3.0: Very Large-Scale Multilingual Resources for LLMs and MT** - Oepen, Burchell, Fedorova i in., LREC 2026 (arXiv 2511.01066, 2025-11-02). https://arxiv.org/abs/2511.01066
- Co wnosi: 30 bln tokenów, 198 kombinacji język-skrypt, LID przez OpenLID-v2 z lowercase i usuwaniem znaków niebędących słowami/cyframi. Ręczna inspekcja (autorzy: 24 języki; tabela: 23 wiersze): błąd LID bośniackiego 66-75% (95% CI), asturyjskiego 19-31%, chorwackiego 6-12%, serbskiego 0-6%. Segmentowo: bośniacki 16% jako bośniacki, 58% jako serbski; minangkabau 3% vs indonezyjski 59%; yue 2% vs chiński 76%.
- Czego nie ma: raporty 01, 04 i 07 cytują przez OpenLID-v3 tylko zdanie „połowa bośniackiego w HPLT 3.0 to serbski”. Nie ma samego raportu HPLT 3.0 z liczbami audytu (66-75%), tabelą segmentową i przepisem preprocessingu LID. 04 omawia HPLT 2.0/4.0 licencyjnie, nie 3.0.
- Czy zmienia wniosek: **tak**. To niezależny, zmierzony dowód, że bs/hr/sr to nie błąd naszego modelu, a właściwość danych webowych - i że „merged hbs” przy ewaluacji może być jedyną uczciwą opcją, dopóki nie mamy lepszego sygnału. Preprocessing HPLT (lowercase + usunięcie cyfr i interpunkcji) to gotowy wariant do testu C3 w w2-01.
- Istotność: **wysoka**.

**4. LIMIT: Language Identification, Misidentification, and Translation using Hierarchical Models in 350+ Languages** - Agarwal, Alam, Anastasopoulos, EMNLP 2023. https://aclanthology.org/2023.emnlp-main.895/
- Co wnosi: korpus MCS-350 (50 tys. równoległych opowieści dla dzieci, 350+ języków) i metoda: trenuj mały klasyfikator „confusion-resolution” dla par/klastrów języków, które główny model myli (np. gudżarati/kutchi, amharski/tigrinya, mandaryński/yue). Redukcja błędu 55% na MCS-350 (0,71→0,32) i 40% na FLORES-200 (0,23→0,14), przy ok. 1000 zdań na język. Wszystkie gotowe systemy (CLD3, langid.py, franc, fastText, HeLI-OTS) mają na MCS-350 macro F1 < 0,20.
- Czego nie ma: raporty omawiają hierarchical softmax tylko jako sztuczkę szybkości (GlotLID small) i analizują pary mylone przez progi/marginesy (E2 w 01), ale nie mają „specjalistycznej podjednostki dla pary” jako metody. Nie ma też MCS-350.
- Czy zmienia wniosek: **tak dla planu eksperymentów**. To tania alternatywa dla E2/E7: zamiast tylko progu per para, mały klasyfikator na `φ` dla bs/hr, ms/id, nb/nn. Nie wymaga retreningu głównego modelu.
- Istotność: **wysoka**.

**5. How Should We Model the Probability of a Language?** - Dent, Ortiz Suarez, Clérice, Sagot, VarDial 2026. https://aclanthology.org/2026.vardial-1.18/
- Co wnosi: position paper: LID jako „routing”, nie zdekontekstualizowana klasyfikacja. Globalny prior zastępuje lokalny `P_local(l)` z metadanych (pochodzenie dokumentu, język interfejsu, ciągłość dyskursu, podpowiedzi użytkownika), twardo lub miękko, bez retreningu; LinguaMeta jako źródło metadanych. Autorzy argumentują, że stały globalny prior w benchmarkach utrwala problem.
- Czego nie ma: raporty mają „context prior” jako eksperyment D w 02 (`log p(l|t) + w·log prior(l|context)`) i progi per język, ale nie mają tej ramy jako głównej osi, listy źródeł metadanych ani tezy, że benchmarki z globalnym priorem zaniżają małe języki.
- Czy zmienia wniosek: **tak (częściowo), co do API**. Nie zmienia liczb; podnosi rangę kontekstowego priora z „opcjonalny dodatek” do „główny mechanizm pokrycia ogona” i uzasadnia ograniczanie zbioru etykiet per sesja/klient.
- Istotność: **średnia**.

**6. AfroScope: A Framework for Studying the Linguistic Landscape of Africa** - Kwon, Elmadany, Abdul-Mageed, 2026. https://arxiv.org/abs/2601.13346
- Co wnosi: AfroScope-Data (640 języków afrykańskich) + modele LID; hierarchiczna klasyfikacja z osobnym embeddingiem „AfroScope-Mirror” do rozstrzygania par mylonych daje +1,57 macro F1 na podzbiorze konfuzyjnym względem najlepszego modelu bazowego; analiza transferu, zgodności skryptów i domen oraz „calibration-based routing”.
- Czego nie ma: raporty znają hierarchiczny softmax GlotLID-a, ale nie „hierarchię pod konkretne pary mylone z wyspecjalizowanym embeddingiem” ani zmierzonego +1,57. 640-językowy zbiór nie występuje.
- Czy zmienia wniosek: **tak jak LIMIT, ale słabiej** - potwierdza kierunek „osobne podjednostki dla par mylonych”. Dla naszych 100 kodów języki afrykańskie są mało istotne, więc przenosimy metodę, nie dane.
- Istotność: **średnia**.

**7. Polyglot Tagger: language-identification / multilabel-language-identification** - Polyglot Tagger (org. HF), 2026. https://huggingface.co/polyglot-tagger/language-identification
- Co wnosi: dostrojony xlm-roberta-base do tagowania tokenów w stylu BIO w 100 językach (token-level LID, wykrywanie code-switchingu) plus osobna wersja multi-label na poziomie zdania, trenowana na tych samych danych. Ograniczenia z karty: minimum 4 tokeny; tekst romanizowany może nie mieć reprezentacji.
- Czego nie ma: raporty mają MixLID (111 par, mmBERT-small) i ILP4LID, ale nie ten model; nie mają gotowego multi-label baseline'u dla eksperymentu E z 02.
- Czy zmienia wniosek: **nie** - kolejny baseline do porównania, nie nowy wynik.
- Istotność: **średnia**.

**8. Word-level Language Identification using Encoder-Only and Decoder-Only Models** - Iranzo-Sánchez, Bahar, Pérez-González-de-Martos, Di Gangi, ICNLSP 2025. https://aclanthology.org/2025.icnlsp-1.9/
- Co wnosi: word-level LID na MuST-C (en-es, en-de) i danych medialnych; małe modele encoder-only (RoBERTa) wypadają lepiej niż Llama 3 8B/70B w few-shot i są znacznie tańsze; autorzy podkreślają potrzebę dedykowanych danych do word-level LID.
- Czego nie ma: raporty porównują LLM-y na COMI-LINGUA (Hinglish) i pokazują, że bywają mocne, ale nie mają tego kontrprzykładu: na word-level LID mały encoder może wygrać z dużym decoderem.
- Czy zmienia wniosek: **nie** - wspiera „nie zakładaj, że LLM wygrywa” z 02, ale bez liczb, które przenoszą się na nasze dane.
- Istotność: **średnia**.

**9. Identifying Rare Languages in Common Crawl Data is a Needles-in-a-Haystack Problem** - Dent, Ortiz Suarez, Clérice, Sagot, Findings EMNLP 2025. https://aclanthology.org/2025.findings-emnlp.77/
- Co wnosi: LID jako zadanie *data mining*, nie klasyfikacji: dokumentowy filtr Bag-of-Types z progiem odrzuca 99%+ dokumentów w snapshocie 2,6 mld stron w kilka godzin na średnim klastrze (ok. 1258 stron/CPU/s), z zachowaniem wysokiego recall na korpusach referencyjnych (Wikipedia, języki kreolskie).
- Czego nie ma: raporty mówią o LID jako etapie kuratoringu, ale nie o taniej warstwie wstępnej przed właściwym LID ani o metryce „recall przy zadanym FPR” zamiast macro-F1.
- Czy zmienia wniosek: **nie dla modelu; tak dla pipeline'u** - jeśli kiedyś filtrujemy duże korpusy, prefilter BoT jest 50-100× szybszy niż pełne LID.
- Istotność: **średnia**.

**10. Building Data Infrastructure for Low-Resource Languages** - Luger, Mosquera-Gómez, Miłowski, Vaughan, Hincapie-Monsalve, Ortiz Suarez, Bollacker, LoResMT 2025. https://aclanthology.org/2025.loresmt-1.14/
- Co wnosi: współpraca MLCommons z Common Crawl: test LID dla 400+ języków zbudowany na Dynabench, publiczny benchmark do zgłaszania modeli LID, najlepsze zgłoszenia mają trafić do stacku Common Crawl; do lutego 2025 ponad 600 adnotacji. Dodatkowo People's Speech 821 tys. godzin w 89+ językach.
- Czego nie ma: raporty mają CommonLID, ale nie ten równoległy, produkcyjny tor „LID challenge → Common Crawl”.
- Czy zmienia wniosek: **nie** - nowy publiczny benchmark, na którym możemy się pokazać, ale bez wpływu na wnioski.
- Istotność: **średnia**.

**11. QINCo2: Vector Compression and Search with Improved Implicit Neural Codebooks** - Vallaeys, Muckley, Verbeek, Douze, ICLR 2025. https://arxiv.org/abs/2501.03078
- Co wnosi: neuronowa wersja residual quantization z codebookami zależnymi od rekonstrukcji; 34% niższy MSE przy 16-bajtowej kompresji na BigANN i +24% R@1 przy 8 bajtach na Deep1M względem SOTA; kodbook 256 (1 bajt na krok), pre-selekcja i beam search.
- Czego nie ma: w2-02 zna product quantization z fastText.zip (2016), DQRM i przegląd 2024, ale nie neuronowe PQ z 2025. Dla naszej tabeli 64D to naturalny krok drugi po zwykłym PQ - jeśli PQ okaże się niewystarczające.
- Czy zmienia wniosek: **nie** - PQ pozostaje pierwszym eksperymentem; QINCo2 kosztuje dekodowanie przez sieć przy każdym lookupie, co na CPU może zjeść zysk z krótszego wiersza.
- Istotność: **średnia**.

**12. Probabilistic Hash Embeddings for Online Learning of Categorical Features** - Li, Sankararaman, Narayanaswamy, AAAI 2026 (Oral). https://arxiv.org/abs/2511.20893
- Co wnosi: traktuje hash embeddings probabilistycznie i uczy je bayesowsko online; pokazuje, że deterministyczne embeddingi zależą od kolejności napływu kategorii i zapominają, a wariant K hashy ma kolizję O(1/B^K) przy pamięci 2-4% tabeli one-hot.
- Czego nie ma: w2-02 cytuje Svenstrupa (2017) dla k=2, ale nie tę kontynuację ani argumentu o kolejności danych. Nasz trening jest batchowy, więc bezpośrednia korzyść jest mała; wiązanie kolizji to to samo, co już znamy.
- Czy zmienia wniosek: **nie** - nie dodaje nowego powodu do eksperymentu k=2; co najwyżej uzasadnia wagę importance.
- Istotność: **średnia**.

**13. Multi-Probe Zero Collision Hash (MPZCH)** - Zhao, Xue, Lin i in., RecSys 2026. https://arxiv.org/abs/2602.17050
- Co wnosi: open addressing z liniowym próbkowaniem w tabeli embeddingów. Przy 150 mln ID standardowy Sigrid hash ma 36,79% kolizji przy współczynniku pojemności 1,0; MPZCH z tabelą 200 mln i próbkowaniem 256 osiąga 0%. Wdrożone w produkcji (video ranking); poprawa Normalized Entropy w 14 z 17 zadań.
- Czego nie ma: w2-02 rozważa zwiększanie B, k=2 i PQ, ale nie czwartą opcję: zachować B i dodać indeks próbkowania, żeby usunąć kolizje kosztem pamięci indeksu.
- Czy zmienia wniosek: **nie** - przy 8 MB budżetu i numpy wąskim gardłem byłby koszt inferencji, a nie zysk; to ciekawostka projektowa, nie rekomendacja.
- Istotność: **średnia**.

**14. ILID: Native Script Language Identification for Indian Languages** - Ingle, Mishra, 2025 (arXiv 2507.11832, v3 2026). https://arxiv.org/abs/2507.11832
- Co wnosi: 250 tys. zdań w 23 językach Indii (22 urzędowe + angielski) w natywnym skrypcie, podział 80/10/10, baseline'y ML i transformerów; autorzy jawnie pokazują pomyłki w obrębie wspólnego skryptu (hindi/maithili/marathi/konkani/sanskrit w dewanagari; kaszmirski/urdu/sindhi w arabskim).
- Czego nie ma: raporty mają Bhasha-Abhijnaanam (22 języki indyjskie, natywny + romani) i IndicLID, ale nie ten większy zbiór natywny.
- Czy zmienia wniosek: **nie** - dodatkowy zewnętrzny test dla języków indyjskich, jeśli ich używamy.
- Istotność: **niska/średnia**.

**15. NusaAksara: A Multimodal and Multilingual Benchmark for Preserving Indonesian Indigenous Scripts** - Adilazuarda, Wijanarko, Susanto, Nur'aini, Wijaya, Aji, ACL 2025. https://arxiv.org/abs/2502.18148
- Co wnosi: 8 skryptów, 7 języków indonezyjskich, multimodalny benchmark z zadaniem LID; LID radzi sobie, gdy skrypt jest unikalny, ale Jawi i Pegon (arabskie pismo dla malajskiego/jawajskiego) są klasyfikowane jako arabski, a wersje romanizowane wypadają bardzo słabo (fastText 0 dla kilku języków).
- Czego nie ma: raporty omawiają niezgodność skryptu jako źródło błędu i proponują bramkę „top-1 skrypt nieobecny w wejściu” (E6 w 01), ale nie mają przypadku, gdzie skrypt jest obecny, a i tak myli - bo ten sam skrypt obsługuje kilka języków.
- Czy zmienia wniosek: **tak (częściowo)** - E6 trzeba przeformułować z „czy skrypt jest w wejściu” na „czy etykieta jest dopuszczalna dla tego skryptu” (mapa dopuszczalnych skryptów per język, jak GlotScript-R), inaczej nic nie złapie dla Jawi/Pegon.
- Istotność: **średnia**.

**16. LEAF: Lightweight, Efficient, Adaptive and Flexible Embedding for Large-Scale Recommendation Models** - RecSys 2025. https://doi.org/10.1145/3705328.3748078
- Co wnosi: wielopoziomowe hashowanie tabel embeddingów sterowane strumieniową estymacją częstości dostępu; gorące i zimne cechy trafiają do różnych tabel; k funkcji haszujących zmniejsza kolizje. Poprawa AUC o 1,411/1,885/2,761/1,243% na Criteo Kaggle/Avazu/KDD12/Criteo TB względem SOTA kompresji.
- Czego nie ma: w2-02 ma pruning po normie i PQ, ale nie „częstość dostępu jako sygnał do podziału tabeli” - inną oś kompresji.
- Czy zmienia wniosek: **nie** - dla LID dostępność kubełka nie jest dostępem do ID; pomysł przenosi się tylko jako eksperyment z pruningiem.
- Istotność: **niska**.

**17. Automatic Language Identification in Texts** - Jauhiainen, Zampieri, Baldwin, Lindén, Springer 2024 (Synthesis Lectures on Human Language Technologies); recenzja w COLING 51(1), 2025. https://doi.org/10.1007/978-3-031-45822-4
- Co wnosi: książkowa synteza LID dla tekstu: podobieństwo języków, niskie zasoby, ortografia i warianty pisowni, krótki tekst, code-switching, modele ogólne, ewaluacja.
- Czego nie ma: raporty cytują starszy przegląd JAIR 2019 (03, 06), ale nie tę nowszą, pełniejszą syntezę.
- Czy zmienia wniosek: **nie** - pozycja referencyjna.
- Istotność: **niska/średnia**.

## 2. Podsumowanie: co wyczerpane, gdzie kopać

**Wyczerpane (dalej kopać bez nowego pytania nie warto):**
- ogólne modele i benchmarki LID: GlotLID, OpenLID, ConLID, fastText, NLLB, UniLID, MixLID, SLIDE, CommonLID, DIVERS-Bench - 01 pokrywa je wszystkie;
- krótki tekst i code-switching: 02 i w2-01 to pełne zestawienie protokołów treningowych z liczbami;
- kalibracja, selektywna predykcja i OOD jako metody ogólne: 05 i w2-03 są bardzo gęste;
- statystyka ewaluacji: 06 i w2-04 obejmują MDE, bootstrap, McNemara, kontaminację i IAA.

**Warto jeszcze kopać:**
- małe modele LID (poniżej 5 mln parametrów): dopiero teraz pojawiły się CommonLingua i Olaverse; nie ma kontrolowanej ablacji hashowania przy tej skali;
- hierarchiczne rozstrzyganie konfuzji (LIMIT, AfroScope): metoda gotowa do przeniesienia na bs/hr, ms/id, nb/nn, a nieobecna w żadnym planie eksperymentów;
- jawna klasa szumu i tryb „traffic vs coverage”: tylko karty modeli, zero ablacji;
- byte-level/tokenizer-free LID: jeden model i brak porównania z char n-gramami.

## 3. Luki (czego nie udało się zweryfikować)

- **Liczby CommonLingua**: karta modelu raportuje CommonLID na 376 tys. akapitów i 200+ językach, a papier CommonLID mówi o 373 230 liniach i 109 odmianach. Nie wiem, jak dokładnie wyrównano zbiory; liczb nie zestawiam wprost.
- **Liczby Olaverse**: test 240 tys. próbek, skład i protokół nieznane; brak publikacji.
- **HPLT 3.0**: ręczna inspekcja objęła 24 języki, nie 198; tabela segmentowa to statystyka próbki, nie całego korpusu.
- **LIMIT**: wyniki z 2023 r. na opowieściach dla dzieci i FLORES; brak testu na krótkich zgłoszeniach wsparcia.
- **Brak nowej pracy LID-specific o kalibracji/OOD/conformal**: przeszukałem arXiv i ACL Anthology; jeśli istnieje, nie znalazłem jej w tej sesji. To luka wyszukiwania, nie dowód, że jej nie ma.
- **Karty modeli**: CommonLingua, Olaverse i Polyglot Tagger nie są recenzowane; traktuję je jako hipotezy.
- **Nie czytałem w całości 04, 07, 08 i w2-05..w2-07** - sprawdziłem je grepem pod kątem duplikatów (Fin.ai i Ada są już w 07/08, więc ich nie zgłaszam). Możliwe inne nakładki, ale nie na wymienione wyżej nazwy.
- **Datowanie arXiv**: część identyfikatorów (2602, 2604, 2609, 2610) to prace z 2026 r.; otwierałem strony tych, które cytuję, ale nie czytałem wszystkich pełnych tekstów.

## 4. Źródła

1. PleIAs (2026). *CommonLingua: Byte-level Language Identification for 334 Languages*. https://huggingface.co/PleIAs/CommonLingua
2. Olaverse (2026). *lid-lite-608*. https://huggingface.co/olaverse/lid-lite-608
3. Olaverse (2026). *lid-neural-608*. https://huggingface.co/olaverse/lid-neural-608
4. Oepen, S., Burchell, L., Fedorova, M. i in. (2026). *HPLT 3.0: Very Large-Scale Multilingual Resources for LLMs and MT*. LREC 2026. https://arxiv.org/abs/2511.01066
5. Agarwal, M., Alam, M. M. I., Anastasopoulos, A. (2023). *LIMIT: Language Identification, Misidentification, and Translation using Hierarchical Models in 350+ Languages*. EMNLP 2023. https://aclanthology.org/2023.emnlp-main.895/
6. Dent, R., Ortiz Suarez, P., Clérice, T., Sagot, B. (2026). *How Should We Model the Probability of a Language?* VarDial 2026. https://aclanthology.org/2026.vardial-1.18/
7. Kwon, S. Y., Elmadany, A., Abdul-Mageed, M. (2026). *AfroScope: A Framework for Studying the Linguistic Landscape of Africa*. https://arxiv.org/abs/2601.13346
8. Polyglot Tagger (2026). *language-identification*. https://huggingface.co/polyglot-tagger/language-identification
9. Iranzo-Sánchez, J., Bahar, P., Pérez-González-de-Martos, A., Di Gangi, M. A. (2025). *Word-level Language Identification using Encoder-Only and Decoder-Only Models*. ICNLSP 2025. https://aclanthology.org/2025.icnlsp-1.9/
10. Dent, R., Ortiz Suarez, P., Clérice, T., Sagot, B. (2025). *Identifying Rare Languages in Common Crawl Data is a Needles-in-a-Haystack Problem*. Findings of EMNLP 2025. https://aclanthology.org/2025.findings-emnlp.77/
11. Luger, S., Mosquera-Gómez, R., Miłowski, A., Vaughan, T., Hincapie-Monsalve, S., Ortiz Suarez, P., Bollacker, K. (2025). *Building Data Infrastructure for Low-Resource Languages*. LoResMT 2025. https://aclanthology.org/2025.loresmt-1.14/
12. Vallaeys, T., Muckley, M., Verbeek, J., Douze, M. (2025). *QINCo2: Vector Compression and Search with Improved Implicit Neural Codebooks*. ICLR 2025. https://arxiv.org/abs/2501.03078
13. Li, A., Sankararaman, A., Narayanaswamy, B. (2026). *Probabilistic Hash Embeddings for Online Learning of Categorical Features*. AAAI 2026. https://arxiv.org/abs/2511.20893
14. Zhao, Z., Xue, B., Lin, E. i in. (2026). *Multi-Probe Zero Collision Hash (MPZCH)*. RecSys 2026. https://arxiv.org/abs/2602.17050
15. Ingle, Y., Mishra, P. (2025). *ILID: Native Script Language Identification for Indian Languages*. https://arxiv.org/abs/2507.11832
16. Adilazuarda, M. F., Wijanarko, M. I., Susanto, L., Nur'aini, K., Wijaya, D., Aji, A. F. (2025). *NusaAksara: A Multimodal and Multilingual Benchmark for Preserving Indonesian Indigenous Scripts*. ACL 2025. https://arxiv.org/abs/2502.18148
17. *LEAF: Lightweight, Efficient, Adaptive and Flexible Embedding for Large-Scale Recommendation Models*. RecSys 2025 (autorzy niezweryfikowani). https://doi.org/10.1145/3705328.3748078
18. Jauhiainen, T., Zampieri, M., Baldwin, T., Lindén, K. (2024). *Automatic Language Identification in Texts*. Springer. https://doi.org/10.1007/978-3-031-45822-4 ; recenzja: COLING 51(1), 2025. https://direct.mit.edu/coli/article/51/1/339/121668/Automatic-Language-Identification-in-Texts

