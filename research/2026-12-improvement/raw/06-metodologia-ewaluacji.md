# 06. Metodologia ewaluacji LID i wiarygodność wyników

Kontekst: Wind-Up Language Recognition (windup-language-recog), lokalny klasyfikator LID na 100 kodów językowych, model 8,3 MB. Ocena obecnie: FLORES-200 devtest (pełne zdania + prefiksy 20/50/100 znaków), publiczny test WiLI/MASSIVE, CommonLID, UDHR, negatywy nynorsk, 84 autobiograficzne tickety napisane przez AI. Liczby oznaczone „z briefu" pochodzą z opisu projektu, nie z moich pomiarów; liczby oznaczone „obliczenie własne" to prosta arytmetyka na podanych n, nie wynik eksperymentu.

## 1. Najważniejsze wnioski

1. **FLORES mierzy wąski rejestr, nie „język w ogóle".** FLORES-101 to 3001 zdań z 842 artykułów Wikimedia, po jednej trzeciej z Wikinews, Wikijunior i Wikivoyage, przetłumaczonych z angielskiego na 101 języków [Goyal 2022]. Na FLORES+ GlotLID osiąga 94,2 macro-F1, a na CommonLID (web) 60,4, czyli o ~34 pp mniej [CommonLID 2026, Tab. 1].
2. **Wysokie F1 na „czystym" held-out nie przenosi się na produkt.** Modele LID raportowały >90% średniego F1 nawet na 1366 językach, ale human-judged dokładność na tekście web-crawl dla wielu języków o małych zasobach wynosiła ~5%; mediana precyzji korpusu to 5,5%, po poprawkach 71,2% [Caswell 2020].
3. **FLORES zawiera błędy referencji.** Dla Hausy skorygowano 632/997 zdań dev (63,4%) i 70/1012 devtest (6,9%), dla isiZulu 190 (19,1%) i 226 (22,3%); TER na devtest sięgał 40,4 (Hausa) [Abdulmumin 2024]. Re-ewaluacja czterech języków dała TQS 40–76 pkt wobec deklarowanego progu 90; w Jinghpaw tylko 1/50 zdań oceniono jako poprawne [Taguchi 2025].
4. **Devtest po wielu odczytach przestaje być testem.** Adaptacyjne, wielokrotne używanie zbioru walidacyjnego zawyża odsetek fałszywych odkryć; „reusable holdout" pozwala zachować ważność statystyczną przy ograniczonym ponownym użyciu [Dwork 2015].
5. **Największa niepewność to próbkowanie zbioru, nie seed.** Przy n=1012 i p=0,95 95% CI wokół dokładności to ~±1,3 pp; przy 84 ticketach ~±6,4 pp (obliczenie własne, wzór dwumianowy). Rozrzut seedów 0,1–0,15 pp (z briefu) jest o rząd wielkości mniejszy niż szum testu, więc trzy seedy nie naprawią 84-elementowego zbioru.
6. **Bez korekty na wielokrotność porównań 400 testów da ~20 fałszywych dodatnich.** Przy 100 językach × 4 długościach = 400 porównań i α=0,05 oczekiwana liczba fałszywych dodatnich to 20. W ACL 2017 tylko 3 z 110 prac używających wielu zbiorów korygowało na wielokrotność (wszystkie Bonferronim); w TACL 4 z 19 [Dror 2018].
7. **„Macro-F1" to dwie różne metryki.** Dwie formuły macro-F1 mogą różnić się nawet o 0,5 i zmienić ranking systemów [Opitz i Burst 2019]; macro traktuje klasy równo, micro faworyzuje duże [Sokolova i Lapalme 2009]. W przeglądzie praktyki shared tasków 73,8% prac nie podało uzasadnienia wyboru metryki [Opitz 2024].
8. **Krótki tekst to osobny problem, a prefiks zdania to nie krótka wiadomość.** Długość dokumentu jest jednym z dominujących czynników; większa liczba języków, krótsze dokumenty i skos klas znacznie utrudniają LID [Baldwin i Lui 2010]. Van der Goot 2025 pokazuje, że 1000 przykładów na język i limit 100 znaków wystarczają do „robust" LID, ale nie twierdzi, że prefiksy zdań reprezentują realne wiadomości.
9. **Code-switching i etykiety pozostają otwarte.** Najlepszy full-match w DIVERS-Bench to 16,0 (OpenLID, eu-es), większość modeli ma ~0, bo LID jest trenowany jako single-label [DIVERS-Bench 2025]. FLORES miesza makrojęzyki i warianty (np. 9 odmian arabskiego), a normalizacja kodów może je skleić [GlotLID 2023; CommonLID 2026].

## 2. Szczegóły

### 2.1 FLORES: co powstaje i co może mierzyć

FLORES-101 powstał jako równoległy zbiór do ewaluacji MT: 3001 zdań z 842 artykułów, średnio 21 słów na zdanie i 3,5 zdania na artykuł. Zdania pochodzą wyłącznie z angielskich źródeł, a tłumaczenia są wykonywane przez profesjonalnych tłumaczy z kontrolą jakości; próg Translation Quality Score ustalono na 90, a około połowa języków przekraczała 95 [Goyal 2022]. Autorzy wprost zauważają ryzyko „translationese" i piszą, że „we conjecture that these effects are rather marginal" [Goyal 2022].

FLORES-200 rozszerzył zestaw do ponad 200 wariantów językowo-skryptowych. Obecny FLORES+ (OLDI) ma 231 wariantów, nadal 997 zdań dev i 1012 devtest, a każdy wariant jest opisany kombinacją ISO 639-3, ISO 15924 (skrypt), glottocode i variant. Ukryty test Meta nie jest zarządzany przez OLDI i nie jest publiczny; devtest jest publiczny [FLORES+ card].

FLORES nie jest „zły" - jest po prostu wąski. Taguchi i in. przebadali po 50 zdań z dev dla czterech języków i znaleźli TQS 40 (Jinghpaw), 70 (Asante Twi), 76 (japoński), 64 (południowoazerbajdżański); TER wynosił 76%, 26%, 2,9% i 64%. Annotatorzy wskazywali na zbyt specjalistyczne i kulturowo anglocentryczne zdania źródłowe; samo kopiowanie nazw własnych dawało średnio BLEU 0,29 w językach z pismem łacińskim [Taguchi 2025]. Abdulmumin i in. znaleźli w Hausie fragmenty wyglądające na tłumaczenie maszynowe oraz liczne błędy terminologii i pisowni [Abdulmumin 2024]. GlotLID dokumentuje błędy w FLORES-200: dane yue_Hant są błędne, a tzm to w rzeczywistości zgh według native speakera; w UDHR ckb i kmr to ten sam plik, a kilka wariantów ma nieużywany skrypt [GlotLID 2023, Appendix A]. CommonLID: FLORES i UDHR to profesjonalnie tłumaczony tekst non-fiction i prawniczy, bez wielu artefaktów webu [CommonLID 2026].

Wniosek: FLORES jest dobrym kontrolowanym testem na „długi, formalny, tłumaczony z angielskiego tekst" i słabym proxy dla produktu.

### 2.2 Dowody, że ewaluacja LID jest „broken"

Caswell i in. pokazują rozjazd między held-out a światem: modele trenowane na 1629 językach miały dobre wyniki na held-out, ale na web-crawl human-judged dokładność była ~5% dla wielu języków o małych zasobach. Przyczyny to domain mismatch, class imbalance, podobieństwo języków i zbyt słaby model; po dodaniu filtrów i modelu semi-supervised mediana precyzji wzrosła z 5,5% do 71,2% [Caswell 2020].

CommonLID mierzy 109 języków webu na 373 230 liniach (średnio 215,5 znaku). Na FLORES+/CommonLID: GlotLID 94,2/60,4 (96,5/68,6 na pokrytych), OpenLID 83,5/47,4 (90,4/68,0), AfroLID 15,9/9,2 (67,9/43,5). Żaden model nie przekracza 75% F1 na wszystkich zbiorach nawet po uwzględnieniu pokrycia [CommonLID 2026].

DIVERS-Bench dodaje domeny i code-switching: ConLID spada z 94,1 na FLORES do 61,6 na SMOL i 59,2 na TweetLID; GlotLID z 93,3 do 64,6 i 71,8; OpenLID ma średnio 68,4, GlotLID 77,8, ConLID 77,3 [DIVERS-Bench 2025]. GlotLID i OpenLID same raportują FLORES-200 F1 0,924/0,0010 FPR oraz 0,927/0,033 (macro, 201 języków) [GlotLID 2023; OpenLID 2023]. Te liczby są poprawne, ale dotyczą tylko FLORES.

Van der Goot 2025 testuje rozmiar wejścia, dane treningowe, domenę, liczbę języków, skryptów i rodzin: najtrudniejsza jest zmiana domeny, pozostałe mają mały wpływ; 1000 instancji na język i max 100 znaków wystarcza do robust LID (94,41% na 2034 językach) [van der Goot 2025]. To optymistyczne dla treningu, ale FLORES to nie produkt.

Szerszy kontekst: audyt 205 korpusów językowych z pięciu wielojęzycznych zbiorów webowych wykazał co najmniej 15 korpusów bez użytecznego tekstu i wiele błędnych etykiet [Kreutzer 2022].

### 2.3 Krótkie teksty

Baldwin i Lui pokazują, że LID jest łatwy na małych zbiorach językowych z długimi dokumentami i wyrównaną ilością danych, a „the task becomes much harder for larger numbers of languages, shorter documents and greater class skew"; dłuższe dokumenty są łatwiejsze, ale dokumenty wielojęzyczne łamią założenie monolingualizmu [Baldwin i Lui 2010].

Nasze prefiksy 20/50/100 znaków to prefiksy zdań FLORES. Przy średnio 21 słowach na zdanie 20 znaków to zaledwie kilka słów, nazwa własna albo początek konstrukcji, która dopiero później się rozstrzyga. Etykieta pozostaje etykietą całego zdania, więc mierzymy „czy model zgaduje język z niedokończonego fragmentu", a nie „czy radzi sobie z krótką wiadomością". Van der Goot potwierdza, że krótkie wejście jest trudne, ale nie dostarcza dowodu, że prefiksy mają tę samą charakterystykę co SMS, tweet czy ticket. CommonLID filtruje linie krótsze niż 10 znaków, bo są zbyt krótkie, by LID miał sens; średnia długość linii to 215,5 znaku [CommonLID 2026]. UDHR ma ~90 linii na język [CommonLID 2026], więc jest małym, ale gęstym zbiorem.

Dodatkowy problem: zdania z jednego artykułu FLORES nie są niezależne (3,5 zdania na artykuł) [Goyal 2022]. Bootstrap po zdaniach zaniża wariancję; należy resamplować artykuły/dokumenty, a nie pojedyncze zdania.

### 2.4 Etykiety: ISO 639-1/2/3, makrojęzyki, skrypty

ISO 639-3 rozróżnia języki indywidualne i makrojęzyki. Dla arabskiego jest ponad 30 identyfikatorów poszczególnych odmian, podczas gdy ISO 639-1 i 639-2 mają jeden „ar"/„ara"; makrojęzyk to grupa blisko spokrewnionych języków, które w niektórych kontekstach uchodzą za jeden język [SIL ISO 639-3]. FLORES używa zarówno makrojęzyków, jak i odmian: aka (Akan) i twi, zho i yue, dziewięć odmian arabskiego, a est tylko jako makrojęzyk [GlotLID 2023]. To decyzja projektowa, nie błąd, ale bez jawnego mapowania wyniki nie są porównywalne.

Modele mają własne, niespójne konwencje. GlotLID dokumentuje, że CLD3 używa „ku" na kmr (północnokurdyjski), a „iw" na hebrajski; FT176 nazywa „als" alemańskim, choć ISO 639-3 „als" to toskijski albański [GlotLID 2023]. CommonLID normalizuje kody, obcinając wszystko po „-"/„_" (zh_Hant → zh) i parsując przez iso639-lang; nierozwiązane etykiety są odrzucane, co może zgubić makro/mikro pary [CommonLID 2026]. OpenLID wykluczył Akan (bo makrojęzyk obejmuje Twi), MSA w skrypcie łacińskim i Minangkabau w arabskim, bo nie znalazł naturalnych danych treningowych [OpenLID 2023].

Dla projektu: trzeba zamrozić kontrakt etykiet (ISO 639-3 + skrypt), opublikować tabelę mapowania makro→poszczególne, raportować wynik „strict" i „merged", a pozycje niejednoznaczne traktować jako „und" albo jawnie wykluczyć. Inaczej 100 kodów może znaczyć różne rzeczy w różnych wersjach modelu.

### 2.5 Metryki odporne na niezbalansowanie

F1 i FPR to standard w LID nie bez powodu. GlotLID podaje przykład: FPR 0,01 przy częstości bazowej języka 0,01 daje korpus, w którym 50% danych to szum [GlotLID 2023]. To pokazuje, dlaczego sama accuracy jest myląca przy ogromnej klasie negatywnej. OpenLID raportuje macro F1 0,927 i FPR 0,033 na 201 językach [OpenLID 2023]; GlotLID na FLORES (subset, θ=0,5) 0,924 i 0,0010 [GlotLID 2023].

Macro i micro mierzą co innego: „Macro-averaging treats all classes equally while micro-averaging favors bigger classes" [Sokolova i Lapalme 2009]. Do tego dochodzą dwie formuły macro-F1 (średnia F1 vs F1 ze średnich precision/recall), które mogą różnić się o 0,5 i zmienić ranking [Opitz i Burst 2019]. Dlatego należy podać wzór, a nie tylko nazwę.

Praktyczny zestaw raportowania:
- macro F1 po wszystkich 100 klasach (klasa bez wsparcia = 0) i macro F1 po klasach pokrytych przez model;
- micro/weighted F1 (odpowiada rzeczywistemu ruchowi, jeśli jest znany);
- FPR i precision per język;
- liczbę języków z F1 = 0 lub undefined (GlotLID uznaje 1665 z 1832 za „operational", bo 167 ma F1 < 0,01 lub FPR > 0,0005 [GlotLID 2023]);
- najgorsze 10 języków i rozkład F1, nie tylko średnią;
- 95% CI bootstrap po dokumentach;
- dla par modeli: różnicę F1 z CI i test McNemara na zgodności predykcji.

Opitz 2024 pokazuje, że wybór metryki często nie jest uzasadniony [Opitz 2024]. OpenLID ma korelację Pearsona między liczbą linii treningowych a F1 per język tylko 0,0242 [OpenLID 2023]. GlotLID na UDHR ma F1 0,770, a na FLORES 0,924 [GlotLID 2023] - 15 pp różnicy między „czystymi" zbiorami.

### 2.6 Statystyka małych efektów

Bouthillier i in. modelują cały proces benchmarku i pokazują, że zmienność pochodzi z próbkowania danych, inicjalizacji i wyboru hiperparametrów; bootstrap danych jest największym pojedynczym źródłem, a inicjalizacja zwykle <50% wariancji bootstrapu. Randomizacja wielu źródeł zbliża do estymatora idealnego przy 51× mniejszym koszcie. W ich symulacjach porównanie pojedynczego punktu miało ~10% fałszywych dodatnich i ~75% fałszywych ujemnych; porównanie średnich <5% fałszywych dodatnich, ale ~90% fałszywych ujemnych; prawdopodobieństwo P(A>B) ~5% fałszywych dodatnich i ~30% fałszywych ujemnych. Rekomendują γ=0,75, α=0,05, β=0,05 [Bouthillier 2021].

Dodge i in. pokazują, że sam wynik na teście bez budżetu hiperparametrów jest niewystarczający: w 50 losowych pracach EMNLP 2018 żadna nie raportowała wszystkich elementów checklisty; 74% podało najlepsze hiperparametry, ale ≤10% podało granice wyszukiwania, liczbę prób lub miary wariancji. Odtworzenie wyniku SQuAD wymagało ~18 GPU-dni (55 prób), a różne modele na SciTail potrzebowały od 2 do 20 prób [Dodge 2019].

Bethard analizuje 85 publikacji ACL i stwierdza, że >50% używa losowych seedów w ryzykowny sposób: stały seed dla „replicability" albo zmienianie tylko seeda w celu uzyskania rozkładu wyników [Bethard 2022]. Gorman i Bedrick porównują 9 taggerów POS z lat 2000–2018 na 20 losowych podziałach 80/10/10 z korektą Bonferroniego i testem McNemara; „we fail to reliably reproduce some rankings" mimo odtworzenia wyników na standardowym podziale [Gorman i Bedrick 2019].

Dror i in. dają praktyczny protokół wyboru testu i pokazują skalę problemu: w ACL 2017 z 110 prac używających wielu zbiorów tylko 3 korygowały na wielokrotność; w TACL 4 z 19 [Dror 2018]. Dietterich analizuje pięć testów dla klasyfikatorów: McNemar wypada dobrze na kontrolę błędu I rodzaju, a 5×2cv t-test jest zalecany przy cross-validation [Dietterich 1998]. Berg-Kirkpatrick i in. używają sparowanego bootstrapu z b=10^6 próbek i pokazują, że w okolicy p=0,05 p-value jest niestabilne: 942 bootstrapy dały p między 0,04 a 0,06, z czego 869 zgadzało się ze znakiem różnicy F1; sam wzrost metryki nie wystarcza, bo korelacja między systemami zmienia wynik testu [Berg-Kirkpatrick 2012].

Praktyczny protokół: predykcje per przykład → McNemar (binarne „dobrze/źle") + sparowany bootstrap różnicy F1 (10^4–10^6, po dokumentach) → Δ z 95% CI → Holm–Bonferroni lub Benjamini–Hochberg przy wielu testach → MDE przed eksperymentem (n=1012: ~1,3 pp; n=84: ~6,4 pp; obliczenie własne) → decyzja P(A>B) ≥ 0,75 z CI wykluczającym 0,5 [Bouthillier 2021].

### 2.7 Selekcja i „reused holdout"

Devtest czytany przy A–G (z briefu) to dokładnie scenariusz Dwork: adaptacyjny wybór na tym samym zbiorze zawyża fałszywe odkrycia [Dwork 2015]. Dodatkowo benchmarki nasycają się: w analizie 60 benchmarków LLM prawie połowa wykazywała saturację, odsetek rósł z wiekiem, a prywatny test nie chronił przed saturacją; pomagała ekspercka kuratoracja [Akhtar 2026]. FLORES dla wysokozasobowych języków jest już nasycony (GlotLID 94,2), więc dalsze 0,1–0,2 pp na nim ma małą wartość diagnostyczną.

Rozwiązanie: zamrozić devtest jako „raport tylko", przenieść selekcję na dev, a nowe porównania robić na świeżym zbiorze (CommonLID, DIVERS-Bench, produkt). Powrót do devtest traktuj jak nową hipotezę i potwierdź na nowym zbiorze.

### 2.8 Kontaminacja i duplikaty

Ahuja i in. testują 7 popularnych wielojęzycznych benchmarków na 7 modelach LLM i stwierdzają, że prawie wszystkie modele wykazują oznaki kontaminacji z prawie wszystkimi benchmarkami [Ahuja 2024]. To dotyczy LLM, ale mechanizm jest ten sam dla LID: dane treningowe mogą zawierać FLORES, UDHR, WiLI albo fragmenty ticketów.

GlotLID pokazuje konkretną metodę: zdanie testowe UDHR uznaje za obecne w treningu, jeśli wszystkie jego word 4-gramy występują w jednym zdaniu GlotLID-C. Wspólnych języków było 374; dla 292 języków żadne zdanie testowe nie wystąpiło w treningu, dla 57 mniej niż 10%, a 25 języków z >10% kontaminacji to języki wysokozasobowe [GlotLID 2023]. CommonLID podejrzewa podobne nakładki: Franc trenowany na UDHR, GlotLID używa Biblii w ogonie, a zespół FUN-LangID był związany ze SmolSent [CommonLID 2026].

Dla projektu: przed każdym „niezależnym" wynikiem policz nakładkę n-gramową między zbiorem testowym a danymi treningowymi (word 4-gramy jak GlotLID, plus długie n-gramy dla FLORES), usuń zduplikowane/near-duplicate zdania (MinHash), zaraportuj odsetek. Próg roboczy: >5% zdań z dopasowaniem = zbiór nie jest czysty, trzeba usunąć i przeliczyć. Krótkie n-gramy dają fałszywe trafienia, więc wymagaj dopasowania całego zdania lub długiego n-gramu.

### 2.9 Dokumentacja i human evaluation

Datasheets for Datasets proponują dokumentować motywację, skład, zbieranie, preprocessing, zastosowania, dystrybucję i utrzymanie zbioru [Gebru 2021]; Model Cards - ewaluację w różnych grupach, zamierzone użycie i procedury [Mitchell 2019]. Bez informacji „kto, kiedy, w jakim języku, z jakiego źródła i z jaką licencją" nie da się odróżnić wyniku od artefaktu.

Human evaluation LID ma własne pułapki. CommonLID: tylko 12,9% linii miało więcej niż jednego annotatora; 3,2% wielokrotnie annotowanych różniło się etykietą, a po odfiltrowaniu angielskiego boilerplate „real" disagreement to 2,3% [CommonLID 2026]. Nawet natywni annotatorzy nie zgadzają się co do etykiety - zwłaszcza arabskiego kontinuum i par makro/mikro.

Dla MT Freitag i in. pokazują, że MQM z profesjonalistami daje inny ranking niż crowd workers z WMT, a do Kendall τ ≥ 0,9 potrzeba ~951 ocen (EnDe) i ~3720 (ZhEn) na system; rozrzut między annotatorami to ±20–30% [Freitag 2021]. LID to nie MT, ale tania ocena ludzka może systematycznie mylić.

Dla 84 ticketów napisanych przez AI (z briefu): brak IAA, brak niezależności od modelu, brak prawdziwego użytkownika. To nie jest „product set". Przy 84 przykładach 95% CI wokół 90% accuracy to ~±6,4 pp (obliczenie własne), więc nawet duża różnica może być szumem. Minimum: dwóch annotatorów, adjudykacja, raport Cohen κ lub Krippendorff α, oraz wyraźne „to są przykłady syntetyczne".

### 2.10 Saturacja benchmarków

Akhtar i in. definiują saturację jako utratę zdolności rozróżniania najlepszych modeli i analizują 60 benchmarków LLM: prawie połowa jest nasycona, odsetek rośnie z wiekiem; prywatny test nie pomaga, ekspercka kuratoracja pomaga [Akhtar 2026]. FLORES przy 94,2 F1 GlotLID jest blisko tego stanu dla języków wysokozasobowych. To argument za trudniejszymi zbiorami (CommonLID, DIVERS-Bench, produkt, code-switching), nie za dokręcaniem 0,1 pp na FLORES.

## 3. Wnioski dla projektu

Kolejność według stosunku zysku do kosztu.

**1. Testy sparowane + CI + poprawka na wielokrotność (największy zysk na koszt).**
- Efekt: odróżnienie realnej zmiany 0,3–0,5 pp od szumu; przy 100 językach łatwo inaczej wybrać „szczęśliwy" wynik.
- Koszt: ~1 dzień (McNemar na parach predykcji, sparowany bootstrap 10^4–10^6 po dokumentach, Holm–Bonferroni lub BH).
- Ryzyko: niskie; główny błąd to resampling zdań zamiast dokumentów przy skorelowanych zdaniach z jednego artykułu.
- Metryka: ΔF1 z 95% CI, p po korekcie, P(A>B).
- Kryterium porażki: CI obejmuje 0 dla zmiany uznanej za poprawę; P(A>B) < 0,75.

**2. Dwa widoki metryk: all vs covered, macro/micro/weighted, FPR, worst-10.**
- Efekt: „macro 0,95" nie ukryje języków z F1 < 0,5; pokazuje, czy poprawa nie jest kosztem najgorszych.
- Koszt: ~0,5 dnia.
- Ryzyko: brak; jedynie większy raport.
- Metryka: macro-all, macro-covered, micro, weighted, FPR, min F1, liczba języków z F1 < 0,5, najgorsze 10.
- Kryterium porażki: poprawa znika w „covered" albo pogarsza worst-10.

**3. Zamrozić devtest jako zbiór raportowy.**
- Efekt: usunięcie selection bias z eksperymentów A–G; devtest przestaje być narzędziem deweloperskim.
- Koszt: proces, 0 kodu; wymaga dyscypliny.
- Ryzyko: mniej swobody tuningu; trzeba przenieść selekcję na dev lub nowy split.
- Metryka: liczba odczytów devtest na release (cel: 1), pre-registered plan.
- Kryterium porażki: >1 odczyt bez udokumentowanej decyzji; jeśli musisz zajrzeć, użyj nowego finalnego zbioru.

**4. Power/MDE przed każdym eksperymentem.**
- Efekt: koniec twierdzeń z 84 ticketów o różnicach < 6 pp.
- Koszt: ~0,5 dnia (skrypt).
- Ryzyko: brak.
- Metryka: MDE dla danego n i p, CI.
- Kryterium porażki: eksperyment zaprojektowany na wykrycie 1 pp na 84 przykładach.

**5. Prawdziwy krótki tekst zamiast prefiksów zdań.**
- Efekt: pomiar na realnym krótkim tekście; weryfikacja, czy prefiksy w ogóle są proxy.
- Koszt: 1–2 dni inference na CommonLID (filtr ≤100 znaków), DIVERS-Bench (SMOL, TweetLID), plus wewnętrzne wiadomości; annotacja wewnętrzna osobno.
- Ryzyko: label noise, domain mismatch, brak pokrycia dla 100 języków.
- Metryka: F1 w binach długości (10–20, 21–50, 51–100, 101–200, >200) i domenach; Spearman r między rankingiem modeli na prefiksach a rankingiem na realnych krótkich.
- Kryterium porażki: r < 0,8 (prefiksy nie są proxy) albo F1 spada >15 pp wobec FLORES.

**6. Audyt kontaminacji i duplikatów.**
- Efekt: wiesz, czy wynik jest zawyżony przez przeciek.
- Koszt: 1–2 dni.
- Ryzyko: fałszywe trafienia krótkich n-gramów.
- Metryka: % zdań testowych z dopasowaniem 4-gramowym (i długim n-gramem), po dedup.
- Kryterium porażki: >5% zanieczyszczenia → usuń i przelicz.

**7. 5 seedów × 3 losowe splity tylko dla finalisty.**
- Efekt: rozdzielenie wariancji seeda od wariancji splitu; P(A>B) zamiast jednej średniej.
- Koszt: 5–15 treningów; przy treningu minutowym tanio, przy godzinnym średnio.
- Ryzyko: brak.
- Metryka: średnia ± SD, P(A>B) z CI.
- Kryterium porażki: P(A>B) < 0,75.

**8. Produktowy zbiór referencyjny: 300–500 prawdziwych, zanonimizowanych ticketów, 2 annotatorów + adjudykacja.**
- Efekt: niezależny punkt odniesienia dla produktu; obecnie go nie ma.
- Koszt: najwyższy; szacunkowo ~20–40 h annotacji na 5 języków, zależnie od długości.
- Ryzyko: PII, słaba IAA, brak native speakerów, etykiety nieostre.
- Metryka: F1, FPR, coverage, 95% CI, Cohen κ / Krippendorff α.
- Kryterium porażki: κ < 0,6; albo F1 spada >10 pp vs FLORES bez wyjaśnienia domenowego.

**9. Kontrakt etykiet ISO 639-3 + skrypt i tabela mapowania.**
- Efekt: wyniki porównywalne z literaturą i między wersjami modelu.
- Koszt: ~1 dzień.
- Ryzyko: utrata języków przy strict mapowaniu.
- Metryka: coverage, % itemów bez mapowania.
- Kryterium porażki: >2% itemów bez mapowania bez jawnej decyzji.

**10. Datasheet/model card dla zestawu ewaluacyjnego.**
- Efekt: powtarzalność i jasne ograniczenia; tanie uzupełnienie 1–9.
- Koszt: 2–3 h.
- Ryzyko: brak.
- Metryka: kompletność pól (pochodzenie, licencja, annotatorzy, znane błędy).
- Kryterium porażki: brak informacji o pochodzeniu/licencji/annotatorach.

## 4. Luki i sprzeczności

- **SPRZECZNOŚĆ:** „rozrzut seedów 0,1–0,15 pp to główny problem walidacji". Przy n=1012 95% CI to ~±1,3 pp, a przy 84 ticketach ~±6,4 pp (obliczenie własne). Wariancja seeda jest mała wobec wariancji próbkowania i selekcji; priorytetem powinny być CI, sparowane testy i zamrożenie devtest, nie kolejne seedy.
- **SPRZECZNOŚĆ:** „slice ≤20 znaków mierzy krótkie wiadomości". To prefiksy formalnych zdań FLORES, często urywające konstrukcję. Van der Goot popiera „100 znaków wystarcza" dla treningu, nie „prefiksy są reprezentatywne".
- **SPRZECZNOŚĆ:** „devtest to niezależny test". Po A–G nie jest; adaptacyjne użycie unieważnia p-value [Dwork 2015], a devtest jest publiczny i nasycony.
- **SPRZECZNOŚĆ:** „FLORES F1 ~0,95 oznacza dobrą jakość LID". Caswell raportuje ~5% human-judged na webie, CommonLID 60,4 dla GlotLID. To różne metryki i populacje, ale kierunek jest jednoznaczny: nie generalizuj.
- **SPRZECZNOŚĆ:** „macro F1 jest bezpieczną metryką". Macro ukrywa najgorsze języki, a dwie formuły macro-F1 mogą różnić się o 0,5 [Opitz i Burst 2019]. OpenLID ma r=0,0242 między rozmiarem danych a F1 per język, GlotLID uznaje 167 z 1832 języków za nieoperacyjne.
- **LUKA:** brak produktowego zbioru, brak IAA dla ticketów, brak audytu kontaminacji, brak realnych krótkich wiadomości, brak ewaluacji code-switchingu, brak analizy mocy per język.

## 5. Źródła

1. Goyal, N. et al. (2022). *The FLORES-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation.* TACL. https://arxiv.org/abs/2106.03193
2. Open Language Data Initiative (2024–2026). *FLORES+ dataset card (wersja 5.0).* https://huggingface.co/datasets/openlanguagedata/flores_plus
3. Taguchi, C. et al. (2025). *Languages Still Left Behind: Toward a Better Multilingual Machine Translation Benchmark.* https://arxiv.org/abs/2508.20511
4. Abdulmumin, I. et al. (2024). *Correcting FLORES Evaluation Dataset for Four African Languages.* https://arxiv.org/abs/2409.00626
5. Kargaran, A. H. et al. (2023). *GlotLID: Language Identification for Low-Resource Languages.* Findings of EMNLP. https://arxiv.org/abs/2310.16248
6. Burchell, L. et al. (2023). *An Open Dataset and Model for Language Identification.* ACL. https://arxiv.org/abs/2305.13820
7. Ortiz Suarez, P. et al. (2026). *CommonLID: Re-evaluating State-of-the-Art Language Identification Performance on Web Data.* https://arxiv.org/abs/2601.18026
8. Ojo, J., Kamel, Z., Adelani, D. I. (2025). *DIVERS-Bench: Evaluating Language Identification Across Domain Shifts and Code-Switching.* https://arxiv.org/abs/2509.17768
9. van der Goot, R. (2025). *Identifying Open Challenges in Language Identification.* ACL 2025. https://aclanthology.org/2025.acl-long.891/
10. Caswell, I. et al. (2020). *Language ID in the Wild: Unexpected Challenges on the Path to a Thousand-Language Web Text Corpus.* COLING. https://aclanthology.org/2020.coling-main.579/
11. Kreutzer, J. et al. (2022). *Quality at a Glance: An Audit of Web-Crawled Multilingual Datasets.* TACL. https://aclanthology.org/2022.tacl-1.4/
12. Thoma, M. (2018). *The WiLI benchmark dataset for written language identification.* https://arxiv.org/abs/1801.07779
13. SIL International (dostęp 2026). *ISO 639-3: Scope of Denotation.* https://iso639-3.sil.org/about/scope
14. Baldwin, T., Lui, M. (2010). *Language Identification: The Long and the Short of the Matter.* NAACL. https://aclanthology.org/N10-1027/
15. Sokolova, M., Lapalme, G. (2009). *A systematic analysis of performance measures for classification tasks.* Information Processing & Management 45(4):427–437. https://doi.org/10.1016/j.ipm.2009.03.002
16. Opitz, J., Burst, S. (2019). *Macro F1 and Macro F1.* https://arxiv.org/abs/1911.03347
17. Opitz, J. (2024). *A Closer Look at Classification Evaluation Metrics and a Critical Reflection of Common Evaluation Practice.* TACL. https://aclanthology.org/2024.tacl-1.46/
18. Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks.* MLSys. https://arxiv.org/abs/2103.03098
19. Dodge, J. et al. (2019). *Show Your Work: Improved Reporting of Experimental Results.* EMNLP. https://arxiv.org/abs/1909.03004
20. Bethard, S. (2022). *We need to talk about random seeds.* https://arxiv.org/abs/2210.13393
21. Dror, R. et al. (2018). *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing.* ACL. https://aclanthology.org/P18-1128/
22. Dietterich, T. G. (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation 10(7). https://doi.org/10.1162/089976698300017197
23. Berg-Kirkpatrick, T., Burkett, D., Klein, D. (2012). *An Empirical Investigation of Statistical Significance in NLP.* EMNLP. https://aclanthology.org/D12-1091/
24. Gorman, K., Bedrick, S. (2019). *We Need to Talk about Standard Splits.* ACL. https://aclanthology.org/P19-1267/
25. Dwork, C. et al. (2015). *The reusable holdout: Preserving validity in adaptive data analysis.* Science 349(6248):636–638. https://www.science.org/doi/10.1126/science.aaa9375
26. Ahuja, S., Gumma, V., Sitaram, S. (2024). *Contamination Report for Multilingual Benchmarks.* https://arxiv.org/abs/2410.16186
27. Gebru, T. et al. (2021). *Datasheets for Datasets.* Communications of the ACM. https://arxiv.org/abs/1803.09010
28. Mitchell, M. et al. (2019). *Model Cards for Model Reporting.* FAT*. https://arxiv.org/abs/1810.03993
29. Freitag, M. et al. (2021). *Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation.* TACL. https://arxiv.org/abs/2104.14478
30. Akhtar, M. et al. (2026). *When AI Benchmarks Plateau: A Systematic Study of Benchmark Saturation.* https://arxiv.org/abs/2602.16763
