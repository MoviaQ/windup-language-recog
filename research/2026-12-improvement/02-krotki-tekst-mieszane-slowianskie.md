# 02 - Krótki tekst, języki mieszane, romanizacja i języki słowiańskie

> Synteza raportów `raw/02-krotki-tekst-i-jezyki-mieszane.md`,
> `raw/w2-01-augmentacja-krotkich-tekstow.md` i `raw/w3-05-slowianskie-polski.md`.

## 1. Krótka odpowiedź

1. **Długość tekstu dominuje nad wszystkim innym, ale zależność nie jest liniowa.**
   Największy spadek jakości jest poniżej ~10 słów. Na 10 znakach dedykowany
   model znakowy (bi-LSTM) ma 91,4% acc@1, fastText dotrenowany 84,1%,
   pretrained 67,7%, a langid.py 53,5% (Toftrup i in., 2021). Nasze 93,30% na
   ≤20 znakach to wynik na prefiksach czystych zdań FLORES, nie na wiadomościach.
2. **Proste n-gramy znakowe wciąż są mocne na krótkim tekście.** Na TweetLID
   n-gramowy model językowy dał 75,0 macro-F1 i pobił 11 z 12 zgłoszeń shared
   tasku; hierarchiczny char-word C2V2L miał 76,2 (Jaech i in., 2016).
3. **Największy pojedynczy zysk daje kontekst poza tekstem.** Dodanie historii
   języków użytkownika i języka interfejsu podniosło macro-F1 z 74,12 do 82,67
   (Balažević i in., 2016) - więcej niż jakakolwiek zmiana samego klasyfikatora
   w tych porównaniach.
4. **Nasza dotychczasowa augmentacja wierszy słownych jest zgodna z literaturą
   i najskuteczniejsza, co zmierzyliśmy.** +2,28 pp na ≤20 znakach bez straty na
   >100 znakach (Exp F). GlotLID v4 robi to inaczej: losowy fragment 5-40 znaków
   z p=0,15 i normalizacja z p=0,15, losowane na nowo w każdej epoce.
5. **Języki mieszane to osobne, wciąż nierozwiązane zadanie.** W DIVERS-Bench
   najlepszy full match to 16,0% (eu-es), większość par ma ~0, a partial match
   ~48-50% - i jest stronniczy w stronę języka dominującego, zwykle angielskiego.
6. **Romanizacja jest nierozwiązana, a syntetyczny test ją zawyża.** Dla 22
   języków Indii: natywnie F1 99,18, zromanizowane najlepszy pipeline 74,72 F1 /
   80,40% acc; ten sam model na syntetycznym teście ma 95,96% acc - o 15,6 pkt
   więcej. Augmentacja wariantami pisowni: 74,7 → 85,4 → 88,2 F1 (Benton 2025).
7. **Dla polskiego: łatwy na pełnym, czystym tekście, kruchy na krótkim bez
   diakrytyków.** Diakrytyki to najsilniejszy pojedynczy sygnał ortograficzny:
   F1 dla 10 znaków rośnie z 49% (bez diakrytyków) do 62% (z), dla 20 znaków
   z 65% do 78%. W polskich tweetach 10,93% wiadomości nie ma diakrytyków.
8. **Najtrudniejsza grupa słowiańska to BCMS (bs/hr/sr).** FastSpell ma 0,370
   dla `bs`, 0,541 dla `hr`, 0,493 dla `sr`, ale **0,983 dla `hbs`**. To nie błąd
   jednego modelu - to granica danych i definicji etykiety.
9. **Czeski/słowacki jest łatwy na gazetach i trudny, gdy zdanie jest poprawne
   w obu językach.** W CHALIS na zdaniach wspólnych OpenLID przypisał 91% do
   czeskiego, GlotLID 83%, fastText 62% - czyli modele systematycznie faworyzują
   lepiej reprezentowany język.
10. **CommonLID nie mówi nic o polskim.** Ma 1 polską linię (czeski 933,
    ukraiński 2, rosyjski 4003). Nasze 95,65% ogółem nie jest dowodem dla
    polskiego.

## 2. Krótki tekst: co realnie działa

**Długość.** Baldwin i Lui (2010) pokazują, że F1 rośnie pseudo-logarytmicznie
z długością, ale dłuższe dokumenty mogą wypadać gorzej, gdy zawierają drugi
język albo tabele liczb. To ważne: „długi" nie zawsze znaczy „łatwy".

**Dane treningowe dopasowane do długości testu.** Największa pojedyncza
obserwacja: trening na 2-sekundowych fragmentach zamiast 3-sekundowych obniżył
EER na 2-sekundowym teście z 10,45 do 9,08 (Dey 2025, mowa). Apple (2019)
ograniczało trening do 50 znaków od początku słowa, bo dłuższe nie dawały zysku,
a test robiło na 10 znakach (łacina) lub 5 (hanzi).

**Architektura znakowa.** Bi-LSTM na znakach, osobna sieć per skrypt, bije
ogólne LID na 10 znakach. Ale ważniejsze: acc@3 wynosiło 96-98%, więc prawie
zawsze poprawna odpowiedź jest w top-3 - to argument za API zwracającym top-k,
nie tylko top-1.

**Wagi słów.** Mean pooling z wagą słów (nasze whole-word ×4) to to samo,
co robi fastText/GlotLID. Nie znalazłem ablacji poolingu dla LID; mean jest
mocnym defaultem z ewidencji ogólnej (SBERT), nie z pomiaru LID.

## 3. Protokół augmentacji - co dokładnie zrobić

### 3.1 Co robią opublikowane przepisy

| Praca | Cięcie | Długość | Granica słowa | Oryginał |
|---|---|---|---|---|
| GlotLID v4 | losowy span | 5-40 znaków, p=0,15 | nieokreślona | 85% linii bez cięcia |
| GlotLID v4 | normalizacja | lowercase, bez interpunkcji/cyfr, p=0,15 | - | losowane co epokę |
| Duvenhage 2017 | prefiks od startu zdania | 15/30/50/100/200 znaków | tak, dociągane do końca słowa | osobne zbiory |
| Apple 2019 | od początku słowa | 50 znaków trening, 10 test | start tak | brak informacji |
| LiteLID | zdania + tokeny słów | do 1 mln słów/etykietę | tokenizacja po spacjach | zdania zostają |
| nasz v23 | losowe 4-16 słów | 30% wierszy, 16-60 znaków | tak (słowa) | 70% pełnych + 30% cropów + wiersze słowne |

**Czego nikt nie porównał:** prefiks vs losowy fragment vs sufiks przy tym samym
budżecie. Nie ma też ablacji granicy słowa dla GlotLID ani ablacji normalizacji
jako augmentacji.

### 3.2 Matryca eksperymentów dla nas (każda komórka = jedna zmiana)

| # | Zmienna | Warianty | Oczekiwany efekt | Kryterium porażki |
|---|---|---|---|---|
| C1 | pozycja cięcia | losowy span (v23) vs prefiks od zdania do granicy słowa, ten sam udział 30% | +0,5-1,5 pp na ≤20 | <+0,5 pp lub >0,2 pp straty na >100 |
| C2 | udział wierszy słownych | 1,0 (v23) vs 0,5 | połowa kosztu, większość zysku | 0,5 gorsze o >0,3 pp na ≤20 |
| C3 | normalizacja | v23 vs + lowercase/bez interpunkcji i cyfr p=0,15 | +0,3-0,8 pp na ≤20 | <+0,3 pp lub ECE gorsze o >0,01 |
| C4 | udział cropów | 30% vs 15% | 15% prawie tak samo dobre | różnica <0,2 pp → zostaje 15% |
| C5 | cap częstości słów | losowo vs słowa >1000 wystąpień odrzucane z 50% | +0,2-0,5 pp na ≤20 | <+0,2 pp przy 2 seedach |

Zasady: 2 seedy dla efektów <0,3 pp; guard na >100 znaków; metryki per
przedział (≤5, 6-10, 11-20, 21-50, 51-100, >100) oraz pokrycie/precyzja/ECE po
akceptacji. Koszt: ~10 runów ≈ 15-20 h na 12-rdzeniowym M2 Pro plus ewaluacja.
Kolejność: C1 i C4 najpierw (ten sam budżet danych), potem C3.

## 4. Języki mieszane i code-switching

**Skala problemu.** DIVERS-Bench: full match najlepszy 16,0% (OpenLID, eu-es),
dla en-hi ConLID 0,4%. Burchell i in. (2024) mierzą exact match: 0,93 na FLORES,
ale 0,02-0,42 na zbiorach code-switched; dla tr-en 0,0665 (MultiLID) i 0,0213
(OpenLID). OpenLID zwracał pustą predykcję dla 12% zdań hiszpańsko-angielskich.

**Dlaczego progi nie wystarczą.** Próg pewności obniża FPR, ale nie wykrywa
drugiego języka - po prostu się wycofuje. Nasze `und` może pełnić dokładnie tę
rolę: wyglądać bezpiecznie, ale nie odpowiadać na pytanie „czy tekst jest
mieszany?". Trzeba osobno mierzyć abstencję i detekcję.

**Co działa częściowo.**
- MaskLID: iteracyjne maskowanie słów dominującego języka i ponowne LID.
  Tr-en: 91/333 (27%) zamiast 4/333; ne-en 22/712; eu-es 43/440. Względnie
  5-22×, absolutnie nadal słabo.
- ILP4LID: zamiana zachłannego przypisania na program całkowitoliczbowy.
  Średni exact match 0,54 → 0,71; assigns 97% słów zamiast 77%.
- Word-level scores GlotLID są niewiarygodne: średnia pewność złotej etykiety
  0,31 na słowie vs 0,98 na zdaniu.
- CMX: trening na syntetycznych mikstach z korpusów monolingwalnych (2 mln
  przykładów, 100 języków) + ograniczenia globalne - sensowny kierunek,
  ale nasz model jest jednoetykietowy.

**Metryki:** exact match, Hamming loss, macro-FPR (Burchell i in. 2024);
full match / partial match / most frequent language (DIVERS-Bench). Nie
precision/recall per klasa - w multi-label mylą.

**Rekomendacja:** najpierw tryb „top-k z progami + iteracyjne maskowanie"
bez retreningu (2-3 dni), z pomiarem FM/PM na małym ręcznym zbiorze. Osobna
głowa span/word-level dopiero, gdy dane pokażą, że użytkownicy tego potrzebują.

## 5. Romanizacja i transliteracja

| System | Native | Romanized |
|---|---|---|
| IndicLID / najlepszy pipeline | F1 99,18 / acc 98,62 | F1 74,72 / acc 80,40 |
| Ten sam model, syntetyczny test romanizowany | - | acc 95,96 (zawyżenie o 15,6 pkt) |
| fastText + syntetyczna wariancja pisowni (Benton 2025) | - | F1 85,4 |
| + zebrany tekst GlotCC | - | F1 88,2 |

Wniosek: liczy się **wariancja pisowni**, nie jedna deterministyczna
transliteracja. Najlepszy przepis: generuj top-k romanizacji (pair n-gram),
próbkuj, trenuj na wariantach. Dla nas: dotyczy hindi/urdu/bengalskiego itd.
zapisywanych łacinką - to luka produktowa, nie tylko modelowa. Uwaga na
konfuzję hi-Latn z angielskim.

## 6. Słowiańskie i polski

**Polski.**
- Na FLORES OpenLID ma F1 0,9956 / FPR 0,0045, NLLB 0,9849 / 0,0153. To łatwy
  przypadek.
- Fleksja: PoliMorf ma 44 tys. leksemów, 4 mln form, 6,5 mln interpretacji.
  To argument za cechami znakowymi/sufiksowymi, przeciw słownikowym.
- Diakrytyki (`ą ć ę ł ń ś ź ż`) są wysoce dyskryminacyjne. Ich usunięcie
  kosztowało czeski/słowacki 8-18 pkt F1 w fastText/OpenLID/GlotLID i 23-35 pkt
  w GCLD3 (CHALIS). Dla polskiego analogicznego pomiaru nie ma - to luka.
- Mieszanie PL-EN jest normą: w korpusie 60 tys. słów z Facebooka 370
  przełączeń, 82% wewnątrzzdaniowych.
- Kaszubski, śląski, rusiński nie mają etykiet - ich tekst trafi do polskiego.
  Dla routingu może być OK, ale trzeba to udokumentować.

**BCMS.** Wszystkie standardy oparte na dialekcie sztokawskim, różnice głównie
leksykalne i ortograficzne. GlotLID v4: bos_Latn 0,9348, hrv_Latn 0,9417,
srp_Latn 0,9521, srp_Cyrl 0,9970. FastSpell: indywidualnie 0,37-0,54, jako
`hbs` 0,983. OpenLID-v3 na Twitterze: precyzja 37,2 dla bs, recall 30,9 dla
sr-Latn. HPLT 3.0: błąd LID dla bośniackiego 66-75%, segmentowo tylko 16%
poprawnie, 58% jako serbski. To niezależny dowód, że to właściwość danych,
nie nasz błąd. Uczciwa opcja: raportować zawsze strict i grouped (`hbs`).

**Czeski/słowacki.** Gazety: 99,9-100% w DSL 2014. Zdania wspólne w CHALIS:
modele wybierają lepiej reprezentowany język. Bez diakrytyków F1 spada do
0,81-0,92.

**Rosyjski/ukraiński/białoruski.** GlotLID v4: ru 0,9257, uk 0,9722, be 0,9980
(różne supporty, to nie ranking). W mowie najgorsza para to BY-UA. Na tokenach
UA-RU GlotLID F1 0,75 vs BERT 0,98.

**Bułgarski/macedoński.** W natywnej cyrylicy praktycznie 100%, po transliteracji
na łacinę F1 0,00 dla fastText/OpenLID/GlotLID (CHALIS). To najostrzejszy
przykład, że skrypt jest częścią zadania.

**Skrypt.** Cecha skryptu pomaga serbskim wariantom (srp_Cyrl 0,997 vs srp_Latn
0,952) i miksom, ale polskiego nie poprawi - polski jest tylko w łacince.
Bramka „top-1 skrypt nieobecny w wejściu" nie złapie Jawi/Pegon, bo ten sam
skrypt obsługuje kilka języków - trzeba mapy dopuszczalnych skryptów per etykieta.

### 6.1 Kolejność działań dla polskiego i Słowian

1. **Diagnostyka bez trenowania (0,5-1 dnia).** Per-język F1, FPR, top-20 par,
   przedziały długości. Kryterium porażki: brak pary z supportem ≥100 i F1 <0,8.
2. **Raport `hbs` grouped obok strict (2 h).**
3. **Stress test diakrytyków (0,5 dnia).** Warianty bez diakrytyków, prefiksy
   10/20 znaków, homoglify; najpierw shingle/near-dup z treningiem.
4. **Progi per język dla polskiego i sąsiadów (0,5-1 dnia).**
5. **Augmentacja: usuwanie diakrytyków + wstawki angielskie (1 trening).**
   Kryterium porażki: <+0,5 pp na pl albo >0,5 pp straty na cz/sk.
6. **Zbiór produktowy 200-300 polskich ticketów (2 adnotatorów, adjudykacja).**
   Przy 200 ticketach połowa CI to 3-6 pp, przy 400 - 2-4 pp. Kryterium:
   α < 0,667 albo <100 polskich przykładów.

## 7. Sprzeczności i luki

- **„Polski łatwy" vs „średni":** OpenLID 0,9956 na FLORES vs GlotLID 0,9726 na
  GlotTeście - inne benchmarki i supporty, nie ranking.
- **GlotLID o krótkim tekście:** README mówi „avoid very short sentences",
  karta v4 mówi „markedly better on short text". Oba mogą być prawdziwe, ale
  brak liczb w przedziałach długości.
- **Kalibracja:** GlotLID deklaruje lepszą kalibrację, SLIDE twierdzi, że
  confidence w LID jest niewiarygodne. Brak ECE dla GlotLID v4.
- **LiteLID:** arXiv 2609.05099 to ILP4LID (Radoła, Crego, Yvon); LiteLID to
  nazwa backbone'u z Dodatku D, nie osobny artykuł. Cytować właściwy tytuł.
- **Luka:** brak porównania prefiks/losowy span/sufiks przy tym samym budżecie.
- **Luka:** brak benchmarku dla 1-9 znaków (CommonLID odrzuca <10).
- **Luka:** brak polskich liczb na krótkich, zaszumionych tekstach i brak
  benchmarku pl/cs/sk. „Polski łatwy" opiera się na FLORES, nie na trudnych parach.

## 8. Źródła (wybrane, sprawdzone)

1. Toftrup i in. *A reproduction of Apple's bi-directional LSTM models for language identification in short strings.* EACL SRW 2021. https://arxiv.org/abs/2102.06282
2. Jaech i in. *Hierarchical Character-Word Models for Language Identification.* SocialNLP 2016. https://aclanthology.org/W16-1704
3. Balažević i in. *Language Detection For Short Text Messages In Social Media.* 2016. https://arxiv.org/abs/1608.08515
4. Baldwin, Lui. *Language Identification: The Long and the Short of the Matter.* NAACL 2010. https://aclanthology.org/N10-1027
5. cisnlp. *GlotLID v4 languages notes.* 2026. https://github.com/cisnlp/GlotLID/blob/main/languages-v4.md
6. Radoła, Crego, Yvon. *Improving Language Identification for Code-Switched Utterances with Integer Linear Programming.* Findings EMNLP 2026. https://arxiv.org/abs/2609.05099
7. Apple ML Research. *Language Identification from Very Short Strings.* 2019. https://machinelearning.apple.com/research/language-identification-from-very-short-strings
8. Burchell i in. *Code-Switched Language Identification is Harder Than You Think.* EACL 2024. https://aclanthology.org/2024.eacl-long.38
9. Kargaran, Yvon, Schütze. *MaskLID.* ACL Short 2024. https://aclanthology.org/2024.acl-short.43
10. Ojo, Kamel, Adelani. *DIVERS-Bench.* 2025. https://arxiv.org/abs/2509.17768
11. Madhani, Khapra, Kunchukuttan. *Bhasha-Abhijnaanam.* ACL Short 2023. https://aclanthology.org/2023.acl-short.71
12. Benton i in. *Improving Informally Romanized Language Identification.* EMNLP 2025. https://aclanthology.org/2025.emnlp-main.117
13. Tichý, Libovický. *CHALIS.* WAC 2026. https://aclanthology.org/2026.wac-1.1.pdf
14. Bañón i in. *FastSpell.* LREC-COLING 2024. https://aclanthology.org/2024.lrec-main.626
15. Fedorova i in. *OpenLID-v3.* VarDial 2026. https://arxiv.org/abs/2602.13139
16. Oepen i in. *HPLT 3.0.* LREC 2026. https://arxiv.org/abs/2511.01066
17. Ort Suarez i in. *CommonLID.* ACL 2026. https://arxiv.org/abs/2601.18026
18. Pańka. *Polish-English Code-Switching in the Language of Polish Facebook Users.* TAPSLA 2021. https://doi.org/10.31261/TAPSLA.7791
19. Ogrodniczuk i in. *Lexical Correction of Polish Twitter Political Data.* LaTeCH-CLfL 2017. https://aclanthology.org/W17-2215
