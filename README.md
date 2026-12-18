# Inteligentny system analizy ruchu drogowego

Aplikacja webowa do analizy ruchu na podstawie obrazu z kamery miejskiej.
Detekcja i śledzenie pojazdów: **YOLO26 + ByteTrack** (Ultralytics).

```
Kamera / nagranie → YOLO26 + ByteTrack → FrameResult → moduły → FastAPI → React
```

## Struktura

| Ścieżka | Co to jest | Właściciel |
|---|---|---|
| `traffic/contracts.py` | **Wspólny kontrakt danych** (`TrackedObject`, `FrameResult`, `Event`). Zmiany ustalamy razem. | wszyscy |
| `traffic/detector.py` | YOLO26 + ByteTrack → `FrameResult` | Oskar |
| `traffic/zones.py` | Konfiguracja kamery i stref, geometria, homografia | wszyscy |
| `traffic/history.py` | Historia położeń, prędkość, przesunięcie | wszyscy |
| `traffic/pipeline.py` | Pętla przetwarzania, tryb nagrania i odtwarzania tracków | wszyscy |
| `traffic/modules/anomalies.py` | 5.1 Jazda pod prąd, blokowanie skrzyżowania, logika rozmyta | Bartosz |
| `traffic/modules/prediction.py` | 5.2 Trajektorie i predykcja | Oskar |
| `traffic/modules/gis.py` | 5.3 Mapa, natężenie, szeregi czasowe | Kamil |
| `traffic/modules/lanes.py` | 5.4 Pasy: liczba pojazdów, kolejka, płynność | Patryk |
| `backend/main.py` | API REST + WebSocket + podgląd MJPEG | wszyscy |
| `config/cameras/*.json` | Kamery: źródło, lokalizacja, strefy (współrzędne 0..1) | wszyscy |
| `tools/run_video.py` | CLI do przetwarzania nagrań | wszyscy |
| `tools/record_stream.py`, `tools/zones_preview.py`, `tools/check_zones.py`, `tools/check_cameras.py`, `tools/audit_analysis.py` | Nagrywanie kamer, podgląd stref i torów, sprawdzanie stref, test kamer, audyt jakości analizy | wszyscy |
| `traffic/counting.py` | Zliczanie pojazdów odporne na błędy trackera (GIS, pasy) | Kamil, Patryk |
| `traffic/stats_store.py` | Zgromadzone wyniki: zapis statystyk sesji do `data/stats/`, historia z wyborem zakresu | Kamil |
| `tools/manual_count.py`, `tools/verify_counts.py` | Weryfikacja z obserwacją: ręczne liczenie i porównanie z systemem, test jazdy pod prąd | wszyscy |
| `Dockerfile`, `docker-compose.yml` | Uruchomienie całego systemu w kontenerze | wszyscy |
| `tools/export_onnx.py` | Eksport modeli do ONNX (~2x szybsza analiza na CPU) | Oskar |
| `tools/build_dataset.py`, `tools/review_classes.py`, `tools/train_model.py` | Zbiór uczący z naszych kamer, przegląd klas, dotrenowanie i porównanie YOLO26 | Oskar |
| `.github/workflows/ci.yml` | GitHub Actions: testy, lint, build frontendu i obrazu Dockera przy każdej zmianie | wszyscy |

Każdy moduł ma wersję bazową, która już działa (testy w `tests/`). Właściciel rozwija ją dalej;
opis „Do rozwinięcia” znajduje się na początku każdego pliku.

## Uruchomienie w Dockerze

Wymaga Docker Desktop (Windows/macOS) albo Docker Engine (Linux):

```powershell
docker compose up --build
```

Potem otwórz http://localhost:8000. Obraz zawiera zbudowany frontend, backend i wagi YOLO26n/26s
(PyTorch CPU). Katalogi `data/` (nagrania, tracki, historia statystyk) i `config/cameras/` są montowane
z dysku, więc wyniki i zmiany stref zostają po zatrzymaniu kontenera.

## Instalacja (Windows, CPU)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

Wagi `yolo26n.pt` pobierają się automatycznie przy pierwszym uruchomieniu.

**Szybciej (zalecane):** eksport modeli do ONNX – analiza na CPU ok. 2x szybsza, wyniki identyczne.
Detektor sam wybiera plik `.onnx` leżący obok wag `.pt` (o ile jest nowszy od nich), a GUI pokazuje
przy modelu „· ONNX”. Obraz Dockera robi to przy budowaniu.

```powershell
.venv\Scripts\python tools\export_onnx.py
```

Klatki referencyjne kamer (`config/cameras/*.jpg`) nie są w repozytorium – to kadry z cudzych transmisji.
Po sklonowaniu otwórz Edytor stref i kliknij „Nowa klatka ze źródła” (albo `POST /api/cameras/{id}/snapshot`).

## Użycie

Przetworzenie nagrania (zapisuje tracki i nagranie z nałożonymi wynikami):

```powershell
.venv\Scripts\python tools\run_video.py --camera config\cameras\example.json --source data\videos\nagranie.mp4 --tracks-out data\out\nagranie.tracks.jsonl --video-out data\out\nagranie.annotated.mp4
```

**Praca nad modułem bez YOLO:** raz przetwórz nagranie do `tracks.jsonl`, potem odtwarzaj same tracki.
To trwa sekundy zamiast minut:

```powershell
.venv\Scripts\python tools\run_video.py --camera config\cameras\example.json --replay data\out\nagranie.tracks.jsonl
```

Backend:

```powershell
.venv\Scripts\python -m uvicorn backend.main:app --reload
```

Dokumentacja API: http://localhost:8000/docs

Testy:

```powershell
.venv\Scripts\python -m pytest
```

## Interfejs (GUI)

Frontend w React (Vite) leży w katalogu `frontend/`. Potrzebny jest Node.js 20 lub nowszy.

Ma trzy zakładki:

- **Analiza**: wybór źródła (transmisja na żywo, nagranie albo zapisane tracki), start i stop analizy,
  podgląd z ramkami, trajektoriami i predykcją, liczniki, zdarzenia z poziomem zagrożenia
  oraz statystyki pasów.
- **Mapa i statystyki**: mapa kamer (Leaflet + OpenStreetMap) z kolorem natężenia,
  wykres bieżącej sesji (Chart.js) i **historia natężenia**: zgromadzone wyniki wszystkich sesji kamery
  z wyborem zakresu (ostatnia godzina … 30 dni albo własny od–do) i przedziału (1 min … 1 doba),
  wykres w czasie zegarowym, tabela przedziałów, podsumowanie (suma, średnia na godzinę, szczyt, klasy)
  i tabela pasów. Statystyki każdej sesji zapisują się co 30 s do `data/stats/<kamera>/<sesja>.json`
  i przetrwają restart serwera (API: `GET /api/cameras/{id}/history?hours=24&bin_s=900`).
- Zdarzenia: nowe zdarzenie pokazuje powiadomienie w rogu ekranu w kolorze poziomu zagrożenia.
  Do oceny zagrożenia liczą się pojazdy w otoczeniu zdarzenia (30% szerokości kadru), nie w całym kadrze.
- Pasy: karty pasów i wykres **porównania pasów** w oknie 5 min / 15 min / 1 h / cała sesja
  (pojazdy i płynność, w podpowiedzi średnia kolejka). Pojazd zalicza się do pasu dopiero wtedy, gdy przejedzie
  nim w kierunku pasu co najmniej 40/1280 szerokości kadru. Pojazdy, które tylko zahaczają o krawędź pasu albo
  na nim stoją, nie są liczone.
- Udogodnienia: eksport danych do CSV (format Excela: średnik, przecinek dziesiętny), wskaźnik wydajności
  (klatki/s i odrzucone klatki), pasek „brak połączenia z serwerem” z ponowieniem i powrotem do trwającej
  sesji, ostrzeżenie przed utratą niezapisanych zmian stref i kalibracji. Wybrana zakładka, źródło, model
  i co którą klatkę analizować są zapamiętywane w przeglądarce.
- **Edytor stref**: rysowanie wielokątów myszką, przeciąganie i dodawanie wierzchołków,
  ustawianie kierunku strzałką, typ, nazwa i lokalizacja kamery. Pobiera nową klatkę ze źródła
  i zapisuje do `config/cameras/<id>.json`.

**Uruchomienie jedną komendą** (backend serwuje zbudowany frontend):

```powershell
cd frontend; npm install; npm run build; cd ..
.venv\Scripts\python -m uvicorn backend.main:app --port 8000
```

Potem otwórz http://localhost:8000.

**Praca nad frontendem** (z automatycznym przeładowaniem). Najpierw backend jak wyżej, a w drugim terminalu:

```powershell
cd frontend; npm run dev
```

Potem otwórz http://localhost:5173. Zapytania `/api` i `/ws` są przekierowywane na :8000.

## Wydajność na CPU

**ONNX Runtime (`tools/export_onnx.py`)** – pomiar 18.12.2026 na 75 klatkach (co 2.) z końcówek nagrań,
YOLO26n + ByteTrack, liczba detekcji identyczna:

| kamera | PyTorch | ONNX Runtime | OpenVINO (dynamiczne wejście) |
|---|---|---|---|
| Shibuya (cały kadr) | 9,2 kl/s | **17,7 kl/s** | 4,1 kl/s |
| Shibuya, model dotrenowany | 6,9 kl/s | **18,9 kl/s** | 4,5 kl/s |
| Fresno (wycinek stref) | 14,2 kl/s | **34,3 kl/s** | 9,4 kl/s |

OpenVINO przy zmiennym rozmiarze wejścia (wycinek stref zależy od kamery) kompiluje model na nowo
i jest wolniejsze, dlatego zostało odrzucone. Na żywo (Shibuya, co 2. klatka, model dotrenowany, ONNX)
analiza nadąża: ok. 15 kl/s, odrzucone 2% klatek.


- `--model yolo26n.pt` (najszybszy) lub `yolo26s.pt` (dokładniejszy).
- `--stride 2` lub `3`: przetwarza co 2. lub 3. klatkę. ByteTrack radzi sobie z tym dobrze.
- `--imgsz 480`: mniejsza rozdzielczość wejścia daje szybsze działanie, ale słabiej wykrywa małe obiekty.
Pomiar na laptopie z i5-10210U (YOLO26n + ByteTrack, bez nagrywania wyniku):

| Wariant | kl/s |
|---|---|
| PyTorch CPU, `imgsz 640` | 8,2 |
| PyTorch CPU, `imgsz 480` | 11,7 |
| OpenVINO, `imgsz 640` | 4,0 (na tym sprzęcie wolniej, nie warto) |

Na mocniejszym CPU lub z kartą NVIDIA (`device=cuda:0`) wyniki będą wyraźnie lepsze.
Do analizy na żywo wystarczy ~5–10 kl/s, więc `--stride 2` lub `3` w zupełności wystarczy.

**Analiza tylko obszaru stref** (domyślnie włączona): YOLO dostaje prostokąt obejmujący strefy kamery
(z marginesem 6%), a rozmiar wejścia maleje proporcjonalnie, więc pojazdy mają tyle samo pikseli co przy
całym kadrze. Wyłączenie: `"crop_to_zones": false` w konfiguracji kamery. Pomiar (300 klatek, YOLO26n):

| Kamera | Cały kadr | Obszar stref | Detekcje w strefach |
|---|---|---|---|
| Fresno (48% kadru) | 9,5 kl/s | 13,1 kl/s | 945 → 913 (−3%) |
| Kauai (39% kadru) | 9,6 kl/s | 13,5 kl/s | 241 → 241 |

Shibuya i Springboro mają strefy na prawie cały kadr – tam analizowany jest cały obraz.
Pojazdy poza obszarem stref nie są liczone także w statystykach GIS.

**Wznawianie transmisji**: zerwana transmisja na żywo (wygasły adres YouTube, przerwa w sieci) jest
wznawiana automatycznie (po 2, 5, 10, 30, 60 s), z zachowaniem stanu modułów i ciągłego czasu.
Sesja kończy się błędem dopiero po 10 nieudanych próbach z rzędu. Liczba wznowień: pole `reconnects`
w `GET /api/sessions/{id}`.

Optymalizacje potoku na żywo (18.12.2026, wyniki analizy bez zmian – sprawdzone odtworzeniem tracków
trzech kamer, identyczne zdarzenia i liczniki):

- **Odczyt obrazu w osobnym wątku** (`iter_frames`): YOLO nie czeka na dekoder ani na sieć/HLS.
  Na żywo, gdy analiza nie nadąża, starsze klatki są odrzucane i bierzemy zawsze najnowszą –
  analiza zostaje w czasie rzeczywistym zamiast narastającego opóźnienia (`frames_dropped` w stanie sesji).
  Nagrania są czytane klatka w klatkę jak dotąd. Pomijane przez `stride` klatki są tylko dekodowane (`grab`).
- **Podgląd MJPEG tylko dla widzów**: bez otwartego podglądu nie rysujemy i nie kodujemy JPEG
  (~15 ms na klatkę 720p). Strumień jest generatorem asynchronicznym, więc nie blokuje wątku na widza.
- **Rysowanie**: warstwa stref liczona raz na kamerę (10,9 → 6,5 ms), bez serializacji
  stanu modułów w każdej klatce.
- **Moduły**: predykcja buduje listy trajektorii dopiero na żądanie API (2,3 → 1,0 ms na klatkę;
  odtworzenie 10 min Shibuyi: 35 → 9 s).
- Podgląd pokazuje dokładnie to, co widziały moduły (bez obiektów ze stref `ignore`).

Pomiar całego potoku (Shibuya 720p, YOLO26n `imgsz 640`, `stride 2`, 150 klatek; w tle działała
druga analiza na żywo, więc liczby są niższe niż na wolnym CPU – porównanie naprzemienne, 2 przebiegi):

| Wariant | kl/s |
|---|---|
| przed zmianami (podgląd zawsze kodowany) | 4,6 / 5,9 |
| po zmianach, podgląd otwarty | 5,5 / 6,6 |
| po zmianach, bez podglądu | 6,6 / 6,7 |

Liczba wątków PyTorch (`--threads`, domyślnie 7 z Ultralytics): 4 i 6 wątków dały wyniki w granicach
szumu pomiaru (4,4–7,2 kl/s), więc domyślne ustawienie zostaje.

## Kamery

Publiczne transmisje na żywo z YouTube. W `source` wystarczy wpisać link do transmisji,
a pipeline sam zamienia go na strumień (`traffic/sources.py`, yt-dlp).
Wszystkie sprawdzone 18.12.2026: działają w 720p, a YOLO26 wykrywa na nich pojazdy.

| Plik w `config/cameras/` | Miejsce | Do czego najlepsza |
|---|---|---|
| `springboro_741_73` | Springboro, Ohio, USA – miejska kamera drogowa | pasy (widok z góry, oznakowanie pasów) |
| `springboro_741_lytle` | Springboro, Ohio, USA | pasy, druga lokalizacja |
| `jackson_town_square` | Jackson Hole, Wyoming, USA | skrzyżowanie w centrum, blokowanie, ogólna demonstracja |
| `halifax_armdale` | Halifax, Kanada – rondo z wysoka | trajektorie, predykcja, jazda pod prąd (pojazdy małe → yolo26s / imgsz 960) |
| `shibuya_crossing` | Tokio – Shibuya Crossing | duży ruch, autobusy; dzień, gdy w Polsce noc/rano |
| `fresno_intersection` | Fresno, Kalifornia, USA | kolejki przed sygnalizatorem |
| `lihue_kaumualii` | Kauai, Hawaje, USA | droga główna z pasami do skrętu |
| `coldwater_4corners` | Coldwater, Michigan, USA | skrzyżowanie w centrum miasta |

Obok każdej konfiguracji leży `<id>.jpg`, czyli klatka referencyjna do rysowania stref.
`example.json` to szablon nowej kamery: ma `"hidden": true`, więc nie pojawia się w GUI ani w `check_cameras.py` (skopiuj go i usuń to pole).
Strefy ma każda kamera (podgląd wszystkich: `data/out/strefy_wszystkie_kamery.jpg`).
Wyznaczono je z kilkuminutowych nagrań (18.12.2026): tory pojazdów nałożone na klatkę pokazują,
gdzie i w którą stronę faktycznie się jeździ. Potem każdą konfigurację sprawdzono odtworzeniem
(`tools\check_zones.py`): na zwykłym ruchu 0 alarmów, na nagraniu odtworzonym od końca – alarmy jazdy pod prąd.

| Kamera | Strefy | Pewność |
|---|---|---|
| `springboro_741_73` | pole skrzyżowania (bez linii zatrzymania wlotu NW), 3 pasy z kierunkiem, 2 wloty | sprawdzone, 0 fałszywych alarmów |
| `shibuya_crossing` | pole skrzyżowania, wloty i wyloty wszystkich 5 ramion – 8 pasów z kierunkiem (ruch lewostronny), ignore: telebim, plac przy stacji | sprawdzone na 25 min ruchu; ramię wschodnie ginie za drzewem, więc ma mało danych |
| `lihue_kaumualii` | 2 jezdnie z kierunkiem, ignore: reklama, pasek, widżet pogody | sprawdzone; skrzyżowanie poza kadrem |
| `fresno_intersection` | pole skrzyżowania, 3 pasy z kierunkiem, ignore: logo, zegar, napis u góry | sprawdzone |
| `jackson_town_square` | pole skrzyżowania, 5 pasów z kierunkiem (wlot i wylot zachodni, wschodni, wlot południowy), 2 bez, ignore: napis u góry | sprawdzone, ale mało ruchu nocą |
| `halifax_armdale` | rondo + 8 sektorów pierścienia (kierunek przeciwny do wskazówek zegara), ignore: napisy | **z geometrii, niesprawdzone** – nocą YOLO nie widzi aut z tej wysokości |
| `coldwater_4corners` | pole skrzyżowania, 4 ramiona bez kierunku, ignore: logo | za mało danych na kierunki (deszcz, odblaski); ramię N bez ani jednego toru |
| `springboro_741_lytle` | 3 strefy tylko do liczenia | za mało danych (6 aut w 5 min) |

Trzy ostatnie warto poprawić po nagraniu w dzień:
`tools\record_stream.py` → `tools\run_video.py --tracks-out` → `tools\zones_preview.py --tracks ... --grid` →
narysuj w GUI (Edytor stref) → `tools\check_zones.py`.
Strefa z kierunkiem musi być na tyle długa, żeby pojazd był w niej ponad 1 s – w krótkich strefach
(np. `W_OUT`, `N_IN` w Shibuyi) szybki pojazd jadący pod prąd może nie zostać wykryty.

Kamery w USA najlepiej nagrywać po 15:00 czasu polskiego (tam jest wtedy dzień).
W Tokio dzień trwa mniej więcej od północy do 9:00 czasu polskiego.

**Nagrywanie klipów do weryfikacji** (stałe nagrania pozwalają porównywać wyniki):

```powershell
.venv\Scripts\python tools\record_stream.py --camera config\cameras\springboro_741_73.json --seconds 300
```

Nowa klatka referencyjna:

```powershell
.venv\Scripts\python tools\record_stream.py --camera config\cameras\springboro_741_73.json --snapshot
```

Transmisje należą do ich właścicieli. Nagrań używamy tylko do analizy w projekcie i nie publikujemy ich.

**Uwaga przy analizie na żywo:** na słabym CPU analiza nie nadąża za strumieniem 30 kl/s.
Czasy zdarzeń są poprawne, bo pochodzą ze znaczników czasu strumienia, ale wyniki coraz bardziej
opóźniają się względem rzeczywistości. Pomaga `--stride 5` lub większy.

## Jakość analizy (audyt 18.12.2026)

Pomiar na nagraniach wszystkich kamer: `tools\audit_analysis.py --camera ... --tracks ...`.

| Co | Przed poprawkami | Po | Jak |
|---|---|---|---|
| Zliczanie pojazdów (GIS, pasy) | ~2× za dużo (liczone ID trackera) | ~+10% na Kauai wobec przekroczeń linii (Shibuya 10 min: 844 → 373) | `traffic/counting.py`: pojazd liczy się po ≥1 s obserwacji, zgubiony i podjęty pod nowym ID jest sklejany |
| Tory < 0.5 s | 30–44% | 16–24% (Shibuya, Kauai, Fresno) | detektor `conf=0.1` + `config/bytetrack_traffic.yaml` (słabe detekcje podtrzymują tory, nowy tor od 0.35) |
| Pojazd rozbity na kilka ID | 10–27% | 16–21% w trackerze; licznik skleja większość | jw. + sklejanie w `counting.py` |
| Fałszywe pojazdy na nakładkach | logo Harleya jako motocykle (Kauai), logo i zegar (Fresno) | 0 | strefy typu `ignore` – detekcje w nich są odrzucane przed analizą |
| Poziom natężenia na mapie | na ruchliwych kamerach zawsze „duże” | progi `traffic_levels` [pojazdów/min] w konfiguracji kamery | skalibrowane: Shibuya (30, 60), Kauai (20, 40), Fresno (20, 45); pozostałe – domyślne (10, 25), GUI to zaznacza |
| Predykcja trajektorii (1.5 s) | – | błąd 3–4× mniejszy niż „pojazd stoi” | bez zmian – działa poprawnie |

Znane ograniczenia:
* **autobus ↔ ciężarówka**: w Shibuyi ciężarówki reklamowe są zwykle rozpoznawane jako autobusy (YOLO26n i 26s,
  model COCO). Do raportów lepiej łączyć je jako „pojazdy ciężkie”; poprawa wymaga dotrenowania modelu.
* progi kamer w USA skalibrować na nagraniach w dzień (dane z 18.12 są nocne),
* przy `conf=0.1` analiza jest ~10% wolniejsza (7.6 zamiast 8.5 kl/s na i5-10210U).

## Weryfikacja z obserwacją

Specyfikacja (rozdz. 6) wymaga sprawdzenia wyników na wybranych nagraniach z rzeczywistym ruchem.

1. **Ręczne liczenie** – osoba ogląda nagranie ze strefami i naciska klawisz 1–9 przy każdym pojeździe
   na danym pasie (0 – pojazd poza pasami); wynik trafia do CSV:

   ```powershell
   .venv\Scripts\python tools\manual_count.py --camera config\cameras\lihue_kaumualii.json --video data\videos\lihue_kaumualii_20261218.mp4 --duration 300 --out data\ground_truth\lihue_5min.csv
   ```

2. **Porównanie z systemem** (ogółem i na pasach, błąd sumy i MAE na minutę) oraz test jazdy pod prąd
   – nagranie odtworzone wstecz, gdzie każdy pojazd jedzie pod prąd:

   ```powershell
   .venv\Scripts\python tools\verify_counts.py --camera config\cameras\lihue_kaumualii.json --tracks data\out\lihue_kaumualii_20261218.v2.tracks.jsonl --truth data\ground_truth\lihue_5min.csv --wrong-way
   ```

Wyniki testu jazdy pod prąd (18.12.2026, `--wrong-way`): na zwykłych nagraniach 0 fałszywych alarmów
we wszystkich kamerach; po odwróceniu nagrania zdarzenia w strefach z ruchem, np. Kauai: 87 i 59,
Fresno: 22, 26 i 4. Ręczne liczenie (2–3 fragmenty po 5 min) – do wykonania przez zespół;
wyniki wpisujemy do tabeli poniżej.

| Kamera, fragment | Człowiek | System | Różnica |
|---|---|---|---|
| _do uzupełnienia_ | | | |

### Błąd pomiarów względem odniesienia (18.12.2026)

Zanim zespół policzy pojazdy ręcznie, zrobiono pomiar względem odniesienia oznaczonego wzrokowo przez model AI
(`tools/eval_groundtruth.py`). Do oznaczania użyto obrazów szczelinowych (czas × linia) i klatek.
Niepewność odniesienia to ok. ±2–3 pojazdy na fragment. Odniesienie
(`data/ground_truth/`) jest lokalne, bo pochodzi z cudzych transmisji. Uruchomienie:
`tools/run_video.py ... --stride 2 --tracks-out <plik>`, potem
`tools/eval_measurement.py --camera <json> --truth <prefiks> --tracks v2=<plik>`.

| Pomiar (model dotrenowany v2) | Kauai 108–288 s (89 pojazdów) | Shibuya 421–536 s (63 pojazdy) |
|---|---|---|
| Przejazdy przez linie: błąd sumy | **−4,5%** | **−14,3%** |
| Wykryte pojazdy (czułość) / fałszywe | 95,5% / 0 | 84,1% / 1 |
| Licznik pasów w GUI: błąd sumy | +9,0% | −15,9% |
| Trafność klasy pojazdu | 100% (same osobowe) | 96,2% |
| Relacje wlot → wylot (OD) | – | 71% wszystkich, 100% ustalonych |
| Skala km/h i kolejek (okres pasów zebry) | – (brak kalibracji) | 0,0% średnio, maks. 5,7% |

Dla porównania model COCO na Shibuyi gubił połowę pojazdów (−50,8%, OD 7%). Model v1 dawał −17,5% na Shibuyi
i −7,9% na Kauai. Największe braki w Shibuyi są na wlocie S_IN i wylocie W_OUT przy dolnej krawędzi kadru. Pojazdy
są tam zasłonięte i przecięte krawędzią obrazu. Chwilowa prędkość pojedynczego pojazdu (okno 1 s) ma szum
o medianie 8% (ok. 1 km/h). Średnie prędkości pasa są dokładniejsze.

## Dotrenowanie modelu na naszych kamerach

Model COCO nie zna naszych ujęć (widok z góry, noc, deszcz, nakładki) i ma klasy niedopasowane do analizy
ruchu. Przegląd 610 wycinków na nagraniach z 18.12.2026 pokazał, że:

* w COCO **pickup = „truck”** – na kamerach w USA prawie każda „ciężarówka” to pickup albo SUV,
* w Shibuyi „ciężarówki” to w większości busy i minivany, a prawdziwe ciężarówki reklamowe są brane za autobusy,
* ~60 „autobusów” to fałszywe wykrycia: barierka wiaduktu i wiata przystanku w Shibuyi.

Dlatego klasy w naszym modelu znaczą: **car** – samochody osobowe z pickupami, SUV-ami, busami i vanami;
**truck** – ciężarówki i furgony; **bus** – autobusy; **motorcycle** – jednoślady.

Proces (wszystko lokalnie, zbiór w `data/dataset/` nie trafia do repozytorium – to kadry z cudzych transmisji):

```powershell
# 1. klatki z nagrań wszystkich kamer + etykiety z dużego modelu (YOLO26x, 1280 px), strefy ignore zamalowane
.venv\Scripts\python tools\build_dataset.py --out data\dataset\traffic_v1 --per-video 50
# 2. przegląd klas: montaże wycinków, poprawki w CSV (id,klasa), zastosowanie
.venv\Scripts\python tools\review_classes.py montage --dataset data\dataset\traffic_v1
.venv\Scripts\python tools\review_classes.py apply --dataset data\dataset\traffic_v1 --fixes poprawki.csv
# 3. uczenie YOLO26n (CPU, ~4 min/epokę) i porównanie z modelem bazowym
.venv\Scripts\python tools\train_model.py train --data data\dataset\traffic_v1\data.yaml --epochs 40
.venv\Scripts\python tools\train_model.py compare --data data\dataset\traffic_v1\data.yaml
```

**Wynik (18.12.2026, 40 epok na CPU, 315 klatek uczących / 135 walidacyjnych z końcówek nagrań):**

| model | mAP50 | mAP50-95 | car | bus | truck |
|---|---|---|---|---|---|
| YOLO26n bazowy (COCO) | 0,380 | 0,301 | 0,36 | 0,45 | 0,12 |
| YOLO26n dotrenowany | **0,555** | **0,438** | 0,63 | 0,73 | 0,39 |

(mAP50-95 dla klas). Na 60 s końcówek nagrań, których model nie widział:

| kamera | krótkie tory < 0,5 s: bazowy → dotrenowany | pojazdy | uwagi |
|---|---|---|---|
| Shibuya | 12% → 8% | 46 → 42 | rozpoznaje ciężarówki reklamowe, mniej „autobusów” |
| Kauai | 18% → 8% | 43 → 45 | |
| Jackson | 5% → 0% | 18 → 18 | pickup nie jest już „truck/motorcycle” |
| Fresno | 34% → 19% | 50 → 56 | |

Szybkość bez zmian (ta sama architektura). Dotrenowany model ma własne progi trackera
(`config/bytetrack_yolo26n_traffic.yaml`, wybierane po nazwie modelu) – z progami modelu COCO
zakładał za dużo krótkich torów. **Ograniczenia:** etykiety walidacyjne pochodzą z YOLO26x
poprawionego ręcznie, a nie z pełnego ręcznego oznaczenia; motocykli w zbiorze prawie nie ma
(1 przykład), więc model ich praktycznie nie wykrywa; noc i deszcz są reprezentowane słabo.
Rzeczywistą poprawę liczenia trzeba potwierdzić ręcznym liczeniem (`tools/manual_count.py`).

**Model v2 (18.12.2026)** – obecny `models/yolo26n_traffic.pt` z trackerem `config/bytetrack_yolo26n_traffic.yaml`.
Poprzednia wersja to `models/yolo26n_traffic_v1.pt` z `config/bytetrack_yolo26n_traffic_v1.yaml`.
Do zbioru v1 doszło 288 klatek:
* z transmisji na żywo (`tools/grab_frames.py`): noc, mgła, świt, dzień,
* z nagrań (`tools/extend_dataset.py`), wybrane tam, gdzie są ciężarówki i autobusy; bez klatek walidacyjnych v1
  i ich sąsiedztwa.

Klasy przejrzano ręcznie (407 wycinków). Usunięto fałszywe „autobusy” z barierki wiaduktu i wiaty w Shibuyi.
Uczenie zaczęło się od wag v1 i trwało 40 epok, ok. 3 h na CPU:
`tools/train_model.py train --base models/yolo26n_traffic.pt --out models/yolo26n_traffic_v2.pt --hsv-v 0.6 --cos-lr --close-mosaic 8`. Potem v1 przemianowano na `_v1`, a v2 na `yolo26n_traffic.pt`.

| model (walidacja v1, 135 klatek) | mAP50 | mAP50-95 | car | bus | truck | błąd liczby pojazdów na klatkę |
|---|---|---|---|---|---|---|
| v1 | 0,555 | 0,438 | 0,63 | 0,73 | 0,39 | 19,8% |
| v2 | **0,650** | **0,522** | 0,66 | 0,84 | 0,59 | **17,6%** |

Wyniki v2:
* Na 60 s końcówek (`tools/eval_tracking.py`) krótkich torów jest 9,6% zamiast 14,6%, a pojazdów 169 zamiast 166.
  We Fresno krótkich torów jest 13% zamiast 22%.
* Na klatkach z transmisji o innej porze dnia błąd liczby pojazdów spadł z 46% do 20%.
* Na odniesieniu (sekcja „Weryfikacja z obserwacją”) przejazdy w Shibuyi mają błąd −14,3% (v1: −17,5%),
  a w Kauai −4,5% (v1: −7,9%).

Szybkość jest taka sama jak v1. Motocykli w danych nadal prawie nie ma.

Wynik trafia do `models/yolo26n_traffic.pt` i pojawia się w GUI na liście modeli
(„YOLO26n dotrenowany na naszych kamerach”). Detektor wybiera klasy po nazwie, więc działa zarówno
z modelem COCO, jak i z naszym 4-klasowym.

## Konfiguracja stref

Wielokąty w `config/cameras/<id>.json` mają współrzędne znormalizowane (x/szerokość, y/wysokość).

- `lane`: pas ruchu. `direction` [dx, dy] to dozwolony kierunek w kadrze; na jego podstawie wykrywana jest jazda pod prąd.
- `direction`: strefa z kierunkiem, która nie jest pasem.
- `intersection_box`: pole skrzyżowania; wykrywa długi postój.
- `ignore`: obszar wykluczony z analizy (logo, zegar, reklama, droga poza skrzyżowaniem) – wykrycia w nim są odrzucane.
- `traffic_levels` (opcjonalnie, w kamerze): progi natężenia [pojazdów/min] dla mapy, np. `[30, 60]`.
- `lane.role` (opcjonalnie): `in` / `out` / `both` – rola pasa w macierzy relacji. Domyślnie z nazwy:
  `…_IN` (też `W_IN_2`) = wlot, `…_OUT` = wylot, inne (np. `N`, `R_NE`) = ramię dwukierunkowe.
- `homography` (opcjonalnie): ≥4 pary punktów obraz ↔ (lat, lon) – ustawiane w zakładce **Kalibracja**.

## Macierz relacji wlot → wylot

Moduł `od` (`traffic/modules/od.py`) ustala dla każdego pojazdu, z którego wlotu na który wylot przejechał:
wlot = pierwszy pas o roli wlotu na jego trasie, wylot = ostatni pas o roli wylotu (inny niż wlot).
W środku skrzyżowania tor często się urywa (piesi, inne pojazdy zasłaniają auto), więc przejazd z samym
wlotem i przejazd z samym wylotem, który zaczął się do 10 s później tam, dokąd mógł dojechać zgubiony pojazd
(kierunek ±100°, prędkość zgodna z dotychczasową), są sklejane – GUI pokazuje, ile relacji powstało w ten sposób.
Zawracania nie są sklejane. Przejazdy bez ustalonego wlotu lub wylotu są liczone osobno i nie są zgadywane.

Macierz bieżącej sesji jest w zakładce „Mapa i statystyki”, a macierz za dowolny zakres – w historii natężenia.

Pomiar na nagraniach z 18.12.2026 (odtworzenie zapisanych torów):

| kamera | pełne relacje | w tym sklejone | tylko wlot / tylko wylot | pokrycie |
|---|---|---|---|---|
| Shibuya (10 min) | 50 | 19 | 90 / 142 | 18% |
| Jackson | 34 | 1 | 13 / 5 | 65% |

W Shibuyi tłum pieszych na skrzyżowaniu gubi większość pojazdów – macierz pokazuje proporcje relacji,
a nie pełną liczbę pojazdów. Coldwater i Springboro mają strefy dwukierunkowe na krótkich odcinkach ramion,
więc pełnych relacji jest tam bardzo mało – do poprawy w strefach (dłuższe pasy wlotów i wylotów).

## Kalibracja kamery (homografia)

Zakładka **Kalibracja**: klikasz punkt leżący na jezdni w kadrze, a potem ten sam punkt na mapie
(narożniki przejść dla pieszych, końce linii, krawędzie wysepek). Z ≥4 par system liczy homografię
obraz → teren i pokazuje:
* błąd kalibracji w metrach (średni i największy rozjazd par; przy dokładnie 4 parach zawsze 0, więc dodaj 6–10),
* strefy kamery przeliczone na mapę – pasy powinny leżeć na właściwych jezdniach.

Z kalibracją:
* pasy podają **prędkość w km/h** i **długość kolejki w metrach** (rozpiętość stojących pojazdów + 5 m),
  a próg „stoi w kolejce” to 5 km/h zamiast pikseli na sekundę (daleki pojazd nie wygląda już na stojący),
* pozycje pojazdów są rysowane na mapie w zakładce „Mapa i statystyki”.

Punkty współliniowe są odrzucane przy zapisie.

**Stan na 18.12.2026: skalibrowana jest Shibuya**, pozostałe kamery nie. Kalibracja Shibuyi powstała z linii
przejść dla pieszych w OpenStreetMap, dopasowanych do namalowanych zebr w kadrze (12 par).
maks. 1,1 m). Sprawdzenie niezależne od OSM: odstęp pasów zebry. W Japonii pas ma 45 cm i przerwa 45 cm,
czyli okres wynosi 0,9 m. Po pierwszej kalibracji skala była zaniżona średnio o 10,6%, bo geometria OSM jest
ściśnięta. Punkty terenowe przeskalowano więc o ×1,1186 względem środka (`tools/eval_speed.py zebra`). Teraz:
* zebra wychodzi średnio z błędem 0,0% (|błąd| średnio 2,8%, maks. 5,7%),
* błąd par kalibracji to średnio 0,47 m, maks. 1,2 m.

Prędkości i kolejki w Shibuyi są więc dokładne do kilku procent. Najdokładniejsze są w obrębie skrzyżowania,
gorsze daleko w głębi kadru.

Kamery w USA są nagrywane w nocy i patrzą nisko, więc ich kalibrację powinna zrobić osoba znająca miejsce
(najlepiej na zdjęciach z dnia i z ≥6 punktami). Niepewna kalibracja dawałaby wiarygodnie wyglądające,
ale błędne km/h.

## Licencja modelu

Ultralytics YOLO26 jest na licencji AGPL-3.0. W projekcie akademickim nie ma z tym problemu.
Przy komercyjnym wykorzystaniu trzeba wykupić licencję Enterprise.
