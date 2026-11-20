# Piano di Implementazione — PixelAssetStudio (Tool Indipendente Python + GTK 3)

## Goal Description

Creare **`PixelAssetStudio`** in `/home/vainn/Progetti/PixelAssetStudio`, un progetto **Python indipendente e riutilizzabile** (lasciando in pausa `ICB`, senza modificarne alcun file) per produrre in locale asset pixel art puliti, coerenti e pronti per qualsiasi motore 2D (incluso `ICB`/Raylib tramite profili di esportazione configurabili).

Il tool unifica in un'unica suite con **interfaccia grafica desktop nativa GTK 3 (`PyGObject`)** i quattro moduli locali individuati:
1. **UI Forge** — Generazione procedurale pixel-perfect di bottoni (stato singolo o spritesheet `normal`/`pressed`), pannelli **9-slice**, slot inventario e barre HP/risorse + ricolorazione automatica di UI kit esistenti.
2. **Pattern Forge** — Generazione procedurale di tile **100% seamless** (cialda/waffle, mattonelle, scacchiera, ghiaccio, mattoni, cielo stellato, sprinkles) + conversione *offset-wrap* di texture esterne + esportazione varianti multi-tile e simulazione live `3×3` animata.
3. **AI & Image Cleaner (Edifici, Sfondi, Illustrazioni)** — Pipeline non distruttiva per trasformare immagini AI online ad alta risoluzione in vera pixel art coerente: rimozione sfondo netta, eliminazione dei *mixells* tramite **Grid Snapping** modale/centrale, quantizzazione su palette di progetto condivisa (CIELAB + dithering opzionale), contorno pixel e ritaglio/ridimensionamento automatico (es. `160x160`, `256x256`, sfondi mobile `270x480` / `540x960`).
4. **Gear & Variant Forge (Equipaggiamenti e Oggetti)** — Gestione di archetipi (PNG importate o silhouette procedurali built-in), segmentazione automatica in regioni cromatiche (es. metallo, impugnatura, dettaglio) e generazione **batch** di varianti per rarità/elemento/materiale con effetti procedurali (*Frost*, *Drip*, *Glow*, *Shadow*) ed export ordinato con manifest JSON.

---

## User Review Required

> [!IMPORTANT]
> **Percorso esterno al workspace corrente:** Come richiesto, il nuovo progetto verrà creato in `/home/vainn/Progetti/PixelAssetStudio` (cartella indipendente accanto a `ICB`, zero modifiche a `/home/vainn/Progetti/ICB`). Approvando questo piano autorizzi la creazione dei file in quella directory.

> [!NOTE]
> **Stack a zero dipendenze esterne su questo sistema:** È stato verificato che l'ambiente Python `3.10.12` locale dispone già di:
> - **PyGObject `3.42.1` + `GTK 3.24` + `PyCairo 1.20.1`** (`cairo.FILTER_NEAREST` disponibile per zoom pixel-perfect senza sfocature; `tkinter` non è invece installato)
> - **`Pillow 9.0.1`**, **`NumPy 2.2.6`**, **`SciPy 1.15.3`**, **`scikit-learn 1.7.2`**
>
> Di conseguenza l'applicazione si avvierà subito via `./run.sh` senza dover installare pacchetti né scaricare modelli AI da gigabyte.

---

## Architettura Generale

Il progetto è strutturato su tre livelli disaccoppiati (Core di Elaborazione -> Moduli Specializzati -> GUI GTK 3):

```mermaid
flowchart TD
    UI["GUI Desktop GTK 3 (ui/app_window.py + widgets)"] --> Ctl["ProjectState & RecipeSerializer (JSON)"]
    UI --> Mod1["1. UI Forge (modules/ui_forge.py)"]
    UI --> Mod2["2. Pattern Forge (modules/pattern_forge.py)"]
    UI --> Mod3["3. AI Cleaner (modules/ai_cleaner.py)"]
    UI --> Mod4["4. Gear & Variants (modules/gear_forge.py)"]

    Mod1 --> Core
    Mod2 --> Core
    Mod3 --> Core
    Mod4 --> Core

    subgraph Core["Shared Pixel Core (core/)"]
        Pal["PaletteManager + Extractor"]
        Quant["CIELAB Quantizer + Bayer/FS Dither"]
        Snap["GridSnapper (No-Mixell Sampler)"]
        BG["BackgroundKeyer + AutoCrop"]
        Ops["PixelOps (Outline, Bevel, 9-Slice, Frost/Drip)"]
        Exp["Exporter (PNG + Metadata/9-Slice JSON)"]
    end
```

### Struttura del Progetto (`/home/vainn/Progetti/PixelAssetStudio`)

```text
PixelAssetStudio/
├── pyproject.toml
├── README.md
├── run.sh
├── profiles/
│   ├── generic_pixel.json
│   └── icb_mobile_profile.json
├── palettes/
│   ├── icb_gelato_32.json
│   ├── pico8_16.json
│   ├── endesga_32.json
│   └── sweetie_16.json
├── src/
│   └── pixel_studio/
│       ├── __init__.py
│       ├── main.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── color_space.py
│       │   ├── palette.py
│       │   ├── quantizer.py
│       │   ├── grid_snapper.py
│       │   ├── background_removal.py
│       │   ├── pixel_ops.py
│       │   ├── project_profile.py
│       │   └── exporter.py
│       ├── modules/
│       │   ├── __init__.py
│       │   ├── ui_forge.py
│       │   ├── pattern_forge.py
│       │   ├── ai_cleaner.py
│       │   └── gear_forge.py
│       └── ui/
│           ├── __init__.py
│           ├── theme.py
│           ├── pixel_canvas.py
│           ├── palette_bar.py
│           ├── app_window.py
│           └── views/
│               ├── __init__.py
│               ├── ui_forge_view.py
│               ├── pattern_forge_view.py
│               ├── ai_cleaner_view.py
│               └── gear_forge_view.py
└── tests/
    ├── test_quantizer_and_snapper.py
    ├── test_ui_forge.py
    ├── test_pattern_forge.py
    ├── test_ai_cleaner.py
    ├── test_gear_forge.py
    └── test_gtk_smoke.py
```

---

## Proposed Changes

### Bootstrap del Progetto, Profili e Libreria Palette

Configura `/home/vainn/Progetti/PixelAssetStudio` come pacchetto Python avviabile con un comando unico (`./run.sh`) e con preset di palette e risoluzioni configurabili per qualsiasi gioco.

#### [NEW] pyproject.toml
Configurazione del package `pixel_studio` (Python `>=3.10`) ed entry-point CLI `pixel-studio`.

#### [NEW] run.sh
Launcher che imposta `PYTHONPATH=src` e avvia `python3 -m pixel_studio.main`, verificando prima la presenza di `gi`, `PIL` e `numpy`.

#### [NEW] profiles/generic_pixel.json & profiles/icb_mobile_profile.json
Definiscono i preset target per evitare numeri hardcoded nel tool:
- **`generic_pixel.json`**: tile `64x64`, icone `64x64`, edifici `160x160`, sfondi `360x640`.
- **`icb_mobile_profile.json`**: preset pronti per il formato di *Ice Cream Battle* (bottoni spritesheet 2-frame `normal`+`pressed` `220x80` a griglia `110x40`, edifici menu `160x160`, tile pattern `64x64`, equipaggiamenti `64x64`, sfondi `270x480` e rarità `Cold`, `Frozen`, `Licked`, `Bitten`, `Dripping`).

#### [NEW] palettes/*.json
Palette pixel-art curate (es. *PICO-8*, *Sweetie 16*, *Endesga 32*, *ICB Gelato 32* con toni pastello crema, fragola, menta, cioccolato, cialda/caramello e neutri scuri per outline).

---

### Core Condiviso di Elaborazione Pixel (`src/pixel_studio/core/`)

Racchiude tutta la logica matematica e grafica riutilizzabile tra i 4 moduli, implementata in modo vettorializzato con **NumPy** e **SciPy** per garantire aggiornamenti interattivi in `< 30–60ms` al trascinamento degli slider nella GUI.

#### [NEW] color_space.py
Conversione vettoriale `sRGB -> Linear -> CIELAB` per calcolare distanze cromatiche percettive anziché euclidee in RGB (evita derive viola/grigie durante la quantizzazione).

#### [NEW] palette.py
- Classe `Palette` (nome, lista colori RGBA/HEX, import/export `.json`, `.gpl` GIMP/Aseprite e `.hex` Lospec).
- `extract_palette_from_image(img, num_colors=24)`: estrazione automatica tramite `MiniBatchKMeans` / K-Means in spazio CIELAB per ricavare una palette coerente partendo da una sola immagine di riferimento.

#### [NEW] quantizer.py
Mappatura dei pixel su una `Palette`:
- Modalità supportate: `None (keep RGBA)`, `Nearest CIELAB`, `Ordered Bayer 4x4`, `Floyd-Steinberg`.
- `harden_alpha(arr, cutoff=128)`: binarizza l'alpha (`0` o `255`) per eliminare bordi semitrasparenti sfocati tipici degli export AI.

#### [NEW] grid_snapper.py
Algoritmo centrale anti-mixell:
- Riceve un'immagine AI ad alta risoluzione (es. `1024x1024`) e un target `(grid_w, grid_h)` oppure una dimensione del blocco pixel rilevata/scelta (`pixel_size`).
- Rilevamento automatico opzionale della griglia pixel reale tramite autocorrelazione dei gradienti X/Y (`estimate_pixel_block_size(img)`).
- Campionamento intelligente per ogni cella:
  - `Center`: campiona il pixel centrale del blocco (ottimo su sprite netti).
  - `Majority / Mode` *(default)*: seleziona il colore dominante/più frequente nel blocco dopo leggera quantizzazione locale (ignora sfocature e bordi anti-aliased).
  - `Medoid CIELAB`: sceglie il pixel reale più vicino al centroide percettivo della cella.

```python
def snap_to_pixel_grid(
    img: Image.Image,
    target_w: int,
    target_h: int,
    mode: Literal["mode", "center", "medoid"] = "mode",
    alpha_cutoff: int = 128,
) -> Image.Image: ...
```

#### [NEW] background_removal.py
- `remove_bg_floodfill(img, tolerance=28, contiguous=True)`: flood-fill dai 4 angoli sullo spazio CIELAB (rimuove sfondi bianchi, grigi, scacchiere o colori piatti senza bucare l'interno dello sprite se `contiguous=True`).
- `remove_bg_chroma(img, key_color, tolerance=30)`: rimozione su colore selezionabile con il contagocce dalla canvas.
- `defringe_alpha_edges(img, strength=1)`: rimuove l'alone residuo intorno ai bordi scontornati.
- `autocrop_and_pad(img, out_w, out_h, padding=2, anchor="center")`: ritaglia i margini trasparenti superflui, ridimensiona in integer/nearest scaling e centra su canvas `(out_w, out_h)`.

#### [NEW] pixel_ops.py
- `apply_pixel_outline(img, color_mode="dark_tint", thickness=1, eight_connected=False)`: contorno netto al singolo pixel (fisso o auto-scurito per colore adiacente).
- `apply_drop_shadow(img, offset=(0, 3), color=(20, 15, 30, 110))`: ombra a terra netta per edifici e item.
- `apply_overlay_effect(img, effect_kind, intensity, seed)`: effetti procedurali *pixel-aligned*:
  - `frost`: cristalli di ghiaccio chiari sui bordi superiori e riflesso ciano.
  - `drip`: gocce di glassa/sciroppo lungo i bordi inferiori.
  - `glow`: alone di pixel esterni colorati per item rari/epici.
  - `metallic`: bande diagonali speculari e contrasto aumentato.

#### [NEW] exporter.py & project_profile.py
Salvataggio PNG ottimizzato + file sidecar opzionale `_meta.json` (contenente `frameWidth`, `frameHeight`, `slice9` insets `[left, top, right, bottom]`, `palette`, `seamlessScore`).

---

### Modulo 1 — UI Forge (`src/pixel_studio/modules/ui_forge.py`)

#### [NEW] ui_forge.py
1. **Generatore Procedurale Pixel UI** con dataclass `UIWidgetSpec`:
   - `kind`: `"button_single"`, `"button_2state_sheet"`, `"panel_9slice"`, `"inventory_slot"`, `"hp_bar_frame"`.
   - Parametri configurabili: `width`, `height`, `grid_scale` (es. disegna in griglia logica `64x24` e poi esporta 1x o 2x crisp), `border_px` (`1..3`), `corner_cut` (`0..4` per angoli smussati pixel-art), `bevel_depth`, `style_preset` (*Gelato Drip*, *Waffle Crust*, *Glossy Candy*, *Clean Flat Bevel*, *Metal Plate*), `base_color`, `accent_color`, `border_color`.
   - Per `"button_2state_sheet"`, genera uno **spritesheet coerente a 2 frame** (`normal` + `pressed` spostato di `1–2px` verso il basso e con bevel invertito), compatibile con componenti tipo `UIButtonScript`.
   - Calcola automaticamente le guide **9-slice** ottimali (`slice_left`, `slice_top`, `slice_right`, `slice_bottom`).
2. **UI Kit Recolorizer (`recolor_ui_kit`)**:
   - Importa una PNG/spritesheet UI esistente (es. un pack CC0), analizza la rampa di luminosità dei pixel opachi e la mappa su qualsiasi combinazione `(Primary, Accent, Border)` oppure sulla palette di progetto, preservando intatti bevel, ombre e trasparenze.

---

### Modulo 2 — Pattern Forge (`src/pixel_studio/modules/pattern_forge.py`)

#### [NEW] pattern_forge.py
1. **Generatori Procedurali 100% Seamless** (`TileSpec` con `tile_size` `16..256`, `seed`, `pattern_type`, colori mappabili sulla palette):
   - `waffle`: trama diagonale/ortogonale da cialda con luce bevel sui bordi e ombra negli incavi.
   - `checkerboard` / `diamond`: scacchiera morbida bicolore o rombi pastello con micro-grana pixel.
   - `pastel_tiles`: piastrelle da gelateria anni '90 con fughe nitide e riflessi angolari.
   - `ice_crystals`: tessere e venature glaciali modulari wrap-around (tutti i segmenti usano modulo `% size`).
   - `sprinkles`: coriandoli/codette colorate distribuiti su coordinate periodiche (zero tagli ai bordi).
   - `cobble_brick`: mattoncini o blocchi di pietra con offset sfalsato regolare.
   - `starfield_sky`: sfondo notturno/retro con gradiente a bande dithered (Bayer) e stelle wrap-around.
   - `generate_tile_variants(spec, count)`: genera una serie (`tile_01.png`, `tile_02.png`, ...) con variazioni controllate dallo stesso stile per sistemi di tiling multi-pattern.
2. **Convertitore Seamless per Immagini Esterne (`make_image_seamless`)**:
   - Applica *circular offset wrap* (`50% X, 50% Y`), identifica la fascia centrale della cucitura, fonde/ricostruisce la transizione tramite blending a maschera morbida + re-quantizzazione alla griglia pixel & palette condivisa.
3. **Metrica di Verifica (`compute_seam_error`)**:
   - Calcola l'errore medio CIELAB tra colonna `0` e colonna `W-1` e tra riga `0` e riga `H-1`, mostrando nella GUI un indicatore verde `SEAMLESS 100%` (errore `0.0` per tutti i generatori procedurali).

---

### Modulo 3 — AI & Image Cleaner (`src/pixel_studio/modules/ai_cleaner.py`)

#### [NEW] ai_cleaner.py
Pipeline ordinata e configurabile tramite `CleanerRecipe` (esportabile/ricaricabile in JSON per elaborare in batch intere cartelle con lo stesso identico stile):

1. **Pre-fit & Target Preset**: `target_w`, `target_h`, `resize_mode` (`contain_pad`, `cover_crop`, `autocrop_fit`), correzione pre-quantizzazione (`contrast`, `saturation`, `brightness`).
2. **Rimozione Sfondo**: `bg_mode` (`none`, `corner_floodfill`, `chroma_key`), `bg_tolerance`, `defringe_px`, `alpha_cutoff`.
3. **Rimozione Mixells (Grid Snap)**: `snap_enabled`, `snap_grid_w`, `snap_grid_h` (oppure `auto_detect_block_size`), `sampler_mode` (`mode`, `center`, `medoid`).
4. **Palette Unica & Dithering**: `palette_id`, `dither_mode` (`none`, `bayer_4x4`, `floyd_steinberg`).
5. **Rifinitura Pixel Art**: `outline_thickness` (`0..2`), `outline_color_mode` (`auto_dark`, `fixed_hex`), `drop_shadow` (`bool`), `final_export_scale` (`1x`, `2x`, `4x` nearest-neighbor).
6. **Batch Processor (`process_folder`)**: processa in serie tutte le immagini `.png/.jpg/.webp` di una directory sorgente applicando la ricetta corrente.

---

### Modulo 4 — Gear & Variant Forge (`src/pixel_studio/modules/gear_forge.py`)

#### [NEW] gear_forge.py
1. **Gestione Archetipi**:
   - Caricamento di qualsiasi icona `64x64` / `128x128` PNG (es. disegnata o pulita con Modulo 3).
   - **Archetipi Procedurali Built-in** pronti per testare subito il flusso senza asset esterni (con segmentazione pulita a layer): *Cucchiaio/Mestolo*, *Paletta da Gelataio*, *Cono/Lama*, *Grembiule/Armatura*, *Cappello Chef/Elmo*, *Occhiali/Anello/Accessorio*.
2. **Segmentazione Semantica in Regioni (`segment_color_regions`)**:
   - Raggruppa i colori dell'archetipo opaco (escludendo i pixel di contorno scuro) in `K` (`2..5`) cluster cromatici ordinati, mostrando nella GUI uno swatch editabile per ciascuna regione (es. `Regione 1: Lama/Coppa`, `Regione 2: Impugnatura`, `Regione 3: Dettaglio/Gemma`) + tolleranza di assegnazione.
3. **Sistema di Varianti & Matrice Rarità (`VariantPreset`)**:
   - Ogni variante specifica: nome suffisso (`cold`, `frozen`, `licked`, `bitten`, `dripping` oppure preset personalizzabili come `fire`, `ice`, `poison`, `gold`), rimappatura colore per ciascuna regione (preservando le sfumature luce/ombra originali dell'archetipo grazie al trasferimento in spazio L\*ch / luminanza relativa!), eventuale overlay (`none`, `frost`, `drip`, `glow`, `metallic`) e tinta outline.
   - `generate_variant(...)` e `export_variant_matrix(...)`: genera anteprima a griglia di tutte le varianti affiancate ed esporta in batch `nome_archetipo_<variante>.png` + `variants_manifest.json`.

---

### Interfaccia Grafica Desktop GTK 3 (`src/pixel_studio/ui/`)

Interfaccia scura stile *pixel editor* (tema scuro GTK compatibile) con zero configurazione richiesta.

```text
+------------------------------------------------------------------------------+
| [PixelAssetStudio]  Profile: [ICB Mobile v]  Palette: [ICB Gelato 32 v]      |
|                     [Extract Palette from PNG]  [Open Recipe] [Save Recipe]  |
+--------------+------------------------------+--------------------------------+
| MODULI       | CONTROLLI MODULO CORRENTE    | ANTEPRIMA PIXEL-PERFECT        |
|              |                              | [Zoom: 4x v] [Grid] [Checker]  |
| > UI Forge   | (Parametri specifici con     | [Mode: Single | 3x3 | Split]   |
| > Pattern    |  slider, color picker,       |                                |
| > AI Cleaner |  preset dropdown e batch)    |    +----------------------+    |
| > Gear Forge |                              |    |  Canvas Nearest-     |    |
|              |                              |    |  Neighbor Cairo      |    |
|              |                              |    |  (Zoom/Pan/Eyedrop)  |    |
|              |                              |    +----------------------+    |
|              |                              | Info: 160x160 | Colors: 18/32  |
|              |                              | [Esporta PNG]  [Export Batch]  |
+--------------+------------------------------+--------------------------------+
| PALETTE ATTIVA: [][][][][][][][][][][][][][][][]  (+ Mostra RGB / HEX)       |
+------------------------------------------------------------------------------+
```

#### [NEW] pixel_canvas.py
Widget riutilizzabile basato su `Gtk.DrawingArea`:
- Converte `PIL.Image (RGBA)` in `cairo.ImageSurface` (`FORMAT_ARGB32` premoltiplicato o BGRA corretto) e disegna tramite `cr.get_source().set_filter(cairo.FILTER_NEAREST)` così ogni pixel resta **chirurgicamente quadrato** a qualsiasi zoom (`1x`–`16x`).
- Funzionalità integrate:
  - **Sfondo a scacchiera** grigio chiaro/scuro per visualizzare subito aloni o trasparenze spurie.
  - **Pixel Grid overlay** opzionale (linee griglia a zoom `>= 4x`).
  - **Scroll-wheel zoom** e **drag-pan**.
  - **Contagocce (Eyedropper)** sul click sinistro con callback verso il controllo attivo (es. *Background Color Key* nel Modulo 3 o *Regione* nel Modulo 4).
  - **Modalità specializzate di anteprima**:
    - `Before / After Split Wipe` (linea trascinabile tra immagine AI originale e pixel art pulita).
    - `3×3 Seamless Tile Preview` + toggle **Auto-Scroll Animation** (`GLib.timeout_add`) e modalità *Staggered / Checkerboard* per il Modulo 2.
    - `9-Slice Interactive Test`: slider Larghezza/Altezza direttamente sotto la canvas per verificare in tempo reale lo stiramento del pannello/bottone UI del Modulo 1.

#### [NEW] palette_bar.py & app_window.py & views/*.py
- `palette_bar.py`: striscia inferiore interattiva con tutti gli swatch della palette caricata (click per copiare HEX o assegnare il colore selezionato).
- `app_window.py`: finestra principale `Gtk.ApplicationWindow` con `Gtk.Stack` + `Gtk.StackSidebar` per i 4 moduli, sincronizzazione di `Palette` e `ProjectProfile`, dialoghi nativi `Gtk.FileChooserDialog` con anteprima immagine e barra di stato.
- `ui_forge_view.py`, `pattern_forge_view.py`, `ai_cleaner_view.py`, `gear_forge_view.py`: viste dedicate per ciascuno dei 4 punti, con debounce (`~60ms`) durante lo scorrimento degli slider per mantenere fluida l'interfaccia anche su immagini AI grandi.

---

## Verification Plan

### Automated Tests
Dopo l'implementazione, eseguire la suite completa di unit test e smoke test dal root di `/home/vainn/Progetti/PixelAssetStudio`:

```bash
cd /home/vainn/Progetti/PixelAssetStudio
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

I test automatici verificheranno:
1. **`test_quantizer_and_snapper.py`**:
   - Quantizzazione CIELAB (output usa esclusivamente i colori della palette + `alpha=0`).
   - `snap_to_pixel_grid`: su immagine sintetica scalata e corrotta con blur anti-aliased (simulazione mixells AI), il campionamento modale ripristina esattamente la griglia e i colori originali.
   - `remove_bg_floodfill` + `autocrop_and_pad`: rimozione completa dello sfondo senza buchi interni e centramento esatto nelle dimensioni target.
2. **`test_ui_forge.py`**:
   - Generazione di tutte le tipologie UI (`button_single`, `button_2state_sheet`, `panel_9slice`, `inventory_slot`, `hp_bar_frame`) con verifica esattezza pixel/trasparenze, allineamento dei 2 frame del bottone `normal`/`pressed`, validità delle coordinate `slice9` e funzionamento di `recolor_ui_kit`.
3. **`test_pattern_forge.py`**:
   - Tutti i generatori procedurali restituiscono `compute_seam_error == 0.0` (seamless perfetto su asse X e Y).
   - `make_image_seamless` riduce drasticamente l'errore sui bordi di una texture non continua.
   - `generate_tile_variants` produce N tile distinti ma coerenti.
4. **`test_ai_cleaner.py`**:
   - Applicazione end-to-end di una `CleanerRecipe` su immagine sintetica ad alta res -> uscita esattamente alla risoluzione target (es. `160x160`), zero pixel semitrasparenti (`alpha in {0, 255}`), colori vincolati alla palette scelta e funzionamento di `process_folder`.
5. **`test_gear_forge.py`**:
   - Generazione di tutti gli archetipi built-in, segmentazione in `K` regioni cromatiche, applicazione di `VariantPreset` + overlay (`frost`, `drip`, `glow`) e verifica del batch export (`N` PNG + `variants_manifest.json`).
6. **`test_gtk_smoke.py`**:
   - Istanziazione headless/display delle viste GTK 3 (`PixelCanvas`, `PaletteBar`, `PixelStudioWindow`) per verificare l'assenza di errori di binding PyGObject/Cairo.

### Manual Verification
1. Lanciare `/home/vainn/Progetti/PixelAssetStudio/run.sh` in sessione grafica Linux.
2. Verificare ciascuno dei **4 tab**:
   - **UI Forge**: generare un `button_2state_sheet` in stile *Gelato Drip*, testare il ridimensionamento con gli slider `9-slice`, esportare PNG + metadata JSON.
   - **Pattern Forge**: selezionare `waffle`, attivare l'anteprima `3×3` + `Auto-Scroll` e verificare l'assenza totale di cuciture; importare una PNG esterna e usare *Make Seamless*.
   - **AI Cleaner**: importare un'immagine reale ad alta risoluzione (o una foto/generazione AI scaricata), usare *Corner Floodfill* o *Eyedropper*, regolare `Grid Snap` + palette *ICB Gelato 32*, scorrere il separatore `Before / After` per controllare i pixel netti ed esportare a `160x160`.
   - **Gear & Variants**: selezionare un archetipo (o importarne uno), ispezionare le regioni rilevate, generare l'anteprima multipla della matrice rarità (*Cold*, *Frozen*, *Licked*, *Bitten*, *Dripping*) ed eseguire *Export Batch*.
