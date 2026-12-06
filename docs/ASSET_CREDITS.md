# TRACK DNA — Asset credits

All images below are stored in `assets/circuits/` and shown on the **Circuit Encyclopedia** page of the application. They are **educational display material only**: no image, map, circuit length or location is ever given to the classifier.

Retrieved from Wikimedia Commons in December 2026. Every licence permits reuse with attribution. Share-alike (BY-SA) applies to adaptations; we did not modify the files apart from the downscaling noted below.

## Aerial photographs: Planet Labs, Inc. (SkySat), CC BY-SA 4.0

- **Creator:** Planet Labs, Inc. The Commons descriptions credit the source series "A Grand Prix World Tour", https://medium.com/planet-stories/a-grand-prix-world-tour-86b08d45ae46
- **Licence:** Creative Commons Attribution-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-sa/4.0
- **Changes:**
  - Downloaded as the Commons 1280-px-wide rendition. The Monaco file is already 1280 × 853, so that one is the original.
  - The application crops the photos for display with CSS (`object-fit: cover`). The files themselves are not edited.

| Local file | Commons file page | Captured |
|---|---|---|
| `Bahrain_photo.jpg` | https://commons.wikimedia.org/wiki/File:Bahrain_International_Circuit,_November_2,_2017_SkySat_(cropped).jpg | 2 Nov 2017 |
| `Monaco_photo.jpg` | https://commons.wikimedia.org/wiki/File:Circuit_de_Monaco,_April_1,_2018_SkySat_(cropped).jpg | 1 Apr 2018 |
| `Monza_photo.jpg` | https://commons.wikimedia.org/wiki/File:Autodromo_Nazionale_Monza,_April_22,_2018_SkySat_(cropped).jpg | 22 Apr 2018 |
| `Silverstone_photo.jpg` | https://commons.wikimedia.org/wiki/File:Silverstone_Circuit,_July_2,_2018_SkySat_(cropped).jpg | 2 Jul 2018 |
| `Spa-Francorchamps_photo.jpg` | https://commons.wikimedia.org/wiki/File:Circuit_de_Spa-Francorchamps,_April_22,_2018_SkySat_(cropped).jpg | 22 Apr 2018 |
| `Suzuka_photo.jpg` | https://commons.wikimedia.org/wiki/File:Suzuka_International_Racing_Course,_July_10,_2018_SkySat_(cropped).jpg | 10 Jul 2018 |

## Layout maps: "2022 F1 CourseLayout" series by ごひょううべこ (own work)

- **Changes:** none. These are the original SVG files.

| Local file | Commons file page | Licence |
|---|---|---|
| `Bahrain_layout.svg` | https://commons.wikimedia.org/wiki/File:2022_F1_CourseLayout_Bahrain.svg | CC BY-SA 3.0, https://creativecommons.org/licenses/by-sa/3.0 |
| `Monaco_layout.svg` | https://commons.wikimedia.org/wiki/File:2022_F1_CourseLayout_Monaco.svg | CC BY-SA 4.0 |
| `Monza_layout.svg` | https://commons.wikimedia.org/wiki/File:2022_F1_CourseLayout_Italia.svg | CC BY-SA 4.0 |
| `Silverstone_layout.svg` | https://commons.wikimedia.org/wiki/File:2022_F1_CourseLayout_Britain.svg | CC BY-SA 4.0 |
| `Spa-Francorchamps_layout.svg` | https://commons.wikimedia.org/wiki/File:2022_F1_CourseLayout_Belgium.svg | CC BY-SA 4.0 |
| `Suzuka_layout.svg` | https://commons.wikimedia.org/wiki/File:2022_F1_CourseLayout_Japan.svg | CC BY-SA 4.0 |

## Circuit facts and quotations

The circuit length, number of laps, race distance, first Grand Prix, lap record and short quotations come from the official Formula 1 2025 event pages, `https://www.formula1.com/en/racing/2025/<bahrain|monaco|italy|great-britain|belgium|japan>`. They are quoted with a link to the source and are not redistributed as data.

Location details that the official pages do not state come from the Commons descriptions of the photos and are labelled that way in the app.

## Track outlines in charts

The track outlines drawn in the Plotly charts (`assets/circuit_outlines.csv`) come from FastF1 position data of one 2024 qualifying lap per circuit. That data is part of the project's own data collection, and the source column of the file names the lap. It is used for display only and is never a model feature.

## Team illustrations

`assets/team/` is reserved for the team's own cartoon illustrations (`member_1.png`, `member_2.png`, `together.png`). The team's details are set in `assets/team/team.json`.

The application shows editable placeholders until these files exist. No personal details are invented.

## 3D model (home page showroom)

- **Model:** "2026 Ferrari SF-26" by **Dave Love SketchFab** (Sketchfab user Tyler_Dave), https://sketchfab.com/3d-models/2026-ferrari-sf-26-e5ca6cecdc42449283f4bed27360f2a7
- **Licence:** Creative Commons Attribution 4.0 (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ (read from the Sketchfab API on 2026-12-06).
- **How it is used:**
  - Embedded unmodified with Sketchfab's official viewer (`https://sketchfab.com/models/e5ca6cecdc42449283f4bed27360f2a7/embed`), streamed from Sketchfab. The model file is **not** stored in this repository.
  - The creator, the source and the licence are credited directly under the viewer.
- **Note:** this is a fan-made model. Team names and liveries belong to their owners. TRACK DNA is not affiliated with Formula 1, the FIA or any team. The model is decoration only and is not used by the classifier.
