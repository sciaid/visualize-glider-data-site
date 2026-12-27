# visualize-glider-data-site

ESD glider deployments – website

A [Quarto](https://quarto.org) website for glider deployments by the NOAA SWFSC Ecosystem Science
Division (ESD) Glider Team, including the Antarctic Marine Living Resources (AMLR) program:

- **Overview** – map of all deployments, filterable by start year and name
- **Deployments** – one page per deployment with a 3D curtain (temperature, salinity,
  chlorophyll, oxygen), a depth–time section with seafloor, σθ contours, five switchable
  mixed-layer-depth definitions (with barrier-layer and spread shading), chlorophyll-maximum
  depth, a day/night strip, and a T–S diagram
- **Methods** – how everything is computed, with references

GitHub builds and publishes the site automatically every time you push to `main`
(see `.github/workflows/publish.yml`). You do not need Quarto installed.

## What's in the repository

| Path | What it is |
|---|---|
| `index.qmd`, `deployments.qmd`, `methods.qmd`, `deployments/*.qmd` | site pages (markdown) |
| `_quarto.yml` | site settings and navigation bar |
| `map/index.html` | overview map (generated) |
| `viewer/index.html`, `viewer/plotly.min.js` | shared 3D curtain viewer (generated) |
| `viewer/plotly-basic.min.js` | small plotly.js 4.1.1 bundle (MIT) for the line plots on the real-time page |
| `scripts/compact_data.py` | site build only: stores the curtain data as 16-bit steps to make downloads smaller |
| `viewer/data/*.json` | one data file per deployment (generated) |
| `scripts/` | Python that generates the files above from the NetCDF files |
| `gliders.json` | shared settings for active gliders (battery capacities, per-deployment options) |
| `gliders.local.json` | **not committed**: this computer's active-gliders folder (see below) |
| `echo/*_echo.nc` | echosounder layer per deployment (from `scripts/echo_ad2.py`) |
| `health/*_health.nc` | glider health per deployment (from `scripts/glider_health.py`), shown on the real-time page |
| `camera/*_camera.nc`, `cache/` | camera (SoloCam) status per deployment (from `scripts/solocam_tbd.py`) |

The NetCDF files and the GEBCO grid are **not** stored here; only the generated data is.

## Publishing

The site is published at **https://sciaid.github.io/visualize-glider-data-site/** by the
workflow in `.github/workflows/publish.yml`, which runs on every push to `main`.

One-time GitHub setting: **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Adding or updating deployments

On the computer with the NetCDF files (Python 3 needed):

```
pip install -r requirements.txt
python scripts/build_site.py "C:\path\to\glider nc files"
```

Then commit and push (or open a pull request). The site rebuilds itself.

- **Only new or changed files are processed**, plus deployments built by an older version of the
  processing (`PROCESSING_VERSION` in `scripts/glider_curtain.py`; version 2 added the
  mixed-layer-depth definitions). Each NetCDF file's fingerprint is stored in
  `viewer/data/index.json`; unchanged deployments keep byte-identical data files, so git does not
  store new copies of them. Add `--force` to rebuild everything (e.g. after changing the processing).
- **Folders:** give one or more folders; they are searched recursively, so a layout like
  `ncfiles\Antarctica\`, `ncfiles\Hawaii\`, `ncfiles\California\` works. The overview map is
  built from all files found, so keep every deployment's file available when rebuilding.
  `--prune` removes deployments whose file is no longer in the folders.

### Daily build from ERDDAP (automatic)

`.github/workflows/publish.yml` runs three times a day (13:37, 19:37 and 01:37 UTC; GitHub may start
scheduled runs late or skip one) (and on every push to `main`, and on demand from
**Actions → Publish site → Run workflow**). It downloads new or updated datasets from the IOOS
Glider DAC ERDDAP, builds their pages and publishes the site. Nothing needs to run on your computer.

- **ERDDAP deployments are built on GitHub and not committed**, so the repository does not grow;
  the gridded downloads are kept in GitHub's cache between runs.
- **Deployments published from local L3 files are never replaced** by their ERDDAP versions. To
  switch one over, add its name to `replace_local_with_erddap` in `erddap.json` (or `"*"` for all).
- **Failures don't break the site**: a dataset that fails keeps its previous version; if ERDDAP is
  down, nothing changes. The run is then marked failed (GitHub emails you) and the home page says so.
- The home and **Real-time** pages show when ERDDAP was last checked.
- Seafloor grids for the GitHub build are in `bathymetry/` (see its README).
- Pull requests run the same build, including a real ERDDAP download, without publishing.

### Deployments from ERDDAP

`scripts/fetch_erddap.py` downloads deployments from the
[IOOS Glider DAC ERDDAP](https://gliders.ioos.us/erddap/) and grids them into the same 5 m
layout as the local L3 files, into `<folder>\ERDDAP\`:

```
python scripts/fetch_erddap.py "C:\path\to\glider nc files" --dry-run   # see the plan
python scripts/fetch_erddap.py "C:\path\to\glider nc files"
python scripts/build_site.py  "C:\path\to\glider nc files"
```

- Only datasets from *NOAA National Marine Fisheries Service Southwest Fisheries Science Center*
  (the older *Antarctic Ecosystem Research Division* datasets are skipped).
- Delayed-mode data are used when published; otherwise real-time data, labelled **real-time
  (provisional)** on the site. When the delayed dataset appears, the real-time one is removed.
- A deployment with a local L3 file is not downloaded: local files win.
- Only new or changed datasets are downloaded (`ERDDAP\manifest.json`); raw downloads are
  deleted after gridding (~1–2 MB per gridded deployment).
- Checked against calanus-20260824: the gridded ERDDAP data matched the local L3 file in
  73,826 of 73,828 cells; the other 2 differ by one sample on a bin edge (< 0.001 °C).

Files under the folder that are not depth × profile grids (e.g. a raw ERDDAP download) are
skipped by the build with a note.

### Files from active gliders

Everything a glider sends goes in one folder per deployment, named exactly as on the site
(glider-YYYYMMDD), under one active-gliders folder:

```
C:\path\to\Active gliders\
    amlr06-20261121\    .sbd/.tbd/.scd/.tcd, .ad2, .nlg, sys.log, ... (subfolders are fine)
    chovy-20261203\
```

Where that folder is goes in `gliders.local.json` in the repository folder. Git ignores that file,
so folder names on your computer never reach the public repository:

```
{"active_folder": "C:\\path\\to\\Active gliders"}
```

(doubled backslashes). Each computer that runs the scripts needs its own copy. Shared settings stay
in `gliders.json`; a key in `gliders.local.json` overrides the same key there.

`echo_ad2.py --all` and `solocam_tbd.py --all` process every such folder; a new deployment needs
only a new folder. When a glider is recovered, move its folder out (e.g. to `Recovered gliders`); its
data stay on the site as last built.

**After each download, one command does everything built from these files:**

```
python scripts/update_gliders.py
```

It runs `echo_ad2.py`, `solocam_tbd.py`, `glider_health.py`, `realtime_tbd.py` and `tides_cats.py` with
`--all` (one failing does not stop the others). Then commit `echo/`, `camera/`, `health/`, `realtime/`,
`tides/` and `cache/` and push. Needs `pip install dbdreader gsw pygeomag pyTMD`.

### Tides (Antarctic gliders)

`tides_cats.py` predicts the tide along each active glider's track south of 60°S. It needs the tide
model once: download `CATS2008_v2023.nc` (1.8 GB) from
[USAP-DC](https://www.usap-dc.org/view/dataset/601772) and put it at `tide_model/CATS2008_v2023.nc` in
the repository folder. Git ignores `tide_model/`. The first run cuts out the area around the gliders,
and later runs read only that; the large file is needed again only if a glider leaves the area.
Without the model the step prints a note and the rest runs as usual.


### Echosounder layer (Nortek Signature 100, real-time)

Gliders with a compact echosounder send `.ad2` files home with each surfacing. The curtain shows
their calibrated Sv at 70 and 120 kHz as a separate **Echosounder** layer (its own descent
profiles, placed along the deployment's track by time).

Daily, on the computer with the `.ad2` files (internet needed for the glider track):

```
python scripts/echo_ad2.py --all
git add echo
git commit -m "Update echosounder layer"
git push
```

- `--all` processes every deployment folder in the active-gliders folder (see
  [Files from active gliders](#files-from-active-gliders)); folders without `.ad2` files are skipped.
  One deployment at a time: `python scripts/echo_ad2.py "<folder>" amlr08-20261119`.
- A run never replaces an echo file with one holding fewer profiles or memory reports (for example
  when `.ad2` files are missing from the folder); it says so and skips. `--force` overrides.
- Each run rebuilds `echo/<deployment>_echo.nc` from every `.ad2` file in the folder. The glider
  sometimes sends a profile again (it can re-send its whole backlog), and the re-sent copy can differ
  slightly; records within 2 minutes are treated as one profile and the copy with the most depth
  bins with data is kept. Differing copies are listed when the script runs.
- With no new data the file comes out byte-identical, so there is nothing to commit and the site
  does not rebuild that deployment. A folder with no echo data yet is skipped with a note.
- **Memory check:** each run also reads the instrument's `RECSTAT` status lines (storage used =
  `TC − FC`, timed by the instrument clock `GETCLOCKSTR` in the same status block) and prints memory used, the growth over the last 12 h and the rate. If memory used has
  not increased for 12 h of reports it prints a line starting `!!` with a warning: the echosounder
  may have stopped recording raw data. The values are kept in the echo file (`mem_*`) and shown in
  the glider health table on the real-time page (Echosounder column, plot in the row's details). This also works for an instrument that sends
  no processed echo profiles (e.g. amlr06-20261121): its echo file then holds only the memory
  reports. Reports from before the deployment date (bench tests) are left out.
- Calibration offsets (Echoview Calibration Assistant) and calibration dates are in `CAL_TABLE`
  at the top of `scripts/echo_ad2.py`, by instrument serial number.
- The deployment name must match the site's (the ERDDAP dataset ID without the `Thhmm` time),
  e.g. `amlr08-20261119` for `amlr08-20261119T2159`.
- `python scripts/echo_plot.py echo/amlr08-20261119_echo.nc` writes echograms (70 kHz, 120 kHz,
  120 − 70 kHz) to a PNG next to the file (needs `matplotlib`).


### Real-time curtains from the glider's own files

The real-time upload to the IOOS Glider DAC is not regular, so `scripts/realtime_tbd.py` builds the
real-time curtain grid straight from the deployment folder's `.tbd`/`.sbd` files
(`realtime/<deployment>_glider-realtime-5m.nc`, same 5 m grid and samples as the ERDDAP real-time
grids). On GitHub the site uses, for each real-time deployment, whichever is newer: the ERDDAP
real-time grid, or the glider-file grid combined with the ERDDAP profiles from before the glider
files start. Delayed-mode data always replace both. Values from the glider's files are raw (no
dark-count or other corrections); the deployment page says so.

Local builds of the site (`build_site.py` with your L3 folder) do not include `realtime/`;
those deployments are built on GitHub.

### Glider health (real-time page)

The real-time page has a **glider health** table: one row per glider out now with last report,
distance over the last 24 h, battery % remaining and the date the 15% recovery reserve is reached,
camera and echosounder storage, whether every instrument that is switched on is still sending data,
the hull check, and which limit is reached first. Click a row for its plots. Each deployment page
also shows a one-line summary above its curtain.

`scripts/glider_health.py` builds `health/<deployment>_health.nc` from the files in each deployment
folder (battery, hull, GPS and `c_*_on` from the `.sbd`/`.scd` files; the time each instrument's data
last arrived from the `.tbd`/`.tcd` files). Camera and echosounder storage come from `camera/` and `echo/`.

```
python scripts/glider_health.py --all
git add health
```

Battery capacity (Ah) by glider and the recovery reserve are in `gliders.json`; capacity can change
between deployments, so a deployment entry overrides the glider's:

```json
"battery": {"reserve_pct": 15,
            "capacity_ah": {"amlr06": 800, "amlr08": 800, "calanus": 300, "chovy": 300},
            "deployments": {"chovy-20270301": {"capacity_ah": 400}}}
```

### Camera storage (SoloCam, real-time)

The glider's science computer logs `sci_solocam_image_files` and `sci_solocam_free_disk_space`.
They come home in the `.tbd`/`.tcd` files but are not in esdglider's NetCDF output (or on ERDDAP),
so `scripts/solocam_tbd.py` reads them straight from those files with dbdreader (plain or
compressed files and caches). The real-time page's glider health table shows images on disk, images per day,
free space, the rate it is being used and the date the camera is expected to run out of space,
with a check that the image count is still going up.

On the computer with the science files:

```
python scripts/solocam_tbd.py --all
python scripts/glider_health.py --all
git add camera health
git commit -m "Update camera status"
git push
```

- `--all` processes every deployment folder in the active-gliders folder (see
  [Files from active gliders](#files-from-active-gliders)); folders without solocam data are skipped.
  Card size per deployment (adds "% used"): `"camera": {"chovy-20261203": {"disk_gb": 2000}}` in
  `gliders.json`. One deployment at a time: `python scripts/solocam_tbd.py "<folder>" chovy-20261203`.
- Cache files (`.cac`) are kept in `cache/`; any a glider needs that are not there are downloaded from
  [SWFSC/standard-glider-files](https://github.com/SWFSC/standard-glider-files) (internet needed).
- Free disk space is read as **MB**: the glider's sensor list labels it `gbytes`, but only MB gives
  sensible numbers (0.5–2.1 MB per image, 0.4–1.6 TB free). Set `"free_units"` for that deployment in `gliders.json` if a
  camera reports differently.
- Each run rebuilds `camera/<deployment>_camera.nc` from every file in the folder; values from
  before the day before the deployment date are dropped.

### Regions

`regions.json` lists named lat/lon boxes (Antarctic Peninsula, Hawaii, Northern and Southern
California, split at 36°N). Each deployment is assigned by its median position; anything
outside every box is "Other". When more than one region is present, the overview page shows
region buttons above the map (`_regionbar.md`, opening on the region with the most recent data;
`?region=<name>` or `?region=All` in the address overrides that), the map's year and project
chips list only the selected region's, the Deployments page is grouped by region, and the
viewer's picker is grouped too. Edit the boxes or names freely, then rerun the build.

### Project labels

`projects.json` maps the start of each file's `project` attribute to the short label shown on
the site, e.g. "CalCOFI Survey Augmentation" → "CalCOFI Augmentation". The full name stays on
each deployment page. Unlisted projects are shortened to the text before any colon. Edit the
list and rerun the build; the labels update without reprocessing any data.

### Bathymetry

Put one GEBCO grid per region (download at [download.gebco.net](https://download.gebco.net),
2D netCDF, ice-surface elevation) in the NetCDF folder or one folder below it, keeping
"gebco" in the file name. Each deployment uses whichever grid covers at least 95% of its
positions (the smallest such grid if several do); deployments with no covering grid are
built without seafloor and the build prints a note.

## Ocean currents on the real-time page

`scripts/fetch_currents.py` runs in every build. For each glider sending real-time data it
writes `currents/currents.json` (not committed): Copernicus Marine model currents (yesterday to
+5 days, every model level down to the glider's dive depth), on the US West Coast NOAA WCOFS
model currents and HF radar surface currents for the last 24 h, and the glider's own
depth-averaged currents for the last 7 days (`u`, `v` from the real-time dataset, which
`fetch_erddap.py` keeps in each real-time grid as `dac_u`, `dac_v`, ...; values that cannot be
real, such as `u` equal to `v` for every dive, are left off with a note). `scripts/fetch_satellite.py`
(called from the same step) adds satellite SST (MUR, CoastWatch ERDDAP) and chlorophyll
(Copernicus-GlobColour gap-free and observed-only) images around each glider for the last 7 days
(and, for gliders south of 50°S, NOAA/NSIDC near-real-time CDR sea ice concentration, G10016 v4,
read from NSIDC's public HTTPS archive),
plus the satellite value at the glider beside its 0–5 m temperature and 0–10 m night chlorophyll.
`scripts/fetch_spray.py` (same step) adds the SIO CUGN Spray gliders on Line 90 inshore of 119.5°W, from the IOOS Glider DAC, for the map's "Other gliders" layer (off by default).
`scripts/fetch_matchups.py` does the same for every deployment, one value per day, for the strip
above the curtain (`viewer/data/<name>.sat.json`, cached in `.erddap-cache/matchups`). `realtime_map/index.html` (written by `build_site.py` from
`scripts/currents_map.py`) draws them, with day and depth sliders.

The model layer needs a free Copernicus Marine account
(<https://data.marine.copernicus.eu/register>). Add its user name and password as repository
secrets named `COPERNICUSMARINE_SERVICE_USERNAME` and `COPERNICUSMARINE_SERVICE_PASSWORD`
(Settings → Secrets and variables → Actions → New repository secret). Without them the map
shows the gliders and HF radar only, with a note.

## Size

About 120 MB of data for 16 deployments (~7.5 MB each). GitHub Pages allows published sites up to
1 GB, so roughly 130 deployments at the current resolution. Beyond that, reduce precision or host
the data files outside the repository.

## Data and credits

Glider data: NOAA SWFSC Ecosystem Science Division Glider Team, public domain (CC0-1.0),
processed with pyglider and esdglider. Bathymetry: GEBCO_2026 Grid,
doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa.
