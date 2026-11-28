# Virtual studio (in-camera virtual production on a TV)

Software for a presenter who films vertical (9:16) short videos in front of a 75" TV that shows a backdrop rendered
from the exact camera viewpoint; the area above the TV is replaced by a rendered set extension (no green screen).
Two first use cases: **Fanfa** (festival app, south-west France) and **Cartes sur Table** (neutral political-information app).

**Talk to the user in French.** Everything in the repository is **English** (public repo): code, identifiers,
comments, docs, commit messages. The UI is **bilingual French / English** with a language switch: every user-facing
string goes through `studio.i18n.tr()` (Python) or `t()` from `web/src/shared/i18n.ts` (web); the French catalog
`locales/fr.json` must be complete. The private project brief (French, personal) is `local/recap-fr.md`: never copy
personal details (names, emails) into the repo; say "the presenter".

## Rules

- **Contracts**: `ARCHITECTURE.md` (frames, pixel convention, colour, frame path, protocol, API). Shared models:
  `studio/contracts.py`. Marker layout: `studio/patterns/layout.py`. Do not bypass or duplicate them.
- **All hardware values and thresholds come from `config/studio.yaml`** (`studio.config.load_config()`), currently tuned
  for the reference rig (Xiaomi TV S Pro Mini LED 75", DJI Osmo Pocket 4P, Insta360 X5). No magic numbers in code.
  `config/local.yaml` (not committed) holds machine overrides; tests use `load_config(use_local=False)`.
- Python: `.venv\Scripts\python.exe` (3.13, numpy 2.5, opencv-contrib 5.1, colour-science 0.4.7, scipy, fastapi).
  Check OpenCV/ArUco calls against the installed version. MediaPipe, OpenColorIO, camera-match are not installed:
  optional, with fallbacks. No CUDA (AMD GPU).
- Images are RGB throughout the Python code (I/O via `studio.image_io`).
- `colour` prints a Matplotlib warning on import: harmless, filtered in `studio/__init__.py`.
- Web: `web/` (Vite + TypeScript; React for the pilot console and calculator; three.js for the TV page and gallery).
- Tests: `.venv\Scripts\python.exe -m pytest` and `cd web; npm test`. Real hardware is not available here: everything is
  validated in the simulator `studio.simulation`, which is independent from the estimators.
- Backdrops: **never large dark areas** (the panel reflects the room in the blacks); automatic check L* ≥ 30.
- 3D props will come from Pixal3D via `..\modeles-3d\scripts\generer.py` (see its CLAUDE.md); never start a generation unasked.
