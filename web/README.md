# APS-WSI Demo Web

React, Vite, and TypeScript frontend for the APS-WSI demo.

## Features

- **Run** tab: dataset selector, `.pt` embedding upload or query slide picker,
  `Replay` / `Live` mode selector, 5-stage progress bar (`Retrieval`, `Agent`,
  `Layout`, `Explanation`, `Verification`), result card with five retrieved bank
  cases and verified explanation statements, and a live **Run trace** covering
  the start card, routing, model thinking, tool results, five-case layout,
  explanation drafts with rule checks, and grader verdicts.
- **Status notices**: displays a clear notice in Replay mode when no recorded
  runs are present, and displays a notice in Live mode when Expert Opinion is
  disabled because the PRISM2 server is unavailable.
- **History** tab: lists saved runs and reopens any past run.
- **Slide comparison and printing**: displays the query slide alongside the five
  similar cases with independent zoom controls, and provides a **Print Report**
  view formatted for A4 output.
- **Thumbnails**: slide previews are fetched in the browser from the Hugging
  Face dataset `johnseenun/thesis-thumbs` (configurable via `VITE_THUMB_BASE`;
  set empty to disable), with fallback to the local API and a neutral
  placeholder.

## Development and build

```bash
npm install
npm run dev
npm run build
```

When `dist/` is built, `api/app.py` serves it directly on `/` alongside `/api`.
Research prototype; not for clinical use.
