# Build, languages and publishing

## Commands

| Task | Command | Folder |
|---|---|---|
| Turkish deck, live | `pnpm dev` → `localhost:3030` | `slides/` |
| English deck, live | `pnpm dev:en` → `localhost:3031` | `slides/` |
| Both decks, static | `just build-all /gen-dl-tutorial/` | `slides/` |
| Check every slide | `node scripts/check.mjs <url>` | `slides/` |
| PDF export | `just pdf`, `just pdf-en` | `slides/` |
| Documentation, live | `pnpm dev` → `localhost:3032/docs/` | `docs/` |
| Documentation, static | `pnpm build`, then `pnpm preview` | `docs/` |
| Check the documentation | `pnpm lint`, `pnpm check` | `docs/` |

Run `pnpm install` once in each folder. Playwright needs a browser once: `pnpm exec playwright install chromium`.

## Base paths

| Content | Address | How it is set |
|---|---|---|
| Turkish deck | `/gen-dl-tutorial/` | `slidev build --base` |
| English deck | `/gen-dl-tutorial/en/` | `slidev build slides.en.md --base … --out dist/en` |
| Documentation | `/gen-dl-tutorial/docs/` | `DECK_BASE=/gen-dl-tutorial/` at build time |
| Demo assets | `/gen-dl-tutorial/assets/` | copied from `slides/public` by Slidev |

`slidev build` empties its output folder. Build Turkish first, English second, documentation last.

## Languages

The decks are separate Markdown files with the same slides in the same order. Components call `t('Türkçe', 'English')` from
`lib/i18n.ts`; the language comes from `lang` in the headmatter. Workers cannot import `i18n.ts`, because it reads
Slidev's configuration, so dataset labels carry a `labelEn` field. `fmtInt` formats integers for each language. The
documentation is English only.

When you change text, change both decks, run both checks, and keep `routeAlias` values equal.

## Publishing

`.github/workflows/pages.yml` runs on each push to `main`:

1. install and build both decks;
2. copy the two PDF files and create `404.html`;
3. install and build the documentation and copy it to `dist/docs`;
4. upload `slides/dist` and deploy it to GitHub Pages.

GitHub Pages returns `404.html` for addresses without a file, such as a reload of `/gen-dl-tutorial/en/12`.
`scripts/pages-404.html` is a small script that loads the matching deck, whose router then opens the slide. For addresses under
`docs/` it loads the documentation's own "not found" page.

PDF files are not built in the workflow. Export and commit them after changing slides.

## What the checks cover

`slides/scripts/check.mjs` opens each slide in Chromium and reports KaTeX errors, raw formulas, overflow, derivation panels
that do not fit, and console or network errors.

In `docs/scripts/`:

| Script | What it checks |
|---|---|
| `refs.mjs` | generates `references.md` from `references.json` |
| `lint.mjs` | internal links and anchors; each citation exists, each reference is cited; image files exist |
| `check.mjs` | opens each page of a built site: console and network errors, math errors, horizontal overflow; opens each demo |
