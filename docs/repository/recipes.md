# Recipes and troubleshooting

## Add an interactive demo

1. Create `slides/components/MyDemo.vue`. Put computation that does not touch the DOM into `slides/lib/`.
2. Draw with `setupCanvas` and the colours in `C` from `lib/plot.ts`. Use `mulberry32` and not `Math.random`.
3. Wrap each visible string in `t('…', '…')`.
4. If one update takes longer than a frame, move it to a worker:
   `new Worker(new URL('../lib/my.worker.ts', import.meta.url), { type: 'module' })`. Terminate it in `onUnmounted`.
5. Build asset addresses from `import.meta.env.BASE_URL`.
6. Add `<MyDemo />` to a slide in **both** decks.
7. Add a row to `docs/demos.md`.
8. Run `just check` and `just check-en`.

## Embed a demo in the documentation

```md
<Demo name="MyDemo" title="What to look for." slide="12" />
```

`name` is the component file without its extension. `slide` is optional and links to the English deck. Text inside the tag becomes a note.

## Add a toy dataset

1. Add a case to `one` and an entry to `DATASETS` in `lib/datasets.ts`, with both labels.
2. Add the same distribution to `sample` in `ddpm_2d.py`, and its name to the lists in `ddpm_2d.py` and `fm_2d.py`.
3. Keep the values roughly within $[-3,3]^2$, on the same scale as the noise.
4. Run `ddpm_2d.py` and then `fm_2d.py`, and commit the new JSON files.

## Replace the model behind a real-model demo

1. Change the model id or prompt in the script and run only its sub-task, for example `uv run python sd_assets.py d8`.
2. Open the demo in both decks and check captions that quote numbers.
3. Update `LICENSE-CONTENT.md`: generated images follow the licence of the model.
4. Run `measure.py` for that script if you quote its cost.

## Add a page or a source to this documentation

1. Add the Markdown file and an entry in `docs/.vitepress/sidebar.mjs`.
2. Cite with `[[key, locator]](../references.md#key)`. On GitHub the key is visible; on the site it becomes a number.
3. Add new keys to `docs/references.json` with data from the publisher, DOI or arXiv record, then run `pnpm refs`.
4. Run `pnpm lint`, `pnpm build`, `pnpm preview` and `pnpm check`.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| A demo stays empty and the console shows 404 for `assets/…` | wrong base path | rebuild with the base path you serve from |
| The English deck disappears after a build | `slidev build` emptied `dist/` | `just build-all` |
| Arrow keys move a slider and not the slide | a new control keeps focus | extend the selector in `setup/main.ts` |
| DDPM samples form the wrong shape after an edit | Python and TypeScript definitions differ | see [Keeping both sides in sync](precompute.md#keeping-both-sides-in-sync) |
| `torch.cuda.is_available()` is false | driver older than the CUDA build in `uv.lock` | toy scripts run on the CPU; for the others install a matching PyTorch build |
| `fm_2d.py` cannot find a JSON file | `ddpm_2d.py` has not run | run the scripts in order |
| `wan_clip.py` is very slow | less than 14 GB of free GPU memory at start | free memory; the script uses offloading otherwise |
| PDF export stops | Chromium is missing | `pnpm exec playwright install chromium` |
| Opening `dist/index.html` directly shows a blank page | modules need a web server | `just serve` |
