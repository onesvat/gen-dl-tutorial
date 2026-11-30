// Generates docs/references.md from docs/references.json.
// Usage: node scripts/refs.mjs
import { readFileSync, writeFileSync } from 'node:fs'

const refs = JSON.parse(readFileSync(new URL('../references.json', import.meta.url), 'utf8'))
const keys = Object.keys(refs)

const groups = [
  ['textbook', 'Textbooks and lecture notes'],
  ['foundations', 'Foundations, architectures and evaluation'],
  ['classical', 'Classical generative models (GAN, VAE, flows, EBMs)'],
  ['diffusion', 'Diffusion, score-based models, sampling and guidance'],
  ['scaling', 'Latent diffusion, transformers and image/video systems'],
  ['flow', 'Flow matching, straight paths and few-step distillation'],
  ['advanced', 'Discrete visual models, editing, alignment, 3D and safety'],
  ['survey', 'Peer-reviewed surveys and further reading'],
]

const num = new Map(keys.map((k, i) => [k, i + 1]))

function formatEntry(key, r) {
  const n = num.get(key)
  const links = []
  if (r.doi) links.push(`[DOI](https://doi.org/${r.doi})`)
  if (r.arxiv) links.push(`[arXiv:${r.arxiv}](https://arxiv.org/abs/${r.arxiv})`)
  if (r.url && !r.doi && !r.arxiv) links.push(`[Link](${r.url})`)
  const tail = links.length ? ` · ${links.join(' · ')}` : ''
  const badge = r.verified === false ? ' *(unverified)*' : ''
  return `<a id="${key}"></a>\n**[${n}]** ${r.authors} (${r.year}). *${r.title}*. ${r.venue}.${tail}${badge}\n`
}

const out = [
  '# References',
  '',
  'Every citation in [How generative AI works](guide/index.md) links to an entry below. Bibliographic metadata is stored in [`docs/references.json`](https://github.com/onesvat/gen-dl-tutorial/blob/main/docs/references.json) and verified against Crossref, DOI or arXiv records.',
  '',
]

const seen = new Set()
for (const [gid, heading] of groups) {
  const items = keys.filter((k) => refs[k].group === gid)
  if (!items.length) continue
  out.push(`## ${heading}`, '')
  for (const k of items) {
    seen.add(k)
    out.push(formatEntry(k, refs[k]))
  }
}

const rest = keys.filter((k) => !seen.has(k))
if (rest.length) {
  out.push('## Other references', '')
  for (const k of rest) out.push(formatEntry(k, refs[k]))
}

writeFileSync(new URL('../references.md', import.meta.url), out.join('\n'))
console.log(`Wrote docs/references.md (${keys.length} references)`)
