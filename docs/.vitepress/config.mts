import { fileURLToPath } from 'node:url'
import { createReadStream, existsSync, statSync } from 'node:fs'
import { extname, join, normalize } from 'node:path'
import { presetWind3 } from 'unocss'
import UnoCSS from 'unocss/vite'
import { defineConfig } from 'vitepress'
import { katex } from '@mdit/plugin-katex'
import { citations } from './citations.mjs'
import { sidebar } from './sidebar.mjs'

// The docs are published under <deck base>docs/, e.g. /gen-dl-tutorial/docs/ on GitHub Pages.
// Demos are the slide deck's own Vue components; they load weights and images from the deck's assets/ folder,
// so nothing is duplicated. In dev a middleware serves slides/public at that path (scripts/serve.mjs does it for a build).
const deckBase = process.env.DECK_BASE || '/'
const slides = fileURLToPath(new URL('../../slides', import.meta.url))
const stub = fileURLToPath(new URL('./theme/slidev-client.ts', import.meta.url))
const i18n = fileURLToPath(new URL('./theme/i18n.ts', import.meta.url))

const MIME: Record<string, string> = { '.json': 'application/json', '.bin': 'application/octet-stream', '.webp': 'image/webp', '.png': 'image/png', '.jpg': 'image/jpeg', '.mp4': 'video/mp4', '.webm': 'video/webm' }

function deckAssets() {
  const serve = (req: any, res: any, next: any) => {
    const url = decodeURIComponent((req.url || '').split('?')[0])
    const prefix = `${deckBase}assets/`
    if (!url.startsWith(prefix)) return next()
    const root = join(slides, 'public', 'assets')
    const f = normalize(join(root, url.slice(prefix.length)))
    if (!f.startsWith(root) || !existsSync(f) || !statSync(f).isFile()) return next()
    res.setHeader('Content-Type', MIME[extname(f)] || 'application/octet-stream')
    createReadStream(f).pipe(res)
  }
  return {
    name: 'deck-assets',
    enforce: 'pre' as const,
    configureServer(s: any) { s.middlewares.use(serve) },
    transform(code: string, id: string) {
      if (!id.startsWith(slides) || !code.includes('import.meta.env.BASE_URL')) return
      return { code: code.replaceAll('import.meta.env.BASE_URL', JSON.stringify(deckBase)), map: null }
    },
    resolveId(id: string, importer?: string) {
      if (id === '@slidev/client') return stub
      if (importer?.startsWith(slides) && /\/lib\/i18n$/.test(id)) return i18n
    },
  }
}

export default defineConfig({
  title: 'Modern Generative Deep Learning',
  description: 'How generative AI works, from probability to video models, and how this repository works.',
  lang: 'en',
  base: `${deckBase}docs/`,
  cleanUrls: true,
  lastUpdated: false,
  srcExclude: ['README.md', 'scripts/**', 'figures/src/**'],
  head: [['link', { rel: 'icon', href: 'data:,' }]],
  markdown: {
    config(md) {
      md.use(katex, { output: 'htmlAndMathml', throwOnError: false, strict: false })
      md.use(citations)
    },
  },
  vite: {
    plugins: [
      deckAssets(),
      UnoCSS({ presets: [presetWind3()], content: { filesystem: [join(slides, 'components/*.vue')], pipeline: { include: [/slides\/components\/.*\.vue/] } } }) as any,
    ],
    resolve: { dedupe: ['vue'] },
    server: { fs: { allow: [fileURLToPath(new URL('../..', import.meta.url))] } },
    worker: { format: 'es' },
    build: { chunkSizeWarningLimit: 1500 },
  },
  themeConfig: {
    nav: [
      { text: 'How generative AI works', link: '/guide/' },
      { text: 'How this repository works', link: '/repository/' },
      { text: 'Demo map', link: '/demos' },
      { text: 'References', link: '/references' },
    ],
    sidebar,
    outline: [2, 3],
    search: { provider: 'local' },
    socialLinks: [{ icon: 'github', link: 'https://github.com/onesvat/gen-dl-tutorial' }],
    editLink: { pattern: 'https://github.com/onesvat/gen-dl-tutorial/edit/main/docs/:path' },
    footer: { message: 'Text CC BY 4.0 · Code MIT', copyright: '© 2026 Onur Nesvat' },
  },
})
