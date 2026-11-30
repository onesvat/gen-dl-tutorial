// Serves the built docs the way GitHub Pages does: docs at <base>docs/, deck assets at <base>assets/, clean URLs.
// Usage: node scripts/serve.mjs [port]   (build first; DECK_BASE must match the build, default /)
import { createReadStream, existsSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { extname, join, normalize } from 'node:path'
import { fileURLToPath } from 'node:url'

const base = process.env.DECK_BASE || '/'
const port = Number(process.argv[2] || 4318)
const at = (p) => fileURLToPath(new URL(p, import.meta.url))
const roots = [[`${base}docs/`, at('../.vitepress/dist/')], [base, at('../../slides/public/')]]
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.webp': 'image/webp', '.png': 'image/png', '.jpg': 'image/jpeg', '.mp4': 'video/mp4', '.webm': 'video/webm', '.woff2': 'font/woff2' }

createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0])
  for (const [prefix, root] of roots) {
    if (!url.startsWith(prefix)) continue
    const f = normalize(join(root, url.slice(prefix.length)))
    if (!f.startsWith(root)) break
    const hit = [f, `${f}.html`, join(f, 'index.html')].find(x => existsSync(x) && statSync(x).isFile())
    if (hit) {
      res.setHeader('Content-Type', MIME[extname(hit)] || 'application/octet-stream')
      return createReadStream(hit).pipe(res)
    }
  }
  res.statusCode = 404
  res.end('not found')
}).listen(port, () => console.log(`http://localhost:${port}${base}docs/`))
