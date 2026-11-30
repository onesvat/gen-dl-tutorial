import { chromium } from 'playwright-chromium'
// Usage: node scripts/check.mjs [url] [screenshot dir]
// The URL is that of a running dev server or static build; default http://localhost:3030 (Turkish deck).
// For the English deck pass the port of `just dev-en` (http://localhost:3031) or the built `/en` path.
// Visits every slide and reports KaTeX errors, overflow, derivation panels (stepped to the end) and console/network errors.
// Exits with status 1 if anything was reported, so it can be used as a CI gate.
const [U0 = 'http://localhost:3030', out] = process.argv.slice(2)
const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1280, height: 720 } })
const errs = []
p.on('pageerror', e => { if (!/Wake Lock/.test(String(e))) errs.push(`[${p.url()}] ${e}`) })
const U = U0.replace(/\/$/, '')
// A 404 on the slide document itself is how GitHub Pages serves SPA deep links (via 404.html); not an error.
const slideDoc = new RegExp('^' + U.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '/\\d+/?(\\?.*)?$')
p.on('response', r => { if (r.status() >= 400 && !(r.status() === 404 && r.request().isNavigationRequest() && slideDoc.test(r.url()))) errs.push(`[${p.url()}] HTTP ${r.status()} ${r.url()}`) })
p.on('console', m => {
  if (m.type() !== 'error' || /FloatingVue|Wake Lock/.test(m.text())) return
  if (/status of 404/.test(m.text()) && slideDoc.test(m.location().url || '')) return  // same Pages deep-link 404
  errs.push(`[${p.url()}] ${m.text()}`)
})
let problems = 0
// A shared slide URL may have a trailing slash. Its cards still target deck routes.
await p.goto(`${U}/2/`, { waitUntil: 'domcontentloaded' })
await p.locator('.slidev-page-2 a.card').first().click()
await p.waitForURL(`${U}/giris`, { timeout: 5000 })
await p.waitForSelector('.slidev-page-3')

await p.goto(`${U}/1`, { waitUntil: 'domcontentloaded' })
await p.waitForSelector('.slidev-page-1')
const total = await p.evaluate(() => window.__slidev__?.nav?.total || 43)
for (let n = 1; n <= total; n++) {
  await p.goto(`${U}/${n}?clicks=99`, { waitUntil: 'domcontentloaded' })
  await p.waitForSelector('.slidev-page-' + n)
  await p.waitForTimeout(550)
  const clicks = Number(new URL(p.url()).searchParams.get('clicks') || 0)
  const slide = p.locator('.slidev-page-' + n)
  const kerr = await p.locator('.katex-error').count()
  // overflow: does the slide content exceed 720 px?
  const raw = await p.evaluate((n) => { const el = document.querySelector('.slidev-page-' + n); if (!el) return []; const t = el.innerText; return (t.match(/\$[^$\n]{1,60}\$|\\(frac|theta|alpha|mathbb|mathcal|sqrt|odot|varepsilon|nabla)\b/g) || []).slice(0, 3) }, n)
  if (raw.length) { problems++; console.log(`RAW FORMULA slide ${n}: ${raw.join(' | ')}`) }
  const over = await p.evaluate((n) => { const el = document.querySelector('.slidev-page-' + n + ' .slidev-layout'); return el ? el.scrollHeight - el.clientHeight : -1 }, n)
  const ders = slide.locator('button:has-text("∑")')
  const nd = await ders.count()
  let dinfo = []
  for (let i = 0; i < nd; i++) {
    await ders.nth(i).click(); await p.waitForTimeout(400)
    const nx = p.locator('.deriv-panel button:has-text("sonraki adım"), .deriv-panel button:has-text("next step")')
    for (let k = 0; k < 12 && await nx.count() && await nx.isEnabled(); k++) { await nx.click(); await p.waitForTimeout(150) }
    await p.waitForTimeout(300)
    const k2 = await p.locator('.katex-error').count()
    const pover = await p.evaluate(() => { const el = document.querySelector('.deriv-panel'); if (!el) return 'missing'; const r = el.getBoundingClientRect(); return (r.bottom > 720 || el.scrollHeight > el.clientHeight + 4) ? 'OVERFLOW' : 'ok' })
    if (out) await p.screenshot({ path: `${out}/d${String(n).padStart(2,'0')}_${i}.png` })
    dinfo.push({ ok: pover === 'ok' && k2 === 0, text: `derivation${i}: panel=${pover} katexErr=${k2}` })
    await p.keyboard.press('Escape'); await p.waitForTimeout(250)
  }
  const dtext = dinfo.map(d => d.text).join(' ')
  if (kerr || over > 4 || dinfo.some(d => !d.ok)) { problems++; console.log(`PROBLEM slide ${n} (clicks=${clicks}): katexErr=${kerr} overflow=${over}px ${dtext}`) }
  else console.log(`ok ${n} clicks=${clicks} ${dtext}`)
}
console.log(errs.length ? errs.join('\n') : 'no console/network errors'); await b.close()
console.log(`${total - problems}/${total} slides ok, ${errs.length} console/network errors`)
process.exit(problems || errs.length ? 1 : 0)
