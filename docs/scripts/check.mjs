#!/usr/bin/env node
// Playwright smoke test for the built VitePress docs site.
// Visits every page in the sidebar + home + demos + references, checking:
//   - HTTP 200 response
//   - 0 console errors & 0 uncaught page errors
//   - 0 KaTeX rendering errors (.katex-error)
//   - 0 broken images (complete && naturalWidth > 0)
//   - 0 horizontal overflow at desktop (1280x800) and mobile (390x844) widths
//   - Embedded <Demo> wrappers render non-empty content
// Usage: node scripts/check.mjs [baseUrl]   (default: starts scripts/serve.mjs on an ephemeral port)
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-chromium'
import { sidebar } from '../.vitepress/sidebar.mjs'

const serveScript = fileURLToPath(new URL('./serve.mjs', import.meta.url))

function collectRoutes() {
  const routes = new Set(['/', '/demos', '/references'])
  const walk = (items) => {
    for (const it of items) {
      if (it.link) routes.add(it.link)
      if (it.items) walk(it.items)
    }
  }
  for (const group of Object.values(sidebar)) walk(group)
  return [...routes]
}

async function startServer(port) {
  const proc = spawn(process.execPath, [serveScript, String(port)], { stdio: ['ignore', 'pipe', 'pipe'] })
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('serve.mjs timed out')), 10000)
    proc.stdout.on('data', (d) => {
      if (d.toString().includes('http://')) {
        clearTimeout(timer)
        resolve()
      }
    })
    proc.on('exit', (code) => {
      clearTimeout(timer)
      reject(new Error(`serve.mjs exited early (${code})`))
    })
  })
  return proc
}

const providedUrl = process.argv[2]
const port = 4319
let serverProc = null
let baseUrl = providedUrl

if (!baseUrl) {
  serverProc = await startServer(port)
  baseUrl = `http://localhost:${port}/docs`
}
baseUrl = baseUrl.replace(/\/$/, '')

const routes = collectRoutes()
const failures = []
const browser = await chromium.launch()

try {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } })
  const page = await context.newPage()

  for (const route of routes) {
    const url = `${baseUrl}${route === '/' ? '/' : route}`
    const consoleErrors = []
    const pageErrors = []
    const onConsole = (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text())
    }
    const onPageError = (err) => pageErrors.push(String(err))
    page.on('console', onConsole)
    page.on('pageerror', onPageError)

    const resp = await page.goto(url, { waitUntil: 'networkidle', timeout: 30000 })
    const status = resp ? resp.status() : 0
    if (status !== 200) failures.push(`${route}: HTTP ${status}`)

    // Wait briefly for any mounted Vue demos / images
    await page.waitForTimeout(250)

    const metrics = await page.evaluate(() => {
      const katexErrors = [...document.querySelectorAll('.katex-error')].map((el) => el.textContent?.trim() || 'katex-error')
      const brokenImgs = [...document.querySelectorAll('img')]
        .filter((img) => !img.complete || img.naturalWidth === 0)
        .map((img) => img.getAttribute('src'))
      const overflowDesktop = document.documentElement.scrollWidth - window.innerWidth
      const demoBoxes = document.querySelectorAll('.demo-frame').length
      const emptyDemos = [...document.querySelectorAll('.demo-frame')]
        .filter((el) => el.getBoundingClientRect().height < 40).length
      return { katexErrors, brokenImgs, overflowDesktop, demoBoxes, emptyDemos }
    })

    if (consoleErrors.length) failures.push(`${route}: console errors: ${consoleErrors.join(' | ')}`)
    if (pageErrors.length) failures.push(`${route}: page errors: ${pageErrors.join(' | ')}`)
    if (metrics.katexErrors.length) failures.push(`${route}: KaTeX errors: ${metrics.katexErrors.join(', ')}`)
    if (metrics.brokenImgs.length) failures.push(`${route}: broken images: ${metrics.brokenImgs.join(', ')}`)
    if (metrics.overflowDesktop > 2) failures.push(`${route}: desktop horizontal overflow (${metrics.overflowDesktop}px)`)
    if (metrics.emptyDemos > 0) failures.push(`${route}: ${metrics.emptyDemos} embedded demo(s) collapsed (<40px)`)

    page.off('console', onConsole)
    page.off('pageerror', onPageError)
  }

  // Also check mobile viewport overflow on key pages
  await page.setViewportSize({ width: 390, height: 844 })
  for (const route of ['/', '/guide/', '/guide/01-introduction', '/guide/10-ddpm', '/guide/15-flow-matching', '/references']) {
    await page.goto(`${baseUrl}${route === '/' ? '/' : route}`, { waitUntil: 'networkidle', timeout: 30000 })
    const overflowMobile = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    if (overflowMobile > 2) failures.push(`${route}: mobile horizontal overflow (${overflowMobile}px)`)
  }
} finally {
  await browser.close()
  if (serverProc) serverProc.kill()
}

console.log(`Checked ${routes.length} routes with Playwright.`)
if (failures.length > 0) {
  console.error(`\nFound ${failures.length} check failure(s):`)
  for (const f of failures) console.error('  - ' + f)
  process.exit(1)
}
console.log('docs Playwright check passed with 0 errors.')
