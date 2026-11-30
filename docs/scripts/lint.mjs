#!/usr/bin/env node
// Static lint for docs/:
// 1. Every sidebar link resolves to a Markdown file
// 2. Every internal Markdown link, anchor, and image resolves to an existing file/anchor
// 3. Every citation [[key]](../references.md#key) exists in references.json
// 4. Every one of the 110 references in references.json is cited at least once
// 5. Every <Demo name="..."> matches an existing Vue component in slides/components/
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { sidebar } from '../.vitepress/sidebar.mjs'

const docsDir = fileURLToPath(new URL('..', import.meta.url))
const repoDir = resolve(docsDir, '..')
const slidesCompDir = join(repoDir, 'slides', 'components')
const refs = JSON.parse(readFileSync(join(docsDir, 'references.json'), 'utf8'))
const refKeys = new Set(Object.keys(refs))
const citedKeys = new Set()
const errors = []

function walkMd(dir, out = []) {
  for (const name of readdirSync(dir)) {
    if (name === 'node_modules' || name === '.vitepress' || name === 'dist' || name === 'scripts' || name === 'figures') continue
    const full = join(dir, name)
    const st = statSync(full)
    if (st.isDirectory()) walkMd(full, out)
    else if (name.endsWith('.md') && name !== 'README.md') out.push(full)
  }
  return out
}

function slugify(h) {
  return h
    .toLowerCase()
    .replace(/`[^`]*`/g, (m) => m.slice(1, -1))
    .replace(/\$[^$]*\$/g, '')
    .replace(/[^\p{L}\p{N}\s-]/gu, '')
    .trim()
    .replace(/\s+/g, '-')
}

function getAnchors(mdPath) {
  const txt = readFileSync(mdPath, 'utf8')
  const anchors = new Set()
  for (const m of txt.matchAll(/<a\s+id="([^"]+)"/g)) anchors.add(m[1])
  for (const m of txt.matchAll(/^#{1,6}\s+(.+)$/gm)) anchors.add(slugify(m[1]))
  return anchors
}

// 1. Sidebar check
function checkSidebarItems(items) {
  for (const it of items) {
    if (it.link) {
      const clean = it.link.replace(/^\//, '')
      const target = clean.endsWith('/') || clean === ''
        ? join(docsDir, clean, 'index.md')
        : join(docsDir, clean + '.md')
      if (!existsSync(target)) errors.push(`Sidebar broken link: ${it.link} -> ${target}`)
    }
    if (it.items) checkSidebarItems(it.items)
  }
}
for (const group of Object.values(sidebar)) checkSidebarItems(group)

// 2-5. Scan all Markdown files
const mdFiles = walkMd(docsDir).sort()
const anchorCache = new Map()
const anchorsOf = (p) => {
  if (!anchorCache.has(p)) anchorCache.set(p, getAnchors(p))
  return anchorCache.get(p)
}

for (const file of mdFiles) {
  const relFile = relative(docsDir, file)
  const raw = readFileSync(file, 'utf8')
  // Strip fenced code blocks and inline code spans so syntax examples do not trigger false positives
  const text = raw.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]+`/g, '')

  // Citations: [[key]](../references.md#key) or [[key, ...]](../references.md#key)
  for (const m of text.matchAll(/\[\[([\w-]+)(?:[^\]]*)\]\]\(([^)]+)\)/g)) {
    const key = m[1]
    const href = m[2]
    if (!refKeys.has(key)) errors.push(`${relFile}: unknown citation key "${key}"`)
    else citedKeys.add(key)
    const hm = /references(?:\.md)?#([\w-]+)$/.exec(href)
    if (!hm || hm[1] !== key) errors.push(`${relFile}: citation "${key}" href mismatch "${href}"`)
  }

  // Images: ![alt](src)
  for (const m of text.matchAll(/!\[[^\]]*\]\(([^)]+)\)/g)) {
    const src = m[1].split(/\s+/)[0]
    if (/^https?:\/\//.test(src)) continue
    const target = src.startsWith('/') ? join(docsDir, src.slice(1)) : resolve(dirname(file), src)
    if (!existsSync(target)) {
      errors.push(`${relFile}: missing image ${src}`)
    } else if (target.endsWith('.svg')) {
      const svg = readFileSync(target, 'utf8').trim()
      if (!svg.includes('<svg') || !svg.endsWith('</svg>')) {
        errors.push(`${relFile}: invalid SVG ${src}`)
      }
    }
  }

  // Internal Markdown links: [text](href) (excluding images)
  for (const m of text.matchAll(/(?<!!)\[[^\]]+\]\(([^)]+)\)/g)) {
    const rawHref = m[1].split(/\s+/)[0]
    if (/^(https?:\/\/|mailto:|#)/.test(rawHref)) continue
    const [pathPart, hash] = rawHref.split('#')
    if (!pathPart) continue
    let target
    if (pathPart.startsWith('/')) {
      const clean = pathPart.slice(1)
      target = clean.endsWith('/') || clean === ''
        ? join(docsDir, clean, 'index.md')
        : existsSync(join(docsDir, clean)) ? join(docsDir, clean) : join(docsDir, clean + '.md')
    } else {
      target = resolve(dirname(file), pathPart)
      if (!existsSync(target) && !pathPart.endsWith('.md') && existsSync(target + '.md')) target += '.md'
      if (existsSync(target) && statSync(target).isDirectory()) target = join(target, 'index.md')
    }
    if (!existsSync(target)) {
      errors.push(`${relFile}: broken link ${rawHref}`)
    } else if (hash && target.endsWith('.md')) {
      const anchors = anchorsOf(target)
      if (!anchors.has(hash)) errors.push(`${relFile}: missing anchor #${hash} in ${pathPart}`)
    }
  }

  // Embedded demos: <Demo name="ComponentName"
  for (const m of text.matchAll(/<Demo\s+[^>]*name="([^"]+)"/g)) {
    const comp = m[1]
    const compPath = join(slidesCompDir, `${comp}.vue`)
    if (!existsSync(compPath)) errors.push(`${relFile}: missing Demo component ${comp}.vue`)
  }
}

// Check all 110 references are cited at least once
const uncited = [...refKeys].filter((k) => !citedKeys.has(k))
if (uncited.length > 0) {
  errors.push(`Uncited references (${uncited.length}/${refKeys.size}): ${uncited.join(', ')}`)
}

console.log(`Checked ${mdFiles.length} Markdown files, ${citedKeys.size}/${refKeys.size} references cited.`)
if (errors.length > 0) {
  console.error(`\nFound ${errors.length} lint error(s):`)
  for (const e of errors) console.error('  - ' + e)
  process.exit(1)
}
console.log('docs lint passed with 0 errors.')
