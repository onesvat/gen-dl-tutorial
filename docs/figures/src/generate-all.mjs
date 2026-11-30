#!/usr/bin/env node
// Regenerates all 38 English SVG figures under docs/figures/.
import { mkdirSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'
import { buildPart1 } from './part1.mjs'
import { buildPart2 } from './part2.mjs'
import { buildPart3 } from './part3.mjs'

const outDir = fileURLToPath(new URL('..', import.meta.url))
mkdirSync(outDir, { recursive: true })

const all = { ...buildPart1(), ...buildPart2(), ...buildPart3() }
const names = Object.keys(all).sort()

for (const name of names) {
  writeFileSync(join(outDir, name), all[name], 'utf8')
}

console.log(`Generated ${names.length} SVG figures in ${outDir}`)
