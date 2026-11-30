// Turns the citation links used in the Markdown sources, [[key, locator]](../references.md#key),
// into numbered links. The sources stay readable on GitHub, where the key itself is shown.
import { readFileSync } from 'node:fs'
const refs = JSON.parse(readFileSync(new URL('../references.json', import.meta.url), 'utf8'))
export const order = new Map(Object.keys(refs).map((k, i) => [k, i + 1]))

export function citations(md) {
  md.core.ruler.after('inline', 'citations', (state) => {
    for (const block of state.tokens) {
      if (block.type !== 'inline' || !block.children) continue
      const ch = block.children
      for (let i = 0; i < ch.length; i++) {
        const href = ch[i].type === 'link_open' ? ch[i].attrGet('href') : null
        const m = href && /references(?:\.md|\.html)?#([\w-]+)$/.exec(href)
        if (!m || ch[i + 1]?.type !== 'text') continue
        const n = order.get(m[1])
        const txt = /^\[([\w-]+)(.*)\]$/s.exec(ch[i + 1].content)
        if (!txt || txt[1] !== m[1]) continue
        if (!n) throw new Error(`unknown reference ${m[1]}`)
        ch[i + 1].content = `[${n}${txt[2]}]`
        ch[i].attrSet('title', refs[m[1]].title)
        ch[i].attrJoin('class', 'cite')
      }
    }
  })
}
