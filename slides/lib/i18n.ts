// UI language of the running deck. Turkish is the default; slides.en.md sets `lang: en` in its headmatter
// (slides.md sets `lang: tr`),
// which Slidev exposes through `configs`. Use only in components (not in Web Workers).
import { configs } from '@slidev/client'

export type Lang = 'tr' | 'en'

export const lang: Lang = (configs as { lang?: string }).lang === 'en' ? 'en' : 'tr'
export const isEn = lang === 'en'

/** Pick the string for the running deck: `t('▶ v_θ sıfırdan eğit', '▶ train v_θ from scratch')`. */
export const t = <T = string>(tr: T, en: T): T => (isEn ? en : tr)

/** Integer with thousands separators: "786 432" (Turkish deck) or "786,432" (English deck). */
export const fmtInt = (v: number) =>
  isEn ? v.toLocaleString('en-US') : v.toLocaleString('tr-TR').replace(/\./g, ' ')
