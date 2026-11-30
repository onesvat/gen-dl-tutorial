// Replaces slides/lib/i18n.ts in the docs build: the documentation is English only.
export type Lang = 'tr' | 'en'
export const lang: Lang = 'en'
export const isEn = true
export const t = <T = string>(_tr: T, en: T): T => en
export const fmtInt = (v: number) => v.toLocaleString('en-US')
