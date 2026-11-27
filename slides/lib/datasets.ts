import { gaussian, mulberry32, type Rng } from './rng'

export type Vec2 = [number, number]
export type DatasetName = 'gauss8' | 'moons' | 'spiral' | 'smiley' | 'checker'

// `label` is Turkish, `labelEn` English (this file is also used by Web Workers, so it does not import lib/i18n).
export const DATASETS: { id: DatasetName, label: string, labelEn: string }[] = [
  { id: 'gauss8', label: '8 Gauss', labelEn: '8 Gaussians' },
  { id: 'moons', label: 'İki ay', labelEn: 'Two moons' },
  { id: 'spiral', label: 'Spiral', labelEn: 'Spiral' },
  { id: 'smiley', label: 'Gülen yüz', labelEn: 'Smiley face' },
  { id: 'checker', label: 'Dama', labelEn: 'Checkerboard' },
]

// All datasets live roughly in [-3, 3]² with unit-order variance,
// so they are on the same scale as N(0, I) noise.
function one(name: DatasetName, rng: Rng): Vec2 {
  switch (name) {
    case 'gauss8': {
      const k = Math.floor(rng() * 8)
      const a = (2 * Math.PI * k) / 8
      return [2 * Math.cos(a) + 0.12 * gaussian(rng), 2 * Math.sin(a) + 0.12 * gaussian(rng)]
    }
    case 'moons': {
      const a = Math.PI * rng()
      const up = rng() < 0.5
      const x = up ? Math.cos(a) : 1 - Math.cos(a)
      const y = up ? Math.sin(a) : 0.5 - Math.sin(a)
      return [1.6 * (x - 0.5) + 0.08 * gaussian(rng), 1.6 * (y - 0.25) + 0.08 * gaussian(rng)]
    }
    case 'spiral': {
      const r = Math.sqrt(rng())
      const a = r * 3.2 * Math.PI + (rng() < 0.5 ? 0 : Math.PI)
      return [2.4 * r * Math.cos(a) + 0.07 * gaussian(rng), 2.4 * r * Math.sin(a) + 0.07 * gaussian(rng)]
    }
    case 'smiley': {
      const u = rng()
      if (u < 0.5) { // mouth: lower arc
        const a = Math.PI * (1.15 + 0.7 * rng())
        return [1.5 * Math.cos(a) + 0.07 * gaussian(rng), 1.5 * Math.sin(a) + 0.2 + 0.07 * gaussian(rng)]
      }
      const left = u < 0.75
      return [(left ? -0.8 : 0.8) + 0.18 * gaussian(rng), 0.9 + 0.18 * gaussian(rng)]
    }
    case 'checker': {
      const i = Math.floor(rng() * 4), j = Math.floor(rng() * 4)
      const jj = (j * 2 + (i % 2)) % 4
      return [-2 + i + rng(), -2 + jj + rng()]
    }
  }
}

export function sampleDataset(name: DatasetName, n: number, seed = 1): Vec2[] {
  const rng = mulberry32(seed)
  return Array.from({ length: n }, () => one(name, rng))
}

export function sampleGaussian(n: number, seed = 2): Vec2[] {
  const rng = mulberry32(seed)
  return Array.from({ length: n }, () => [gaussian(rng), gaussian(rng)] as Vec2)
}
