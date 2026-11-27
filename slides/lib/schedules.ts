// DDPM noise schedules: ᾱ_t = ∏_{s≤t} (1 − β_s), t = 1…T.
export type ScheduleName = 'linear' | 'cosine'
export const T = 1000

export function alphaBar(name: ScheduleName, steps = T): Float64Array {
  const ab = new Float64Array(steps + 1)
  ab[0] = 1
  if (name === 'linear') {
    // Ho et al. (2020): β linear 1e-4 → 0.02
    let prod = 1
    for (let t = 1; t <= steps; t++) {
      const beta = 1e-4 + ((0.02 - 1e-4) * (t - 1)) / (steps - 1)
      prod *= 1 - beta
      ab[t] = prod
    }
  }
  else {
    // Nichol & Dhariwal (2021): ᾱ_t = f(t)/f(0), f(t) = cos²(((t/T)+s)/(1+s) · π/2)
    const s = 0.008
    const f = (t: number) => Math.cos(((t / steps + s) / (1 + s)) * Math.PI / 2) ** 2
    for (let t = 1; t <= steps; t++) ab[t] = Math.max(f(t) / f(0), 1e-5)
  }
  return ab
}

export function betaAt(ab: Float64Array, t: number) {
  return 1 - ab[t] / ab[t - 1]
}
