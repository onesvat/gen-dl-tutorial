// Figures for Part III (Chapters 13-18)
import { C, svgDoc, plotAxes, polyline, scatter, legend, box, mulberry32, randn, sampleMoons, esc } from './svg.mjs'

export function buildPart3() {
  const figs = {}

  // 13-ldm-pipeline.svg
  {
    let body = `<text x="320" y="24" text-anchor="middle" font-size="14" font-weight="600" fill="${C.ink}">Latent Diffusion: Frozen Autoencoder + Latent Denoising</text>`
    body += box(20, 56, 90, 44, ['Image x', '512×512×3'], { fill: C.blueLight, stroke: C.blue, bold: true })
    body += box(136, 56, 86, 44, ['Encoder E', '(frozen)'], { fill: C.ink, textColor: '#fff', bold: true })
    body += box(248, 56, 100, 44, ['Latent z_0', '64×64×4 (48×)'], { fill: C.blueLight, stroke: C.blue })
    body += box(374, 56, 130, 44, ['Diffusion U-Net / DiT', 'ε_θ(z_t, t, τ(c))'], { fill: C.orangeLight, stroke: C.orange, bold: true })
    body += box(530, 56, 90, 44, ['Decoder D', 'x̂ = D(z_0)'], { fill: C.ink, textColor: '#fff', bold: true })
    body += box(374, 144, 130, 38, ['Text Encoder τ(c)', 'cross-attention'], { fill: '#fff', stroke: C.muted })
    const ar = (x1, y1, x2, y2, col = C.ink) =>
      `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="1.7" marker-end="url(#arr)"/>`
    body += ar(110, 78, 134, 78)
    body += ar(222, 78, 246, 78)
    body += ar(348, 78, 372, 78)
    body += ar(504, 78, 528, 78)
    body += ar(439, 144, 439, 102)
    body += `<text x="179" y="118" text-anchor="middle" font-size="11" fill="${C.muted}">training only</text>`
    body += `<text x="575" y="118" text-anchor="middle" font-size="11" fill="${C.muted}">sampling only</text>`
    figs['13-ldm-pipeline.svg'] = svgDoc(640, 200, body)
  }

  // 14-dit-scaling.svg (Peebles & Xie 2023, Table 4 exact data)
  {
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 205, xMin: -0.6, xMax: 2.2, yMin: 10, yMax: 165, xLabel: 'log10(Gflops)', yLabel: 'ImageNet 256 FID-50K (400K steps, no CFG)', title: 'DiT scaling: compute (Gflops) predicts FID (r = -0.93)', xTicks: [-0.5, 0, 0.5, 1, 1.5, 2], yTicks: [20, 60, 100, 140] })
    const families = [
      { name: 'DiT-S (33M)', col: C.muted, pts: [[0.36, 153.6], [1.41, 100.4], [6.06, 68.4]] },
      { name: 'DiT-B (130M)', col: C.teal, pts: [[1.42, 127.0], [5.56, 68.38], [23.01, 43.47]] },
      { name: 'DiT-L (458M)', col: C.orange, pts: [[5.07, 110.2], [19.70, 45.64], [80.71, 23.33]] },
      { name: 'DiT-XL (675M)', col: C.blue, pts: [[7.39, 106.4], [29.05, 43.0], [118.64, 19.47]] },
    ]
    let body = ax.out
    for (const f of families) {
      const lpts = f.pts.map(([g, fid]) => [Math.log10(g), fid])
      body += polyline(lpts, ax.sx, ax.sy, { stroke: f.col, width: 2.2 })
      body += scatter(lpts, ax.sx, ax.sy, { fill: f.col, r: 4.2, opacity: 1 })
    }
    body += legend(465, 56, families.map((f) => ({ color: f.col, label: f.name })))
    body += `<text x="${ax.sx(Math.log10(118.64)) - 10}" y="${ax.sy(19.47) - 10}" text-anchor="end" font-size="11" font-weight="600" fill="${C.blue}">DiT-XL/2 (19.5)</text>`
    figs['14-dit-scaling.svg'] = svgDoc(640, 285, body)
  }

  // 15-conditional-vs-marginal.svg
  {
    const rng = mulberry32(1515)
    const ax1 = plotAxes({ x: 52, y: 36, w: 260, h: 195, xMin: 0, xMax: 1, yMin: -3.2, yMax: 3.2, xLabel: 'time t', yLabel: 'x', title: 'Conditional paths (straight, crossing)', xTicks: [0, 0.5, 1], yTicks: [-2, 0, 2] })
    const ax2 = plotAxes({ x: 362, y: 36, w: 256, h: 195, xMin: 0, xMax: 1, yMin: -3.2, yMax: 3.2, xLabel: 'time t', title: 'Marginal ODE paths (curved, non-crossing)', xTicks: [0, 0.5, 1], yTicks: [-2, 0, 2] })
    let body = ax1.out + ax2.out
    for (let i = 0; i < 18; i++) {
      const x0 = -2.2 + (i / 17) * 4.4
      const x1 = (rng() < 0.5 ? -2 : 2) + randn(rng) * 0.25
      body += polyline([[0, x0], [1, x1]], ax1.sx, ax1.sy, { stroke: x1 > 0 ? C.blue : C.orange, width: 1.2, opacity: 0.55 })
    }
    // Highlight crossing pair
    body += polyline([[0, -2], [1, 2]], ax1.sx, ax1.sy, { stroke: C.ink, width: 2.2 })
    body += polyline([[0, 2], [1, -2]], ax1.sx, ax1.sy, { stroke: C.ink, width: 2.2 })
    body += `<circle cx="${ax1.sx(0.5)}" cy="${ax1.sy(0)}" r="4.5" fill="${C.orange}"/>`
    // Marginal ODE for bimodal +-2, std 0.3
    const steps = 60, dt = 1 / steps
    for (let i = 0; i < 16; i++) {
      let x = -2.2 + (i / 15) * 4.4
      if (Math.abs(x) < 0.05) continue
      const pts = [[0, x]]
      for (let k = 0; k < steps; k++) {
        const t = k * dt
        const varT = (1 - t) ** 2 + t * t * 0.09
        const pP = Math.exp(-0.5 * ((x - 2 * t) ** 2) / varT)
        const pM = Math.exp(-0.5 * ((x + 2 * t) ** 2) / varT)
        const wP = pP / (pP + pM)
        const uComp = (m) => m + ((t * 0.09 - (1 - t)) / varT) * (x - t * m)
        const v = wP * uComp(2) + (1 - wP) * uComp(-2)
        x += v * dt
        pts.push([(k + 1) * dt, x])
      }
      body += polyline(pts, ax2.sx, ax2.sy, { stroke: x > 0 ? C.blue : C.orange, width: 1.6, opacity: 0.85 })
    }
    figs['15-conditional-vs-marginal.svg'] = svgDoc(640, 275, body)
  }

  // 15-fm-velocity-field.svg
  {
    const rng = mulberry32(1525)
    const moons = sampleMoons(140, rng, 0.06)
    const stages = [
      { label: 't = 0.0 (points to mean)', t: 0.0, x0: 32 },
      { label: 't = 0.5 (splitting)', t: 0.5, x0: 234 },
      { label: 't = 0.9 (locking modes)', t: 0.9, x0: 436 },
    ]
    let body = ''
    for (const st of stages) {
      const ax = plotAxes({ x: st.x0, y: 36, w: 182, h: 182, xMin: -2.2, xMax: 2.2, yMin: -2.2, yMax: 2.2, title: st.label, xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
      body += ax.out
      body += scatter(moons, ax.sx, ax.sy, { fill: C.blue, r: 1.8, opacity: 0.3 })
      for (let gx = -1.8; gx <= 1.81; gx += 0.6) {
        for (let gy = -1.8; gy <= 1.81; gy += 0.6) {
          let vx, vy
          if (st.t === 0) {
            vx = -gx; vy = -gy
          } else {
            let ws = 0, tx = 0, ty = 0
            const sig = 1 - st.t + 0.05
            for (let i = 0; i < moons.length; i += 4) {
              const [mx, my] = moons[i]
              const w = Math.exp(-((gx - st.t * mx) ** 2 + (gy - st.t * my) ** 2) / (2 * sig * sig))
              ws += w; tx += w * (mx - gx) / sig; ty += w * (my - gy) / sig
            }
            vx = tx / (ws + 1e-9); vy = ty / (ws + 1e-9)
          }
          const n = Math.hypot(vx, vy) + 1e-6
          const len = Math.min(0.45, 0.25 * Math.log1p(n))
          body += `<line x1="${ax.sx(gx).toFixed(1)}" y1="${ax.sy(gy).toFixed(1)}" x2="${ax.sx(gx + (vx / n) * len).toFixed(1)}" y2="${ax.sy(gy + (vy / n) * len).toFixed(1)}" stroke="${C.orange}" stroke-width="1.2" marker-end="url(#arr-orange)"/>`
        }
      }
    }
    figs['15-fm-velocity-field.svg'] = svgDoc(640, 250, body)
  }

  // 15-fm-vs-ddim-steps.svg
  {
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 195, xMin: 0, xMax: 2.1, yMin: 0, yMax: 1.02, xLabel: 'log10(Euler / DDIM steps)', yLabel: 'on-data precision (8 Gaussians)', title: 'Flow matching vs. DDIM from identical noise', xTicks: [0, 0.6, 0.9, 1.3, 1.7, 2], yTicks: [0, 0.25, 0.5, 0.75, 1] })
    const xs = [1, 2, 4, 8, 20, 50, 100].map((s) => Math.log10(s))
    const fm = [0.02, 0.22, 0.77, 0.92, 0.96, 0.97, 0.97]
    const ddim = [0.01, 0.06, 0.21, 0.71, 0.94, 0.96, 0.97]
    let body = ax.out
    body += polyline(xs.map((x, i) => [x, fm[i]]), ax.sx, ax.sy, { stroke: C.blue, width: 2.4 }) + scatter(xs.map((x, i) => [x, fm[i]]), ax.sx, ax.sy, { fill: C.blue, r: 3.8, opacity: 1 })
    body += polyline(xs.map((x, i) => [x, ddim[i]]), ax.sx, ax.sy, { stroke: C.orange, width: 2.4, dash: '5,3' }) + scatter(xs.map((x, i) => [x, ddim[i]]), ax.sx, ax.sy, { fill: C.orange, r: 3.5, opacity: 1 })
    body += legend(405, 165, [{ color: C.blue, label: 'Flow matching (Euler)' }, { color: C.orange, dash: '5,3', label: 'Diffusion (DDIM)' }])
    figs['15-fm-vs-ddim-steps.svg'] = svgDoc(640, 275, body)
  }

  // 16-coupling-comparison.svg
  {
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 195, xMin: 0.8, xMax: 8.2, yMin: 0, yMax: 1.02, xLabel: 'Euler steps K', yLabel: 'on-data precision (two moons)', title: 'Effect of coupling on few-step Euler quality', xTicks: [1, 2, 4, 8], yTicks: [0, 0.25, 0.5, 0.75, 1] })
    const ks = [1, 2, 4, 8]
    const icfm = [0.0, 0.16, 0.76, 0.92]
    const ot = [0.81, 0.90, 0.91, 0.93]
    const reflow = [0.91, 0.92, 0.92, 0.92]
    let body = ax.out
    body += polyline(ks.map((k, i) => [k, icfm[i]]), ax.sx, ax.sy, { stroke: C.orange, width: 2.3, dash: '5,3' }) + scatter(ks.map((k, i) => [k, icfm[i]]), ax.sx, ax.sy, { fill: C.orange, r: 4, opacity: 1 })
    body += polyline(ks.map((k, i) => [k, ot[i]]), ax.sx, ax.sy, { stroke: C.teal, width: 2.3 }) + scatter(ks.map((k, i) => [k, ot[i]]), ax.sx, ax.sy, { fill: C.teal, r: 4, opacity: 1 })
    body += polyline(ks.map((k, i) => [k, reflow[i]]), ax.sx, ax.sy, { stroke: C.blue, width: 2.6 }) + scatter(ks.map((k, i) => [k, reflow[i]]), ax.sx, ax.sy, { fill: C.blue, r: 4.2, opacity: 1 })
    body += legend(405, 150, [
      { color: C.blue, label: 'Reflow (2-rectified, S < 1e-3)' },
      { color: C.teal, label: 'Mini-batch OT (S = 0.004)' },
      { color: C.orange, dash: '5,3', label: 'Independent I-CFM (S = 1.01)' },
    ])
    figs['16-coupling-comparison.svg'] = svgDoc(640, 275, body)
  }

  // 16-time-shift.svg
  {
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 195, xMin: 0, xMax: 1, yMin: 0, yMax: 1.02, xLabel: 'uniform grid noise σ = 1 - t', yLabel: 'shifted noise σ\'', title: 'Resolution-dependent time shift σ\' = sσ / (1 + (s - 1)σ)', xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [0, 0.25, 0.5, 0.75, 1] })
    const xs = Array.from({ length: 120 }, (_, i) => i / 119)
    const sh = (s) => xs.map((x) => [x, (s * x) / (1 + (s - 1) * x)])
    let body = ax.out
    body += polyline(sh(1), ax.sx, ax.sy, { stroke: C.muted, width: 1.8, dash: '5,4' })
    body += polyline(sh(3), ax.sx, ax.sy, { stroke: C.orange, width: 2.3 })
    body += polyline(sh(6), ax.sx, ax.sy, { stroke: C.blue, width: 2.5 })
    body += legend(435, 155, [
      { color: C.blue, label: 's = 6 (1024² Lumina)' },
      { color: C.orange, label: 's = 3 (SD3)' },
      { color: C.muted, dash: '5,4', label: 's = 1 (uniform)' },
    ])
    figs['16-time-shift.svg'] = svgDoc(640, 275, body)
  }

  // 17-t2i-pipeline.svg
  {
    let body = `<text x="320" y="24" text-anchor="middle" font-size="14" font-weight="600" fill="${C.ink}">Modern Text-to-Image Pipeline (Flow Matching + DiT + 16-ch VAE)</text>`
    body += box(14, 58, 76, 46, ['Prompt', 'text'], { fill: '#fff', stroke: C.ink })
    body += box(110, 58, 92, 46, ['Text Encoder', 'T5 / LLM'], { fill: C.ink, textColor: '#fff', bold: true })
    body += box(222, 58, 92, 46, ['z_0 ~ N(0, I)', 'latent noise'], { fill: C.orangeLight, stroke: C.orange })
    body += box(334, 58, 108, 46, ['DiT × K steps', 'v_θ(z_t,t,c)+CFG'], { fill: C.ink, textColor: '#fff', bold: true })
    body += box(462, 58, 76, 46, ['VAE Dec', '16-ch'], { fill: C.ink, textColor: '#fff', bold: true })
    body += box(558, 58, 68, 46, ['Image', '1024²'], { fill: C.blueLight, stroke: C.blue, bold: true })
    const ar = (x1, y1, x2, y2) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${C.ink}" stroke-width="1.6" marker-end="url(#arr)"/>`
    body += ar(90, 81, 108, 81) + ar(202, 81, 220, 81) + ar(314, 81, 332, 81) + ar(442, 81, 460, 81) + ar(538, 81, 556, 81)
    body += `<path d="M 156 104 Q 272 152 388 106" fill="none" stroke="${C.blue}" stroke-width="1.7" marker-end="url(#arr-blue)"/>`
    body += `<text x="272" y="144" text-anchor="middle" font-size="11" fill="${C.blue}" font-weight="600">conditioning tokens c</text>`
    figs['17-t2i-pipeline.svg'] = svgDoc(640, 172, body)
  }

  // 18-video-attention-cost.svg
  {
    const ax = plotAxes({ x: 74, y: 36, w: 530, h: 200, xMin: 0, xMax: 120, yMin: 0, yMax: 13, xLabel: 'spatio-temporal tokens N (thousands)', yLabel: 'attention scores (billions)', title: 'Quadratic explosion of full 3D video attention vs. factorised attention', xTicks: [0, 20, 40, 60, 80, 100, 120], yTicks: [0, 4, 8, 12] })
    const ns = Array.from({ length: 120 }, (_, i) => i + 1)
    let body = ax.out
    // Full attention: (N*1000)^2 / 1e9 = N^2 / 1000
    body += polyline(ns.map((n) => [n, (n * n) / 1000]), ax.sx, ax.sy, { stroke: C.orange, width: 2.5 })
    // Factorised (~31x smaller at 720p)
    body += polyline(ns.map((n) => [n, (n * n) / 31000]), ax.sx, ax.sy, { stroke: C.blue, width: 2.4, dash: '5,3' })
    // Mark 1024^2 image (4.1k), 480p 81f (32.8k), 720p 121f (111.6k)
    const marks = [
      { n: 4.1, label: '1024² img (4.1K)' },
      { n: 32.76, label: '480p 81f (32.8K)' },
      { n: 111.6, label: '720p 121f (111.6K)' },
    ]
    for (const m of marks) {
      const y = (m.n * m.n) / 1000
      body += `<circle cx="${ax.sx(m.n).toFixed(1)}" cy="${ax.sy(y).toFixed(1)}" r="4.5" fill="${C.ink}"/>`
      body += `<text x="${(ax.sx(m.n) - 8).toFixed(1)}" y="${(ax.sy(y) - 10).toFixed(1)}" text-anchor="${m.n > 80 ? 'end' : 'start'}" font-size="11" font-weight="600" fill="${C.ink}">${esc(m.label)}</text>`
    }
    body += legend(96, 56, [
      { color: C.orange, label: 'Full 3D attention (N²)' },
      { color: C.blue, dash: '5,3', label: 'Factorised spatial + temporal' },
    ])
    figs['18-video-attention-cost.svg'] = svgDoc(640, 280, body)
  }

  return figs
}
