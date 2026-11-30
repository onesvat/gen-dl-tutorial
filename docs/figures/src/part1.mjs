// Figures for Part I (Chapters 1-7)
import { C, svgDoc, plotAxes, polyline, areaUnder, scatter, legend, box, mulberry32, randn, gaussPdf, sampleMoons, sample8Gauss, esc } from './svg.mjs'

export function buildPart1() {
  const figs = {}

  // 01-transport.svg
  {
    const rng = mulberry32(101)
    const noise = Array.from({ length: 160 }, () => [randn(rng) * 0.75, randn(rng) * 0.75])
    const data = sampleMoons(160, rng, 0.07)
    const left = plotAxes({ x: 48, y: 36, w: 230, h: 210, xMin: -2.5, xMax: 2.5, yMin: -2.2, yMax: 2.2, title: 'Base noise z ~ N(0, I)', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const right = plotAxes({ x: 382, y: 36, w: 230, h: 210, xMin: -2.5, xMax: 2.5, yMin: -2.2, yMax: 2.2, title: 'Target data x ~ p_data', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    let body = left.out + right.out
    body += scatter(noise, left.sx, left.sy, { fill: C.orange, r: 2.8, opacity: 0.75 })
    body += scatter(data, right.sx, right.sy, { fill: C.blue, r: 2.8, opacity: 0.75 })
    body += `<path d="M 288 140 L 368 140" stroke="${C.ink}" stroke-width="2" marker-end="url(#arr)"/>`
    body += box(296, 102, 64, 28, ['G_θ(z)'], { fill: C.ink, textColor: '#fff', bold: true, fontSize: 12 })
    body += `<text x="328" y="160" text-anchor="middle" font-size="11" fill="${C.muted}">transport map</text>`
    figs['01-transport.svg'] = svgDoc(640, 275, body)
  }

  // 01-inverse-cdf.svg
  {
    const ax1 = plotAxes({ x: 54, y: 36, w: 250, h: 195, xMin: 0, xMax: 4, yMin: 0, yMax: 1.05, xLabel: 'x', yLabel: 'F(x)', title: 'CDF F(x) = 1 - exp(-x)', xTicks: [0, 1, 2, 3, 4], yTicks: [0, 0.5, 1] })
    const ax2 = plotAxes({ x: 374, y: 36, w: 240, h: 195, xMin: 0, xMax: 4, yMin: 0, yMax: 1.05, xLabel: 'x', yLabel: 'p(x)', title: 'Target density p(x) = exp(-x)', xTicks: [0, 1, 2, 3, 4], yTicks: [0, 0.5, 1] })
    const xs = Array.from({ length: 120 }, (_, i) => (i / 119) * 4)
    let body = ax1.out + ax2.out
    body += polyline(xs.map((x) => [x, 1 - Math.exp(-x)]), ax1.sx, ax1.sy, { stroke: C.blue, width: 2.4 })
    const u = 0.7, xv = -Math.log(1 - u)
    body += `<line x1="${ax1.sx(0)}" y1="${ax1.sy(u)}" x2="${ax1.sx(xv)}" y2="${ax1.sy(u)}" stroke="${C.orange}" stroke-width="1.8" stroke-dasharray="5,3"/>`
    body += `<line x1="${ax1.sx(xv)}" y1="${ax1.sy(u)}" x2="${ax1.sx(xv)}" y2="${ax1.sy(0)}" stroke="${C.orange}" stroke-width="1.8" stroke-dasharray="5,3"/>`
    body += `<circle cx="${ax1.sx(xv)}" cy="${ax1.sy(u)}" r="4.5" fill="${C.orange}"/>`
    body += `<text x="${ax1.sx(0.15)}" y="${ax1.sy(u) - 6}" font-size="11" fill="${C.orange}" font-weight="600">u = 0.7</text>`
    body += `<text x="${ax1.sx(xv) + 6}" y="${ax1.sy(0.1)}" font-size="11" fill="${C.orange}" font-weight="600">x ≈ 1.204</text>`
    const pdfPts = xs.map((x) => [x, Math.exp(-x)])
    body += areaUnder(pdfPts, ax2.sx, ax2.sy, 0, { fill: C.blue, opacity: 0.18 })
    body += polyline(pdfPts, ax2.sx, ax2.sy, { stroke: C.blue, width: 2.4 })
    body += `<line x1="${ax2.sx(xv)}" y1="${ax2.sy(0)}" x2="${ax2.sx(xv)}" y2="${ax2.sy(Math.exp(-xv))}" stroke="${C.orange}" stroke-width="2"/>`
    body += `<circle cx="${ax2.sx(xv)}" cy="${ax2.sy(Math.exp(-xv))}" r="4" fill="${C.orange}"/>`
    figs['01-inverse-cdf.svg'] = svgDoc(640, 278, body)
  }

  // 02-gaussian-2d.svg
  {
    const rng = mulberry32(202)
    const configs = [
      { title: 'Isotropic (ρ = 0)', rho: 0, sx1: 1, sy1: 1, x0: 44 },
      { title: 'Positive corr. (ρ = 0.8)', rho: 0.8, sx1: 1.2, sy1: 0.8, x0: 244 },
      { title: 'Negative corr. (ρ = -0.8)', rho: -0.8, sx1: 1.1, sy1: 0.9, x0: 444 },
    ]
    let body = ''
    for (const cfg of configs) {
      const ax = plotAxes({ x: cfg.x0, y: 36, w: 175, h: 175, xMin: -3.2, xMax: 3.2, yMin: -3.2, yMax: 3.2, title: cfg.title, xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
      body += ax.out
      const pts = []
      const l21 = cfg.rho * cfg.sy1
      const l22 = cfg.sy1 * Math.sqrt(1 - cfg.rho * cfg.rho)
      for (let i = 0; i < 200; i++) {
        const z1 = randn(rng), z2 = randn(rng)
        pts.push([cfg.sx1 * z1, l21 * z1 + l22 * z2])
      }
      body += scatter(pts, ax.sx, ax.sy, { fill: C.blue, r: 2.1, opacity: 0.55 })
      // 2-sigma contour
      const ell = Array.from({ length: 80 }, (_, i) => {
        const th = (i / 79) * 2 * Math.PI
        const c = 2 * Math.cos(th), s = 2 * Math.sin(th)
        return [cfg.sx1 * c, l21 * c + l22 * s]
      })
      body += polyline(ell, ax.sx, ax.sy, { stroke: C.orange, width: 2 })
    }
    figs['02-gaussian-2d.svg'] = svgDoc(640, 248, body)
  }

  // 02-change-of-variables.svg
  {
    const ax1 = plotAxes({ x: 52, y: 36, w: 250, h: 190, xMin: -3.5, xMax: 3.5, yMin: 0, yMax: 0.5, xLabel: 'z', yLabel: 'p(z)', title: 'Standard normal z ~ N(0, 1)', xTicks: [-3, 0, 3], yTicks: [0, 0.2, 0.4] })
    const ax2 = plotAxes({ x: 374, y: 36, w: 245, h: 190, xMin: 0, xMax: 6, yMin: 0, yMax: 0.8, xLabel: 'x = exp(z)', yLabel: 'p(x)', title: 'Log-normal density p(x) = p(ln x)/x', xTicks: [0, 2, 4, 6], yTicks: [0, 0.4, 0.8] })
    const zs = Array.from({ length: 120 }, (_, i) => -3.5 + (i / 119) * 7)
    const xs = Array.from({ length: 140 }, (_, i) => 0.05 + (i / 139) * 5.95)
    let body = ax1.out + ax2.out
    const p1 = zs.map((z) => [z, gaussPdf(z, 0, 1)])
    const p2 = xs.map((x) => [x, gaussPdf(Math.log(x), 0, 1) / x])
    body += areaUnder(p1, ax1.sx, ax1.sy, 0, { fill: C.orange, opacity: 0.2 }) + polyline(p1, ax1.sx, ax1.sy, { stroke: C.orange, width: 2.3 })
    body += areaUnder(p2, ax2.sx, ax2.sy, 0, { fill: C.blue, opacity: 0.2 }) + polyline(p2, ax2.sx, ax2.sy, { stroke: C.blue, width: 2.3 })
    body += `<path d="M 312 130 L 358 130" stroke="${C.ink}" stroke-width="2" marker-end="url(#arr)"/>`
    body += `<text x="335" y="120" text-anchor="middle" font-size="11" fill="${C.ink}" font-weight="600">x = e^z</text>`
    figs['02-change-of-variables.svg'] = svgDoc(640, 270, body)
  }

  // 02-monte-carlo.svg
  {
    const rng = mulberry32(209)
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 195, xMin: 1, xMax: 4, yMin: -2.2, yMax: -0.2, xLabel: 'log10(N samples)', yLabel: 'log10(|error|)', title: 'Monte Carlo error convergence: O(1 / sqrt(N))', xTicks: [1, 2, 3, 4], yTicks: [-2, -1.5, -1, -0.5] })
    let body = ax.out
    const ns = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000]
    const errs = ns.map((n) => {
      let sumErr = 0
      for (let t = 0; t < 30; t++) {
        let s = 0
        for (let i = 0; i < n; i++) s += randn(rng) ** 2
        sumErr += Math.abs(s / n - 1)
      }
      return [Math.log10(n), Math.log10(sumErr / 30)]
    })
    const ref = [[1, Math.log10(1.15 / Math.sqrt(10))], [4, Math.log10(1.15 / Math.sqrt(10000))]]
    body += polyline(ref, ax.sx, ax.sy, { stroke: C.muted, width: 1.8, dash: '6,4' })
    body += polyline(errs, ax.sx, ax.sy, { stroke: C.blue, width: 2.3 })
    body += scatter(errs, ax.sx, ax.sy, { fill: C.blue, r: 3.5, opacity: 1 })
    body += legend(405, 58, [{ color: C.blue, label: 'Empirical |mean(z^2) - 1|' }, { color: C.muted, dash: '6,4', label: 'Slope -1/2 reference' }])
    figs['02-monte-carlo.svg'] = svgDoc(640, 275, body)
  }

  // 03-forward-reverse-kl.svg
  {
    const xs = Array.from({ length: 180 }, (_, i) => -4.5 + (i / 179) * 9)
    const mix = (x) => 0.5 * gaussPdf(x, -2, 0.5) + 0.5 * gaussPdf(x, 2, 0.5)
    const ax1 = plotAxes({ x: 52, y: 36, w: 260, h: 190, xMin: -4.5, xMax: 4.5, yMin: 0, yMax: 0.9, xLabel: 'x', yLabel: 'density', title: 'Forward KL: mass-covering', xTicks: [-4, -2, 0, 2, 4], yTicks: [0, 0.4, 0.8] })
    const ax2 = plotAxes({ x: 356, y: 36, w: 260, h: 190, xMin: -4.5, xMax: 4.5, yMin: 0, yMax: 0.9, xLabel: 'x', title: 'Reverse KL: mode-seeking', xTicks: [-4, -2, 0, 2, 4], yTicks: [0, 0.4, 0.8] })
    const pPts = xs.map((x) => [x, mix(x)])
    const qFwd = xs.map((x) => [x, gaussPdf(x, 0, 2.062)])
    const qRev = xs.map((x) => [x, gaussPdf(x, 2, 0.5)])
    let body = ax1.out + ax2.out
    body += areaUnder(pPts, ax1.sx, ax1.sy, 0, { fill: C.blue, opacity: 0.15 }) + polyline(pPts, ax1.sx, ax1.sy, { stroke: C.blue, width: 2.2 })
    body += polyline(qFwd, ax1.sx, ax1.sy, { stroke: C.orange, width: 2.4 })
    body += areaUnder(pPts, ax2.sx, ax2.sy, 0, { fill: C.blue, opacity: 0.15 }) + polyline(pPts, ax2.sx, ax2.sy, { stroke: C.blue, width: 2.2 })
    body += polyline(qRev, ax2.sx, ax2.sy, { stroke: C.orange, width: 2.4 })
    body += legend(70, 56, [{ color: C.blue, label: 'Target mixture p' }, { color: C.orange, label: 'Fitted Gaussian q' }])
    figs['03-forward-reverse-kl.svg'] = svgDoc(640, 270, body)
  }

  // 03-js-wasserstein.svg
  {
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 195, xMin: -2.2, xMax: 2.2, yMin: 0, yMax: 2.3, xLabel: 'separation θ between δ_0 and δ_θ', yLabel: 'divergence / distance', title: 'Disjoint point masses: JS saturates at ln 2 while W_1 = |θ| stays smooth', xTicks: [-2, -1, 0, 1, 2], yTicks: [0, 0.7, 1.5, 2] })
    let body = ax.out
    const xs = Array.from({ length: 160 }, (_, i) => -2.2 + (i / 159) * 4.4)
    body += polyline(xs.map((x) => [x, Math.abs(x)]), ax.sx, ax.sy, { stroke: C.blue, width: 2.5 })
    body += polyline([[-2.2, Math.LN2], [-0.02, Math.LN2]], ax.sx, ax.sy, { stroke: C.orange, width: 2.5 })
    body += polyline([[0.02, Math.LN2], [2.2, Math.LN2]], ax.sx, ax.sy, { stroke: C.orange, width: 2.5 })
    body += `<circle cx="${ax.sx(0)}" cy="${ax.sy(0)}" r="4.5" fill="${C.orange}"/>`
    body += `<circle cx="${ax.sx(0)}" cy="${ax.sy(Math.LN2)}" r="4.5" fill="#fff" stroke="${C.orange}" stroke-width="2"/>`
    body += legend(420, 56, [{ color: C.blue, label: 'W_1(δ_0, δ_θ) = |θ|' }, { color: C.orange, label: 'JS(δ_0, δ_θ) = ln 2 (θ ≠ 0)' }])
    figs['03-js-wasserstein.svg'] = svgDoc(640, 275, body)
  }

  // 04-optimizer.svg
  {
    const ax = plotAxes({ x: 56, y: 36, w: 550, h: 200, xMin: -1.6, xMax: 1.6, yMin: -0.9, yMax: 0.9, xLabel: 'θ_1 (flat direction)', yLabel: 'θ_2 (steep direction)', title: 'Ill-conditioned valley f(θ) = 0.5 θ_1^2 + 6 θ_2^2: GD zigzags vs Momentum', xTicks: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], yTicks: [-0.8, 0, 0.8] })
    let body = ax.out
    for (const lv of [0.15, 0.5, 1.2, 2.2]) {
      const rx = Math.sqrt(2 * lv), ry = Math.sqrt(lv / 6)
      const ell = Array.from({ length: 80 }, (_, i) => {
        const a = (i / 79) * 2 * Math.PI
        return [rx * Math.cos(a), ry * Math.sin(a)]
      })
      body += polyline(ell, ax.sx, ax.sy, { stroke: C.grid, width: 1.2 })
    }
    // GD
    const gd = [[-1.4, 0.65]]
    for (let k = 0; k < 24; k++) {
      const [x, y] = gd[gd.length - 1]
      gd.push([x - 0.14 * x, y - 0.14 * 12 * y])
    }
    // Momentum
    const mom = [[-1.4, 0.65]]
    let vx = 0, vy = 0
    for (let k = 0; k < 24; k++) {
      const [x, y] = mom[mom.length - 1]
      vx = 0.72 * vx + x
      vy = 0.72 * vy + 12 * y
      mom.push([x - 0.06 * vx, y - 0.06 * vy])
    }
    body += polyline(gd, ax.sx, ax.sy, { stroke: C.orange, width: 2 }) + scatter(gd, ax.sx, ax.sy, { fill: C.orange, r: 2.5 })
    body += polyline(mom, ax.sx, ax.sy, { stroke: C.blue, width: 2.3 }) + scatter(mom, ax.sx, ax.sy, { fill: C.blue, r: 2.5 })
    body += `<circle cx="${ax.sx(0)}" cy="${ax.sy(0)}" r="4.5" fill="${C.ink}"/>`
    body += legend(430, 56, [{ color: C.orange, label: 'Gradient descent' }, { color: C.blue, label: 'Momentum (β = 0.72)' }])
    figs['04-optimizer.svg'] = svgDoc(640, 280, body)
  }

  // 04-activations.svg
  {
    const ax = plotAxes({ x: 56, y: 36, w: 550, h: 205, xMin: -4, xMax: 4, yMin: -1.2, yMax: 3.5, xLabel: 'x', yLabel: 'φ(x)', title: 'Common neural network activation functions', xTicks: [-4, -2, 0, 2, 4], yTicks: [-1, 0, 1, 2, 3] })
    const xs = Array.from({ length: 160 }, (_, i) => -4 + (i / 159) * 8)
    const sig = (x) => 1 / (1 + Math.exp(-x))
    const relu = (x) => Math.max(0, x)
    const silu = (x) => x * sig(x)
    const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)))
    let body = ax.out
    body += polyline(xs.map((x) => [x, relu(x)]), ax.sx, ax.sy, { stroke: C.ink, width: 2 })
    body += polyline(xs.map((x) => [x, silu(x)]), ax.sx, ax.sy, { stroke: C.blue, width: 2.3 })
    body += polyline(xs.map((x) => [x, gelu(x)]), ax.sx, ax.sy, { stroke: C.orange, width: 2.2, dash: '5,3' })
    body += polyline(xs.map((x) => [x, Math.tanh(x)]), ax.sx, ax.sy, { stroke: C.teal, width: 2 })
    body += polyline(xs.map((x) => [x, sig(x)]), ax.sx, ax.sy, { stroke: C.purple, width: 2, dash: '2,3' })
    body += legend(78, 56, [
      { color: C.ink, label: 'ReLU' },
      { color: C.blue, label: 'SiLU (Swish)' },
      { color: C.orange, dash: '5,3', label: 'GELU' },
      { color: C.teal, label: 'tanh' },
      { color: C.purple, dash: '2,3', label: 'sigmoid' },
    ])
    figs['04-activations.svg'] = svgDoc(640, 285, body)
  }

  // 05-unet.svg
  {
    let body = ''
    body += `<text x="320" y="24" text-anchor="middle" font-size="14" font-weight="600" fill="${C.ink}">Diffusion U-Net with Encoder, Bottleneck, Decoder &amp; Skip Connections</text>`
    body += box(16, 48, 76, 38, ['Input x_t', '64×64×3'], { fill: C.orangeLight, stroke: C.orange })
    body += box(112, 48, 80, 38, ['Enc 1', '64×64×128'], { fill: C.blueLight, stroke: C.blue })
    body += box(156, 110, 84, 38, ['Enc 2', '32×32×256'], { fill: C.blueLight, stroke: C.blue })
    body += box(200, 172, 92, 40, ['Enc 3 + Attn', '16×16×512'], { fill: C.blueLight, stroke: C.blue })
    body += box(270, 238, 100, 40, ['Bottleneck', '8×8×512'], { fill: C.ink, textColor: '#fff', bold: true })
    body += box(348, 172, 92, 40, ['Dec 3 + Attn', '16×16×512'], { fill: C.blueLight, stroke: C.blue })
    body += box(400, 110, 84, 38, ['Dec 2', '32×32×256'], { fill: C.blueLight, stroke: C.blue })
    body += box(448, 48, 80, 38, ['Dec 1', '64×64×128'], { fill: C.blueLight, stroke: C.blue })
    body += box(548, 48, 76, 38, ['Output ε̂', '64×64×3'], { fill: C.orangeLight, stroke: C.orange })
    // arrows
    const ar = (x1, y1, x2, y2, col = C.ink, dash = '') =>
      `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="1.6"${dash ? ` stroke-dasharray="${dash}"` : ''} marker-end="url(#${col === C.orange ? 'arr-orange' : 'arr'})"/>`
    body += ar(92, 67, 110, 67)
    body += ar(152, 86, 174, 108)
    body += ar(198, 148, 222, 170)
    body += ar(246, 212, 282, 236)
    body += ar(358, 236, 392, 214)
    body += ar(416, 170, 440, 150)
    body += ar(462, 108, 484, 88)
    body += ar(528, 67, 546, 67)
    // skips
    body += ar(192, 67, 446, 67, C.orange, '6,4')
    body += ar(240, 129, 398, 129, C.orange, '6,4')
    body += ar(292, 192, 346, 192, C.orange, '6,4')
    body += `<text x="320" y="60" text-anchor="middle" font-size="11" fill="${C.orange}" font-weight="600">skip connections (concatenation)</text>`
    body += box(264, 138, 112, 30, ['emb(t) + emb(c)'], { fill: '#fff', stroke: C.muted, fontSize: 11 })
    figs['05-unet.svg'] = svgDoc(640, 296, body)
  }

  // 05-sinusoidal-embedding.svg
  {
    const ax1 = plotAxes({ x: 52, y: 36, w: 260, h: 190, xMin: 0, xMax: 1000, yMin: -1.15, yMax: 1.15, xLabel: 'timestep t', yLabel: 'sin(ω_k t)', title: 'Sinusoidal embedding components', xTicks: [0, 250, 500, 750, 1000], yTicks: [-1, 0, 1] })
    const ax2 = plotAxes({ x: 372, y: 36, w: 245, h: 190, xMin: 0, xMax: 1000, yMin: -0.2, yMax: 1.05, xLabel: 'timestep t\'', yLabel: 'cos similarity', title: 'Similarity to emb(t = 500)', xTicks: [0, 250, 500, 750, 1000], yTicks: [0, 0.5, 1] })
    const ts = Array.from({ length: 200 }, (_, i) => (i / 199) * 1000)
    const freqs = [0.003, 0.015, 0.06]
    const cols = [C.blue, C.orange, C.teal]
    let body = ax1.out + ax2.out
    freqs.forEach((w, idx) => {
      body += polyline(ts.map((t) => [t, Math.sin(w * t)]), ax1.sx, ax1.sy, { stroke: cols[idx], width: 1.8 })
    })
    const D = 32
    const omegas = Array.from({ length: D }, (_, k) => Math.pow(10000, -k / D))
    const emb = (t) => [...omegas.map((w) => Math.sin(w * t)), ...omegas.map((w) => Math.cos(w * t))]
    const e500 = emb(500)
    const simPts = ts.map((t) => {
      const e = emb(t)
      let dot = 0
      for (let i = 0; i < e.length; i++) dot += e[i] * e500[i]
      return [t, dot / D]
    })
    body += polyline(simPts, ax2.sx, ax2.sy, { stroke: C.blue, width: 2.3 })
    body += `<line x1="${ax2.sx(500)}" y1="${ax2.sy(-0.2)}" x2="${ax2.sx(500)}" y2="${ax2.sy(1)}" stroke="${C.orange}" stroke-dasharray="4,3"/>`
    figs['05-sinusoidal-embedding.svg'] = svgDoc(640, 270, body)
  }

  // 05-attention-weights.svg
  {
    const W = [
      [0.401, 0.198, 0.401],
      [0.198, 0.401, 0.401],
      [0.248, 0.248, 0.503],
    ]
    const cell = 64, x0 = 190, y0 = 64
    let body = `<text x="290" y="28" text-anchor="middle" font-size="14" font-weight="600" fill="${C.ink}">Attention Weight Matrix softmax(QKᵀ / √d_k)</text>`
    for (let j = 0; j < 3; j++) {
      body += `<text x="${x0 + j * cell + cell / 2}" y="${y0 - 12}" text-anchor="middle" font-size="12" fill="${C.muted}">Key ${j + 1}</text>`
    }
    for (let i = 0; i < 3; i++) {
      body += `<text x="${x0 - 14}" y="${y0 + i * cell + cell / 2 + 4}" text-anchor="end" font-size="12" fill="${C.muted}">Query ${i + 1}</text>`
      for (let j = 0; j < 3; j++) {
        const v = W[i][j]
        const alpha = (0.15 + v * 1.4).toFixed(2)
        body += `<rect x="${x0 + j * cell}" y="${y0 + i * cell}" width="${cell}" height="${cell}" fill="${C.blue}" fill-opacity="${alpha}" stroke="#fff" stroke-width="2"/>`
        body += `<text x="${x0 + j * cell + cell / 2}" y="${y0 + i * cell + cell / 2 + 5}" text-anchor="middle" font-size="13" font-weight="600" fill="${v > 0.35 ? '#fff' : C.ink}">${v.toFixed(3)}</text>`
      }
    }
    figs['05-attention-weights.svg'] = svgDoc(560, 286, body)
  }

  // 06-euler-heun.svg
  {
    const ax = plotAxes({ x: 56, y: 36, w: 548, h: 200, xMin: 0, xMax: 1, yMin: 0.2, yMax: 1.05, xLabel: 'time t', yLabel: 'x(t)', title: 'Solving dx/dt = -x, x(0) = 1 with step size h = 0.25', xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [0.2, 0.4, 0.6, 0.8, 1] })
    const exact = Array.from({ length: 100 }, (_, i) => [i / 99, Math.exp(-i / 99)])
    const euler = [[0, 1]], heun = [[0, 1]]
    const h = 0.25
    for (let k = 0; k < 4; k++) {
      const xe = euler[euler.length - 1][1]
      euler.push([(k + 1) * h, xe * (1 - h)])
      const xh = heun[heun.length - 1][1]
      heun.push([(k + 1) * h, xh * (1 - h + 0.5 * h * h)])
    }
    let body = ax.out
    body += polyline(exact, ax.sx, ax.sy, { stroke: C.ink, width: 2.3 })
    body += polyline(euler, ax.sx, ax.sy, { stroke: C.orange, width: 2.2, dash: '5,3' }) + scatter(euler, ax.sx, ax.sy, { fill: C.orange, r: 3.8, opacity: 1 })
    body += polyline(heun, ax.sx, ax.sy, { stroke: C.blue, width: 2.2 }) + scatter(heun, ax.sx, ax.sy, { fill: C.blue, r: 3.5, opacity: 1 })
    body += legend(405, 58, [
      { color: C.ink, label: 'Exact exp(-t)' },
      { color: C.blue, label: 'Heun (2nd order, err 0.0047)' },
      { color: C.orange, dash: '5,3', label: 'Euler (1st order, err 0.0515)' },
    ])
    figs['06-euler-heun.svg'] = svgDoc(640, 280, body)
  }

  // 06-brownian.svg
  {
    const rng = mulberry32(606)
    const ax = plotAxes({ x: 56, y: 36, w: 548, h: 200, xMin: 0, xMax: 1, yMin: -2.6, yMax: 2.6, xLabel: 'time t', yLabel: 'W_t', title: 'Six Brownian motion paths with ±2√t envelopes', xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [-2, -1, 0, 1, 2] })
    let body = ax.out
    const ts = Array.from({ length: 120 }, (_, i) => i / 119)
    body += polyline(ts.map((t) => [t, 2 * Math.sqrt(t)]), ax.sx, ax.sy, { stroke: C.ink, width: 1.5, dash: '5,4' })
    body += polyline(ts.map((t) => [t, -2 * Math.sqrt(t)]), ax.sx, ax.sy, { stroke: C.ink, width: 1.5, dash: '5,4' })
    const cols = [C.blue, C.orange, C.teal, C.purple, '#2563eb', '#ea580c']
    const steps = 160, dt = 1 / steps
    for (let p = 0; p < 6; p++) {
      let w = 0
      const pts = [[0, 0]]
      for (let k = 1; k <= steps; k++) {
        w += Math.sqrt(dt) * randn(rng)
        pts.push([k * dt, w])
      }
      body += polyline(pts, ax.sx, ax.sy, { stroke: cols[p], width: 1.4, opacity: 0.85 })
    }
    figs['06-brownian.svg'] = svgDoc(640, 280, body)
  }

  // 06-ou-sde-vs-ode.svg
  {
    const rng = mulberry32(616)
    const ax1 = plotAxes({ x: 50, y: 36, w: 262, h: 195, xMin: 0, xMax: 4, yMin: -3.5, yMax: 3.5, xLabel: 'time t', yLabel: 'x(t)', title: 'Ornstein-Uhlenbeck SDE paths', xTicks: [0, 1, 2, 3, 4], yTicks: [-3, -1.5, 0, 1.5, 3] })
    const ax2 = plotAxes({ x: 356, y: 36, w: 262, h: 195, xMin: 0, xMax: 4, yMin: -3.5, yMax: 3.5, xLabel: 'time t', title: 'Probability flow ODE (same marginals)', xTicks: [0, 1, 2, 3, 4], yTicks: [-3, -1.5, 0, 1.5, 3] })
    let body = ax1.out + ax2.out
    const steps = 160, dt = 4 / steps
    // 12 trajectories from bimodal +-2, std 0.35
    for (let p = 0; p < 12; p++) {
      const sign = p < 6 ? -1 : 1
      let xs = sign * 2 + randn(rng) * 0.35
      let xo = xs
      const sPts = [[0, xs]], oPts = [[0, xo]]
      for (let k = 1; k <= steps; k++) {
        const t = (k - 1) * dt
        xs = xs - 0.5 * xs * dt + Math.sqrt(dt) * randn(rng)
        sPts.push([k * dt, xs])
        // exact bimodal OU score
        const m = 2 * Math.exp(-0.5 * t)
        const v = 1 + (0.35 * 0.35 - 1) * Math.exp(-t)
        const pPlus = Math.exp(-0.5 * ((xo - m) ** 2) / v)
        const pMinus = Math.exp(-0.5 * ((xo + m) ** 2) / v)
        const wPlus = pPlus / (pPlus + pMinus)
        const score = -(xo - (2 * wPlus - 1) * m) / v
        xo = xo + (-0.5 * xo - 0.5 * score) * dt
        oPts.push([k * dt, xo])
      }
      const col = sign < 0 ? C.blue : C.orange
      body += polyline(sPts, ax1.sx, ax1.sy, { stroke: col, width: 1.3, opacity: 0.78 })
      body += polyline(oPts, ax2.sx, ax2.sy, { stroke: col, width: 1.5, opacity: 0.85 })
    }
    figs['06-ou-sde-vs-ode.svg'] = svgDoc(640, 275, body)
  }

  // 07-precision-recall.svg
  {
    const rng = mulberry32(707)
    const real = sample8Gauss(200, rng, 0.16, 1.8)
    const panels = [
      {
        title: 'Mode collapse (P=0.92, R=0.22)',
        x0: 32,
        gen: Array.from({ length: 160 }, (_, i) => {
          const ang = (i % 2) * (Math.PI / 4)
          return [1.8 * Math.cos(ang) + randn(rng) * 0.16, 1.8 * Math.sin(ang) + randn(rng) * 0.16]
        }),
      },
      {
        title: 'Blurry Gaussian (P=0.23, R=0.92)',
        x0: 234,
        gen: Array.from({ length: 160 }, () => [randn(rng) * 1.3, randn(rng) * 1.3]),
      },
      {
        title: 'Good model (P=0.93, R=0.93)',
        x0: 436,
        gen: sample8Gauss(160, rng, 0.17, 1.8),
      },
    ]
    let body = ''
    for (const p of panels) {
      const ax = plotAxes({ x: p.x0, y: 38, w: 182, h: 182, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: p.title, xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
      body += ax.out
      body += scatter(real, ax.sx, ax.sy, { fill: C.blue, r: 2.1, opacity: 0.4 })
      body += scatter(p.gen, ax.sx, ax.sy, { fill: C.orange, r: 2.1, opacity: 0.65 })
    }
    figs['07-precision-recall.svg'] = svgDoc(640, 248, body)
  }

  return figs
}
