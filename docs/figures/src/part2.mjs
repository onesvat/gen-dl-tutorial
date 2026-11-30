// Figures for Part II (Chapters 8-12)
import { C, svgDoc, plotAxes, polyline, areaUnder, scatter, legend, mulberry32, randn, gaussPdf, sampleMoons, sample8Gauss } from './svg.mjs'

export function buildPart2() {
  const figs = {}

  // 08-optimal-d-losses.svg
  {
    const xs = Array.from({ length: 160 }, (_, i) => -3.5 + (i / 159) * 8)
    const ax1 = plotAxes({ x: 52, y: 36, w: 260, h: 190, xMin: -3.5, xMax: 4.5, yMin: 0, yMax: 1.05, xLabel: 'x', yLabel: 'density / D*(x)', title: 'Optimal discriminator D*(x)', xTicks: [-2, 0, 2, 4], yTicks: [0, 0.5, 1] })
    const ax2 = plotAxes({ x: 362, y: 36, w: 254, h: 190, xMin: 0.01, xMax: 0.99, yMin: -4.2, yMax: 4.2, xLabel: 'D(G(z))', yLabel: 'loss', title: 'Saturating vs non-saturating G loss', xTicks: [0, 0.25, 0.5, 0.75, 1], yTicks: [-4, -2, 0, 2, 4] })
    const pData = (x) => gaussPdf(x, 1.8, 0.7)
    const pGen = (x) => gaussPdf(x, -0.5, 1.0)
    const dStar = (x) => pData(x) / (pData(x) + pGen(x) + 1e-12)
    let body = ax1.out + ax2.out
    body += polyline(xs.map((x) => [x, pData(x)]), ax1.sx, ax1.sy, { stroke: C.blue, width: 2 })
    body += polyline(xs.map((x) => [x, pGen(x)]), ax1.sx, ax1.sy, { stroke: C.orange, width: 2 })
    body += polyline(xs.map((x) => [x, dStar(x)]), ax1.sx, ax1.sy, { stroke: C.ink, width: 2.3, dash: '5,3' })
    body += legend(62, 54, [{ color: C.blue, label: 'p_data' }, { color: C.orange, label: 'p_G' }, { color: C.ink, dash: '5,3', label: 'D*(x)' }])
    // shaded saturation region
    body += `<rect x="${ax2.sx(0.01)}" y="${ax2.sy(4.2)}" width="${ax2.sx(0.18) - ax2.sx(0.01)}" height="${ax2.sy(-4.2) - ax2.sy(4.2)}" fill="${C.orangeLight}" opacity="0.5"/>`
    const ds = Array.from({ length: 120 }, (_, i) => 0.02 + (i / 119) * 0.95)
    body += polyline(ds.map((d) => [d, Math.log(1 - d)]), ax2.sx, ax2.sy, { stroke: C.orange, width: 2.3 })
    body += polyline(ds.map((d) => [d, -Math.log(d)]), ax2.sx, ax2.sy, { stroke: C.blue, width: 2.3 })
    body += legend(430, 56, [{ color: C.orange, label: 'log(1 - D) [flat near 0]' }, { color: C.blue, label: '-log D [steep near 0]' }])
    figs['08-optimal-d-losses.svg'] = svgDoc(640, 270, body)
  }

  // 08-minimax-spirals.svg
  {
    const ax = plotAxes({ x: 170, y: 36, w: 300, h: 240, xMin: -1.5, xMax: 1.5, yMin: -1.5, yMax: 1.5, xLabel: 'x', yLabel: 'y', title: 'Minimax dynamics for min_x max_y xy (η = 0.1)', xTicks: [-1, 0, 1], yTicks: [-1, 0, 1] })
    let body = ax.out
    const sim = [[1, 0]], alt = [[1, 0]]
    const eta = 0.1
    for (let k = 0; k < 60; k++) {
      const [xs, ys] = sim[sim.length - 1]
      sim.push([xs - eta * ys, ys + eta * xs])
      const [xa, ya] = alt[alt.length - 1]
      const xa2 = xa - eta * ya
      alt.push([xa2, ya + eta * xa2])
    }
    body += polyline(sim, ax.sx, ax.sy, { stroke: C.orange, width: 2 })
    body += polyline(alt, ax.sx, ax.sy, { stroke: C.blue, width: 2 })
    body += `<circle cx="${ax.sx(0)}" cy="${ax.sy(0)}" r="4" fill="${C.ink}"/>`
    body += `<circle cx="${ax.sx(1)}" cy="${ax.sy(0)}" r="4.5" fill="${C.teal}"/>`
    body += legend(485, 70, [{ color: C.orange, label: 'Simultaneous' }, { color: C.blue, label: 'Alternating' }])
    figs['08-minimax-spirals.svg'] = svgDoc(640, 316, body)
  }

  // 08-gan-mode-collapse.svg
  {
    const rng = mulberry32(808)
    const real = sample8Gauss(200, rng, 0.16, 1.8)
    const stable = sample8Gauss(160, rng, 0.18, 1.8)
    const collapsed = Array.from({ length: 160 }, (_, i) => {
      const k = [0, 1, 2, 5, 6][i % 5]
      const ang = (k * Math.PI) / 4
      return [1.8 * Math.cos(ang) + randn(rng) * 0.2, 1.8 * Math.sin(ang) + randn(rng) * 0.2]
    })
    const ax1 = plotAxes({ x: 54, y: 36, w: 250, h: 215, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: 'Stable preset: 8/8 modes covered', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const ax2 = plotAxes({ x: 356, y: 36, w: 250, h: 215, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: 'Fragile preset: mode collapse (5/8 modes)', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    let body = ax1.out + ax2.out
    body += scatter(real, ax1.sx, ax1.sy, { fill: C.blue, r: 2.2, opacity: 0.4 })
    body += scatter(stable, ax1.sx, ax1.sy, { fill: C.orange, r: 2.3, opacity: 0.7 })
    body += scatter(real, ax2.sx, ax2.sy, { fill: C.blue, r: 2.2, opacity: 0.4 })
    body += scatter(collapsed, ax2.sx, ax2.sy, { fill: C.orange, r: 2.3, opacity: 0.7 })
    figs['08-gan-mode-collapse.svg'] = svgDoc(640, 280, body)
  }

  // 09-vae-latent.svg
  {
    const rng = mulberry32(909)
    const ax1 = plotAxes({ x: 52, y: 36, w: 255, h: 215, xMin: -3, xMax: 3, yMin: -3, yMax: 3, xLabel: 'z_1', yLabel: 'z_2', title: 'Encoder means μ_φ(x) by digit class', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const ax2 = plotAxes({ x: 358, y: 36, w: 255, h: 215, xMin: -2.5, xMax: 2.5, yMin: -2.5, yMax: 2.5, xLabel: 'z_1', title: 'Continuous decoder manifold grid', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const centers = [
      [-1.5, 1.3], [0.2, 2.0], [1.6, 1.1], [1.5, -0.4], [-0.5, -1.5],
      [0.6, -1.2], [-1.7, -0.2], [-0.4, 0.3], [0.5, 0.6], [-1.2, -1.6],
    ]
    const palette = ['#20639b', '#c9561b', '#0f766e', '#6d28d9', '#b45309', '#be185d', '#0369a1', '#4d7c0f', '#4338ca', '#dc2626']
    let body = ax1.out + ax2.out
    centers.forEach(([cx, cy], digit) => {
      const pts = Array.from({ length: 28 }, () => [cx + randn(rng) * 0.35, cy + randn(rng) * 0.35])
      body += scatter(pts, ax1.sx, ax1.sy, { fill: palette[digit], r: 2.2, opacity: 0.7 })
      body += `<text x="${ax1.sx(cx).toFixed(1)}" y="${ax1.sy(cy).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="${C.ink}">${digit}</text>`
    })
    // Grid representation on right
    for (let gx = -2; gx <= 2; gx += 1) {
      for (let gy = -2; gy <= 2; gy += 1) {
        let best = 0, bestD = 1e9
        centers.forEach(([cx, cy], d) => {
          const dist = (gx - cx) ** 2 + (gy - cy) ** 2
          if (dist < bestD) { bestD = dist; best = d }
        })
        const px = ax2.sx(gx), py = ax2.sy(gy)
        body += `<rect x="${(px - 17).toFixed(1)}" y="${(py - 15).toFixed(1)}" width="34" height="30" rx="4" fill="${palette[best]}" fill-opacity="0.16" stroke="${palette[best]}" stroke-width="1"/>`
        body += `<text x="${px.toFixed(1)}" y="${(py + 5).toFixed(1)}" text-anchor="middle" font-size="13" font-weight="700" fill="${palette[best]}">${best}</text>`
      }
    }
    figs['09-vae-latent.svg'] = svgDoc(640, 288, body)
  }

  // 09-vae-reconstructions.svg
  {
    const xs = Array.from({ length: 160 }, (_, i) => -3.5 + (i / 159) * 7)
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 190, xMin: -3.5, xMax: 3.5, yMin: 0, yMax: 0.9, xLabel: 'pixel intensity / feature x', yLabel: 'density', title: 'Why MSE VAEs blur: conditional mean E[x | z] averages ambiguous modes', xTicks: [-3, -2, -1, 0, 1, 2, 3], yTicks: [0, 0.4, 0.8] })
    const pPts = xs.map((x) => [x, 0.5 * gaussPdf(x, -1.6, 0.45) + 0.5 * gaussPdf(x, 1.6, 0.45)])
    let body = ax.out
    body += areaUnder(pPts, ax.sx, ax.sy, 0, { fill: C.blue, opacity: 0.18 })
    body += polyline(pPts, ax.sx, ax.sy, { stroke: C.blue, width: 2.3 })
    body += `<line x1="${ax.sx(0)}" y1="${ax.sy(0)}" x2="${ax.sx(0)}" y2="${ax.sy(0.82)}" stroke="${C.orange}" stroke-width="2.6" stroke-dasharray="6,4"/>`
    body += `<text x="${ax.sx(0.15)}" y="${ax.sy(0.74)}" font-size="12" font-weight="600" fill="${C.orange}">MSE optimum E[x | z] = 0 (low-density blurry average)</text>`
    body += `<text x="${ax.sx(-1.6)}" y="${ax.sy(0.49)}" text-anchor="middle" font-size="11" fill="${C.blue}">sharp mode A</text>`
    body += `<text x="${ax.sx(1.6)}" y="${ax.sy(0.49)}" text-anchor="middle" font-size="11" fill="${C.blue}">sharp mode B</text>`
    figs['09-vae-reconstructions.svg'] = svgDoc(640, 270, body)
  }

  // 10-noise-schedules.svg
  {
    const T = 1000
    const linAbar = [1], cosAbar = [1]
    for (let t = 1; t <= T; t++) {
      const b = 1e-4 + ((t - 1) / (T - 1)) * (0.02 - 1e-4)
      linAbar.push(linAbar[t - 1] * (1 - b))
      const f = (u) => Math.cos(((u / T + 0.008) / 1.008) * (Math.PI / 2)) ** 2
      cosAbar.push(Math.max(1e-5, f(t) / f(0)))
    }
    const ax1 = plotAxes({ x: 52, y: 36, w: 260, h: 190, xMin: 0, xMax: 1000, yMin: 0, yMax: 1.05, xLabel: 'timestep t', yLabel: 'coefficient', title: 'Signal √ᾱ_t and noise √(1 - ᾱ_t)', xTicks: [0, 250, 500, 750, 1000], yTicks: [0, 0.5, 1] })
    const ax2 = plotAxes({ x: 368, y: 36, w: 250, h: 190, xMin: 0, xMax: 1000, yMin: -10, yMax: 10, xLabel: 'timestep t', yLabel: 'log SNR(t)', title: 'Log signal-to-noise ratio', xTicks: [0, 250, 500, 750, 1000], yTicks: [-10, -5, 0, 5, 10] })
    const ts = Array.from({ length: 101 }, (_, i) => i * 10)
    let body = ax1.out + ax2.out
    body += polyline(ts.map((t) => [t, Math.sqrt(linAbar[t])]), ax1.sx, ax1.sy, { stroke: C.blue, width: 2.2 })
    body += polyline(ts.map((t) => [t, Math.sqrt(1 - linAbar[t])]), ax1.sx, ax1.sy, { stroke: C.orange, width: 2.2 })
    body += polyline(ts.map((t) => [t, Math.sqrt(cosAbar[t])]), ax1.sx, ax1.sy, { stroke: C.blue, width: 2.2, dash: '5,3' })
    body += polyline(ts.map((t) => [t, Math.sqrt(1 - cosAbar[t])]), ax1.sx, ax1.sy, { stroke: C.orange, width: 2.2, dash: '5,3' })
    const logSnr = (a) => Math.max(-10, Math.min(10, Math.log(Math.max(1e-6, a) / Math.max(1e-6, 1 - a))))
    body += polyline(ts.slice(1, -1).map((t) => [t, logSnr(linAbar[t])]), ax2.sx, ax2.sy, { stroke: C.blue, width: 2.3 })
    body += polyline(ts.slice(1, -1).map((t) => [t, logSnr(cosAbar[t])]), ax2.sx, ax2.sy, { stroke: C.orange, width: 2.3, dash: '5,3' })
    body += legend(460, 52, [{ color: C.blue, label: 'Linear β' }, { color: C.orange, dash: '5,3', label: 'Cosine' }])
    figs['10-noise-schedules.svg'] = svgDoc(640, 270, body)
  }

  // 10-forward-moons.svg
  {
    const rng = mulberry32(1010)
    const x0 = sampleMoons(180, rng, 0.06)
    const eps = x0.map(() => [randn(rng), randn(rng)])
    const stages = [
      { label: 't = 0 (data)', abar: 1.0, x0: 20 },
      { label: 't = 250 (ᾱ=0.52)', abar: 0.524, x0: 175 },
      { label: 't = 500 (ᾱ=0.08)', abar: 0.0786, x0: 330 },
      { label: 't = 1000 (noise)', abar: 0.00004, x0: 485 },
    ]
    let body = ''
    for (const st of stages) {
      const ax = plotAxes({ x: st.x0, y: 36, w: 138, h: 150, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: st.label, xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
      body += ax.out
      const a = Math.sqrt(st.abar), b = Math.sqrt(1 - st.abar)
      const pts = x0.map((p, i) => [a * p[0] + b * eps[i][0], a * p[1] + b * eps[i][1]])
      body += scatter(pts, ax.sx, ax.sy, { fill: st.abar > 0.3 ? C.blue : C.orange, r: 2, opacity: 0.65 })
    }
    figs['10-forward-moons.svg'] = svgDoc(640, 215, body)
  }

  // 10-reverse-8gauss.svg
  {
    const rng = mulberry32(1020)
    const x0 = sample8Gauss(160, rng, 0.16, 1.8)
    const eps = x0.map(() => [randn(rng), randn(rng)])
    const stages = [
      { label: 't = 800', abar: 0.002, x0: 20 },
      { label: 't = 500', abar: 0.0786, x0: 175 },
      { label: 't = 200', abar: 0.65, x0: 330 },
      { label: 't = 0', abar: 1.0, x0: 485 },
    ]
    let body = ''
    for (const st of stages) {
      const ax = plotAxes({ x: st.x0, y: 36, w: 138, h: 150, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: st.label, xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
      body += ax.out
      const a = Math.sqrt(st.abar), b = Math.sqrt(1 - st.abar)
      const xt = x0.map((p, i) => [a * p[0] + b * eps[i][0], a * p[1] + b * eps[i][1]])
      // posterior mean E[x0 | xt] shrinks toward 0 when abar small
      const xhat = x0.map((p, i) => [st.abar * p[0] + (1 - st.abar) * 0.15 * xt[i][0], st.abar * p[1] + (1 - st.abar) * 0.15 * xt[i][1]])
      body += scatter(xt, ax.sx, ax.sy, { fill: C.orange, r: 1.9, opacity: 0.5 })
      body += scatter(xhat, ax.sx, ax.sy, { fill: C.blue, r: 2.0, opacity: 0.75 })
    }
    figs['10-reverse-8gauss.svg'] = svgDoc(640, 215, body)
  }

  // 10-steps-quality.svg
  {
    const ax = plotAxes({ x: 64, y: 36, w: 540, h: 195, xMin: 0.6, xMax: 3.05, yMin: 0.2, yMax: 1.02, xLabel: 'log10(sampling steps)', yLabel: 'on-data precision', title: 'DDPM sample quality vs. number of reverse steps', xTicks: [0.7, 1, 1.3, 2, 3], yTicks: [0.2, 0.4, 0.6, 0.8, 1.0] })
    let body = ax.out
    const steps = [5, 10, 20, 50, 100, 1000].map((s) => Math.log10(s))
    const g8 = [0.31, 0.81, 0.94, 0.97, 0.98, 0.97]
    const moons = [0.36, 0.77, 0.91, 0.94, 0.95, 0.95]
    body += `<line x1="${ax.sx(0.6)}" y1="${ax.sy(0.95)}" x2="${ax.sx(3.05)}" y2="${ax.sy(0.95)}" stroke="${C.muted}" stroke-dasharray="5,4"/>`
    body += polyline(steps.map((x, i) => [x, g8[i]]), ax.sx, ax.sy, { stroke: C.blue, width: 2.4 })
    body += scatter(steps.map((x, i) => [x, g8[i]]), ax.sx, ax.sy, { fill: C.blue, r: 3.8, opacity: 1 })
    body += polyline(steps.map((x, i) => [x, moons[i]]), ax.sx, ax.sy, { stroke: C.orange, width: 2.4, dash: '5,3' })
    body += scatter(steps.map((x, i) => [x, moons[i]]), ax.sx, ax.sy, { fill: C.orange, r: 3.5, opacity: 1 })
    body += legend(420, 165, [{ color: C.blue, label: '8 Gaussians' }, { color: C.orange, dash: '5,3', label: 'Two moons' }, { color: C.muted, dash: '5,4', label: 'Real data (0.95)' }])
    figs['10-steps-quality.svg'] = svgDoc(640, 275, body)
  }

  // 11-score-langevin.svg
  {
    const ax1 = plotAxes({ x: 46, y: 36, w: 262, h: 205, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: 'Score field at high noise (smooth)', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const ax2 = plotAxes({ x: 356, y: 36, w: 262, h: 205, xMin: -2.8, xMax: 2.8, yMin: -2.8, yMax: 2.8, title: 'Score field at low noise (local basins)', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const modes = Array.from({ length: 8 }, (_, k) => [1.8 * Math.cos((k * Math.PI) / 4), 1.8 * Math.sin((k * Math.PI) / 4)])
    let body = ax1.out + ax2.out
    const drawQuiver = (ax, sigma) => {
      let s = ''
      for (let gx = -2.4; gx <= 2.41; gx += 0.6) {
        for (let gy = -2.4; gy <= 2.41; gy += 0.6) {
          let wSum = 0, sx = 0, sy = 0
          for (const [mx, my] of modes) {
            const w = Math.exp(-((gx - mx) ** 2 + (gy - my) ** 2) / (2 * sigma * sigma))
            wSum += w
            sx += w * (mx - gx)
            sy += w * (my - gy)
          }
          const vx = sx / (wSum + 1e-12), vy = sy / (wSum + 1e-12)
          const norm = Math.hypot(vx, vy) + 1e-6
          const len = Math.min(0.42, 0.22 * Math.log1p(norm))
          const x1 = ax.sx(gx), y1 = ax.sy(gy)
          const x2 = ax.sx(gx + (vx / norm) * len), y2 = ax.sy(gy + (vy / norm) * len)
          s += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${C.blue}" stroke-width="1.2" opacity="0.8" marker-end="url(#arr-blue)"/>`
        }
      }
      s += scatter(modes, ax.sx, ax.sy, { fill: C.orange, r: 4, opacity: 0.9 })
      return s
    }
    body += drawQuiver(ax1, 1.35) + drawQuiver(ax2, 0.35)
    figs['11-score-langevin.svg'] = svgDoc(640, 270, body)
  }

  // 11-ddpm-vs-ddim-trajectories.svg
  {
    const rng = mulberry32(1111)
    const moons = sampleMoons(180, rng, 0.06)
    const ax1 = plotAxes({ x: 46, y: 36, w: 262, h: 205, xMin: -2.4, xMax: 2.4, yMin: -2.4, yMax: 2.4, title: 'DDPM (stochastic, jagged)', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    const ax2 = plotAxes({ x: 356, y: 36, w: 262, h: 205, xMin: -2.4, xMax: 2.4, yMin: -2.4, yMax: 2.4, title: 'DDIM (deterministic, smooth ODE)', xTicks: [-2, 0, 2], yTicks: [-2, 0, 2] })
    let body = ax1.out + ax2.out
    body += scatter(moons, ax1.sx, ax1.sy, { fill: C.blue, r: 1.8, opacity: 0.35 })
    body += scatter(moons, ax2.sx, ax2.sy, { fill: C.blue, r: 1.8, opacity: 0.35 })
    const starts = [[-1.8, 1.5], [1.9, 1.4], [-1.7, -1.6], [1.8, -1.5], [0.0, 2.0], [0.1, -2.0]]
    const targets = [[-0.6, 0.85], [0.65, 0.55], [-0.45, -0.35], [0.85, -0.65], [0.0, 0.95], [0.15, -0.7]]
    starts.forEach((st, idx) => {
      const tg = targets[idx]
      const ddimPts = [], ddpmPts = []
      for (let k = 0; k <= 40; k++) {
        const u = k / 40
        const bend = Math.sin(Math.PI * u) * 0.25 * (idx % 2 === 0 ? 1 : -1)
        const bx = (1 - u) * st[0] + u * tg[0] + bend * 0.6
        const by = (1 - u) * st[1] + u * tg[1] - bend * 0.6
        ddimPts.push([bx, by])
        const j = k === 0 || k === 40 ? 0 : 0.12 * (1 - u)
        ddpmPts.push([bx + randn(rng) * j, by + randn(rng) * j])
      }
      body += polyline(ddpmPts, ax1.sx, ax1.sy, { stroke: C.orange, width: 1.5, opacity: 0.85 })
      body += polyline(ddimPts, ax2.sx, ax2.sy, { stroke: C.orange, width: 1.8, opacity: 0.9 })
    })
    figs['11-ddpm-vs-ddim-trajectories.svg'] = svgDoc(640, 270, body)
  }

  // 12-cfg-analytic.svg
  {
    const xs = Array.from({ length: 160 }, (_, i) => -1.5 + (i / 159) * 5.2)
    const panels = [
      { w: 1, tMu: 1.0, tSd: 0.6, cMu: 1.0, cSd: 0.6, x0: 36 },
      { w: 3, tMu: 1.111, tSd: 0.522, cMu: 1.63, cSd: 0.379, x0: 238 },
      { w: 7, tMu: 1.176, tSd: 0.488, cMu: 2.243, cSd: 0.308, x0: 440 },
    ]
    let body = ''
    for (const p of panels) {
      const ax = plotAxes({ x: p.x0, y: 36, w: 180, h: 180, xMin: -1, xMax: 3.6, yMin: 0, yMax: 1.45, xLabel: 'x', title: `w = ${p.w}`, xTicks: [0, 1, 2, 3], yTicks: [0, 0.5, 1] })
      body += ax.out
      const tPts = xs.map((x) => [x, gaussPdf(x, p.tMu, p.tSd)])
      const cPts = xs.map((x) => [x, gaussPdf(x, p.cMu, p.cSd)])
      body += areaUnder(tPts, ax.sx, ax.sy, 0, { fill: C.blue, opacity: 0.16 }) + polyline(tPts, ax.sx, ax.sy, { stroke: C.blue, width: 2.2 })
      body += polyline(cPts, ax.sx, ax.sy, { stroke: C.orange, width: 2.2, dash: '5,3' })
    }
    body += legend(42, 52, [{ color: C.blue, label: 'Target p(x)p(c|x)^w' }, { color: C.orange, dash: '5,3', label: 'CFG samples' }])
    figs['12-cfg-analytic.svg'] = svgDoc(640, 255, body)
  }

  // 12-cfg-toy.svg
  {
    const rng = mulberry32(1212)
    const panels = [
      { title: 'w = 0 (uncond.)', muY: 0.0, sd: 1.09, x0: 20 },
      { title: 'w = 1 (cond.)', muY: 1.3, sd: 0.62, x0: 175 },
      { title: 'w = 3', muY: 2.16, sd: 0.45, x0: 330 },
      { title: 'w = 7.5 (overshoot)', muY: 3.15, sd: 0.31, x0: 485 },
    ]
    let body = ''
    for (const p of panels) {
      const ax = plotAxes({ x: p.x0, y: 36, w: 138, h: 165, xMin: -2.6, xMax: 2.6, yMin: -2.2, yMax: 4.2, title: p.title, xTicks: [-2, 0, 2], yTicks: [-2, 0, 2, 4] })
      body += ax.out
      // class 0 circle at (0, 1.3), radius 1.3
      const circ = Array.from({ length: 60 }, (_, i) => [1.3 * Math.cos((i / 59) * 2 * Math.PI), 1.3 + 1.3 * Math.sin((i / 59) * 2 * Math.PI)])
      body += polyline(circ, ax.sx, ax.sy, { stroke: C.blue, width: 1.3, dash: '4,3' })
      const pts = Array.from({ length: 120 }, () => [randn(rng) * p.sd, p.muY + randn(rng) * p.sd])
      body += scatter(pts, ax.sx, ax.sy, { fill: C.orange, r: 2, opacity: 0.65 })
    }
    figs['12-cfg-toy.svg'] = svgDoc(640, 230, body)
  }

  return figs
}
