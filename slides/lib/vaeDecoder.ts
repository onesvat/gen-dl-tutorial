// Pretrained MNIST VAE decoder (precompute/vae_mnist.py); forward pass in plain JS.
export interface Decoder { decode: (z: [number, number]) => Float32Array }

export async function loadDecoder(base: string): Promise<Decoder> {
  const meta = await (await fetch(`${base}decoder.json`)).json() as { sizes: number[] }
  const buf = new Float32Array(await (await fetch(`${base}decoder.bin`)).arrayBuffer())
  const W: Float32Array[] = [], b: Float32Array[] = []
  let o = 0
  for (let l = 0; l < meta.sizes.length - 1; l++) {
    const fin = meta.sizes[l], fout = meta.sizes[l + 1]
    W.push(buf.subarray(o, o + fin * fout)); o += fin * fout
    b.push(buf.subarray(o, o + fout)); o += fout
  }
  const sizes = meta.sizes
  return {
    decode(z) {
      let h: Float32Array = Float32Array.from(z)
      for (let l = 0; l < W.length; l++) {
        const fin = sizes[l], fout = sizes[l + 1], out = Float32Array.from(b[l])
        for (let k = 0; k < fin; k++) {
          const v = h[k]; if (v === 0) continue
          const wk = k * fout
          for (let j = 0; j < fout; j++) out[j] += v * W[l][wk + j]
        }
        if (l < W.length - 1) for (let j = 0; j < fout; j++) out[j] = out[j] > 0 ? out[j] : 0
        else for (let j = 0; j < fout; j++) out[j] = 1 / (1 + Math.exp(-out[j]))
        h = out
      }
      return h
    },
  }
}
