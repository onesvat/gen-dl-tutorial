# Modern Generative Deep Learning — Interactive Tutorial Slides

**[English](#english) · [Türkçe](#türkçe)**

| | Live site | PDF / Source |
|---|---|---|
| English slides | https://onesvat.github.io/gen-dl-tutorial/en/ | [`slides/slides.en.pdf`](slides/slides.en.pdf) |
| Turkish slides | https://onesvat.github.io/gen-dl-tutorial/ | [`slides/slides.pdf`](slides/slides.pdf) |
| Documentation (English) | https://onesvat.github.io/gen-dl-tutorial/docs/ | [`docs/`](docs/) (26-chapter guide + repo docs) |

---

## English

A 43-slide tutorial, in English and Turkish, on how modern generative models turn Gaussian noise into images and video,
built with [Slidev](https://sli.dev). It follows one question — *how do we carry an easy-to-sample
distribution to the data distribution?* — through the sequence

**GAN / VAE → DDPM → Latent Diffusion → DiT → Flow Matching → image and video models.**

What makes it different from a static deck:

- **19 interactive demos** ([list](docs/demos.md)) that run entirely in the browser, no GPU and no server. Small MLPs are trained
  live (GAN, flow matching, reflow) or loaded from pretrained weights (DDPM, CFG, VAE).
- **Real model outputs** from open-weight models (Stable Diffusion 1.5, Lumina-Image-2.0, Wan 2.1 T2V 1.3B):
  denoising trajectories, CFG sweeps, VAE latents, cross-attention maps, a short video clip.
- **Step-by-step derivations** behind a `∑` button on the slides that have them.
- **Reproducible.** The scripts in [`precompute/`](precompute/) regenerate all weights, images and the video
  from scratch. A full re-run on the machine that made them (same GPU and driver) reproduced all 14 toy-model files
  and 255 of 258 real-model files byte for byte; the other three differ only in stored timings and a video
  container. Details, and measured time, VRAM and RAM per script:
  [precompute/README.md](precompute/README.md#reproducibility).

### Repository layout

| Path | What it is | Docs |
|---|---|---|
| [`slides/`](slides/) | Slidev deck, Vue demo components, TypeScript ML code for the browser | [slides/README.md](slides/README.md) |
| [`precompute/`](precompute/) | Python/PyTorch scripts that produce the pretrained toy networks and real-model images | [precompute/README.md](precompute/README.md) |
| [`docs/`](docs/) | VitePress documentation site: 26-chapter textbook (*How generative AI works*), repository guide, demo map, 110 verified references | [docs/guide/index.md](docs/guide/index.md) · [docs/repository/index.md](docs/repository/index.md) · [docs/demos.md](docs/demos.md) |

### Quick start

```bash
git clone https://github.com/onesvat/gen-dl-tutorial.git
cd gen-dl-tutorial/slides
pnpm install
pnpm dev            # Turkish deck:  http://localhost:3030
pnpm dev:en         # English deck: http://localhost:3031
```

Both decks share the same demo components; the UI language follows the deck.

Requirements: Node 22+ and pnpm. To regenerate the assets you also need Python 3.12, [uv](https://docs.astral.sh/uv/)
and an NVIDIA GPU. The toy networks need almost none; the largest real-model script needs 16–17 GB of VRAM, and
the video script ~32 GB of system RAM. See [precompute/README.md](precompute/README.md#hardware-requirements).

### References

The full reference list is on the References slide. The core papers are GAN (Goodfellow et al., 2014),
VAE (Kingma & Welling, 2014), DDPM (Ho et al., 2020), DDIM (Song et al., 2021), LDM (Rombach et al., 2022),
DiT (Peebles & Xie, 2023), Flow Matching (Lipman et al., 2023), Rectified Flow (Liu et al., 2023),
SD3 (Esser et al., 2024) and Wan (Wan Team, 2025).

### License

- **Code** and build files: [MIT](LICENSE).
- **Slides** (both decks and PDFs), **documentation**, measurement records and the toy-model assets made by this
  repository: [CC BY 4.0](LICENSE-CONTENT.md).
- **Third-party material** keeps its own license: images generated with SD 1.5 (CreativeML OpenRAIL-M, use-based
  restrictions), Lumina-Image-2.0 (Apache-2.0; its Gemma 2 text encoder falls under the Gemma Terms of Use) and
  Wan 2.1 (Apache-2.0), the Galata Tower photo (CC0) and MNIST labels.
  Exact file lists in [LICENSE-CONTENT.md](LICENSE-CONTENT.md).

### Publishing your own copy

Fork, then set **Settings → Pages → Source: GitHub Actions**. The workflow in `.github/workflows/pages.yml` builds
the Turkish deck at `/<repo>/` and the English deck at `/<repo>/en/` on every push to `main`.

---

## Türkçe

Modern üretici modellerin Gauss gürültüsünden nasıl görüntü ve video ürettiğini anlatan 43 slaytlık bir tutorial;
Türkçe ve İngilizce iki sürümü var. [Slidev](https://sli.dev) ile hazırlandı. Sunum tek bir soruyu izliyor: *Kolayca örnekleyebildiğimiz bir
dağılımı gerçek verinin dağılımına nasıl taşırız?* Bu soruya verilen cevaplar sırasıyla şunlar:

**GAN / VAE → DDPM → Latent Diffusion → DiT → Flow Matching → görüntü ve video modelleri.**

Durağan bir sunumdan farkları:

- **19 etkileşimli demo** ([liste](docs/demos.md)) tamamen tarayıcıda çalışıyor, GPU ya da sunucu gerektirmiyor. Küçük ağlar ya canlı
  eğitiliyor (GAN, flow matching, reflow) ya da önceden eğitilmiş ağırlıklardan yükleniyor (DDPM, CFG, VAE).
- **Gerçek model çıktıları** açık ağırlıklı modellerden alındı (Stable Diffusion 1.5, Lumina-Image-2.0,
  Wan 2.1 T2V 1.3B). Denoising adımları, CFG taraması, VAE latent'leri, cross-attention haritaları ve kısa bir
  video klip bunlardan geliyor.
- **Adım adım türetimler** ilgili slaytlarda `∑` düğmesinin arkasında.
- **Yeniden üretilebilir.** [`precompute/`](precompute/) içindeki betikler bütün ağırlıkları, görselleri ve
  videoyu baştan üretir. Varlıkları üreten makinede (aynı GPU ve sürücü) yapılan tam bir tekrar koşusunda 14
  oyuncak model dosyasının hepsi ve 258 gerçek model dosyasının 255'i bayt bayt aynı çıktı; kalan üçünde fark
  yalnızca kayıtlı sürelerde ve video kapsayıcısında. Ayrıntılar ve her betiğin süre, VRAM, RAM ölçümleri:
  [precompute/README.md](precompute/README.md#reproducibility).

### Hızlı başlangıç

```bash
git clone https://github.com/onesvat/gen-dl-tutorial.git
cd gen-dl-tutorial/slides
pnpm install
pnpm dev            # Türkçe sunum:   http://localhost:3030
pnpm dev:en         # İngilizce sunum: http://localhost:3031
```

Canlı sürüm: https://onesvat.github.io/gen-dl-tutorial/ (İngilizcesi `/en/`, VitePress dokümantasyon sitesi `/docs/` altında). İki sunum aynı demo
bileşenlerini kullanıyor; arayüz dili sunumun diline göre değişiyor. 26 bölümlük İngilizce ders kitabı ([docs/guide/](docs/guide/index.md)),
depo dokümantasyonu ([docs/repository/](docs/repository/index.md)) ve demo haritası ([docs/demos.md](docs/demos.md)) `docs/` klasöründe.

Gereksinimler: Node 22+ ve pnpm. Varlıkları yeniden üretmek için ayrıca Python 3.12, uv ve bir NVIDIA GPU gerekir.
Oyuncak ağlar neredeyse hiç VRAM kullanmıyor; en büyük gerçek model betiği 16–17 GB VRAM, video betiği yaklaşık
32 GB sistem RAM'i istiyor.

| Klasör | İçerik |
|---|---|
| [`slides/`](slides/) | Slidev sunumları, Vue demo bileşenleri, tarayıcıda çalışan TypeScript ML kodu |
| [`precompute/`](precompute/) | Oyuncak ağları ve gerçek model görsellerini üreten Python betikleri, ölçüm ve doğrulama araçları |
| [`docs/`](docs/) | VitePress dokümantasyon sitesi: 26 bölümlük ders kitabı, depo kılavuzu, demo haritası ve 110 doğrulanmış kaynak |

### Lisans

- **Kod** ve derleme dosyaları için [MIT](LICENSE) geçerli.
- **Slaytlar**, belgeler, ölçüm kayıtları ve bu depoda üretilen oyuncak model varlıkları [CC BY 4.0](LICENSE-CONTENT.md) ile lisanslı.
- **Üçüncü taraf görseller** kendi lisanslarına bağlı. Ayrıntılar [LICENSE-CONTENT.md](LICENSE-CONTENT.md) dosyasında.

**Yazar:** Onur Nesvat. Derin Öğrenme Mimarileri ve Uygulamaları dersi için hazırlandı.
