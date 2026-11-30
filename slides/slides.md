---
theme: default
title: Modern Üretici Derin Öğrenme Modelleri
info: |
  GAN/VAE → Diffusion → Latent Diffusion → DiT → Flow Matching → Görüntü/Video
  Doktora dersi tutorial sunumu
colorSchema: light
canvasWidth: 1280
aspectRatio: 16/9
fonts:
  provider: none
transition: fade
drawings:
  persist: false
mdc: true
lang: tr
htmlAttrs:
  lang: tr
layout: cover
class: dark-slide
---

<div class="eyebrow">Tutorial</div>

# Modern Üretici Derin Öğrenme Modelleri

<div class="mono muted text-xl mt-5">GAN/VAE → Diffusion → Latent Diffusion → DiT → Flow Matching → Görüntü/Video</div>

<div class="text-xl mt-10 leading-relaxed" style="max-width: 56rem; color: #C9CEDC">
Gauss gürültüsünden görüntü ve video üreten modellerin çalışma mantığı, veri akışı, temel matematiği ve bir sonraki yaklaşıma geçiş nedenleri.
</div>

<div class="absolute bottom-12 left-14 right-14 flex justify-between muted">
  <span>Onur Nesvat · Derin Öğrenme Mimarileri ve Uygulamaları</span>
</div>

---

<div class="eyebrow">Yol haritası</div>

# Sunumun akışı

<div class="grid grid-cols-7 gap-3.5 mt-8">
  <SlideLink v-for="(s, i) in [
    ['00', 'Temeller', 'Problem tanımı ve temel kavramlar', 'giris'],
    ['01', 'GAN / VAE', 'Gürültüden tek adımda üretim', 'gan'],
    ['02', 'Diffusion', 'Küçük adımlarla gürültü temizleme', 'diffusion'],
    ['03', 'Latent Diffusion', 'Sıkıştırılmış uzayda 48 kat az boyut', 'ldm'],
    ['04', 'DiT', 'Transformer omurga ve ölçeklenme', 'dit'],
    ['05', 'Flow Matching', 'Düz yol ve hız alanı tahmini', 'flow'],
    ['06', 'Görüntü / Video', 'Bileşenlerin üretim hattında birleşimi', 'goruntu'],
  ]" :key="i" :to="s[3]" class="card min-h-[12.5rem] flex flex-col justify-between !no-underline !text-inherit hover:border-[var(--c-data)] transition">
    <div>
      <div class="mono noise text-sm font-semibold">{{ s[0] }}</div>
      <div class="font-semibold text-[1.12rem] leading-snug mt-2" style="font-family: var(--f-display); color: var(--c-ink)">{{ s[1] }}</div>
    </div>
    <div class="text-[0.92rem] muted leading-snug mt-3">{{ s[2] }}</div>
  </SlideLink>
</div>

<div class="text-[0.92rem] muted mt-3"><b>GAN</b>: Generative Adversarial Network · <b>VAE</b>: Variational Autoencoder · <b>DiT</b>: Diffusion Transformer</div>

<div v-click class="grid grid-cols-2 gap-7 mt-9 text-[1.08rem] leading-relaxed">
<div class="card roomy !py-6">
<b>Temel soru.</b> Örneklemesi kolay bir dağılımı (Gauss gürültüsü) gerçek verinin dağılımına (ör. görüntüler) nasıl dönüştürebiliriz?
</div>
<div class="card roomy !py-6">
<b>İlerleme düzeni.</b> Her bölümde temel fikir ve veri akışı, matematiksel işlemler, basit bir sayısal örnek ya da demo ve o yaklaşımın sınırı üzerinden ilerleyeceğiz.
</div>
</div>

<div v-click class="callout roomy !py-5 text-[1.08rem] mt-8 leading-relaxed">
<b>Genel yönelim.</b> Önce <b>daha küçük bir uzaya</b> (Latent Diffusion), sonra <b>daha iyi ölçeklenen bir mimariye</b> (DiT), ardından <b>daha basit ve düz bir yola</b> (Flow Matching) geçiş.
</div>

---
routeAlias: giris
---

<div class="eyebrow">00 · Problem tanımı</div>

# Üretici modelleme: veri dağılımını öğrenmek

<div class="grid grid-cols-2 gap-7 mt-7 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-7">

<b>Ayırt edici (discriminative) model</b> bir resme bakıp etiket verir: $p(y\,|\,x)$. Örnek: "Bu kedi mi, köpek mi?" Çıktı bir etikettir.

</div>
<div class="card roomy !py-7" style="border-color: var(--c-data)">

<b>Üretici (generative) model</b> verinin kendisini öğrenir: $p_\text{data}(x)$. Amaç, eğitimde hiç görülmemiş ama gerçeğinden ayırt edilemeyen <b>yeni örnekler</b> üretmek: resim, ses, video.

</div>
</div>

<div class="grid grid-cols-3 gap-6 mt-8 text-[1.06rem] leading-relaxed">
<div v-click class="card roomy !py-7">

<b>Neden zor? (1) Boyut.</b> 512×512 renkli bir resim $512\cdot512\cdot3 = 786\,432$ sayıdır. Bu uzayda rastgele bir nokta neredeyse her zaman anlamsız gürültüdür.

</div>
<div v-click class="card roomy !py-7">

<b>Neden zor? (2) Formül yok.</b> $p_\text{data}(x)$'i bir denklemle yazamayız. Elimizde yalnızca örnekler var.

</div>
<div v-click class="card roomy !py-7">

<b>Neden zor? (3) Kalite ve çeşitlilik.</b> Sonuç hem gerçekçi hem de çeşitli olmalı. İkisini birden sağlamak zordur.

</div>
</div>

<div v-click class="callout roomy !py-6 mt-8 text-[1.1rem] leading-relaxed">

<b>Çözüm.</b> Formülü yazmak yerine, kolay bir gürültüyü gerçek veriye çeviren bir <b>dönüşüm</b> öğreniriz. Bugünkü bütün modeller bunu farklı yollarla yapar.

</div>

---

<div class="eyebrow">00 · Temel kavramlar</div>

# Kullanacağımız dört temel kavram

<div class="grid grid-cols-2 gap-8 mt-8 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-7">

<b>Gauss dağılımı.</b> Bildiğimiz çan eğrisi: $\mathcal{N}(\mu, \sigma^2)$. Standart hâli $\mathcal{N}(0, I)$: ortalama 0, varyans 1. Örnek çekmek çok kolay; bu yüzden bütün yöntemlerde <span class="noise font-semibold">başlangıç noktası</span>.

</div>
<div v-click class="card roomy !py-7">

<b>Reparametrization.</b> $z \sim \mathcal{N}(\mu, \sigma^2)$ çekmek yerine $z = \mu + \sigma\,\varepsilon$, $\varepsilon\sim\mathcal{N}(0,1)$ yazarız. Rastgelelik $\varepsilon$'da kalır; gradyan $\mu$ ve $\sigma$ üzerinden rahatça geçer.

</div>
<div v-click class="card roomy !py-7">

<b>Olabilirlik (likelihood).</b> $p_\theta(x)$: model gerçek bir $x$'e ne kadar olasılık veriyor? Eğitim $\mathbb{E}_{x\sim p_\text{data}}[\log p_\theta(x)]$'i büyütür. $\mathbb{E}$'yi pratikte bir mini-batch ortalaması olarak düşünebiliriz.

</div>
<div v-click class="card roomy !py-7">

<b>KL (Kullback–Leibler) ıraksaklığı.</b> İki dağılımın ne kadar farklı olduğunu ölçer: $\mathrm{KL}(q\,\|\,p) = \mathbb{E}_{q}\big[\log q(x) - \log p(x)\big] \ge 0$. Yalnızca $q = p$ iken sıfırdır. Olabilirliği büyütmek, $\mathrm{KL}(p_\text{data}\,\|\,p_\theta)$'yı küçültmekle aynı şeydir.

</div>
</div>

<div v-click class="mathbox roomy !py-6 mt-9 text-[1.1rem] leading-relaxed">

<b>Gösterim.</b> $z$ veya $\varepsilon$: Gauss gürültüsü · $x, x_0, x_1$: veri (yönü bölüm başında belirtilir) · $\theta$: ağ parametreleri · $t$: zaman / gürültü seviyesi · $\hat{\cdot}$: ağ tahmini · $\|\cdot\|^2$: kare hata (MSE, Mean Squared Error).

</div>

---

<div class="eyebrow">00 · Ortak çerçeve · demo</div>

# Ortak çerçeve: basit bir dağılımı veri dağılımına taşımak

<div class="grid grid-cols-[1fr_23rem] gap-8 mt-4 items-stretch">
<DistributionMorph />
<div class="flex flex-col justify-between gap-4 text-[1.02rem] leading-relaxed">
  <div><span class="mono noise font-semibold">z ~ N(0, I)</span><br><span class="muted">örneklemesi kolay başlangıç dağılımı (turuncu)</span></div>
  <div><span class="mono data font-semibold">x ~ p<sub>data</sub>(x)</span><br><span class="muted">yalnızca örnekleri bilinen hedef dağılım (mavi)</span></div>
  <div class="mathbox roomy !py-4">

Hedef: $x = G_\theta(z)$ dönüşümünü öğrenmek; çıktılar $p_\text{data}$'dan gelmiş gibi görünsün.

  </div>
  <div v-click class="card roomy !py-5">
    <b>İki yol.</b> <b>Tek adım:</b> ağ gürültüyü bir hamlede veriye çevirir (GAN, VAE). <b>Çok adım:</b> yol küçük, kolay adımlara bölünür (Diffusion, Flow Matching).
  </div>
  <div v-click class="text-[0.9rem] muted">Renk kodu sunum boyunca aynı: turuncu = gürültü, mavi = veri, lacivert kutu = sinir ağı.</div>
</div>
</div>

---
routeAlias: gan
---

<div class="eyebrow">01 · GAN · Generative Adversarial Network</div>

# GAN: üretici ve ayırt edici arasındaki min-max oyunu

<FlowRow :items="[
  { label: 'z ~ N(0, I)', kind: 'noise' },
  { label: 'G', kind: 'net', sub: 'generator' },
  { label: 'x̂ (sahte)' },
  { label: 'D', kind: 'net', sub: 'discriminator' },
  { label: 'D(·) ∈ [0, 1]', sub: '“gerçek mi?”' },
]" />
<div class="text-[0.84rem] muted mt-1.5 ml-[27.5rem]">↑ gerçek veri x de D'ye girer</div>

<div v-click class="grid grid-cols-[1fr_23.5rem] gap-6 mt-5">
<div class="mathbox roomy !py-5">

<div class="text-[1.22rem]">

$$\min_G \max_D \; \underbrace{\mathbb{E}_{x\sim p_\text{data}}[\log D(x)]}_{\text{gerçeği gerçek bilmek}} + \underbrace{\mathbb{E}_{z}[\log(1 - D(G(z)))]}_{\text{sahteyi sahte bilmek}}$$

</div>

<div class="text-[1.02rem] leading-relaxed">

<b>Polis</b> $D$ bu ifadeyi <b>büyütür</b>: gerçeğe 1, sahteye 0 demek ister. <b>Sahtekâr</b> $G$ ifadeyi <b>küçültür</b>: $D(G(z))$'yi 1'e yaklaştırıp polisi kandırmaya çalışır.

</div>
</div>
<div class="card roomy !py-5 text-[1.02rem] leading-relaxed flex flex-col justify-center">

<b>Eğitim döngüsü.</b> (1) $D$'yi gerçek ve sahte örneklerle güncelle. (2) $D$ sabitken $G$'yi güncelle. (3) Sırayla tekrarla.

</div>
</div>

<div class="grid grid-cols-3 gap-6 mt-6 text-[0.99rem] leading-relaxed">
<div v-click class="card roomy !py-5">

<b>Sayısal örnek.</b> $D(x)=0.9$, $D(G(z))=0.2$ ise değer $\log 0.9 + \log 0.8 = -0.33$. En iyi değer 0; yani $D$ şu an iyi ayırıyor.

</div>
<div v-click class="card roomy !py-5">

<b>Başlangıç sorunu.</b> Başta $D(G(z))\approx0$ olur ve $G$'ye neredeyse gradyan gitmez. Çözüm: $G$ için $-\log D(G(z))$ kullanmak. Hedef aynı, sinyal daha güçlü.

</div>
<div v-click class="card roomy !py-5"><b>Artı / eksi.</b> Keskin örnekler, tek adımda hızlı üretim. Ama eğitim kararsız, <b>mode collapse</b> olabilir ve olabilirlik hesaplanamaz.</div>
</div>

<Derivation title="Optimal D ve JS ıraksaklığı">

Sabit $G$ için amaç: $V(D,G)=\int \big[p_\text{data}(x)\log D(x) + p_g(x)\log(1-D(x))\big]\,dx$

$a\log y + b\log(1-y)$ ifadesi $y = \frac{a}{a+b}$'de en büyük değerini alır. Noktasal olarak: $\;D^*(x) = \dfrac{p_\text{data}(x)}{p_\text{data}(x) + p_g(x)}$

Yerine konunca: $\;V(D^*,G) = -\log 4 + 2\,\mathrm{JSD}(p_\text{data}\,\|\,p_g)$. Dolayısıyla G, Jensen–Shannon ıraksaklığını küçültür; en küçük değer $p_g = p_\text{data}$ iken elde edilir.

Pratik sorun: iki dağılımın desteği örtüşmüyorsa $\mathrm{JSD} = \log 2$ sabit kalır ve G'ye anlamlı gradyan ulaşmaz. Bu durum kararsızlığın ve mode collapse'ın başlıca nedenlerinden biridir.

</Derivation>

---

<div class="eyebrow">01 · GAN · demo</div>

# GAN eğitiminin kararsızlığı: aynı algoritma, farklı sonuçlar

<GanDemo />

<div class="text-[0.95rem] mt-3 leading-relaxed">

<b>Düzenek.</b> Hedef: çember üzerinde 8 küme. İki ağ da tarayıcıda sıfırdan eğitilir. Arka plan $D$'nin kararı: mavi "gerçek", turuncu "sahte". <b>Ayar A</b> 8 kümeyi de bulur. <b>Ayar B</b> 1–2 kümeye sıkışır (<b>mode collapse</b>).

</div>

---
routeAlias: vae
---

<div class="eyebrow">01 · VAE · Variational Autoencoder</div>

# VAE: veriyi olasılıksal bir latent uzaya kodlama

<FlowRow :items="[
  { label: 'x', kind: 'data' },
  { label: 'Encoder', kind: 'net', sub: 'q<sub>φ</sub>(z|x)' },
  { label: 'μ, σ' },
  { label: 'z = μ + σ ⊙ ε', sub: 'ε ~ N(0, I)' },
  { label: 'Decoder', kind: 'net', sub: 'p<sub>θ</sub>(x|z)' },
  { label: 'x̂', kind: 'data' },
]" />

<div v-click="1" class="mathbox roomy !py-5 mt-6 text-center text-[1.28rem]">

$$\mathcal{L}_\text{ELBO} = \underbrace{\mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]}_{\text{reconstruction: } \hat x \approx x} - \underbrace{\mathrm{KL}\big(q_\phi(z|x)\,\|\,\mathcal{N}(0,I)\big)}_{\text{regularization: latent} \approx \mathcal{N}(0,I)}$$

</div>

<div class="grid grid-cols-3 gap-6 mt-6 text-[1.0rem] leading-relaxed">
<div v-click="2" class="card roomy !py-5">

<b>Çalışma mantığı.</b> Encoder resmi tek bir noktaya değil, bir Gauss'a $(\mu, \sigma)$ çevirir. Buradan $z$ çekilir, decoder $z$'den $\hat x$'i çizer. ELBO (Evidence Lower Bound), $\log p_\theta(x)$'in alt sınırıdır.

</div>
<div v-click="2" class="card roomy !py-5">

<b>İki terim.</b> İlki: çıktı girdiye benzesin. İkincisi (KL): latent $\mathcal{N}(0,I)$'ye yakın olsun. Böylece üretimde $z\sim\mathcal{N}(0,I)$ çekip doğrudan decoder'a verebiliriz.

</div>
<div v-click="3" class="card roomy !py-5">

<b>Sayısal örnek (1B).</b> $\mu=0.5,\ \sigma=0.8,\ \varepsilon=1.2$ için $z = 0.5+0.8\cdot1.2 = 1.46$. KL terimi: $\tfrac12(\sigma^2+\mu^2-1-\ln\sigma^2) = 0.168$. $\mu=0$, $\sigma=1$ olduğunda KL tam 0'dır.

</div>
</div>

<div v-click="4" class="callout roomy !py-4 text-[1.0rem] mt-6 leading-relaxed"><b>Sınır.</b> Kayıp L2'ye (MSE) dönüşür. L2 emin olmadığında ortalamayı seçer; birkaç keskin resmin ortalaması da <b>bulanık</b> bir resimdir.</div>

<Derivation title="ELBO (Jensen eşitsizliği ile)">

$\log p_\theta(x) = \log \int p_\theta(x|z)\,p(z)\,dz = \log \mathbb{E}_{q_\phi(z|x)}\!\left[\dfrac{p_\theta(x|z)\,p(z)}{q_\phi(z|x)}\right]$

Jensen ($\log$ içbükey): $\;\log p_\theta(x) \ge \mathbb{E}_{q}[\log p_\theta(x|z)] - \mathrm{KL}(q_\phi(z|x)\,\|\,p(z)) = \mathcal{L}_\text{ELBO}$

Aradaki fark: $\;\log p_\theta(x) - \mathcal{L}_\text{ELBO} = \mathrm{KL}\big(q_\phi(z|x)\,\|\,p_\theta(z|x)\big) \ge 0$. Encoder gerçek posterior'a yaklaştıkça alt sınır sıkılaşır.

Gauss için kapalı form (her boyutta): $\;\mathrm{KL}\big(\mathcal{N}(\mu,\sigma^2)\,\|\,\mathcal{N}(0,1)\big) = \tfrac12\left(\mu^2 + \sigma^2 - 1 - \ln\sigma^2\right)$; $\mu=0,\sigma=1$ için 0.

$p_\theta(x|z) = \mathcal{N}(x;\,\text{Dec}(z),\,s^2 I)$ seçilirse $-\log p = \frac{1}{2s^2}\|x-\text{Dec}(z)\|^2 + C$ olur. Bu L2 kaybıdır; belirsizlik altında ortalamayı tercih eder ve bulanıklığa yol açar.

</Derivation>

---

<div class="eyebrow">01 · VAE · Latent uzay · demo</div>

# Latent uzay: düzenli temsil ve olasılıksal üretim

<div class="grid grid-cols-[1fr_19rem] gap-5 mt-4 text-[0.95rem] leading-relaxed items-stretch">
<VaeLatentDemo />
<div class="flex flex-col justify-between gap-4">
<div class="card roomy">
<b>Gözlem.</b> El yazısı rakamlarla (MNIST) eğitilmiş, 2B latent'li bir VAE. Yakın noktalar benzer rakamlar verir; KL sayesinde uzayda boşluk yok.
</div>
<div v-click class="mathbox roomy">

<b>Doğrusal interpolasyon</b>

<div class="text-[1.08rem] my-1.5">

$z(\lambda) = (1-\lambda)\,z_A + \lambda\,z_B$

</div>

<div class="text-[0.86rem] mono mt-1">z<sub>A</sub> = (−1, 0.5), z<sub>B</sub> = (1, −0.5)<br>λ = 0.25 → (−0.5, 0.25)</div>

</div>
<div v-click class="card roomy">

<b>Yeni örnek üretme.</b> Turuncu çemberler $\mathcal{N}(0,I)$'nin $1\sigma$ ve $2\sigma$ sınırları. Buradan $z$ çekince yeni ama hafif bulanık rakamlar çıkar.

</div>
</div>
</div>

---

<div class="eyebrow">01 · Ara değerlendirme</div>

# Tek adımlı modellerin sınırı

<div class="summary-wrap mt-6">
  <table class="summary-table">
    <thead>
      <tr>
        <th style="width: 24%">Ölçüt</th>
        <th style="width: 38%">GAN</th>
        <th style="width: 38%">VAE</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="col-method">Örnek kalitesi</td>
        <td class="col-gain">Keskin, gerçekçi</td>
        <td class="col-limit">Bulanık (L2 kaybı ortalamaya kayar)</td>
      </tr>
      <tr>
        <td class="col-method">Eğitim kararlılığı</td>
        <td class="col-limit">Düşük (min-max oyunu hassas)</td>
        <td class="col-gain">Yüksek (tek amaç fonksiyonu)</td>
      </tr>
      <tr>
        <td class="col-method">Çeşitlilik</td>
        <td class="col-limit">Mode collapse riski</td>
        <td class="col-gain">Dağılımın tamamını kapsar</td>
      </tr>
      <tr>
        <td class="col-method">Olabilirlik</td>
        <td class="col-limit">Hesaplanamaz</td>
        <td class="col-gain">Alt sınır (ELBO) hesaplanır</td>
      </tr>
      <tr>
        <td class="col-method">Üretim hızı</td>
        <td>Tek ileri geçiş</td>
        <td>Tek ileri geçiş</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="grid grid-cols-2 gap-6 mt-6 text-[1.02rem] leading-relaxed">
<div v-click class="card roomy !py-5">

<b>Yanımıza aldığımız fikir: latent uzay.</b> Resmi küçük ve düzenli bir temsile sıkıştırmak. Latent Diffusion'da bu fikre geri döneceğiz.

</div>
<div v-click class="card roomy !py-5">

<b>Ortak sorun: tek adım.</b> İkisi de gürültüden veriye <b>tek hamlede</b> gitmeye çalışıyor. 786 432 boyutlu, karmaşık bir dağılım için bu çok zor.

</div>
</div>

<div v-click class="callout roomy !py-4 mt-6 flex gap-6 items-center text-[1.02rem] leading-relaxed">
<b class="tracking-widest shrink-0">SONRAKİ ADIM</b>
<span>Bu tek büyük sıçramayı çok sayıda küçük ve kolay adıma bölsek?</span>
</div>

---
routeAlias: diffusion
---

<div class="eyebrow">02 · Diffusion modelleri · DDPM: Denoising Diffusion Probabilistic Model</div>

# Diffusion: dönüşümü küçük denoising adımlarına bölmek

<div class="text-[1.4rem] mt-8 leading-relaxed" style="max-width: 72rem">
Saf gürültüden tek seferde net bir resim çıkarmak zor. Ama <b>biraz</b> gürültülü bir resmi biraz temizlemek kolay. Diffusion bu kolay işi öğrenir ve yaklaşık bin kez tekrarlar.
</div>

<div class="grid grid-cols-2 gap-8 mt-10 text-[1.15rem] leading-relaxed">
<div v-click class="card roomy !py-9">

<b>İleri süreç (forward): sabit, öğrenme yok.</b> Resme $T=1000$ adımda azar azar gürültü eklenir: $x_0 \to x_1 \to \dots \to x_T$. Sonunda saf gürültü kalır: $x_T \approx \mathcal{N}(0, I)$.

</div>
<div v-click class="card roomy !py-9" style="border-color: var(--c-data)">

<b>Geri süreç (reverse): öğrenilir.</b> Bir ağ her adımda eklenen gürültüyü tahmin eder. Üretimde saf gürültüden başlayıp adım adım temizleriz (denoising).

</div>
</div>

<div v-click class="grid grid-cols-3 gap-6 mt-9 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-9">

<b>1 · İleri süreç.</b> Gürültü nasıl eklenir? 1000 adımı beklemeden bir $t$'ye nasıl atlarız?

</div>
<div class="card roomy !py-9"><b>2 · Eğitim.</b> Ağ tam olarak hangi hedefi öğrenir?</div>
<div class="card roomy !py-9"><b>3 · Örnekleme.</b> Yeni resim nasıl üretilir? Prompt nasıl eklenir?</div>
</div>

---

<div class="eyebrow">02 · İleri süreç · demo</div>

# İleri süreç: adım adım gürültü ekleme

<div class="grid grid-cols-[auto_1fr] gap-6 mt-4 items-stretch">
<ForwardDiffusion />
<div class="flex flex-col justify-between gap-4 text-[0.98rem] leading-relaxed">
<div class="mathbox roomy !py-4">

<b>Tek adım.</b> Resmi biraz kıs, üstüne $\beta_t$ kadar gürültü ekle:

<div class="text-[1.06rem] my-1.5">

$q(x_t\,|\,x_{t-1}) = \mathcal{N}\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big)$

</div>

$\beta_t$ küçük bir sayıdır; lineer takvimde $10^{-4}$'ten $0.02$'ye çıkar.

</div>
<div v-click class="mathbox roomy !py-4" style="background: var(--c-data-soft); border: 1.5px solid var(--c-data)">

<b class="data">Kısayol (kapalı form):</b> herhangi bir $t$'ye tek adımda atlanır:

<div class="text-[1.08rem] my-1.5">

$x_t = {\color{#2556C4}\sqrt{\bar\alpha_t}\,x_0} + {\color{#B4531A}\sqrt{1-\bar\alpha_t}\,\varepsilon}$

</div>

$\bar\alpha_t = \prod_{s\le t}(1-\beta_s)$: $t$ anında resimden kalan pay. Başta 1, sonda neredeyse 0.

</div>
<div v-click class="card roomy !py-4 text-[0.97rem] leading-relaxed">

<b>Neden önemli?</b> Eğitimde 1000 adımı tek tek yapmak gerekmez; rastgele bir $t$ için $x_t$ hemen bulunur. Katsayıların kareleri toplamı 1, yani büyüklük korunur.

</div>
</div>
</div>

<Derivation title="Kapalı formun türetimi">

$\alpha_t = 1-\beta_t$ ile tek adım: $\;x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\varepsilon_{t-1}$

İki adım birleştirilirse: $\;x_t = \sqrt{\alpha_t\alpha_{t-1}}\,x_{t-2} + \sqrt{\alpha_t(1-\alpha_{t-1})}\,\varepsilon_{t-2} + \sqrt{1-\alpha_t}\,\varepsilon_{t-1}$

Bağımsız iki Gauss'un toplamı yine Gauss'tur; varyans: $\;\alpha_t(1-\alpha_{t-1}) + (1-\alpha_t) = 1 - \alpha_t\alpha_{t-1}$

Tümevarımla: $\;x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\quad \bar\alpha_t=\prod_{s=1}^t\alpha_s$, yani $q(x_t|x_0)=\mathcal{N}(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$

Cosine takvim (Nichol & Dhariwal): $\bar\alpha_t = f(t)/f(0)$, $f(t)=\cos^2\!\big(\tfrac{t/T+s}{1+s}\cdot\tfrac{\pi}{2}\big)$. Lineer takvim bilgiyi çok erken siler (demoda karşılaştırılabilir).

</Derivation>

---

<div class="eyebrow">02 · Sayısal örnek</div>

# Tek piksel üzerinde ileri adım ve geri tahmin

<div class="grid grid-cols-2 gap-7 mt-7 text-[1.08rem] leading-relaxed">
<div class="flex flex-col gap-6">
<div class="card roomy !py-6">

<b>Adım 1 · Gürültü ekleme.</b> Piksel değeri $x_0 = 2.0$, gürültü $\varepsilon = 0.5$ ve $t=500$ (lineer takvim) olsun. Bu adımda $\sqrt{\bar\alpha_t} \approx 0.280$, $\sqrt{1-\bar\alpha_t} \approx 0.960$.

<div class="text-[1.15rem]">

$$x_t = 0.280\cdot2.0 + 0.960\cdot0.5 = 1.040$$

</div>

</div>
<div v-click class="card roomy !py-5">

<b>Adım 2 · Ağın tahmini.</b> Ağ yalnızca $x_t=1.040$ ve $t=500$'ü görür ve eklenen gürültüyü tahmin eder: $\hat\varepsilon$.

</div>
<div v-click class="card roomy !py-5">

<b>Adım 3 · Temiz pikseli geri bulma.</b> Formülü ters çeviririz:

<div class="text-[1.18rem]">

$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon}{\sqrt{\bar\alpha_t}}$$

</div>

</div>
</div>
<div class="flex flex-col gap-5">
<div v-click class="card roomy !py-5" style="border-color: var(--c-data)">

<b>Durum A · Hatasız tahmin.</b> $\hat\varepsilon = 0.50$ ise:

<div class="text-[1.18rem]">

$$\hat x_0 = \frac{1.040 - 0.960\cdot0.50}{0.280} = 2.000$$

</div>

</div>
<div v-click class="card roomy !py-5" style="border-color: var(--c-noise)">

<b>Durum B · 0,05'lik küçük hata.</b> $\hat\varepsilon = 0.45$ ise $\hat x_0 = 2.171$. Küçücük hata yaklaşık <b>3,4 kat</b> büyüyüp 0,171 oldu.

</div>
<div v-click class="callout roomy !py-6 flex-1 flex flex-col justify-center">

<b>Neden tek adımda temizlemiyoruz?</b> Gürültü arttıkça bu büyütme 100 katı geçer. O yüzden her adımda biraz düzeltip tahmini yenileriz.

</div>
</div>
</div>

---

<div class="eyebrow">02 · Eğitim</div>

# Eğitim: eklenen gürültüyü tahmin etme

<div class="mt-4">
<FlowRow :items="[
  { label: 'x<sub>0</sub> ~ veri', kind: 'data' },
  { label: 't ~ U{1…T}', sub: 'ε ~ N(0, I)', kind: 'noise' },
  { label: 'x<sub>t</sub> = √ᾱ x<sub>0</sub> + √(1−ᾱ) ε', sub: 'kapalı form, tek adım' },
  { label: 'ε<sub>θ</sub>(x<sub>t</sub>, t)', kind: 'net', sub: 'U-Net' },
  { label: '‖ε − ε̂‖²', sub: 'MSE, backpropagation' },
]" />
</div>

<div v-click class="mathbox roomy !py-8 mt-8 text-center text-[1.46rem]" style="background: var(--c-data-soft); border: 1.5px solid var(--c-data)">

$$\mathcal{L}_\text{simple} = \mathbb{E}_{x_0,\varepsilon,t}\,\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\ t\big)\big\|^2$$

</div>

<div class="grid grid-cols-3 gap-6 mt-9 text-[1.12rem] leading-relaxed">
<div v-click class="card roomy !py-8">

<b>Bir eğitim adımı.</b> (1) Veriden $x_0$ çek. (2) Rastgele $t$ ve $\varepsilon$ çek. (3) Kapalı formla $x_t$'yi oluştur. (4) Ağdan $\hat\varepsilon = \varepsilon_\theta(x_t,t)$ al. (5) Kare hatayı geriye yay.

</div>
<div v-click class="card roomy !py-8">

<b>Neden kararlı?</b> İki ağlı oyun yok. Girdi $x_t$, hedef $\varepsilon$: düz bir regresyon. Bu basit kayıp da ELBO'dan türetilir.

</div>
<div v-click class="card roomy !py-8">

<b>Ağ: U-Net.</b> Girdi bir resim, çıktı aynı boyutta bir gürültü haritası; U-Net tam bu iş için. Zaman $t$ ve metin ağa ayrıca verilir (Bölüm 3).

</div>
</div>

<Derivation title="ELBO'dan basit MSE'ye">

Negatif log-olabilirliğin üst sınırı: $\;-\log p_\theta(x_0) \le \mathbb{E}_q\Big[\underbrace{\mathrm{KL}(q(x_T|x_0)\|p(x_T))}_{\text{sabit}} + \sum_{t>1}\mathrm{KL}\big(q(x_{t-1}|x_t,x_0)\,\|\,p_\theta(x_{t-1}|x_t)\big) - \log p_\theta(x_0|x_1)\Big]$

Bayes ile posterior Gauss'tur: $\;q(x_{t-1}|x_t,x_0) = \mathcal{N}(\tilde\mu_t, \tilde\beta_t I)$, $\;\tilde\mu_t = \dfrac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \dfrac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t$, $\;\tilde\beta_t = \dfrac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$

$x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon)/\sqrt{\bar\alpha_t}$ yerine konunca: $\;\tilde\mu_t = \dfrac{1}{\sqrt{\alpha_t}}\Big(x_t - \dfrac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon\Big)$

Model aynı biçimde kurulur ($\varepsilon\to\varepsilon_\theta$) ve varyans $\sigma_t^2$ sabitlenir: $\;\mathrm{KL} = \dfrac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\,\|\varepsilon - \varepsilon_\theta(x_t,t)\|^2 + C$

Ho vd. ağırlık katsayısını atar ve $\mathcal{L}_\text{simple}$'a ulaşır. Ağırlıksız hâli ELBO'nun yeniden ağırlıklandırılmış bir biçimidir ve görsel kalite açısından daha iyi sonuç verir.

</Derivation>

---

<div class="eyebrow">02 · Örnekleme · demo</div>

# Örnekleme: gürültüden veriye adım adım geri yürüme

<div class="grid grid-cols-[39.5rem_1fr] gap-6 mt-3 items-stretch">
<DdpmSampler />
<div class="flex flex-col justify-between gap-3 text-[0.94rem] leading-relaxed">
<div class="card !py-2.5 !px-4 text-[0.86rem] flex items-center justify-between mono">
  <span class="noise font-semibold">x<sub>T</sub> ~ N(0, I)</span><span>→</span><span class="font-semibold">ε<sub>θ</sub>(x<sub>t</sub>, t)</span><span>→</span><span>x<sub>t−1</sub> <span class="muted">(T adım)</span></span><span>→</span><span class="data font-semibold">x<sub>0</sub></span>
</div>
<div class="mathbox !py-3 !px-4">

<b>DDPM adımı.</b> Tahmin edilen gürültünün bir kısmını çıkar, biraz taze gürültü ($\sigma_t z$) ekle:

<div class="text-[1.02rem] mt-1">

$x_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\Big(x_t - \dfrac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\Big) + \sigma_t z$

</div>

</div>
<div v-click class="mathbox !py-3 !px-4">

<b>Ağın "temiz hâli" tahmini</b> (demoda mavi kareler): $\;\hat x_0 = \dfrac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta}{\sqrt{\bar\alpha_t}}$

</div>
<div v-click class="card !py-3 !px-4">

<b>Bedeli: hız.</b> DDPM 1000 ağ çağrısı ister; adım azalınca kalite düşer. Büyük modellerde DDIM ile 20–50 adım yeter.

</div>
<div v-click class="card !py-3 !px-4">

<b>DDIM (Denoising Diffusion Implicit Model): taze gürültü yok.</b> $x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\varepsilon_\theta$. Aynı ağ, ama artık belirli (deterministik) bir <b>ODE</b> (adi diferansiyel denklem): aynı gürültü hep aynı sonuca gider.

</div>
</div>
</div>

<Derivation title="ε, score ve x̂₀ arasındaki ilişki (Tweedie)">

Koşullu score: $\;\nabla_{x_t}\log q(x_t|x_0) = -\dfrac{x_t - \sqrt{\bar\alpha_t}x_0}{1-\bar\alpha_t} = -\dfrac{\varepsilon}{\sqrt{1-\bar\alpha_t}}$

Denoising score matching: $\varepsilon$'u tahmin eden ağ, marjinal score'u da tahmin eder: $\;s_\theta(x_t,t) \approx \nabla\log q_t(x_t) = -\dfrac{\varepsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}}$

Tweedie formülü: $\;\mathbb{E}[x_0\,|\,x_t] = \dfrac{x_t + (1-\bar\alpha_t)\nabla\log q_t(x_t)}{\sqrt{\bar\alpha_t}}$. Bu ifade tam olarak $\hat x_0$ formülüdür.

Sonuç: $\varepsilon$ tahmini, score tahmini ve $\mathbb{E}[x_0|x_t]$ tahmini birbirine doğrusal olarak dönüştürülebilir. Gürültüsüz geri yürüyüş bir ODE'dir (probability flow ODE); Flow Matching bu ODE bakışını doğrudan kullanır.

</Derivation>

---
routeAlias: ek-denoise
---

<div class="eyebrow">02 · Gerçek model · demo</div>

# Gerçek modelde denoising: önce genel yapı, sonra detay

<DenoiseStrip />

<div class="text-[0.95rem] mt-3 leading-relaxed">

<b>Düzenek.</b> Stable Diffusion 1.5, DDIM 50 adım, $w = 7.5$. Solda o adımdaki gürültülü hâl, sağda ağın "sonuç bu olacak" tahmini. ~5. adım: gökyüzü ve ufuk · 15–20. adım: kule · son adımlar: martılar ve doku.

</div>

---
routeAlias: cfg
---

<div class="eyebrow">02 · Koşullu üretim</div>

# Classifier-free guidance (CFG): prompt'un etkisini ayarlama

<div class="mathbox roomy !py-4 text-center text-[1.24rem] mt-2" style="background: var(--c-data-soft); border: 1.5px solid var(--c-data)">

$$\tilde\varepsilon = \underbrace{\varepsilon_\theta(x_t,\varnothing)}_{\text{koşulsuz tahmin}} + w\,\big(\underbrace{\varepsilon_\theta(x_t,c) - \varepsilon_\theta(x_t,\varnothing)}_{\text{prompt'un yönü}}\big)$$

</div>

<div class="grid grid-cols-2 gap-6 mt-5 text-[0.95rem] leading-relaxed">
<div class="flex flex-col gap-4">
<div class="card roomy">

<b>Neden gerekli?</b> Model $\varepsilon_\theta(x_t, c)$ prompt'u alsa da çoğu zaman yarım yamalak dinler. Prompt'un "sesini açmamız" gerekir.

</div>
<div v-click="1" class="card roomy">

<b>Nasıl çalışır?</b> Her adımda iki tahmin: prompt'lu ($c$) ve prompt'suz ($\varnothing$). Farkları = prompt'un yönü. Bu fark $w$ ile büyütülür ($w=0$ prompt yok, $w=1$ normal model).

</div>
<div v-click="3" class="card roomy">

<b>Tek ağ yeter.</b> Eğitimde prompt'ların ~%10'u boş bırakılır. Aynı ağ iki işi de öğrenir; ayrı bir sınıflandırıcı gerekmez.

</div>
</div>
<div class="flex flex-col gap-4">
<div v-click="2" class="card roomy flex-1 flex flex-col justify-center">

<b>Sayısal örnek.</b> $\varepsilon_\varnothing = 0.20$, $\varepsilon_c = 0.50$, $w = 7.5$ olsun:

$$\tilde\varepsilon = 0.20 + 7.5\cdot(0.50 - 0.20) = 2.45$$

Prompt'un yarattığı 0,30'luk fark 7,5 kat güçlendi.

</div>
<div v-click="4" class="card roomy flex-1 flex flex-col justify-center">

<b>Bedeli.</b> $w$ büyüdükçe prompt'a uyum artar, çeşitlilik azalır; çok büyük $w$'da renkler yanar. Her adımda ağ iki kez çalışır.

</div>
</div>
</div>

<Derivation title="CFG'nin Bayes yorumu">

Bayes: $\;\nabla\log p(x|c) = \nabla\log p(x) + \nabla\log p(c|x)$

Sınıflandırıcı terimi $w$ ile güçlendirilirse: $\;\nabla\log p(x) + w\,\nabla\log p(c|x) = (1-w)\,\nabla\log p(x) + w\,\nabla\log p(x|c)$

$t\to0$'da bu, $\;\tilde p_w(x|c) \propto p(x)\,p(c|x)^w$ dağılımının score'udur: $w>1$ için örnekler, sınıflandırıcının en emin olduğu bölgelerde yoğunlaşır. Gürültülü $t$'lerde ilişki yaklaşıktır (gürültü ekleme ile üs alma yer değiştirmez).

Score ile ε arasındaki dönüşüm ($s = -\varepsilon/\sqrt{1-\bar\alpha}$) kullanılınca: $\;\tilde\varepsilon = (1-w)\,\varepsilon_\varnothing + w\,\varepsilon_c = \varepsilon_\varnothing + w(\varepsilon_c - \varepsilon_\varnothing)$.

</Derivation>

---

<div class="eyebrow">02 · Koşullu üretim · demo</div>

# Guidance katsayısının etkisi: aynı gürültü, farklı w

<CfgGrid />

<div class="text-[0.94rem] mt-3 leading-relaxed mx-auto" style="max-width: 63rem">

<b>Düzenek.</b> Stable Diffusion 1.5. Her satırda başlangıç gürültüsü aynı, yalnızca $w$ değişiyor. $w=0$: prompt yok · $w=1$: zayıf uyum · $w=3$: sahne oturur · $w=7.5$: prompt'a uygun · $w=15$: renkler yanar, çeşitlilik azalır.

</div>

---
routeAlias: ldm
---

<div class="eyebrow">03 · Latent diffusion · LDM: Latent Diffusion Model</div>

# Neden Latent Diffusion? Piksel uzayının maliyeti

<div class="grid grid-cols-2 gap-8 mt-10 text-center">
  <div class="card !py-14"><div class="text-[5rem] leading-none font-semibold" style="font-family: var(--f-display); color: var(--c-accent-dark)">786 432</div><div class="muted text-xl mt-5">boyut: 512×512×3 piksel değeri</div></div>
  <div class="card !py-14"><div class="text-[5rem] leading-none font-semibold" style="font-family: var(--f-display)">× 1000</div><div class="muted text-xl mt-5">adım (DDPM); U-Net her adımda bu tensörü işler</div></div>
</div>

<div class="grid grid-cols-2 gap-8 mt-10 text-[1.12rem] leading-relaxed">
<div v-click class="card roomy !py-10">

<b>Gözlem.</b> Bu sayıların çoğu gözün fark etmediği ince piksel detayları. Piksel uzayında hesabın büyük kısmı bunlara harcanır.

</div>
<div v-click class="card roomy !py-10" style="border-color: var(--c-data)">

<b>Çözüm: işi ikiye böl.</b> (1) <b>Sıkıştır:</b> bir autoencoder resmi küçük bir latent'e indirir (zip dosyası gibi). (2) <b>Üret:</b> diffusion yalnızca bu küçük latent'te çalışır.

</div>
</div>

---
routeAlias: xattn
---

<div class="eyebrow">03 · Latent diffusion</div>

# Latent Diffusion: veri akışı, kayıp ve metin koşulu

<div class="flex flex-col gap-3.5 mt-3 mb-6">
<div class="flex items-center gap-3"><span class="mono text-[0.82rem] font-semibold muted shrink-0" style="width: 4.8rem">EĞİTİM</span>
<FlowRow :items="[
  { label: 'x', kind: 'data', sub: '512×512×3' },
  { label: 'E (sabit)', kind: 'net', sub: 'VAE encoder' },
  { label: 'z<sub>0</sub> → z<sub>t</sub>', kind: 'noise', sub: '64×64×4, kapalı form' },
  { label: 'ε<sub>θ</sub>(z<sub>t</sub>, t, c)', kind: 'net', sub: 'U-Net' },
  { label: '‖ε − ε̂‖²', sub: 'MSE (D kullanılmaz)' },
]" />
</div>
<div v-click="1" class="flex items-center gap-3"><span class="mono text-[0.82rem] font-semibold muted shrink-0" style="width: 4.8rem">ÜRETİM</span>
<FlowRow :items="[
  { label: 'z<sub>T</sub> ~ N(0, I)', kind: 'noise', sub: '64×64×4' },
  { label: 'z<sub>T</sub> → … → z<sub>0</sub>', kind: 'net', sub: 'T adım denoising' },
  { label: 'D (sabit)', kind: 'net', sub: 'VAE decoder (1 kez)' },
  { label: 'x̂', kind: 'data', sub: '512×512×3' },
]" />
</div>
</div>

<div v-click="2" class="grid grid-cols-2 gap-6 text-[1.0rem] leading-relaxed">
<div class="card roomy !py-5">

<b>Aşama 1 · Neden bulanık değil?</b> Bu autoencoder üretmez, sadece sıkıştırır; bir kez eğitilip dondurulur. L2 yerine <b>L1 + algısal kayıp (LPIPS: Learned Perceptual Image Patch Similarity) + küçük bir GAN kaybı</b> ile eğitilir, detaylar korunur.

</div>
<div class="mathbox roomy !py-5 flex flex-col justify-center">

<b>Aşama 2 · Latent'te diffusion.</b> DDPM ile aynı kayıp; sadece $x$ yerine $z = E(x)$:

<div class="text-[1.16rem] mt-2 text-center">

$$\mathcal{L}_\text{LDM} = \mathbb{E}_{z_0,\,\varepsilon,\,t}\,\|\varepsilon - \varepsilon_\theta(z_t, t, \tau(y))\|^2$$

</div>

</div>
</div>

<div class="grid grid-cols-2 gap-6 mt-6 text-[1.0rem] leading-relaxed">
<div v-click="3" class="mathbox roomy !py-5 flex flex-col justify-center">

<b>Metin nasıl girer? Cross-attention.</b> $Q$ resimden, $K$ ve $V$ metinden ($\tau(y)$: CLIP ya da T5 metin encoder'ının çıktısı) gelir:

<div class="text-[1.08rem] mt-1.5 leading-loose">

$Q = W_Q\,\varphi(z_t),\quad K = W_K\,\tau(y),\quad V = W_V\,\tau(y)$

$\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\big(QK^\top/\sqrt{d}\big)\,V$

</div>

</div>
<div v-click="4" class="card roomy !py-5">

<b>Boyut örneği.</b> 4096 latent konumu × 77 metin token'ı = $4096\times77$'lik bir dikkat tablosu. Böylece "tower" (kule) kelimesi resimde kulenin olduğu yere odaklanır.

</div>
</div>

---

<div class="eyebrow">03 · Sıkıştırma · demo</div>

# Latent sıkıştırma: 786 432 boyuttan 16 384 boyuta

<VaeCompress />

<div class="grid grid-cols-2 gap-6 mt-5 text-[0.97rem] leading-relaxed">
<div v-click class="card roomy">

<b>Sayılarla.</b> $786\,432 \to 64\cdot64\cdot4 = 16\,384$: <b>48 kat</b> küçük. Latent hâlâ bir 2B harita gibi işlenir. Yeni modeller (SD3 = Stable Diffusion 3, FLUX, Lumina) 16 kanal kullanır (12 kat); aynı fotoğrafta PSNR (Peak Signal-to-Noise Ratio) 22,1 dB'den 30,9 dB'ye çıkar.

</div>
<div v-click class="callout roomy flex flex-col gap-2 justify-center">
<b class="tracking-widest text-sm">SONRAKİ ADIM</b>
<span>Maliyet düştü. Ama omurga hâlâ <b>U-Net</b>: büyütünce ne kazanacağımız belli değil. Transformer'larda ise hesap arttıkça kalite düzenli artıyor.</span>
</div>
</div>

---
routeAlias: dit
---

<div class="eyebrow">04 · Diffusion Transformer · demo</div>

# DiT: latent'i patch'lere bölüp Transformer ile işleme

<PatchifyDemo />

<div class="grid grid-cols-3 gap-4 mt-3 text-[0.93rem] leading-relaxed">
<div class="card">

<b>1 · Parçala (patchify).</b> Latent ($32\times32\times4$) $p\times p$ parçalara bölünür, yapboz gibi. Her parça bir token olur, konum bilgisi eklenir. Token sayısı $N = (32/p)^2$.

</div>
<div v-click="1" class="card">

<b>2 · DiT blokları.</b> Token'lar $L$ tane Transformer bloğundan geçer. Zaman $t$ ve koşul her bloğa adaLN-Zero ile verilir (sonraki slayt).

</div>
<div v-click="1" class="card">

<b>3 · Birleştir (unpatchify).</b> Token'lar tekrar parçalara döner ve latent boyutunda gürültü tahmini $\hat\varepsilon$ çıkar.

</div>
</div>

<div v-click="2" class="mathbox !py-2.5 !px-4 mt-3 text-[0.9rem] leading-snug">

<b>FID</b> (Fréchet Inception Distance, kalite ölçüsü): üretilen resimler gerçeklere ne kadar benziyor? İki kümenin öznitelik dağılımları arasındaki uzaklık: $\|\mu_r-\mu_g\|^2 + \mathrm{Tr}\big(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}\big)$. <b>Ne kadar düşükse o kadar iyi.</b>

</div>

<Derivation title="Patch boyutu ve hesap maliyeti">

Latent $I\times I$, patch $p$ ise token sayısı $\;N = (I/p)^2$ olur. Örnek $I=32$: $p=8\to16$, $p=4\to64$, $p=2\to256$.

Bir blokta self-attention maliyeti $\;O(N^2 d)$ (skor matrisi $N\times N$); MLP ve projeksiyonların maliyeti $\;O(N d^2)$.

$p$ yarıya indirilirse $N$ dört katına çıkar: attention 16 kat, doğrusal kısımlar 4 kat artar. Parametre sayısı neredeyse değişmez (yalnızca giriş/çıkış projeksiyonu değişir).

Dolayısıyla $p$, modeli büyütmeden hesabı (Gflops) ayarlayan bir parametredir.

</Derivation>

---

<div class="eyebrow">04 · DiT bloğu · adaLN: adaptive Layer Normalization</div>

# adaLN-Zero: zaman ve koşulu bloğa enjekte etme

<div class="grid grid-cols-[30.5rem_1fr] gap-6 mt-2 items-center text-[0.94rem] leading-relaxed">
<DitBlockDiagram />
<div class="flex flex-col gap-3.5">
<div v-click class="mathbox roomy">

<b>Blok denklemleri.</b> Zaman ve sınıf $c = \mathrm{emb}(t) + \mathrm{emb}(y)$ küçük bir MLP'den (Multilayer Perceptron) geçip 6 "ayar düğmesi" üretir: $(\gamma_1,\beta_1,\alpha_1,\gamma_2,\beta_2,\alpha_2)$. $\gamma$ ölçekler, $\beta$ kaydırır, $\alpha$ kapıdır.

<div class="text-[1.03rem] mt-1.5 leading-loose">

$h \leftarrow h + \alpha_1 \odot \mathrm{Attn}\big((1+\gamma_1) \odot \mathrm{LN}(h) + \beta_1\big)$

$h \leftarrow h + \alpha_2 \odot \mathrm{MLP}\big((1+\gamma_2) \odot \mathrm{LN}(h) + \beta_2\big)$

</div>

</div>
<div v-click class="card">

<b>"Zero": düğmeler sıfırdan başlar.</b> $h = 2.0$, $\mathrm{LN}(h) = 1.0$ ve $\mathrm{Attn}(1.0) = 0.8$ olsun:
- <b>Başta</b> ($\gamma=\beta=\alpha=0$): $h_\text{out} = 2.0 + 0\cdot 0.8 = 2.0$ → blok girdiyi olduğu gibi geçirir; derin ağ sorunsuz eğitilir.
- <b>Eğitimde</b> ($\gamma=0.5,\ \beta=0.1,\ \alpha=0.2$): girdi $1.5\cdot1.0+0.1=1.6$ olur; çıktıya $0.2\cdot\mathrm{Attn}(1.6)$ eklenir. Blok devreye girer.

</div>
<div v-click class="card text-[0.91rem]">

<b>Neden bu yöntem?</b> Koşulu ayrı token yapmak: FID 35,2. Cross-attention: FID 26,1 (+%16 hesap). adaLN-Zero: FID 19,5, neredeyse ek hesapsız. Metin koşulunda (SD3, FLUX) metin ve resim token'ları birlikte self-attention'a girer (<b>MMDiT</b>: Multimodal Diffusion Transformer).

</div>
</div>
</div>

<Derivation title="Sıfırla başlatma neden öğrenmeyi engellemez?">

Başlangıçta $\alpha_1=\alpha_2=0$ olduğu için $h_\text{out} = h_\text{in}$: $L$ bloklu ağ başlangıçta özdeşlik fonksiyonudur.

Ancak $\alpha$'ya göre türev sıfır değildir: $\;\partial h_\text{out}/\partial\alpha_1 = \mathrm{Attn}(\cdot) \ne 0$. Dolayısıyla $\alpha$ ilk adımdan itibaren güncellenir ve bloklar eğitim boyunca yavaşça devreye girer.

</Derivation>

---

<div class="eyebrow">04 · Ölçeklenme</div>

# DiT'in temel kazanımı: öngörülebilir ölçeklenme

<div class="grid grid-cols-2 gap-7 mt-7 text-[1.05rem] leading-relaxed">
<div class="card roomy !py-6 flex flex-col justify-between gap-4">

<div><b>Aynı model, daha küçük parça.</b> DiT-XL (675M parametre, 400K adım, guidance yok):</div>

<div class="summary-wrap">
  <table class="summary-table">
    <thead>
      <tr>
        <th>Yapılandırma</th>
        <th style="text-align:right">Token N</th>
        <th style="text-align:right">Gflops</th>
        <th style="text-align:right">FID-50K</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="col-method">XL/8</td>
        <td style="text-align:right" class="mono">16</td>
        <td style="text-align:right" class="mono">7,39</td>
        <td style="text-align:right" class="mono">106</td>
      </tr>
      <tr>
        <td class="col-method">XL/4</td>
        <td style="text-align:right" class="mono">64</td>
        <td style="text-align:right" class="mono">29,05</td>
        <td style="text-align:right" class="mono">43,0</td>
      </tr>
      <tr class="row-highlight">
        <td class="col-method">XL/2</td>
        <td style="text-align:right" class="mono">256</td>
        <td style="text-align:right" class="mono">118,64</td>
        <td style="text-align:right" class="mono col-gain"><b>19,5</b></td>
      </tr>
    </tbody>
  </table>
</div>

<div class="text-[0.92rem] muted">Parametre sayısı sabit; yalnızca token sayısı ve hesap artıyor.</div>

</div>
<div class="flex flex-col gap-6">
<div v-click class="card roomy !py-6 flex-1 flex flex-col justify-center">

<b>Kaliteyi belirleyen: hesap.</b> S/2 (6,06 Gflops, FID 68,4) ve B/4 (5,56 Gflops, FID 68,38): boyutları farklı, hesapları benzer, kaliteleri neredeyse aynı. Gflops–FID korelasyonu $-0.93$.

</div>
<div v-click class="card roomy !py-6 flex-1 flex flex-col justify-center">

<b>Büyük ölçek.</b> 28 bloklu DiT-XL/2 ($d=1152$, 16 head, 675M parametre), uzun eğitim ve CFG ile ImageNet 256×256'da <b>2,27</b> FID'e ulaşır.

</div>
</div>
</div>

<div v-click class="callout roomy !py-6 mt-8 flex gap-6 items-center text-[1.08rem] leading-relaxed">
<b class="tracking-widest shrink-0">SONRAKİ ADIM</b>
<span>Latent uzay ve iyi büyüyen bir mimari hazır. Ama üretim hâlâ onlarca adım sürüyor ve yol eğri. Yolun kendisini düzeltebilir miyiz?</span>
</div>

---
routeAlias: flow
---

<div class="eyebrow">05 · Flow matching</div>

# Yolun geometrisi: eğri diffusion yolu ve düz yol

<div class="mathbox roomy !py-6 mb-9 mt-7 text-[1.12rem] flex items-center justify-between" style="background: #FBEEE3; border: 1.5px solid var(--c-noise)">
  <span><b class="noise">Notasyon değişimi:</b> Diffusion'da <span class="mono">x<sub>0</sub> = veri, x<sub>T</sub> = gürültü</span> idi.</span>
  <span>Flow Matching'de <span class="mono font-semibold">x<sub>0</sub> = gürültü (t=0) → x<sub>1</sub> = veri (t=1)</span>.</span>
</div>

<div class="grid grid-cols-2 gap-8 text-[1.12rem] leading-relaxed">
<div v-click="1" class="card roomy !py-9">

<b>Diffusion yolu: eğri.</b> $x_t = a_t\,x_\text{veri} + b_t\,\varepsilon$, $a_t = \sqrt{\bar\alpha_t}$, $b_t = \sqrt{1-\bar\alpha_t}$. $a_t^2 + b_t^2 = 1$ olduğu için yol bir <b>çember yayı</b>; hız sürekli değişir.

</div>
<div v-click="2" class="card roomy !py-9" style="border-color: var(--c-data)">

<b>Flow Matching yolu: düz.</b> Gürültüden resme düz çizgi: $x_t = (1-t)\,x_0 + t\,x_1$. Hız $dx_t/dt = x_1 - x_0$ <b>sabit</b>. Sabit hızlı bir yolu az adımla izlemek kolay.

</div>
</div>

<div class="grid grid-cols-3 gap-6 mt-9 text-[1.08rem] leading-relaxed">
<div v-click="3" class="card roomy !py-9">

<b>ODE bakışı.</b> DDIM'de bir ODE çözmüştük. Flow Matching bu ODE'nin hızını doğrudan öğrenir: $dx/dt = v_\theta(x,t)$.

</div>
<div v-click="3" class="card roomy !py-9">

<b>Euler adımı.</b> $x_{t+\Delta t} = x_t + \Delta t\cdot v_\theta(x_t, t)$: hız yönünde bir adım at. Hız sabitse büyük adım bile hatasız; hız değişiyorsa çok adım gerekir.

</div>
<div v-click="4" class="card roomy !py-9">

<b>Dikkat.</b> Düz olan <b>tek bir çiftin</b> yolu. Bütün dağılımın yolları yine kıvrılabilir; iki slayt sonra göreceğiz.

</div>
</div>

---

<div class="eyebrow">05 · Flow matching</div>

# Flow Matching: eğitim, üretim ve sayısal örnek

<div class="flex flex-col gap-5 mt-6 mb-9">
<div class="flex items-center gap-3"><span class="mono text-[0.84rem] font-semibold muted shrink-0" style="width: 4.6rem">EĞİTİM</span>
<FlowRow compact :items="[
  { label: 'x<sub>0</sub> ~ N(0, I)', kind: 'noise' },
  { label: 'x<sub>1</sub> ~ veri', kind: 'data' },
  { label: 't ~ U[0, 1]' },
  { label: 'x<sub>t</sub> = (1−t)x<sub>0</sub> + t·x<sub>1</sub>', sub: 'düz yol, tek adım' },
  { label: 'v<sub>θ</sub>(x<sub>t</sub>, t)', kind: 'net', sub: 'U-Net / DiT' },
  { label: '‖v<sub>θ</sub> − (x<sub>1</sub> − x<sub>0</sub>)‖²', sub: 'MSE' },
]" />
</div>
<div v-click="1" class="flex items-center gap-3"><span class="mono text-[0.84rem] font-semibold muted shrink-0" style="width: 4.6rem">ÜRETİM</span>
<FlowRow compact :items="[
  { label: 'x<sub>0</sub> ~ N(0, I)', kind: 'noise' },
  { label: 'x ← x + Δt · v<sub>θ</sub>(x, t)', kind: 'net', sub: 'K Euler adımı, t: 0 → 1' },
  { label: 'x<sub>1</sub>', kind: 'data', sub: 'üretilen örnek' },
]" />
</div>
</div>

<div class="grid grid-cols-3 gap-6 text-[1.12rem] leading-relaxed">
<div v-click="1" class="mathbox roomy !py-9 min-h-[21rem] flex flex-col justify-between">

<b>Kayıp (Conditional Flow Matching).</b>

<div class="text-[0.98rem] my-2">

$$\mathcal{L}_\text{CFM} = \mathbb{E}_{t,x_0,x_1}\,\big\|v_\theta(x_t,t) - (x_1 - x_0)\big\|^2$$

</div>

Ağ, $x_t$ noktasındaki hızı tahmin eder. Simülasyon yok; kayıp yine basit MSE.

</div>
<div v-click="2" class="card roomy !py-9 min-h-[21rem] flex flex-col justify-center">

<b>Sayısal örnek (1B).</b> Gürültü $x_0=-1$, veri $x_1=3$, hız $v = 4$. 4 Euler adımı: $-1 \to 0 \to 1 \to 2 \to 3$, hata 0. Eğri (diffusion) yolda aynı 4 adım $3.34$'te kalır.

</div>
<div v-click="3" class="card roomy !py-9 min-h-[21rem] flex flex-col justify-center">

<b>Neden çalışır?</b> Tek tek çiftlerle eğitmek bütün dağılımı öğretir (Lipman vd., 2023). Ağ, bir noktadan geçen tüm düz yolların ortalama hızını öğrenir: $v^*(x,t) = \mathbb{E}[x_1 - x_0 \mid x_t = x]$.

</div>
</div>

<Derivation title="Conditional → marginal: neden aynı gradyanı verir?">

Marjinal yol: $\;p_t(x) = \int p_t(x|x_1)\,q(x_1)\,dx_1$; marjinal hız: $\;u_t(x) = \int u_t(x|x_1)\,\dfrac{p_t(x|x_1)\,q(x_1)}{p_t(x)}\,dx_1$

Asıl istenen $\mathcal{L}_\text{FM} = \mathbb{E}_{t,\,x\sim p_t}\|v_\theta(x,t) - u_t(x)\|^2$'dir, ancak $u_t$ hesaplanamaz.

Kareler açılırsa: $\|v\|^2$ terimleri aynıdır; çapraz terim $\;\mathbb{E}_{p_t(x)}\langle v_\theta, u_t(x)\rangle = \mathbb{E}_{q(x_1)\,p_t(x|x_1)}\langle v_\theta, u_t(x|x_1)\rangle$ eşitliğini sağlar; $\|u\|^2$ terimleri $\theta$'dan bağımsızdır.

Dolayısıyla $\;\nabla_\theta \mathcal{L}_\text{FM} = \nabla_\theta \mathcal{L}_\text{CFM}$: tek çiftlik hedefle eğitmek marjinal akışı öğretir.

Optimum: $\;v^*(x,t) = \mathbb{E}[\,x_1 - x_0 \mid x_t = x\,]$, yani o noktadan geçen tüm düz çizgilerin ortalama hızı.

</Derivation>

---

<div class="eyebrow">05 · Yörüngeler · demo</div>

# DDIM ve Flow Matching: aynı gürültü, farklı yollar

<div class="text-[0.89rem] -mt-1.5 mb-2">

Aynı gürültü, iki yöntem. Sol: diffusion'ın <b>DDIM</b>'i. Sağ: flow matching, <b>Euler</b> ile. İki ağ da aynı boyutta (64×3 MLP).

</div>

<FmCompare />

<div v-click class="text-[0.88rem] mt-2 leading-snug">

<b>Ölçüm (5 veri kümesi, 5000 örnek, "veri üzerinde" oranı; FM = Flow Matching).</b> 50 adım: ikisi de %89–97. 8 adım: FM %83–95, DDIM %46–80. 4 adım: FM %52–83, DDIM %19–47. 50 adımda ikisi aynı gürültüyü neredeyse aynı yere götürür; fark az adımda ortaya çıkar.

</div>

---

<div class="eyebrow">05 · Reflow</div>

# Yollar neden hâlâ eğri? Kesişen çiftler ve Reflow

<div class="grid grid-cols-2 gap-7 mt-6 text-[1.06rem] leading-relaxed">
<div class="card roomy !py-7">

<b>Sorun: çiftler kesişiyor.</b> Gürültü ve veri <b>rastgele</b> eşleştirilir. Örnek: $-2\to+2$ ($v=+4$) ve $+2\to-2$ ($v=-4$) yolları $t=0.5$'te $x=0$'da kesişir. Ağ iki hızın ortalamasını öğrenir: $v_\theta(0, 0.5) = 0$. Yollar kesişemediği için <b>kıvrılır</b>.

</div>
<div v-click class="card roomy !py-7" style="border-color: var(--c-data)">

<b>Reflow (rectified flow).</b> (1) Eğitilmiş modelle her gürültünün nereye gittiğini bul: $\Phi(x_0)$. (2) Modeli yeni çiftlerle $(x_0, \Phi(x_0))$ tekrar eğit. Yeni çiftler az kesişir, yollar düzleşir, 1–4 adım yeter.

</div>
</div>

<div v-click class="grid grid-cols-3 gap-6 mt-7 text-[1.03rem] leading-relaxed">
<div class="card roomy !py-6"><b>1B deney ölçümü.</b> Bağımsız eşleşmede çiftlerin ~%48'i kesişir; 1 Euler adımı hatası ~2,0. Reflow sonrası kesişme %0'a, 1 adımlık hata ~0,1'e düşer.</div>
<div class="card roomy !py-6"><b>Uygulamadaki yeri.</b> Rectified flow, InstaFlow ve FLUX.1-schnell gibi 1–4 adımlı modeller reflow ya da damıtma (distillation) kullanır.</div>
<div class="card roomy !py-6"><b>Bedeli.</b> Ek bir eğitim aşaması gerekir; ilk modelin hataları yeni modele kısmen geçer.</div>
</div>

<div v-click class="callout roomy !py-5 mt-7 flex gap-6 items-center text-[1.06rem] leading-relaxed">
<b class="tracking-widest shrink-0">SONRAKİ ADIM</b>
<span>Tüm parçalar hazır: <b>VAE latent + DiT + Flow Matching + CFG</b>. Şimdi bunların gerçek görüntü ve video üretim hatlarında nasıl birleştiğine bakalım.</span>
</div>

<Derivation title="Diffusion da bir interpolasyon yoludur">

Genel interpolant (veri $x_1$, gürültü $\varepsilon$): $\;x_t = a_t\,x_1 + b_t\,\varepsilon$

Diffusion (VP), FM zamanına çevrilmiş hâliyle ($t=0$ gürültü, $t=1$ veri): $a_t = \sqrt{\bar\alpha_{\tau}}$, $b_t = \sqrt{1-\bar\alpha_{\tau}}$, $\tau = T(1-t)$ (katsayılar çember üzerinde: $a^2+b^2=1$). Flow matching / rectified flow: $a_t = t$, $b_t = 1-t$ (düz çizgi).

Hız: $\;v = \dot a_t\,x_1 + \dot b_t\,\varepsilon$. $\varepsilon$ tahmininden hıza geçiş: $\hat x_1 = (x_t - b_t\hat\varepsilon)/a_t$, $\;\hat v = \dot a_t\hat x_1 + \dot b_t\hat\varepsilon$

Dolayısıyla diffusion ve flow matching aynı ailenin üyeleridir; fark yolun ($a_t, b_t$) ve tahmin hedefinin ($\varepsilon$ ya da $v$) seçimindedir. SD3 ve FLUX düz yolu ve $v$ tahminini kullanır.

</Derivation>

---
routeAlias: goruntu
---

<div class="eyebrow">06 · Görüntü üretimi · demo</div>

# Modern metinden görüntü hattı: bileşenlerin birleşimi

<div class="mt-4">
<PipelineNav />
</div>

<div class="text-[1.02rem] mt-6 leading-relaxed">

Metin encoder'dan geçer. Latent uzayda gürültüden başlanır. DiT, flow matching hızını CFG ile tahmin eder. En sonda VAE decoder bir kez çalışıp resmi çizer. Aşağıda: <b>Lumina-Image-2.0</b> (2,6B DiT, flow matching, 16 kanallı VAE); aynı gürültü, farklı adım sayıları.

</div>

<div v-click class="mt-6">
<FlowSteps />
</div>

---

<div class="eyebrow">06 · Video üretimi</div>

# Video üretimi: uzay-zaman latent'i ve token artışı

<div class="mt-7 mb-9">
<FlowRow compact :items="[
  { label: 'Prompt', sub: 'metin' },
  { label: 'Metin Enc', kind: 'net' },
  { label: '3B Gürültü', kind: 'noise', sub: 'T×H×W×C' },
  { label: '3B Patchify', sub: '1×2×2' },
  { label: 'DiT (3B Attn)', kind: 'net', sub: 'flow ODE + CFG' },
  { label: '3B VAE Dec', kind: 'net', sub: 'zaman ×4, uzay ×8' },
  { label: 'Video', kind: 'data', sub: 'F kare' },
]" />
</div>

<div v-click class="grid grid-cols-3 gap-6 text-[1.12rem] leading-relaxed">
<div class="card roomy !py-9">

<b>3B VAE.</b> Kareler birlikte sıkıştırılır: zamanda 4 kat, uzayda 8×8 kat, 16 kanal. İlk kare ayrı kodlanır; latent kare sayısı $1 + (F-1)/4$.

</div>
<div class="card roomy !py-9">

<b>Uzay-zaman attention.</b> Latent $1\times2\times2$ parçalara bölünür. Wan gibi yeni modellerde her token bütün karelerdeki bütün token'lara bakar.

</div>
<div class="card roomy !py-9">

<b>Kareler arası tutarlılık.</b> Bütün kareler aynı gürültü bloğundan <b>birlikte</b> temizlenir. Kareleri tek tek üretmek titreme ve nesne değişmesi yapar.

</div>
</div>

<div class="grid grid-cols-2 gap-7 mt-9 text-[1.12rem] leading-relaxed">
<div v-click class="card roomy !py-9">

<b>Sayısal örnek: 121 kare, 720p.</b> 334,5M piksel → 7,1M latent (47×) → <b>111 600 token</b>. Bu, 1024² bir resmin (4096 token) 27 katı; attention hesabı yaklaşık <b>742 kat</b> büyür.

</div>
<div v-click class="card roomy !py-9">

<b>Gerçek model: Wan 2.1 T2V 1.3B.</b> 81 kare, 832×480 (16 fps'de 5 sn), 40 adım. Latent $16\times21\times60\times104$, yani <b>32 760 token</b>. RTX 3090'da denoising 418 sn (Lumina 1024² görüntü 33 sn).

</div>
</div>

---
routeAlias: ek-video
---

<div class="eyebrow">06 · Video · demo</div>

# Video token hesabı ve Wan 2.1 örneği

<VideoTokens />

---

<div class="eyebrow">Özet</div>

# Genel özet: yaklaşımlar arası geçiş

<div class="summary-wrap mt-6">
  <table class="summary-table">
    <thead>
      <tr>
        <th>Yaklaşım</th>
        <th>Gürültüden veriye</th>
        <th>Adım</th>
        <th>Kazanım</th>
        <th>Sınır / kalan sorun</th>
      </tr>
    </thead>
    <tbody>
      <tr v-click>
        <td class="col-method">GAN</td>
        <td>tek adım, <span class="mono">G(z)</span></td>
        <td class="col-steps"><span class="step-pill">1</span></td>
        <td class="col-gain">keskin, hızlı</td>
        <td class="col-limit">kararsız eğitim, mode collapse</td>
      </tr>
      <tr v-click>
        <td class="col-method">VAE</td>
        <td>tek adım, <span class="mono">D(z)</span></td>
        <td class="col-steps"><span class="step-pill">1</span></td>
        <td class="col-gain">kararlı eğitim, düzenli latent</td>
        <td class="col-limit">bulanık örnekler</td>
      </tr>
      <tr v-click>
        <td class="col-method">DDPM</td>
        <td><span class="mono">ε</span> tahmini, kademeli</td>
        <td class="col-steps"><span class="step-pill">~1000 · DDIM 20–50</span></td>
        <td class="col-gain">yüksek kalite ve çeşitlilik</td>
        <td class="col-limit">piksel uzayında pahalı, yavaş</td>
      </tr>
      <tr v-click>
        <td class="col-method">Latent Diffusion</td>
        <td>aynı süreç, latent uzayda</td>
        <td class="col-steps"><span class="step-pill">20–50</span></td>
        <td class="col-gain">48× küçük temsil</td>
        <td class="col-limit">U-Net ölçeklenmesi belirsiz</td>
      </tr>
      <tr v-click>
        <td class="col-method">DiT</td>
        <td>Transformer omurga</td>
        <td class="col-steps"><span class="step-pill">20–50</span></td>
        <td class="col-gain">öngörülebilir ölçeklenme</td>
        <td class="col-limit">çok adım, eğri yol</td>
      </tr>
      <tr v-click class="row-highlight">
        <td class="col-method">Flow Matching</td>
        <td>düz koşullu yol, hız tahmini</td>
        <td class="col-steps"><span class="step-pill">4–30 · reflow 1–2</span></td>
        <td class="col-gain">sade kayıp, az adım</td>
        <td class="col-limit">video ölçeğinde <span class="mono">N²</span> hesap</td>
      </tr>
    </tbody>
  </table>
</div>

<div v-click class="callout roomy !py-5 mt-7 text-[1.03rem] leading-relaxed">
<b>Genel resim.</b> Tek adımlı modellerin (GAN/VAE) kararlılık ve kalite sınırını <b>Diffusion</b> çözdü; yüksek piksel maliyetini <b>Latent Diffusion</b> (VAE sıkıştırması) düşürdü; mimari ölçeklenmeyi <b>DiT</b> sağladı; adım sayısını ve yol karmaşıklığını <b>Flow Matching</b> azalttı. Video ölçeğindeki token ve attention maliyeti ise bugün hâlâ aktif çalışılan temel darboğaz.
</div>

---

<div class="eyebrow">Kaynaklar</div>

# Kaynaklar

<div class="grid grid-cols-2 gap-6 mt-4 text-[0.88rem] leading-relaxed">
<div class="card roomy flex flex-col gap-2">
<div class="eyebrow !mb-1">TEMEL YÖNTEM MAKALELERİ</div>
<div>Goodfellow vd. <i>Generative Adversarial Nets</i>. NeurIPS 2014.</div>
<div>Kingma, Welling. <i>Auto-Encoding Variational Bayes</i>. ICLR 2014.</div>
<div>Ho, Jain, Abbeel. <i>Denoising Diffusion Probabilistic Models</i>. NeurIPS 2020.</div>
<div>Song, Meng, Ermon. <i>Denoising Diffusion Implicit Models</i>. ICLR 2021.</div>
<div>Rombach vd. <i>High-Resolution Image Synthesis with Latent Diffusion Models</i>. CVPR 2022.</div>
<div>Peebles, Xie. <i>Scalable Diffusion Models with Transformers</i>. ICCV 2023.</div>
<div>Lipman vd. <i>Flow Matching for Generative Modeling</i>. ICLR 2023.</div>
<div>Liu, Gong, Liu. <i>Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow</i>. ICLR 2023.</div>
<div>Esser vd. <i>Scaling Rectified Flow Transformers for High-Resolution Image Synthesis</i> (SD3). ICML 2024.</div>
<div>Wan Team. <i>Wan: Open and Advanced Large-Scale Video Generative Models</i>. arXiv:2503.20314, 2025.</div>
</div>
<div class="card roomy flex flex-col gap-2.5">
<div class="eyebrow !mb-1">İLERİ OKUMA VE TARAMA MAKALELERİ</div>
<div>Kingma, Welling. An introduction to variational autoencoders. <i>Found. Trends Mach. Learn.</i> 12(4), 2019.</div>
<div>Croitoru vd. Diffusion models in vision: A survey. <i>IEEE TPAMI</i> 45(9), 2023.</div>
<div>Yang vd. Diffusion models: A comprehensive survey of methods and applications. <i>ACM Computing Surveys</i> 56(4), 2023.</div>
<div>Tong vd. Improving and generalizing flow-based generative models with minibatch optimal transport. <i>TMLR</i>, 2024.</div>
<div>Xing vd. A survey on video diffusion models. <i>ACM Computing Surveys</i> 57(2), 2024.</div>
</div>
</div>

<div class="mathbox mt-5 text-[0.84rem] muted leading-relaxed">
<b>Açık modeller ve görseller.</b> Kullanılan açık ağırlıklı modeller: Stable Diffusion 1.5, Lumina-Image-2.0, Wan 2.1 T2V 1.3B. Oyuncak demolar ve ölçümler bu sunum için üretilmiştir. Galata fotoğrafı: Afurkanakin, Wikimedia Commons, CC0.
</div>

---
layout: center
class: dark-slide
routeAlias: kapanis
---

<div class="text-5xl font-semibold leading-relaxed text-center" style="max-width: 58rem; font-family: var(--f-display)">
Dinlediğiniz için teşekkürler.
</div>

<div class="text-center text-2xl mt-6 muted">Sorularınız varsa alabilirim.</div>

<div class="text-center text-base mt-16 muted"><SlideLink to="ek" class="!text-inherit px-5 py-2 rounded-full border border-white/20 !no-underline hover:border-white/50 transition">Ek: etkileşimli demolar →</SlideLink></div>

---
routeAlias: ek
---

<div class="eyebrow">Ek</div>

# Ek: soru-cevap için etkileşimli demolar

<div class="text-base muted mb-6">Bu bölüm sunum süresine dahil değildir; soru geldiğinde ilgili konuyu etkileşimli göstermek için hazırlanmıştır.</div>

<div class="grid grid-cols-3 gap-5 text-base">
  <SlideLink v-for="(s, i) in [
    ['01 · VAE · D3', 'Reparametrization', 'z = μ + σε ile gradyan akışı ve KL hesabı', 'ek-reparam'],
    ['02 · Diffusion · D5', 'Tek piksel hesabı', 'Gürültü hatasının x̂₀ hatasına büyümesi', 'ek-pixel'],
    ['02 · Guidance · D8', '2B classifier-free guidance', 'Üç Gauss sınıfı, w ile sadakat/çeşitlilik', 'ek-cfg'],
    ['03 · LDM · D10', 'LDM veri akışı ve cross-attention', 'Eğitim/üretim yolları, gerçek attention haritaları', 'ek-ldm'],
    ['04 · DiT · D12', 'adaLN-Zero', 'γ, β, α modülasyonu ve özdeşlik başlatması', 'ek-adaln'],
    ['04 · DiT · D13', 'DiT ölçeklenme grafiği', '12 modelin Gflops ve FID ilişkisi', 'ek-scaling'],
    ['05 · Flow Matching · D16', 'Tek çift için Euler', 'Düz yol ve çember yayı karşılaştırması', 'ek-pair'],
    ['05 · Reflow · D15', '1B Reflow canlı eğitim', 'Kesişen çiftlerin düzleşmesi (%48 → %0)', 'ek-reflow'],
  ]" :key="i" :to="s[3]" class="card roomy !no-underline !text-inherit hover:border-[var(--c-data)] transition">
    <div class="mono noise text-[0.8rem] font-semibold">{{ s[0] }}</div>
    <div class="font-semibold text-lg leading-snug mt-1" style="font-family: var(--f-display); color: var(--c-ink)">{{ s[1] }}</div>
    <div class="text-[0.9rem] muted mt-1.5 leading-snug">{{ s[2] }}</div>
  </SlideLink>
</div>

<div class="mathbox mt-6 text-[0.9rem] muted leading-relaxed">
<b>Kullanım.</b> Herhangi bir Ek demosundan sağ üstteki <b>↩ Ek dizinine dön</b> düğmesiyle buraya, buradan da <b>↩ Kapanışa dön</b> ile soru-cevap slaytına dönebilirsiniz. Matematiksel türetimler için ana slaytlardaki <span class="mono">∑</span> düğmeleri kullanılır.
</div>

---
routeAlias: ek-reparam
---

<div class="eyebrow">Ek · D3 · VAE</div>

# Reparametrization: rastgeleliği ε değişkenine taşıma

<div class="grid grid-cols-[1fr_24rem] gap-7 mt-4 items-start">
<ReparamDemo />
<div class="text-[1.02rem] leading-relaxed flex flex-col gap-4">
<div class="card roomy !py-6">

$z = \mu + \sigma\,\varepsilon$, $\varepsilon\sim\mathcal{N}(0,1)$. Doğrudan örneklemeden gradyan geçmez; bu yazımla rastgelelik $\varepsilon$'a taşınır ve $\partial z/\partial\mu = 1$, $\partial z/\partial\sigma = \varepsilon$ olur. Böylece gradyan encoder'a geri akabilir.

</div>
</div>
</div>

---
routeAlias: ek-pixel
---

<div class="eyebrow">Ek · D5 · Diffusion</div>

# Tek piksel hesabı: gürültü tahmin hatasının büyümesi

<PixelCalc />

<div class="card roomy !py-5 text-[1.02rem] mt-6 leading-relaxed">

Varsayılan değerler ana akıştaki sayısal örnekle aynı ($t=500$, $x_0=2$, $\varepsilon=0.5$). $\delta$ kaydırıcısı gürültü tahminine hata ekler; sağdaki eğri hata büyütme katsayısının $t$ ile nasıl arttığını gösterir.

</div>

---
routeAlias: ek-cfg
---

<div class="eyebrow">Ek · D8 · Guidance</div>

# 2B classifier-free guidance: sadakat ve çeşitlilik

<CfgDemo />

---
routeAlias: ek-ldm
---

<div class="eyebrow">Ek · D10 · Latent Diffusion</div>

# Latent Diffusion veri akışı ve cross-attention haritaları

<LdmArch />

---
routeAlias: ek-adaln
---

<div class="eyebrow">Ek · D12 · DiT</div>

# adaLN-Zero: modülasyon parametrelerinin etkisi

<AdaLNDemo />

---
routeAlias: ek-scaling
---

<div class="eyebrow">Ek · D13 · DiT</div>

# DiT ölçeklenme grafiği: Gflops ve FID ilişkisi

<DitScaling />

---
routeAlias: ek-pair
---

<div class="eyebrow">Ek · D16 · Flow matching</div>

# Tek çift için Euler: düz yol ve çember yayı

<div class="grid grid-cols-[1fr_24rem] gap-7 mt-4 items-start">
<PairEuler />
<div class="card roomy !py-6 text-[1.02rem] leading-relaxed">

$x_0=-1$, $x_1=3$, $v=4$. Düz yolda 4 (hatta 1) Euler adımı tam isabet eder. Çember yayı (VP) yolunda hız $4.71 \to 4.95 \to 4.44 \to 3.25$ biçiminde değişir; 4 adımda varış 3,34 (hata 0,34), 1 adımda 3,71.

</div>
</div>

---
routeAlias: ek-reflow
---

<div class="eyebrow">Ek · D15 · Reflow</div>

# Reflow: 1B oyuncak problemde yolların düzleşmesi

<FlowReflow />

<div class="card roomy !py-4 text-[0.96rem] mt-5 leading-relaxed">

<b>Düzenek.</b> Gürültü $\mathcal{N}(0,1)$ (solda), veri $\pm2$'de iki tepe (sağda). Gri çizgiler bağımsız eşleştirilmiş çiftler (~%48 kesişme). <b>Adım 1:</b> $v_\theta$ eğitilir; yollar kesişmez ama eğridir ve 1 Euler adımında örnekler ortalamaya yığılır. <b>Adım 2:</b> reflow ile $(x_0, \Phi(x_0))$ çiftleri kurulur; kesişme %0'a, 1 adımlık hata ~2'den ~0,1'e iner.

</div>
