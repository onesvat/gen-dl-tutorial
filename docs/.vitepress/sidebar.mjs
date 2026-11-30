export const sidebar = {
  '/repository/': [
    {
      text: 'How this repository works',
      items: [
        { text: 'Overview', link: '/repository/' },
        { text: 'Slides and demos', link: '/repository/slides' },
        { text: 'Machine learning in the browser', link: '/repository/browser-ml' },
        { text: 'Precomputed assets', link: '/repository/precompute' },
        { text: 'Build, languages and publishing', link: '/repository/build' },
        { text: 'Recipes and troubleshooting', link: '/repository/recipes' },
        { text: 'Demo map', link: '/demos' },
      ],
    },
  ],
  '/guide/': [
    {
      text: 'Overview',
      items: [
        { text: 'How generative AI works', link: '/guide/' },
      ],
    },
    {
      text: 'Part I — Foundations',
      collapsed: false,
      items: [
        { text: '1. Introduction: From Noise to Data', link: '/guide/01-introduction' },
        { text: '2. Probability and Gaussians', link: '/guide/02-probability' },
        { text: '3. Information and Divergences', link: '/guide/03-information' },
        { text: '4. Neural Networks and Optimisation', link: '/guide/04-neural-networks' },
        { text: '5. Architectures: CNN, U-Net, Transformer', link: '/guide/05-architectures' },
        { text: '6. Differential Equations: ODEs and SDEs', link: '/guide/06-ode-sde' },
        { text: '7. Generative Model Families and Evaluation', link: '/guide/07-families' },
      ],
    },
    {
      text: 'Part II — Classical Models & Diffusion',
      collapsed: false,
      items: [
        { text: '8. Generative Adversarial Networks', link: '/guide/08-gan' },
        { text: '9. Variational Autoencoders', link: '/guide/09-vae' },
        { text: '10. Denoising Diffusion (DDPM)', link: '/guide/10-ddpm' },
        { text: '11. Score Matching, SDEs and Fast Samplers', link: '/guide/11-score-sde' },
        { text: '12. Conditional Generation and Guidance', link: '/guide/12-guidance' },
      ],
    },
    {
      text: 'Part III — Scaling, Flow Matching & Systems',
      collapsed: false,
      items: [
        { text: '13. Latent Diffusion Models', link: '/guide/13-latent-diffusion' },
        { text: '14. Diffusion Transformers (DiT)', link: '/guide/14-dit' },
        { text: '15. Flow Matching', link: '/guide/15-flow-matching' },
        { text: '16. Straight Paths and Few-Step Generation', link: '/guide/16-straight-paths' },
        { text: '17. Modern Image Generation Systems', link: '/guide/17-image-systems' },
        { text: '18. Video Generation Systems', link: '/guide/18-video-systems' },
        { text: '19. Synthesis: One Question, One Framework', link: '/guide/19-synthesis' },
      ],
    },
    {
      text: 'Part IV — Advanced Topics',
      collapsed: false,
      items: [
        { text: '20. Discrete Visual & Autoregressive Models', link: '/guide/20-discrete-visual' },
        { text: '21. Editing, Inversion and Spatial Control', link: '/guide/21-editing-control' },
        { text: '22. Personalization and Adaptation', link: '/guide/22-personalization' },
        { text: '23. Preference Alignment & Test-Time Scaling', link: '/guide/23-alignment' },
        { text: '24. 3D Generation and World Models', link: '/guide/24-3d-world-models' },
        { text: '25. Audio, Multimodal and Unified Models', link: '/guide/25-multimodal-audio' },
        { text: '26. Memorization, Provenance and Safety', link: '/guide/26-safety-provenance' },
      ],
    },
    {
      text: 'Reference',
      items: [
        { text: 'Notation', link: '/guide/notation' },
        { text: 'Glossary', link: '/guide/glossary' },
        { text: 'References', link: '/references' },
      ],
    },
  ],
}
