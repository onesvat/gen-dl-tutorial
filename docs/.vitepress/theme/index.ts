import DefaultTheme from 'vitepress/theme'
import Demo from './Demo.vue'
import 'virtual:uno.css'
import 'katex/dist/katex.min.css'
import './style.css'
export default { extends: DefaultTheme, enhanceApp({ app }: any) { app.component('Demo', Demo) } }
