// Stand-in for '@slidev/client' when slide components are embedded in the docs.
export const configs = { lang: 'en' }
export const onSlideEnter = (_: () => void) => {}
export const onSlideLeave = (_: () => void) => {}
export const useNav = () => ({ go: (_: unknown) => {}, currentSlideNo: { value: 1 } })
