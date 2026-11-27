// defineAppSetup is only a type helper, so the function is exported directly.

// If focus stays on a demo button or slider, a presentation remote's arrow keys change
// the control instead of the slide. Release focus once the interaction ends.
export default function setup() {
  if (typeof window === 'undefined') return
  const release = (e: Event) => {
    const el = e.target as HTMLElement | null
    if (!el || !(el instanceof HTMLElement)) return
    if (el.matches('button, input[type=range], input[type=checkbox], select'))
      setTimeout(() => el.blur(), 0)
  }
  window.addEventListener('click', release, true)
  window.addEventListener('change', release, true)
  window.addEventListener('pointerup', release, true)
}
