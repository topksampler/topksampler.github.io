import './index.css'
import './App.css'
import './styles/AboutPage.css'
import './styles/HomePage.css'
import './styles/SocialLinks.css'
import './styles/ReadingPage.css'

// Keep old hash links and GitHub Pages redirect URLs working.
const { pathname, hash, search } = window.location
const legacy = hash.slice(1) || new URLSearchParams(search).get('p')
if (pathname === '/' && legacy && /^\/(about|post\/[a-z0-9-]+)\/?$/.test(legacy)) {
  window.location.replace(legacy.replace(/\/?$/, '/'))
} else if (import.meta.env.DEV) {
  // Production serves these same components as complete HTML documents.
  const { createRoot } = await import('react-dom/client')
  const { default: App } = await import('./App')
  createRoot(document.getElementById('root')!).render(<App path={pathname.replace(/\/?$/, '/')} />)
}
