import { useEffect, useState } from 'react';

const STORAGE_KEY = 'ragsale-theme';

function getInitialTheme() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // Storage can be unavailable in restricted browser sessions.
  }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

// Set before React's first render to avoid a flash of the wrong colors.
const initialTheme = getInitialTheme();
document.documentElement.dataset.theme = initialTheme;

export default function ThemeToggle() {
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      // The toggle still works if the browser cannot save the preference.
    }
  }, [theme]);

  const next = theme === 'dark' ? 'light' : 'dark';
  // The label names what the button does, so it always matches the icon shown.
  return <button type="button" className="theme-toggle btn-quiet" aria-label={`Switch to ${next} mode`}
    title={`Switch to ${next} mode`} onClick={() => setTheme(next)}>
    <span aria-hidden="true">{theme === 'dark' ? '☀' : '☾'}</span>
  </button>;
}
