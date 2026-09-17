// Adapter for the pinned Streamlit 1.58 public menu DOM. No React internals,
// global server configuration, synthetic storage writes, or page reloads.
(() => {
  const hostId = 'fiber-appearance-controls';
  const query = id => document.querySelector(`[data-testid="${id}"]`);
  const nativeTheme = name => query('stMainMenuItem-theme-' + name);
  const languageButton = () => document.querySelector('.st-key-language_toggle button');
  const host = () => document.getElementById(hostId);
  const paint = name => {
    const light = name === 'Light' || (name === 'System' && !window.matchMedia('(prefers-color-scheme: dark)').matches);
    document.documentElement.setAttribute('data-fiber-light', String(light));
    host()?.querySelectorAll('[data-theme]').forEach(button => {
      const value = String(button.dataset.theme === name);
      if (button.getAttribute('aria-pressed') !== value) button.setAttribute('aria-pressed', value);
    });
  };
  const saved = () => {
    try {
      const value = JSON.parse(localStorage.getItem(`stActiveTheme-${location.pathname}-v2`));
      return ['System', 'Light', 'Dark'].includes(value) ? value : 'System';
    } catch { return 'System'; }
  };
  if (!window.__fiberAppearance) {
    const state = {pending: null, timer: null, scheduled: false};
    const notice = text => {
      const node = host()?.querySelector('[role="status"]');
      if (node) node.textContent = text;
    };
    const closeMenu = () => {
      const button = query('stMainMenuButton');
      if (button?.getAttribute('aria-expanded') === 'true') button.click();
    };
    state.choose = name => {
      if (!['System', 'Light', 'Dark'].includes(name)) return;
      clearTimeout(state.timer);
      notice('');
      const item = nativeTheme(name);
      if (item) { item.click(); closeMenu(); paint(name); return; }
      const menu = query('stMainMenuButton');
      if (!menu) { notice(host()?.dataset.fallback || 'Use the main menu to change the theme.'); return; }
      state.pending = name;
      menu.click();
      state.timer = setTimeout(() => {
        if (state.pending) {
          state.pending = null;
          notice(host()?.dataset.fallback || 'Use the main menu to change the theme.');
        }
      }, 1500);
    };
    state.sync = () => {
      const selected = ['System', 'Light', 'Dark'].find(name => nativeTheme(name)?.getAttribute('aria-checked') === 'true');
      paint(selected || saved());
      if (state.pending && nativeTheme(state.pending)) {
        const name = state.pending;
        state.pending = null;
        clearTimeout(state.timer);
        nativeTheme(name).click();
        closeMenu();
        paint(name);
        return;
      }
      const menu = query('stMainMenuPopover');
      const source = languageButton();
      if (!menu || !source) return;
      let row = menu.querySelector('[data-fiber-language]');
      if (!row) {
        row = document.createElement('div');
        row.dataset.fiberLanguage = 'true';
        row.className = 'fiber-menu-language';
        const button = document.createElement('button');
        button.type = 'button';
        button.onclick = () => { closeMenu(); languageButton()?.click(); };
        row.append(button);
        menu.append(row);
        // Include the added language action in the native menu's keyboard loop.
        menu.addEventListener('keydown', event => {
          const items = [...menu.querySelectorAll('[role="menuitem"], [role="menuitemradio"], [role="menuitemcheckbox"]')];
          const last = items.at(-1), first = items[0];
          let target;
          if (event.key === 'End' || (event.target === last && ['ArrowDown', 'Tab'].includes(event.key) && !event.shiftKey)) target = button;
          if (event.target === button && ['ArrowDown', 'Home'].includes(event.key)) target = first;
          if (event.target === button && event.key === 'ArrowUp') target = last;
          if (target) { event.preventDefault(); event.stopPropagation(); target.focus(); }
          if (event.target === button && event.key === 'Escape') { event.preventDefault(); closeMenu(); }
        }, true);
      }
      const button = row.querySelector('button');
      const label = host()?.dataset.languageLabel || source.textContent.trim();
      if (button.textContent !== label) button.textContent = label;
      if (button.disabled !== source.disabled) button.disabled = source.disabled;
    };
    const observer = new MutationObserver(records => {
      // Watch menu insertion/selection; do not scan charts during animation.
      const relevant = records.some(record => record.target.closest?.('[data-testid="stMainMenuPopover"]') || record.target.closest?.('.st-key-language_toggle') ||
        [...record.addedNodes].some(node => node.nodeType === 1 &&
          (node.matches?.('[data-testid="stMainMenuPopover"]') || node.querySelector?.('[data-testid="stMainMenuPopover"]'))));
      if (!relevant || state.scheduled) return;
      state.scheduled = true;
      requestAnimationFrame(() => { state.scheduled = false; state.sync(); });
    });
    observer.observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ['aria-checked', 'disabled']});
    state.observer = observer;
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => state.sync());
    window.__fiberAppearance = state;
  }
  host()?.querySelectorAll('[data-theme]').forEach(button => {
    button.onclick = () => window.__fiberAppearance.choose(button.dataset.theme);
  });
  window.__fiberAppearance.sync();
})();
