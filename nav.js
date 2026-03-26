(function() {
  // ── Inject nav CSS into <head> ──────────────────────────────────────────────
  var css = `
.top-nav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  padding: 10px 16px;
  background: #0f1117;
  border-bottom: 1px solid #1e293b;
  position: sticky;
  top: 0;
  z-index: 100;
}
.nav-link {
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
  color: #64748b;
  padding: 6px 14px;
  border-radius: 6px;
  transition: background .15s, color .15s;
  white-space: nowrap;
  font-family: inherit;
  cursor: pointer;
  background: none;
  border: none;
}
.nav-link:hover { background: #1e293b; color: #e2e8f0; }
.nav-link.active { background: #1e3a5f; color: #7dd3fc; border: 1px solid #1e40af; }

/* ── Dropdown ─────────────────────────────────────────────────────────────── */
.nav-dropdown {
  position: relative;
  display: inline-block;
}
.nav-dropdown-btn {
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
  color: #64748b;
  padding: 6px 14px;
  border-radius: 6px;
  transition: background .15s, color .15s;
  white-space: nowrap;
  font-family: inherit;
  cursor: pointer;
  background: none;
  border: none;
  display: flex;
  align-items: center;
  gap: 4px;
}
.nav-dropdown-btn:hover { background: #1e293b; color: #e2e8f0; }
.nav-dropdown-btn.active { background: #1e3a5f; color: #7dd3fc; border: 1px solid #1e40af; }
.nav-dropdown-btn .caret {
  font-size: 9px;
  transition: transform .2s;
  display: inline-block;
}
.nav-dropdown.open .caret { transform: rotate(180deg); }
.nav-dropdown-menu {
  display: none;
  position: absolute;
  top: calc(100% + 6px);
  left: 0;
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 8px;
  padding: 4px;
  min-width: 160px;
  box-shadow: 0 8px 24px rgba(0,0,0,.5);
  z-index: 200;
}
.nav-dropdown.open .nav-dropdown-menu { display: block; }
.nav-dropdown-menu a {
  display: block;
  text-decoration: none;
  font-size: 13px;
  font-weight: 600;
  color: #94a3b8;
  padding: 7px 12px;
  border-radius: 5px;
  white-space: nowrap;
  transition: background .12s, color .12s;
}
.nav-dropdown-menu a:hover { background: #0f1117; color: #e2e8f0; }
.nav-dropdown-menu a.active { color: #7dd3fc; background: #1e3a5f; }
`;
  var style = document.createElement('style');
  style.textContent = css;
  document.head.appendChild(style);

  // ── Auto-detect active page from pathname ───────────────────────────────────
  var path = window.location.pathname;
  var page = path.substring(path.lastIndexOf('/') + 1) || 'index.html';

  // ── Option C: "⚙ Technical" dropdown ────────────────────────────────────────
  // Groups: App Map · Tuning · Decision Tree
  var technicalPages = [
    { href: 'app_diagram.html',   label: '◈ App Map' },
    { href: 'tuning.html',        label: '⚙ Tuning' },
    { href: 'decision_tree.html', label: '⋱ Decision Tree' },
    { href: 'txt.html',                label: '✎ TXT' },
    { href: 'exploration_report.html', label: '◎ Exploration' }
  ];
  var technicalHrefs = technicalPages.map(function(p) { return p.href; });
  var technicalActive = technicalHrefs.indexOf(page) !== -1;

  // ── Top-level nav items (flat links + 1 dropdown slot) ──────────────────────
  var flatLeft = [
    { href: 'index.html',           label: '⌂ Home' },
    { href: 'pipeline_diagram.html',label: '⬡ Pipeline' },
    { href: 'assignment_map.html',  label: '📋 Assignment' }
  ];
  var flatRight = [
    { href: 'findings.html',        label: '⚑ Findings' },
    { href: 'graphs.html',          label: '◎ Graphs' },
    { href: 'leaderboard.html',     label: '⊞ Leaderboard' }
  ];

  function flatLink(p) {
    var active = (page === p.href) ? ' active' : '';
    return '<a href="' + p.href + '" class="nav-link' + active + '">' + p.label + '</a>';
  }

  // ── Build dropdown HTML ─────────────────────────────────────────────────────
  var dropdownItems = technicalPages.map(function(p) {
    var active = (page === p.href) ? ' active' : '';
    return '<a href="' + p.href + '" class="' + active.trim() + '">' + p.label + '</a>';
  }).join('\n      ');

  var dropdownHTML =
    '<div class="nav-dropdown" id="nav-tech-dropdown">' +
      '<button class="nav-dropdown-btn' + (technicalActive ? ' active' : '') + '" onclick="(function(el){el.closest(\'.nav-dropdown\').classList.toggle(\'open\')})(this)">' +
        '⚙ Technical <span class="caret">▾</span>' +
      '</button>' +
      '<div class="nav-dropdown-menu">' +
        '\n      ' + dropdownItems + '\n    ' +
      '</div>' +
    '</div>';

  // ── Assemble nav ────────────────────────────────────────────────────────────
  var parts = []
    .concat(flatLeft.map(flatLink))
    .concat([dropdownHTML])
    .concat(flatRight.map(flatLink));

  var html = '<nav class="top-nav">\n  ' + parts.join('\n  ') + '\n</nav>';

  // ── Inject nav right after <script src="nav.js"> ────────────────────────────
  document.currentScript.insertAdjacentHTML('afterend', html);

  // ── Close dropdown on outside click ─────────────────────────────────────────
  document.addEventListener('click', function(e) {
    var dd = document.getElementById('nav-tech-dropdown');
    if (dd && !dd.contains(e.target)) dd.classList.remove('open');
  });
})();
