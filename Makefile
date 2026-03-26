# ══════════════════════════════════════════════════════════════════════════════
#  Makefile — FakeNews Dashboard
#  Single entry point for all project maintenance tasks.
#
#  Usage:  make help
# ══════════════════════════════════════════════════════════════════════════════

PYTHON      := .venv/bin/python
SERVER_PORT := 7331

.DEFAULT_GOAL := help

.PHONY: help status refresh patch all serve open \
        run-5a run-5b run-report \
        check-5a check-5b

# ── Help ──────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  ┌─────────────────────────────────────────────────────────┐"
	@echo "  │  FakeNews Dashboard — Makefile                          │"
	@echo "  └─────────────────────────────────────────────────────────┘"
	@echo ""
	@echo "  STATUS & REFRESH"
	@echo "    make status     print dashboard status (read-only, no writes)"
	@echo "    make refresh    collect metrics → dashboard_data.json"
	@echo "    make patch      refresh + write dashboard_data.js (browser)"
	@echo ""
	@echo "  RUN TASKS"
	@echo "    make run-5a     char n-gram experiment + auto-refresh"
	@echo "    make run-5b     hierarchical classifier + auto-refresh"
	@echo "    make all        run all pending tasks then refresh"
	@echo ""
	@echo "  WEB SERVER"
	@echo "    make serve      start server → http://localhost:$(SERVER_PORT)"
	@echo "    make open       open dashboard in browser"
	@echo ""
	@echo "  REPORT"
	@echo "    make run-report compile report.tex → report.pdf (runs twice)"
	@echo ""

# ── Status (read-only) ────────────────────────────────────────────────────────
status:
	@$(PYTHON) refresh.py --status

# ── Refresh: collect metrics → dashboard_data.json ───────────────────────────
refresh:
	@$(PYTHON) refresh.py

# ── Patch: refresh + write dashboard_data.js for browser ─────────────────────
patch:
	@$(PYTHON) refresh.py --patch

# ── Run all pending tasks then refresh ───────────────────────────────────────
all: check-5a check-5b refresh
	@echo ""
	@echo "  ✓  All tasks complete — dashboard refreshed."

check-5a:
	@test -f Models/char_svm.pkl \
		&& echo "  ✓  Task_5a already done (char_svm.pkl exists)" \
		|| $(MAKE) run-5a

check-5b:
	@test -f Models/h_stage2_clf.pkl \
		&& echo "  ✓  Task_5b already done (h_stage2_clf.pkl exists)" \
		|| $(MAKE) run-5b

# ── Individual task runners ───────────────────────────────────────────────────
run-5a:
	@echo "  ▶  Running Task_5a — Char N-gram experiment..."
	$(PYTHON) Task_5a_chargrams.py
	@$(MAKE) refresh

run-5b:
	@echo "  ▶  Running Task_5b — Hierarchical classifier..."
	$(PYTHON) Task_5b_hierarchical.py
	@$(MAKE) refresh

# ── Web server ────────────────────────────────────────────────────────────────
serve:
	@echo "  Starting web server → http://localhost:$(SERVER_PORT)/index.html"
	@echo "  Press Ctrl+C to stop."
	@python3 -m http.server $(SERVER_PORT)

open:
	@open http://localhost:$(SERVER_PORT)/index.html 2>/dev/null \
		|| xdg-open http://localhost:$(SERVER_PORT)/index.html 2>/dev/null \
		|| echo "  Open http://localhost:$(SERVER_PORT)/index.html in your browser"

# ── Report ────────────────────────────────────────────────────────────────────
run-report:
	@echo "  ▶  Compiling report.tex (pass 1 of 2)..."
	pdflatex -interaction=nonstopmode report.tex > /dev/null
	@echo "  ▶  Compiling report.tex (pass 2 of 2 — resolves references)..."
	pdflatex -interaction=nonstopmode report.tex > /dev/null
	@echo "  ✓  report.pdf compiled"
	@ls -lh report.pdf
