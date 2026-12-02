WALLPAPER := output/bianca-live-v4.mp4

.PHONY: export
export: $(WALLPAPER)
	@set -eu; \
	if [ -f .env ]; then . ./.env; fi; \
	destination="$${DOWNLOAD_PATH:-}"; \
	if [ -z "$$destination" ]; then \
		destination="$$(xdg-user-dir DOWNLOAD 2>/dev/null || true)"; \
		if [ -z "$$destination" ] || [ "$$destination" = "$$HOME" ]; then \
			destination="$$HOME/Downloads"; \
		fi; \
	fi; \
	mkdir -p -- "$$destination"; \
	target="$$destination/$(notdir $(WALLPAPER))"; \
	if ! cmp -s -- "$(WALLPAPER)" "$$target"; then \
		temporary="$$(mktemp --tmpdir="$$destination" .zlivewall-export.XXXXXX)"; \
		trap 'rm -f -- "$$temporary"' EXIT; \
		cp -p -- "$(WALLPAPER)" "$$temporary"; \
		mv --backup=numbered -T -- "$$temporary" "$$target"; \
	fi; \
	printf 'Exported %s\n' "$$target"
