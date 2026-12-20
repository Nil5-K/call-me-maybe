# **************************************************************************** #
#                                                                              #
#                                                         :::      ::::::::    #
#    Makefile                                           :+:      :+:    :+:    #
#                                                     +:+ +:+         +:+      #
#    By: nkerstin <nkerstin@student.42heilbronn.    +#+  +:+       +#+         #
#                                                 +#+#+#+#+#+   +#+            #
#    Created: 2026/11/19 16:39:09 by nkerstin          #+#    #+#              #
#    Updated: 2026/12/20 01:11:51 by nkerstin         ###   ########.fr        #
#                                                                              #
# **************************************************************************** #

GREEN      = \033[0;32m
RED        = \033[0;31m
YELLOW     = \033[0;33m
RESET      = \033[0m

define BAR
printf "$(1)$(2)$(RESET)\n"; printf "$(1)["; \
for i in $$(seq 1 20); do printf "■"; sleep 0.03; done; \
printf "] 100%%$(RESET)\n"
endef

install:
	@uv sync

run:
	@$(call BAR,$(GREEN),Compiling call-me-maybe...)
	@uv run python -m src

debug:
	@$(call BAR,$(GREEN),Debugging call-me-maybe...)
	@uv run python -m pdb -m src

clean:
	@$(call BAR,$(RED),Deleting...)
	@find . -path ./.venv -prune -o -type d -name "__pycache__" -exec rm -rf {} +
	@find . -path ./.venv -prune -o -type d -name ".mypy_cache" -exec rm -rf {} +

fclean:
	@$(call BAR,$(RED),Deleting .venv...)
	@find . -path ./.venv -prune -o -type d -name "__pycache__" -exec rm -rf {} +
	@find . -path ./.venv -prune -o -type d -name ".mypy_cache" -exec rm -rf {} +
	@rm -rf .venv
	@rm -rf /home/$(USER)/goinfre/venvs/call-me-maybe

lint:
	@$(call BAR,$(YELLOW),Linting...)
	@uv run flake8 . --exclude .venv,llm_sdk,moulinette
	@uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	@$(call BAR,$(YELLOW),Linting STRICT...)
	@uv run flake8 . --exclude .venv,llm_sdk,moulinette
	@uv run mypy . --strict

.PHONY: install run debug clean fclean lint lint-strict