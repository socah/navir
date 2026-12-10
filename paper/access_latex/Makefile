.PHONY: all clean tables pareto

all: main_manuscript.pdf

main_manuscript.pdf: main_manuscript.tex navir_better.bib $(wildcard generated/*.tex) figures/fig_pareto.png
	latexmk -pdf main_manuscript.tex

# Rebuilds every data table from saved reports; runs no training or evaluation.
tables:
	cd ../.. && .venv/bin/python scripts/paper/build_paper_tables.py

clean:
	latexmk -C main_manuscript.tex
