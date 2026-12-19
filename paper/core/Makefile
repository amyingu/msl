# Standalone build. All plots and table rows are included.
export SOURCE_DATE_EPOCH ?= 1797552000
LATEX = pdflatex -file-line-error -interaction=nonstopmode -halt-on-error -output-directory=build
.PHONY: all verify
all:
	mkdir -p build
	$(LATEX) multimodal.tex >build/pass1.txt || (tail -40 build/pass1.txt && exit 1)
	cd build && BIBINPUTS=..: bibtex multimodal
	$(LATEX) multimodal.tex >build/pass2.txt || (tail -40 build/pass2.txt && exit 1)
	$(LATEX) multimodal.tex >build/pass3.txt || (tail -40 build/pass3.txt && exit 1)
	! grep -E 'undefined references|undefined citations|There were undefined|multiply defined|Overfull .(h|v)box' build/multimodal.log
	cp build/multimodal.pdf multimodal.pdf
	cp build/multimodal.bbl multimodal.bbl
verify:
	python3 verify.py
