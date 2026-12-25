cd ~/sampling/latex/6afd319822624bda375c71d9
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=/tmp/meeting-report-build \
  /tmp/meeting-report-build/preview.tex
pdflatex -interaction=nonstopmode -halt-on-error \
  -output-directory=/tmp/meeting-report-build \
  /tmp/meeting-report-build/preview.tex
cp /tmp/meeting-report-build/preview.pdf 18112026-preview.pdf