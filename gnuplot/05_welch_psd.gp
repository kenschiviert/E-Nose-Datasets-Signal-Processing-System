load 'gnuplot/style.gp'
set title 'Welch PSD P3 sample_001 MOX1'
set xlabel 'Frekuensi (Hz)'
set ylabel 'PSD (unit^2/Hz)'
set logscale y
set format y '10^{%L}'
set output 'results/figures/05_welch_psd.png'
set terminal pngcairo size 1200,800 enhanced font 'Helvetica,11'
plot 'results/data/P3/welch_psd.csv' using 1:2 with lines lw 1.5 title 'Baseline', '' using 1:3 with lines lw 1.5 title 'Butterworth zero-phase'
set output 'results/figures/05_welch_psd.pdf'
set terminal pdfcairo size 10cm,7cm enhanced font 'Helvetica,11'
replot
