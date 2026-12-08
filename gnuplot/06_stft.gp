load 'gnuplot/style.gp'
set title 'STFT P3 sample_001 MOX1'
set xlabel 'Waktu (s)'
set ylabel 'Frekuensi (Hz)'
set pm3d map
set colorbox
set view map
set cblabel 'Magnitude'
set output 'results/figures/06_stft.png'
set terminal pngcairo size 1200,800 enhanced font 'Helvetica,11'
splot 'results/data/P3/stft.csv' using 1:2:3 with pm3d title ''
set output 'results/figures/06_stft.pdf'
set terminal pdfcairo size 10cm,7cm enhanced font 'Helvetica,11'
replot
