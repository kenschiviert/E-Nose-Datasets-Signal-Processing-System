load 'gnuplot/style.gp'
set terminal pngcairo size 1200,800 enhanced font 'Helvetica,11'
set output 'results/figures/03_filter_response.png'
set multiplot layout 2,1 title 'Respon filter FIR Hamming'
set xlabel 'Frekuensi (Hz)'
set ylabel 'Magnitudo (dB)' 
set yrange [-100:5]
plot 'results/data/P3/filter_response.csv' using 1:2 with lines lw 2 title '|H(f)|'
set xlabel 'Frekuensi (Hz)'
set ylabel 'Group delay (s)'
unset yrange
plot 'results/data/P3/filter_response.csv' using 1:3 with lines lw 2 title 'Delay'
unset multiplot
set output 'results/figures/03_filter_response.pdf'
set terminal pdfcairo size 10cm,10cm enhanced font 'Helvetica,11'
set multiplot layout 2,1 title 'Respon filter FIR Hamming'
set xlabel 'Frekuensi (Hz)'
set ylabel 'Magnitudo (dB)'
set yrange [-100:5]
plot 'results/data/P3/filter_response.csv' using 1:2 with lines lw 2 title '|H(f)|'
set xlabel 'Frekuensi (Hz)'
set ylabel 'Group delay (s)'
unset yrange
plot 'results/data/P3/filter_response.csv' using 1:3 with lines lw 2 title 'Delay'
unset multiplot
