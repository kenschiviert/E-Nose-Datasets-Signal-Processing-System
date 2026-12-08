load 'gnuplot/style.gp'
set title 'Akurasi awal keputusan P3'
set xlabel 'Waktu pengamatan T (s)'
set ylabel 'Akurasi rata-rata'
set yrange [0:1]
set output 'results/figures/08_t_accuracy.png'
set terminal pngcairo size 1200,800 enhanced font 'Helvetica,11'
plot 'results/data/P3/t_accuracy_dft_knn_no_compensation.csv' using 1:2:3 with yerrorlines lw 2 pt 7 title 'DFT k-NN tanpa kompensasi'
set output 'results/figures/08_t_accuracy.pdf'
set terminal pdfcairo size 10cm,7cm enhanced font 'Helvetica,11'
replot
