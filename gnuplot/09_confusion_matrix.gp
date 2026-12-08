load 'gnuplot/style.gp'
set title 'Confusion matrix P3 - T=30 s, DFT k-NN'
set xlabel 'Prediksi'
set ylabel 'Aktual'
set xtics ('No_explosives' 0, 'Explosives' 1)
set ytics ('No_explosives' 0, 'Explosives' 1)
set cblabel 'Jumlah'
set pm3d map
set view map
set output 'results/figures/09_confusion_matrix.png'
set terminal pngcairo size 1200,800 enhanced font 'Helvetica,11'
plot 'results/data/P3/confusion_30_dft_knn.csv' using 1:2:3 with image pixels title ''
set output 'results/figures/09_confusion_matrix.pdf'
set terminal pdfcairo size 10cm,7cm enhanced font 'Helvetica,11'
replot
