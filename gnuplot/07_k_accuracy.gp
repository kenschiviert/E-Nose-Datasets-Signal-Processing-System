load 'gnuplot/style.gp'
set title 'Akurasi DFT terhadap bin K terpilih melalui CV'
set xlabel 'Jumlah bin DFT K'
set ylabel 'Akurasi rata-rata'
set yrange [0:1]
set xtics (8,16,32)
set output 'results/figures/07_k_accuracy.png'
set terminal pngcairo size 1200,800 enhanced font 'Helvetica,11'
plot 'results/data/P3/k_accuracy.csv' using 1:2:xtic(1) with linespoints lw 2 pt 7 ps 1.5 title 'Rata-rata hasil CV'
set output 'results/figures/07_k_accuracy.pdf'
set terminal pdfcairo size 10cm,7cm enhanced font 'Helvetica,11'
replot
