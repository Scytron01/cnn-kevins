# Laporan Komparasi Python dan Verilog CNN

## Status awal

**Belum dapat dinyatakan PASS pada repository saat ini.** File bobot di verilog/weights/*.mem yang tersimpan di repository masih placeholder nol dan belum mewakili checkpoint hasil training. Dataset NPZ hasil preprocessing dan checkpoint training juga tidak disimpan di GitHub.

Karena itu, belum ada angka akurasi, kesamaan kelas, selisih logit, atau hasil simulasi bit-exact yang valid untuk dilaporkan. Angka tersebut tidak boleh dibuat-buat.

## Artefak verifikasi

- algoritma/compare_verilog.py: referensi Python integer/INT8 yang membaca ROM .mem yang sama dengan RTL, memilih sampel dari split test, membuat vektor input/golden output, menjalankan Icarus Verilog, lalu memperbarui laporan ini.
- verilog/tb_cnn_golden.v: testbench yang membandingkan kelima logit INT32 dan kelas ArgMax.
- verilog/run_cnn_golden.do: skrip ModelSim untuk menjalankan testbench setelah vektor dibuat.
- verilog/test_vectors/README.md: format file vektor yang dihasilkan.

## Alur menjalankan komparasi

Dari root repository:

~~~bash
python -m algoritma.prepare_fashion_images
python -m algoritma.train --epochs 40 --batch-size 32
python -m algoritma.export_verilog_weights
python -m algoritma.compare_verilog --samples 5
~~~

Perintah terakhir membutuhkan iverilog dan vvp pada PATH. Untuk split test yang lebih besar, atur --samples hingga jumlah sampel yang tersedia.

## Cara membaca hasil

- Python FP32 vs Python INT8: kesamaan kelas mengukur perubahan prediksi akibat kuantisasi.
- Python INT8 vs Verilog: testbench membandingkan lima logit INT32 dan kelas akhir secara exact. PASS berarti tidak ada selisih pada sampel yang diuji.
- Akurasi klasifikasi terhadap label dataset adalah metrik terpisah dan tidak boleh disamakan dengan bit-exact parity.

Setelah komparasi sukses, skrip otomatis menulis ulang dokumen ini dengan jumlah sampel, hasil setiap sampel, logit golden, hasil simulator, dan ringkasan selisih.

## Batas klaim

Kelulusan komparasi RTL tidak membuktikan Quartus synthesis, timing closure, penggunaan ALM/M10K/DSP, atau operasi pada board Cyclone V/DE10-Standard. Semua hasil tersebut memerlukan build dan pengujian pada toolchain serta board target.
