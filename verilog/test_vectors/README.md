# Verilog/Python golden-test vectors

Generated locally by running:

~~~bash
python -m algoritma.compare_verilog --samples 5
~~~

The generator uses the held-out dataset/processed/laundry64_test.npz, the trained FP32 checkpoint, and exported INT8 ROMs in verilog/weights. Generated vector files are not committed because they depend on the local dataset split and trained checkpoint.

Generated files:
- golden_pixels.mem: one binary pixel per line, 4096 lines per sample, row-major.
- golden_geometry.mem: one 32-bit word per sample; the four Q7 geometry bytes are packed least-significant byte first.
- golden_logits.mem: five signed INT32 expected logits per sample, encoded as 8-digit two's-complement hex.
- golden_classes.mem: expected ArgMax class ID per sample.

tb_cnn_golden.v compares all five FC2 logits and the final class. Any mismatch terminates simulation with $fatal.
