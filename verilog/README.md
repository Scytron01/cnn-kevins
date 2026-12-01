# Verilog CNN inference core

Top-level module: cnn_top in cnn_top.v. It follows the Python LaundryShapeCNN topology: SAME-padded 3x3 Conv blocks (1→8, 8→16, 16→32), each with ReLU and 2x2 max-pooling; Global Average Pooling; four geometry features; FC 36→64 with ReLU; FC 64→5; ArgMax.

## Datapath contract
- Input mask: 64×64, one bit per beat, row-major. The RTL maps foreground pixels to code 1 and background to 0, matching the Python model input range (0.0/1.0).
- Pulse start while idle. The core then asserts in_ready while receiving exactly 4096 valid pixels.
- geometry_q7 is latched at start. Byte order: area, aspect ratio, bbox occupancy, lower-two-run score. Each byte is round(normalized_feature*127) clamped to 0..127.
- result_valid pulses when result_class (0..4) is ready.
- One signed 8x8 MAC is time-shared by all convolution/FC operations. Accumulators and biases are signed INT32; weights/activations are signed INT8; requant multipliers are unsigned Q24.
- FC2 logits stay as raw signed accumulators; Softmax is not needed for ArgMax and is not implemented in RTL.

## Weight export
After training, run:

~~~bash
python -m algoritma.export_verilog_weights
~~~

The exporter calibrates activation scales using dataset/processed/laundry64_train.npz by default and writes .mem ROMs in verilog/weights. The checked-in files are zero placeholders until this command is run with an actual checkpoint and calibration split. Placeholder weights cannot produce meaningful classifications.

## Original smoke simulation
From repository root, run verilog/run_cnn.bat, or use ModelSim Transcript:

~~~tcl
do verilog/run_cnn.do
~~~

The original smoke test streams one synthetic 64x64 mask and checks completion and class range. It does not check model accuracy or Python/RTL numerical parity.

## Bit-exact Python versus Verilog comparison

The new golden comparison checks all five signed INT32 FC2 logits and the final ArgMax class against an integer Python reference that reads the same exported .mem files as cnn_top.

First prepare the data, train the model, and export its weights:

~~~bash
python -m algoritma.prepare_fashion_images
python -m algoritma.train --epochs 40 --batch-size 32
python -m algoritma.export_verilog_weights
~~~

Then generate golden vectors and run Icarus Verilog:

~~~bash
python -m algoritma.compare_verilog --samples 5
~~~

The command requires iverilog and vvp in PATH, plus the held-out dataset/processed/laundry64_test.npz and trained checkpoint. The generator writes temporary test vectors under verilog/test_vectors/, compares FP32 class predictions with INT8 reference predictions, executes tb_cnn_golden.v, and updates report/VERILOG_PYTHON_COMPARISON.md with sample-by-sample output and logits.

For ModelSim, after generating vectors, use:

~~~tcl
do verilog/run_cnn_golden.do
~~~

tb_cnn_golden.v fails immediately if any of the five logits or the predicted class differs. The expected vectors depend on the local dataset and trained model, so they are not checked into Git. Review verilog/test_vectors/README.md for the file formats.

A bit-exact PASS only confirms RTL equality to the quantized integer reference for the tested vectors. It does not imply the quantized model matches FP32 perfectly, does not establish dataset accuracy, and does not replace Quartus synthesis/timing or physical Cyclone V/DE10-Standard validation.

## Integration boundary
cnn_top does not directly consume raw Avalon-MM geometry registers. Upstream logic/CPU must normalize the four geometry values to Q7 bytes and replay the stored 64x64 mask to the CNN stream after the frame geometry is available. Frame buffering/replay and board-specific Platform Designer/QSF integration remain to be implemented.

This is a serial reference accelerator. Synchronous RAM pipelining, resource optimization, Quartus synthesis/timing, and physical Cyclone V validation remain separate tasks.
