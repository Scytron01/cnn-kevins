transcript on
if {![file exists verilog/test_vectors/golden_pixels.mem]} {
    echo "ERROR: golden vectors missing. Run: python -m algoritma.compare_verilog --samples 5"
    quit -code 1
}
if {[file exists work_golden]} { vdel -lib work_golden -all }
vlib work_golden
vlog -2001 -work work_golden verilog/cnn_mac_unit.v
vlog -2001 -work work_golden verilog/cnn_top.v
vlog -2001 -work work_golden verilog/tb_cnn_golden.v
vsim -c -voptargs=+acc -gNUM_TESTS=5 work_golden.tb_cnn_golden
run -all
quit -f
