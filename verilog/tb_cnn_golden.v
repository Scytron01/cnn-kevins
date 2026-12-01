// Bit-exact testbench: compares all five FC2 logits and the ArgMax class.
module tb_cnn_golden;
    parameter integer NUM_TESTS = 5;
    localparam integer PIXELS_PER_TEST = 4096;

    reg clk = 1'b0, reset_n = 1'b0, start = 1'b0;
    reg in_valid = 1'b0, in_pixel = 1'b0;
    reg [31:0] geometry_q7 = 32'd0;
    wire in_ready, result_valid, busy;
    wire [2:0] result_class;

    reg [0:0] pixel_mem [0:NUM_TESTS*PIXELS_PER_TEST-1];
    reg [31:0] geometry_mem [0:NUM_TESTS-1];
    reg [31:0] expected_logits [0:NUM_TESTS*5-1];
    reg [2:0] expected_classes [0:NUM_TESTS-1];

    integer sample_index, pixel_index, class_index, watchdog;

    cnn_top dut (
        .clk(clk), .reset_n(reset_n), .start(start), .geometry_q7(geometry_q7),
        .in_valid(in_valid), .in_ready(in_ready), .in_pixel(in_pixel),
        .result_valid(result_valid), .result_class(result_class), .busy(busy)
    );

    always #5 clk = ~clk;

    initial begin
        $readmemh("verilog/test_vectors/golden_pixels.mem", pixel_mem);
        $readmemh("verilog/test_vectors/golden_geometry.mem", geometry_mem);
        $readmemh("verilog/test_vectors/golden_logits.mem", expected_logits);
        $readmemh("verilog/test_vectors/golden_classes.mem", expected_classes);

        repeat (5) @(negedge clk);
        reset_n = 1'b1;

        for (sample_index = 0; sample_index < NUM_TESTS; sample_index = sample_index + 1) begin
            @(negedge clk);
            geometry_q7 = geometry_mem[sample_index];
            start = 1'b1;
            @(negedge clk);
            start = 1'b0;

            for (pixel_index = 0; pixel_index < PIXELS_PER_TEST; pixel_index = pixel_index + 1) begin
                while (in_ready !== 1'b1) @(negedge clk);
                in_valid = 1'b1;
                in_pixel = pixel_mem[sample_index*PIXELS_PER_TEST + pixel_index][0];
                @(negedge clk);
            end
            in_valid = 1'b0;

            watchdog = 0;
            while (result_valid !== 1'b1) begin
                @(negedge clk);
                watchdog = watchdog + 1;
                if (watchdog > 3500000)
                    $fatal(1, "TIMEOUT: CNN inference sample %0d", sample_index);
            end

            if (result_class !== expected_classes[sample_index])
                $fatal(1, "CLASS MISMATCH sample=%0d expected=%0d actual=%0d",
                       sample_index, expected_classes[sample_index], result_class);

            for (class_index = 0; class_index < 5; class_index = class_index + 1) begin
                if ($signed(dut.logits_mem[class_index]) !==
                    $signed(expected_logits[sample_index*5 + class_index])) begin
                    $fatal(1, "LOGIT MISMATCH sample=%0d class=%0d expected=%0d actual=%0d",
                           sample_index, class_index,
                           $signed(expected_logits[sample_index*5 + class_index]),
                           $signed(dut.logits_mem[class_index]));
                end
            end

            $display("GOLDEN_PASS sample=%0d class=%0d logits=[%0d,%0d,%0d,%0d,%0d]",
                     sample_index, result_class,
                     $signed(dut.logits_mem[0]), $signed(dut.logits_mem[1]),
                     $signed(dut.logits_mem[2]), $signed(dut.logits_mem[3]),
                     $signed(dut.logits_mem[4]));
        end

        $display("ALL_GOLDEN_TESTS_PASSED samples=%0d", NUM_TESTS);
        $finish;
    end
endmodule
