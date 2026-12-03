`timescale 1ns / 1ps

module tb_ssmdvfs_mac_engine;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    reg start = 1'b0;
    reg [31:0] feat_in = 32'd2;
    reg [31:0] weight_in = 32'd3;

    wire [31:0] acc_out;
    wire [2:0]  vf_class_out;
    wire        done;
    wire [9:0]  cycle_count;

    // 1165 MHz clock (~0.858 ns period)
    always #0.429 clk = ~clk;

    ssmdvfs_mac_engine dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .feat_in(feat_in),
        .weight_in(weight_in),
        .acc_out(acc_out),
        .vf_class_out(vf_class_out),
        .done(done),
        .cycle_count(cycle_count)
    );

    initial begin
        #5 rst_n = 1'b1;
        @(posedge clk);
        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        wait (done == 1'b1);
        $display("[RTL TB] Inference completed in %0d cycles (~%.3f us @ 1165 MHz), vf_class=%0d",
                 cycle_count, cycle_count / 1165.0, vf_class_out);
        if (cycle_count != 192) begin
            $display("[RTL TB] ERROR: Expected 192 cycles, got %0d", cycle_count);
            $finish;
        end
        $display("[RTL TB] PASS");
        $finish;
    end
endmodule
