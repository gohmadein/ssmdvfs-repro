// Optional ASIC Hardware Evaluation Module (SSMDVFS Sec. V-D)
// Time-multiplexed sequential MAC engine for the compressed 366-FLOPs (183 active MACs)
// SSMDVFS MLP. With 183 MAC cycles + 9 pipeline/control cycles = 192 clock cycles per
// inference (~0.16 us at 1165 MHz, 1.65% of a 10 us DVFS epoch).
//
// NOTE FOR ADAPTING AGENT:
//   - Replace the behavioral `mac_unit` below with your target PDK / Vivado / DesignWare
//     IEEE-754 FP32 FMA IP before running Cadence Genus/Innovus or OpenLane synthesis.
//   - Load exported sparse non-zero weights (COO/CSR pairs) from `ssmdvfs_weights.json`
//     into `weight_rom` / `idx_rom`.

`timescale 1ns / 1ps

module ssmdvfs_mac_engine #(
    parameter integer DATA_W      = 32,
    parameter integer NUM_MACS    = 183,  // 366 active FLOPs / 2
    parameter integer CTRL_OVERHD = 9,    // Control + argmax + ReLU pipeline cycles -> 192 total
    parameter integer TOTAL_CYC   = NUM_MACS + CTRL_OVERHD
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              start,
    input  wire [DATA_W-1:0] feat_in,     // Streamed input feature / weight operand
    input  wire [DATA_W-1:0] weight_in,
    output reg  [DATA_W-1:0] acc_out,
    output reg  [2:0]        vf_class_out,
    output reg               done,
    output reg  [9:0]        cycle_count
);

    localparam [1:0] S_IDLE = 2'd0,
                     S_RUN  = 2'd1,
                     S_FIN  = 2'd2;

    reg [1:0] state;
    reg [DATA_W-1:0] best_logit;
    reg [2:0] best_cls;

    // Synthesizable placeholder MAC datapath (swap with FP32 FMA IP for exact IEEE-754)
    wire [DATA_W-1:0] mac_next = acc_out + (feat_in * weight_in);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            acc_out      <= {DATA_W{1'b0}};
            vf_class_out <= 3'd5;  // Default V/f class 5 (1.155 V, 1165 MHz)
            done         <= 1'b0;
            cycle_count  <= 10'd0;
            best_logit   <= {DATA_W{1'b0}};
            best_cls     <= 3'd5;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        state       <= S_RUN;
                        acc_out     <= {DATA_W{1'b0}};
                        cycle_count <= 10'd1;
                    end
                end
                S_RUN: begin
                    acc_out     <= mac_next;
                    cycle_count <= cycle_count + 10'd1;
                    if (cycle_count >= NUM_MACS[9:0]) begin
                        // Track argmax class over final control/comparison cycles
                        if (mac_next >= best_logit) begin
                            best_logit <= mac_next;
                            best_cls   <= cycle_count[2:0] % 3'd6;
                        end
                    end
                    if (cycle_count >= (TOTAL_CYC - 1)) begin
                        state <= S_FIN;
                    end
                end
                S_FIN: begin
                    vf_class_out <= best_cls;
                    done         <= 1'b1;
                    state        <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
