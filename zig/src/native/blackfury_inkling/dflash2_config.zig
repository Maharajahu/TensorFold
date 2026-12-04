//! Check the published Inkling drafter geometry before selecting the CUDA ABI.
const std = @import("std");

const Checkpoint = struct {
    architectures: []const []const u8,
    dtype: []const u8,
    attention_bias: bool,
    hidden_act: []const u8,
    is_causal: bool,
    hidden_size: u32,
    intermediate_size: u32,
    num_hidden_layers: u32,
    num_target_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    rms_norm_eps: f64,
    use_sliding_window: bool,
    sliding_window: u32,
    layer_types: []const []const u8,
    rope_parameters: struct {
        rope_type: []const u8,
        rope_theta: f64,
    },
    dflash_config: struct {
        block_size: u32,
        conv_group_size: u32,
        conv_kernel_size: u32,
        final_logit_softcapping: f32,
        mask_token_id: u32,
        selector_rank: u32,
        selector_softcap_mode: []const u8,
        selector_top_k: u32,
        target_layer_ids: []const u32,
    },
};

pub fn validate(a: std.mem.Allocator, bytes: []const u8) !void {
    const parsed = try std.json.parseFromSlice(Checkpoint, a, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const c = parsed.value;
    const d = c.dflash_config;
    if (c.architectures.len != 1 or !std.mem.eql(u8, c.architectures[0], "DFlash2DraftModel") or
        !std.mem.eql(u8, c.dtype, "bfloat16") or c.attention_bias or !std.mem.eql(u8, c.hidden_act, "silu") or
        c.is_causal or c.hidden_size != 2304 or c.intermediate_size != 6912 or c.num_hidden_layers != 5 or
        c.num_target_layers != 48 or c.num_attention_heads != 32 or c.num_key_value_heads != 8 or
        c.head_dim != 128 or c.vocab_size != 201024 or c.rms_norm_eps != 1e-6 or !c.use_sliding_window or
        c.sliding_window != 2048 or c.layer_types.len != 5 or
        !std.mem.eql(u8, c.rope_parameters.rope_type, "default") or c.rope_parameters.rope_theta != 10000 or
        d.block_size != 8 or d.conv_kernel_size != 2 or d.conv_group_size != 16 or d.final_logit_softcapping != 30 or
        d.mask_token_id != 200056 or d.selector_rank != 256 or d.selector_top_k != 16 or
        !std.mem.eql(u8, d.selector_softcap_mode, "after_correction") or
        !std.mem.eql(u32, d.target_layer_ids, &.{ 5, 23, 41, 48 })) return error.IncompatibleDFlash2Config;
    for (c.layer_types) |layer| {
        if (!std.mem.eql(u8, layer, "sliding_attention")) return error.IncompatibleDFlash2Config;
    }
}
