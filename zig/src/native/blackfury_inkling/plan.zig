const std = @import("std");

pub const model_type = "inkling2_loop";
pub const architecture = "Inkling2LoopForConditionalGeneration";
pub const physical_layers = 24;
pub const execution_visits = 48;

const LoopConfig = struct {
    core_start: u8,
    core_end: u8,
    num_passes: u8,
    gate_rank: u16,
    is_varloop: bool,
};

const TextConfig = struct {
    model_type: []const u8,
    hidden_size: u16,
    intermediate_size: u16,
    num_hidden_layers: u8,
    num_attention_heads: u8,
    num_key_value_heads: u8,
    head_dim: u16,
    d_rel: u8,
    sconv_kernel_size: u8,
    n_routed_experts: u16,
    num_experts_per_tok: u8,
    n_shared_experts: u8,
    local_layer_ids: []const u8,
    sliding_window_size: u16,
    n_layers_per_attn_res_block: u8,
    loop_config: LoopConfig,
};

const Config = struct {
    architectures: []const []const u8,
    model_type: []const u8,
    text_config: TextConfig,
    quantization_config: struct { quant_method: []const u8, quant_algo: []const u8 },
    mtp_config: struct { target_layer_ids: [4]u8 },
};

pub const Visit = struct {
    weight_layer: u8,
    state_slot: u8,
    core_pass: ?u8,
    restart_from_prelude: bool,
    local_attention: bool,
};

pub const Plan = struct {
    visits: [execution_visits]Visit,
    core_start: u8,
    core_end: u8,
    gate_rank: u16,
    hidden_size: u16,
    intermediate_size: u16,
    num_experts: u16,
    sliding_window: u16,
    draft_input_visits: [3]u8,
};

fn visit(layer: u8, slot: usize, pass: ?u8, restart: bool, sliding: [physical_layers]bool) Visit {
    return .{ .weight_layer = layer, .state_slot = @intCast(slot), .core_pass = pass, .restart_from_prelude = restart, .local_attention = sliding[layer] };
}

pub fn parse(allocator: std.mem.Allocator, json: []const u8) !Plan {
    const parsed = try std.json.parseFromSlice(Config, allocator, json, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const cfg = parsed.value;
    const text = cfg.text_config;
    const loop = text.loop_config;
    if (cfg.architectures.len != 1 or !std.mem.eql(u8, cfg.architectures[0], architecture) or
        !std.mem.eql(u8, cfg.model_type, model_type) or !std.mem.eql(u8, text.model_type, "inkling2_loop_text"))
        return error.WrongModelFamily;
    if (loop.is_varloop) return error.VariableLoopUnsupported;
    if (!std.mem.eql(u8, cfg.quantization_config.quant_method, "modelopt") or
        !std.mem.eql(u8, cfg.quantization_config.quant_algo, "NVFP4")) return error.WrongQuantization;
    if (text.num_hidden_layers != physical_layers or text.hidden_size != 2304 or text.intermediate_size != 1152 or
        text.num_attention_heads != 24 or text.num_key_value_heads != 8 or text.head_dim != 128 or text.d_rel != 16 or
        text.sconv_kernel_size != 4 or text.n_routed_experts != 128 or text.num_experts_per_tok != 8 or
        text.n_shared_experts != 0 or text.sliding_window_size != 1024 or text.n_layers_per_attn_res_block != 6 or
        loop.core_start != 6 or loop.core_end != 18 or loop.num_passes != 3 or loop.gate_rank != 64)
        return error.UnsupportedGeometry;

    var sliding: [physical_layers]bool = @splat(false);
    for (text.local_layer_ids) |layer| {
        if (layer >= physical_layers or sliding[layer]) return error.InvalidLocalLayers;
        sliding[layer] = true;
    }
    // The checkpoint groups five sliding layers and one full layer per block.
    for (sliding, 0..) |local, layer| {
        if (local != (layer % 6 != 5)) return error.InvalidLocalLayers;
    }
    const taps = cfg.mtp_config.target_layer_ids;
    if (!std.mem.eql(u8, &taps, &.{ 5, 23, 41, execution_visits })) return error.InvalidDraftTaps;

    var result: Plan = .{
        .visits = undefined,
        .core_start = loop.core_start,
        .core_end = loop.core_end,
        .gate_rank = loop.gate_rank,
        .hidden_size = text.hidden_size,
        .intermediate_size = text.intermediate_size,
        .num_experts = text.n_routed_experts,
        .sliding_window = text.sliding_window_size,
        .draft_input_visits = taps[0..3].*,
    };
    var slot: usize = 0;
    for (0..loop.core_start) |layer| {
        result.visits[slot] = visit(@intCast(layer), slot, null, false, sliding);
        slot += 1;
    }
    for (0..loop.num_passes) |pass| {
        for (loop.core_start..loop.core_end) |layer| {
            result.visits[slot] = visit(@intCast(layer), slot, @intCast(pass), pass != 0 and layer == loop.core_start, sliding);
            slot += 1;
        }
    }
    for (loop.core_end..physical_layers) |layer| {
        result.visits[slot] = visit(@intCast(layer), slot, null, false, sliding);
        slot += 1;
    }
    std.debug.assert(slot == result.visits.len);
    return result;
}
