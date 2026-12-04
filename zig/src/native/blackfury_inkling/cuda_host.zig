//! The private BLACKFURY Exact CUDA family, using the native server and one lane.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const env = sys.environment;
const api = @import("engine_api");
const lanes = @import("lanes");
const st = @import("core").safetensors;
const plan = @import("plan.zig");
const dflash2_config = @import("dflash2_config.zig");

pub const model_type = plan.model_type;
pub const supported = builtin.os.tag == .windows;
pub const capability: api.Family = .{ .model_type = model_type, .formats = &.{"nvfp4+mxfp8"} };

const default_chunk = 512;
const max_context = 262144;
const d2_masks = 7;
const max_drafts = 15; // Validated target capacity including causal-history continuations.
const dspark_max_drafts = 6; // DSpark also consumes the previous row.
const Allocator = std.mem.Allocator;
const be = lanes.backend;
const Model = opaque {};
const Loader = *const fn (*anyopaque, [*:0]const u8, c_int, [*]const usize, c_int) callconv(.c) ?*const anyopaque;
const Create = *const fn (c_int, c_int, c_int, c_int, *anyopaque, Loader, [*]const c_int, [*]u8, usize) callconv(.c) ?*Model;
const SetSampling = *const fn (*Model, u64, f64, u32, f64, f64) callconv(.c) void;
const Forward = *const fn (*Model, c_int, [*]const u32, c_int, ?*u32, [*]u8, usize) callconv(.c) c_int;
const CachedState = *const fn (*Model, [*]const u32, c_int, c_int, [*]u8, usize) callconv(.c) c_int;
const CacheInit = *const fn (*Model, u64, [*]u8, usize) callconv(.c) c_int;
const Destroy = *const fn (*Model) callconv(.c) void;
const LoadDraft = *const fn (*Model, *anyopaque, Loader, [*]u8, usize) callconv(.c) c_int;
const LoadDFlash2 = *const fn (*Model, *anyopaque, Loader, [*]u8, usize) callconv(.c) c_int;
const Propose = *const fn (*Model, c_int, u32, c_int, [*]u32, [*]u8, usize) callconv(.c) c_int;
const Verify = *const fn (*Model, c_int, [*]const u32, c_int, [*]u32, [*]u8, usize) callconv(.c) c_int;
const Keep = *const fn (*Model, c_int, [*]u8, usize) callconv(.c) c_int;
const ProposeVariable = *const fn (*Model, c_int, u32, c_int, [*]u32, *c_int, [*]u8, usize) callconv(.c) c_int;
const DraftApi = struct { propose: Propose, propose_variable: ?ProposeVariable, verify: Verify, keep: Keep };

fn tensorBytes(ctx: *anyopaque, name: [*:0]const u8, ty: c_int, shape: [*]const usize, rank: c_int) callconv(.c) ?*const anyopaque {
    const file: *const st.File = @ptrCast(@alignCast(ctx));
    const tensor = file.get(std.mem.span(name)) orelse return null;
    const dtype: st.DType = switch (ty) {
        0 => .bf16,
        1 => .f32,
        2 => .u8,
        3 => .f8_e4m3,
        4 => .i32,
        else => return null,
    };
    if (tensor.dtype != dtype or tensor.rank != rank or
        !std.mem.eql(usize, tensor.shape[0..tensor.rank], shape[0..tensor.rank]))
        return null;
    return @ptrCast(tensor.bytes.ptr);
}

const Host = struct {
    gpa: Allocator,
    lib: sys.DynLib,
    model: *Model,
    chunk: u32,
    forward: Forward,
    set_sampling: SetSampling,
    destroy: Destroy,
    draft_api: ?DraftApi,
    config: lanes.Config,
    clock: be.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    owner: ?*lanes.Stream = null,
    at: usize = 0,
    next: ?u32 = null,
    staged: usize = 0,
    proposals: [max_drafts]u32 = undefined,
    held_count: usize = 0,
    // Keep append-only global KV below the checkpoint and save overwriteable state separately.
    cache_op: ?CachedState = null,
    cache_ids: []u32 = &.{},
    cache_len: usize = 0,
    cache_next: ?u32 = null,
    cache_sampling: ?api.Sampling = null,

    fn checkpoint(h: *Host, ids: []const u32, restore: bool) !void {
        var detail: [768]u8 = @splat(0);
        if (h.cache_op.?(h.model, ids.ptr, @intCast(ids.len), @intFromBool(restore), &detail, detail.len) != 0) {
            h.cache_len = 0;
            std.log.err("Inkling prompt checkpoint: {s}", .{std.mem.sliceTo(&detail, 0)});
            return error.InklingPromptCheckpoint;
        }
    }

    fn self(ptr: *anyopaque) *Host {
        return @ptrCast(@alignCast(ptr));
    }
    fn halt(ptr: *anyopaque, reason: []const u8) void {
        self(ptr).host.halt(reason);
    }
    fn close(ptr: *anyopaque) void {
        const h = self(ptr);
        h.host.stop();
        h.core.deinit();
        h.config.deinit(h.gpa);
        h.gpa.free(h.cache_ids);
        h.destroy(h.model);
        h.lib.close();
        h.gpa.destroy(h);
    }
    fn run(h: *Host, tokens: []const u32, output: bool) !void {
        try h.keepPrefix(h.staged);
        var detail: [768]u8 = @splat(0);
        var token: u32 = 0;
        if (h.forward(h.model, @intCast(h.at), tokens.ptr, @intCast(tokens.len), if (output) &token else null, &detail, detail.len) != 0) {
            std.log.err("BLACKFURY Exact Inkling at token {d}: {s}", .{ h.at, std.mem.sliceTo(&detail, 0) });
            return error.InklingCudaForward;
        }
        h.at += tokens.len;
        h.next = if (output) token else null;
    }
    fn prefillStep(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
        const h = self(ptr);
        if (s.isCancelled()) return error.Cancelled;
        if (s.images.len != 0) return error.InklingTextOnly;
        const prompt = s.prompt();
        if (prompt.len == 0) return error.EmptyPrompt;
        const step: usize = h.chunk;
        if (h.owner == null) {
            // Set once for each stream, including greedy streams following a sampled request.
            if (s.sampling) |sampling| {
                h.set_sampling(h.model, sampling.seed, sampling.temperature, sampling.top_k, sampling.top_p, sampling.min_p);
            } else {
                h.set_sampling(h.model, 0, 0, 0, 1, 0);
            }
            h.owner = s;
            h.at = 0;
            h.next = null;
            const saved = h.cache_len;
            const same_short = saved == prompt.len and h.cache_next != null and std.meta.eql(h.cache_sampling, s.sampling);
            if (saved > 0 and (same_short or (saved < prompt.len and h.cache_next == null)) and
                std.mem.eql(u32, h.cache_ids[0..saved], prompt[0..saved]))
            {
                try h.checkpoint(prompt[0..saved], true);
                h.at = saved;
                s.fill_at.store(@intCast(saved), .monotonic);
                if (same_short) {
                    h.next = h.cache_next;
                    s.cached = @intCast(saved);
                    return true;
                }
            } else h.cache_len = 0;
            s.cached = @intCast(h.at);
            s.reuse_failed = s.reuse.saved != null;
        }
        if (h.owner != s) return error.NoFreeSlot;
        if (h.at >= prompt.len) return error.PositionMismatch;
        const cap = if (max_rows == 0) h.chunk else @min(h.chunk, max_rows);
        const end = @min(h.at + cap, prompt.len);
        const done = end == prompt.len;
        try h.run(prompt[h.at..end], done);
        // Checkpoint at the final block boundary and cache the first token for a sampler-matched short prompt.
        if (h.cache_op != null and ((done and prompt.len <= step and end < h.cache_ids.len) or
            (!done and end % step == 0 and prompt.len - end <= step)))
        {
            h.cache_len = 0;
            try h.checkpoint(prompt[0..end], false);
            @memcpy(h.cache_ids[0..end], prompt[0..end]);
            h.cache_next = if (done) h.next else null;
            h.cache_sampling = s.sampling;
            h.cache_len = end;
        }
        s.fill_at.store(@intCast(end), .monotonic);
        return done;
    }
    fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        while (!try prefillStep(ptr, s, self(ptr).chunk)) {}
    }
    fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
        const h = self(ptr);
        if (h.owner != s or pos != h.at) return error.PositionMismatch;
        return h.next orelse error.NoSuchToken;
    }
    fn read(_: *anyopaque, handle: u64) anyerror!u32 {
        return std.math.cast(u32, handle) orelse error.NoSuchToken;
    }
    fn queue(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, pos: u64) anyerror!u64 {
        const h = self(ptr);
        if (h.owner != s or pos != h.at + 1) return error.PositionMismatch;
        const t = switch (feed) {
            .value => |token| token,
            .handle => |handle| try read(ptr, handle),
        };
        try h.run(&.{t}, true);
        return h.next.?;
    }
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        if (windows.len != 1 or windows[0].rows() > max_drafts + 1 or windows[0].masks.len != 0 or
            windows[0].parents != null) return error.InklingGreedyOnly;
        const h = self(ptr);
        const w = windows[0];
        const n = w.rows();
        if (n == 1) {
            out[0].sampled[0] = @intCast(try queue(ptr, w.stream, .{ .value = w.pending }, w.positions[0]));
            return;
        }
        const d = h.draft_api orelse return error.NoDraftHead;
        if (h.owner != w.stream or w.held > h.held_count) return error.PositionMismatch;
        try h.keepPrefix(h.staged);
        for (w.positions, 0..) |pos, i| if (pos != h.at + i + 1) return error.PositionMismatch;
        var tokens: [max_drafts + 1]u32 = undefined;
        tokens[0] = w.pending;
        if (w.held > 0) {
            @memcpy(tokens[1..n], h.proposals[0..w.held]);
        } else {
            @memcpy(tokens[1..n], w.tokens);
        }
        var detail: [768]u8 = @splat(0);
        if (d.verify(h.model, @intCast(h.at), &tokens, @intCast(n), out[0].sampled.ptr, &detail, detail.len) != 0) {
            std.log.err("BLACKFURY Exact Inkling verify at token {d}: {s}", .{ h.at, std.mem.sliceTo(&detail, 0) });
            return error.InklingCudaVerify;
        }
        @memcpy(out[0].drafts[0 .. n - 1], tokens[1..n]);
        h.staged = n;
        h.at += n;
    }
    fn keepPrefix(h: *Host, count: usize) !void {
        if (h.staged == 0 and count <= 1) return;
        if (count == 0 or count > h.staged) return error.InvalidInklingPath;
        var detail: [768]u8 = @splat(0);
        if (h.draft_api.?.keep(h.model, @intCast(count), &detail, detail.len) != 0) {
            std.log.err("BLACKFURY Exact Inkling commit: {s}", .{std.mem.sliceTo(&detail, 0)});
            return error.InklingCudaCommit;
        }
        h.at -= h.staged - count;
        h.staged = 0;
    }
    fn keep(ptr: *anyopaque, _: []const be.Window, paths: []const []const u32) anyerror!void {
        if (paths.len != 1 or paths[0].len == 0) return error.InvalidInklingPath;
        for (paths[0], 0..) |row, i| if (row != i) return error.InvalidInklingPath;
        try self(ptr).keepPrefix(paths[0].len);
    }
    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const h = self(ptr);
        for (requests) |r| {
            if (h.owner != r.stream) return error.PositionMismatch;
            try h.keepPrefix(h.staged);
            h.held_count = 0;
            r.stream.proposal_depth = 0;
            if (r.depth == 0) continue;
            const d = h.draft_api orelse return error.NoDraftHead;
            if (r.position != h.at + 1 or r.depth > max_drafts or r.lanes != null)
                return error.PositionMismatch;
            const pending = if (r.first) |first_feed| switch (first_feed) {
                .handle => |handle| try read(ptr, handle),
                .value => |token| token,
            } else r.follow[r.follow.len - 1];
            var detail: [768]u8 = @splat(0);
            const requested: c_int = @intCast(r.depth);
            var actual = requested;
            const status = if (d.propose_variable) |propose|
                propose(h.model, @intCast(h.at), pending, requested, &h.proposals, &actual, &detail, detail.len)
            else
                d.propose(h.model, @intCast(h.at), pending, requested, &h.proposals, &detail, detail.len);
            if (status != 0) {
                std.log.err("BLACKFURY Exact Inkling proposer at token {d}: {s}", .{ h.at, std.mem.sliceTo(&detail, 0) });
                return error.InklingCudaDraft;
            }
            if (actual < 1 or actual > requested) return error.InvalidInklingDraftDepth;
            h.held_count = @intCast(actual);
            r.stream.proposal_depth = @intCast(actual);
        }
    }
    fn held(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const h = self(ptr);
        if (h.owner != s or out.len > h.held_count) return error.PositionMismatch;
        @memcpy(out, h.proposals[0..out.len]);
    }
    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const h = self(ptr);
        if (h.owner == s) {
            h.owner = null;
            h.at = 0;
            h.next = null;
            h.staged = 0;
            h.held_count = 0;
        }
    }
    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .prefill_step = prefillStep,
        .first = first,
        .read = read,
        .queue = queue,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .held = held,
        .variable_draft_depth = true,
        .release = release,
        .reports_fill = true,
    };
};

fn validateDFlash2Config(a: Allocator, io: std.Io, dir: []const u8) !void {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(bytes);
    try dflash2_config.validate(a, bytes);
}

fn loadExternalDraft(a: Allocator, gpa: Allocator, io: std.Io, lib: *sys.DynLib, model: *Model, dir: []const u8, detail: []u8) !void {
    const load = lib.lookup(LoadDFlash2, "tf_inkling_mini_load_inkling_dflash2_v1") orelse return error.RequiresDFlash2KernelBuild;
    const path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    defer a.free(path);
    var drafter = try st.File.open(gpa, io, path);
    defer drafter.close(io);
    if (load(model, &drafter, tensorBytes, detail.ptr, detail.len) != 0) return error.DFlash2WeightLoadFailed;
}

pub fn selected(o: api.Open) bool {
    return supported and std.mem.eql(u8, o.model_type, model_type) and std.mem.eql(u8, sys.getenv("BF_INKLING_RELEASE_ROUTE") orelse "", "1");
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (comptime !supported) {
        problem.* = "this BLACKFURY Exact Inkling port is built for Windows CUDA on SM120";
        return null;
    }
    var common = o;
    common.mtp_drafts = null; // This backend validates the seven trained DFlash2 masks below.
    if (@import("../cuda_refusal.zig").backend(common)) |why| {
        problem.* = why;
        return null;
    }
    const context = o.context orelse max_context;
    if (context < 1 or context > max_context) {
        problem.* = "BLACKFURY Exact Inkling supports up to 262144 context tokens";
        return null;
    }
    if (o.tp != 1 or (o.lanes_fixed and o.lanes != 1) or o.vision != null or o.record != null or
        o.mtp_confidence != null or o.recall or o.learn != null or o.slide or
        o.prompt_int8 or o.ssd_experts_gib != null or o.precision != null)
    {
        problem.* = "BLACKFURY Exact Inkling requires one text lane, BF16 or FP8 KV, compressed checkpoint weights and text-only requests";
        return null;
    }
    const depth: u32 = if (o.drafts) o.mtp_drafts orelse 3 else 0;
    if (o.drafter) |dir| {
        if (depth == 0 or depth > d2_masks or o.drafter_bits != 0) {
            problem.* = "Inkling DFlash2 uses BF16 (--drafter-bits 0) and --mtp-drafts 1 through 7";
            return null;
        }
        validateDFlash2Config(a, io, dir) catch |err| {
            problem.* = try std.fmt.allocPrint(a, "Inkling DFlash2 config rejected ({s})", .{@errorName(err)});
            return null;
        };
    }
    if (o.drafter == null and depth > dspark_max_drafts) {
        problem.* = "Inkling DSpark supports --mtp-drafts from 0 through 6";
        return null;
    }
    const config_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    const json = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(1 << 20));
    const schedule = plan.parse(a, json) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "Inkling 2 Mini config rejected ({s})", .{@errorName(err)});
        return null;
    };
    const path = try std.fs.path.join(a, &.{ o.dir, "model-00001-of-00001.safetensors" });
    var file = try st.File.openPrefix(gpa, io, path, "model.llm.");
    defer file.close(io);
    const exe = try std.process.executablePathAlloc(io, a);
    const library_path = try std.fs.path.join(a, &.{ std.fs.path.dirname(exe).?, "blackfury-inkling-kernels.dll" });
    var lib = sys.DynLib.openRestricted(library_path) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot load {s} ({s})", .{ library_path, @errorName(err) });
        return null;
    };
    errdefer lib.close();
    const create = lib.lookup(Create, "tf_inkling_mini_open_v2") orelse return error.BadInklingKernelLibrary;
    const forward = lib.lookup(Forward, "tf_inkling_mini_forward") orelse return error.BadInklingKernelLibrary;
    const destroy = lib.lookup(Destroy, "tf_inkling_mini_close") orelse return error.BadInklingKernelLibrary;
    var visits: [plan.execution_visits * 2]c_int = undefined;
    for (schedule.visits, 0..) |v, i| {
        visits[i * 2] = v.weight_layer;
        visits[i * 2 + 1] = if (v.core_pass) |p| p else -1;
    }
    var detail: [768]u8 = @splat(0);
    const chunk = if (env.rawText("TENSORFOLD_PREFILL_TOKENS")) |v| std.fmt.parseInt(u32, v, 10) catch 0 else default_chunk;
    if (chunk < 64 or chunk > 16384 or chunk % 64 != 0) {
        problem.* = "Inkling TENSORFOLD_PREFILL_TOKENS must be a multiple of 64 between 64 and 16384";
        lib.close();
        return null;
    }
    const model = create(@intCast(o.device orelse 0), @intCast(context), @intFromBool(o.kv8), @intCast(chunk), &file, tensorBytes, &visits, &detail, detail.len) orelse {
        problem.* = try std.fmt.allocPrint(a, "BLACKFURY Exact Inkling load failed ({s})", .{std.mem.sliceTo(&detail, 0)});
        lib.close();
        return null;
    };
    errdefer destroy(model);
    const draft_api: ?DraftApi = if (depth > 0) blk: {
        const loaded: DraftApi = .{
            .propose = lib.lookup(Propose, "tf_inkling_mini_propose") orelse return error.BadInklingKernelLibrary,
            .propose_variable = lib.lookup(ProposeVariable, "tf_inkling_mini_propose_variable"),
            .verify = lib.lookup(Verify, "tf_inkling_mini_verify") orelse return error.BadInklingKernelLibrary,
            .keep = lib.lookup(Keep, "tf_inkling_mini_keep") orelse return error.BadInklingKernelLibrary,
        };
        if (o.drafter) |dir| {
            loadExternalDraft(a, gpa, io, &lib, model, dir, &detail) catch |err| {
                problem.* = try std.fmt.allocPrint(a, "Inkling external DFlash2 load failed ({s}) {s}", .{ @errorName(err), std.mem.sliceTo(&detail, 0) });
                destroy(model);
                lib.close();
                return null;
            };
        } else {
            const load_draft = lib.lookup(LoadDraft, "tf_inkling_mini_load_draft") orelse return error.BadInklingKernelLibrary;
            const draft_path = try std.fs.path.join(a, &.{ o.dir, "mtp.safetensors" });
            var draft_file = try st.File.open(gpa, io, draft_path);
            defer draft_file.close(io);
            if (load_draft(model, &draft_file, tensorBytes, &detail, detail.len) != 0) {
                problem.* = try std.fmt.allocPrint(a, "BLACKFURY Exact DSpark load failed ({s})", .{std.mem.sliceTo(&detail, 0)});
                destroy(model);
                lib.close();
                return null;
            }
        }
        break :blk loaded;
    } else null;
    if (o.drafter != null) std.log.info("BLACKFURY Inkling DFlash2 loaded (BF16, draft depth {d})", .{depth});
    const cache_gib = o.prompt_cache_gib orelse 0;
    if (!std.math.isFinite(cache_gib) or cache_gib < 0 or cache_gib > 1024) return error.InvalidPromptCacheSize;
    const cache_op: ?CachedState = if (cache_gib > 0) blk: {
        if (o.drafter == null or !o.kv8) return error.InklingPromptCacheRequiresD2FP8;
        const init = lib.lookup(CacheInit, "bf_inkling_cache_init") orelse return error.BadInklingKernelLibrary;
        const op = lib.lookup(CachedState, "bf_inkling_cache_state") orelse return error.BadInklingKernelLibrary;
        if (init(model, @intFromFloat(cache_gib * 1073741824.0), &detail, detail.len) != 0) {
            problem.* = try std.fmt.allocPrint(a, "Inkling prompt cache: {s}", .{std.mem.sliceTo(&detail, 0)});
            return error.InklingPromptCacheInit;
        }
        break :blk op;
    } else null;
    const cache_ids: []u32 = if (cache_op != null) try gpa.alloc(u32, @intCast(context)) else &.{};
    errdefer gpa.free(cache_ids);
    var target_depth = depth;
    if (sys.getenv("BF_WIDE_CHAIN")) |value| {
        if (std.mem.eql(u8, value, "1")) {
            if (o.drafter == null or depth != d2_masks) return error.InvalidInklingWideConfiguration;
            const capacity = lib.lookup(*const fn () callconv(.c) c_int, "bf_inkling_wide_capacity") orelse return error.BadInklingKernelLibrary;
            if (capacity() != max_drafts + 1) return error.InvalidInklingWideConfiguration;
            target_depth = max_drafts;
            std.log.info("BLACKFURY Inkling D2: {d} trained masks, up to {d} causal-history tokens, {d} target rows", .{ depth, target_depth - depth, target_depth + 1 });
        }
    }
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    var costs: [max_drafts]lanes.config.Cost = undefined;
    var cost_count: usize = 0;
    const prices = if (o.drafter != null) env.rawText("TF_INKLING_DFLASH2_WINDOW_MS") else env.rawText("TF_INKLING_DSPARK_WINDOW_MS");
    if (prices) |s| {
        var it = std.mem.splitScalar(u8, s, ',');
        while (it.next()) |field| {
            const ms = std.fmt.parseFloat(f64, field) catch return error.InvalidInklingWindowCosts;
            if (!std.math.isFinite(ms) or ms <= 0 or cost_count == costs.len) return error.InvalidInklingWindowCosts;
            costs[cost_count] = .{ .width = @intCast(cost_count + 2), .ms = ms };
            cost_count += 1;
        }
    }
    if (o.drafter != null and cost_count != 0)
        std.log.info("Inkling DFlash2 initialized {d} window costs for adaptive depth", .{cost_count});
    h.* = .{
        .gpa = gpa,
        .lib = lib,
        .model = model,
        .chunk = chunk,
        .forward = forward,
        .cache_op = cache_op,
        .cache_ids = cache_ids,
        .set_sampling = lib.lookup(SetSampling, "tf_inkling_mini_set_sampling") orelse return error.BadInklingKernelLibrary,
        .destroy = destroy,
        .draft_api = draft_api,
        .config = try lanes.Config.init(gpa, .{
            .copy_drafts = false,
            .lone_copies = false,
            .max_streams = 1,
            .mtp = draft_api != null,
            .speculate = draft_api != null,
            .speculate_early = false,
            .exact_width = target_depth + 1,
            .drafts = target_depth,
            .window_costs = costs[0..cost_count],
        }, target_depth + 1, target_depth),
        .clock = .{ .io = io },
        .core = undefined,
        .host = undefined,
    };
    errdefer h.config.deinit(gpa);
    if (o.drafter != null) {
        if ((try env.value(bool, "TF_INKLING_GRAPH", env.rawText("TF_INKLING_GRAPH"), false)) and (try env.value(bool, "TF_INKLING_D2_PRICE_REPLAY", env.rawText("TF_INKLING_D2_PRICE_REPLAY"), false)))
            h.config.k.graph_startup_rounds = 2;
        h.config.k.fixed_probe_depth = (try env.value(bool, "TF_INKLING_D2_FIXED_PROBE_DEPTH", env.rawText("TF_INKLING_D2_FIXED_PROBE_DEPTH"), false));
    }
    h.core = lanes.Engine.init(gpa, &h.config, .{
        .ptr = h,
        .vtable = &Host.vtable,
        .first_before_draft = draft_api != null,
    }, h.clock.clock());
    errdefer h.core.deinit();
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .name = "blackfury-exact-v1.0.6-inkling2-mini",
        .lanes = 1,
        .context_window = @intCast(context),
        .prefill_step = chunk,
        .plain_only = draft_api == null,
        .draft_sources = if (o.drafter) |dir| .{
            .drafter = .{ .kind = "DFlash2", .name = o.drafter_name orelse dir },
        } else .{ .mtp = draft_api != null },
        .greedy_only = false,
        .thinking_budget = true,
    });
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .halt = Host.halt, .ctx = h };
}
