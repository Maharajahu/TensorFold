//! Build the Windows SM120a Inkling release kernel from its CUDA translation units.
const std = @import("std");
const src = "zig/kernels/cuda/inkling2/blackfury/";

pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, native_nvcc: ?[]const u8, step: *std.Build.Step) void {
    const cutlass = b.option([]const u8, "inkling-blackfury-cutlass", "CUTLASS source root for BLACKFURY Inkling on Windows SM120a") orelse return;
    const compiler = b.option([]const u8, "inkling-blackfury-nvcc", "CUDA compiler for the BLACKFURY module") orelse native_nvcc orelse "nvcc";
    if (target.result.os.tag != .windows or b.graph.host.result.os.tag != .windows or target.result.cpu.arch != .x86_64) {
        step.dependOn(&b.addFail("BLACKFURY Inkling requires an x86_64 Windows host and target").step);
        return;
    }
    const version = b.addSystemCommand(&.{ compiler, "--version" });
    version.has_side_effects = true;
    const stamp = version.captureStdOut(.{});
    var objects: [3]std.Build.LazyPath = undefined;
    for (&objects, 0..) |*object, index| {
        const cc = b.addSystemCommand(&.{ compiler, "-c", "-std=c++17", "-O3", "-gencode=arch=compute_120a,code=sm_120a" });
        cc.addFileInput(stamp);
        if (index < 2) {
            cc.addArgs(&.{ "--expt-relaxed-constexpr", "--extended-lambda", "-Xcompiler=/MD,/Zc:preprocessor,/bigobj,/O2", b.fmt("-DGROUP_PING={d}", .{index}) });
            cc.addDirectoryArg2(b.graph.cwdRelativePath(b.pathJoin(&.{ cutlass, "include" })), .{ .prefix = "-I" });
            cc.addDirectoryArg2(b.graph.cwdRelativePath(b.pathJoin(&.{ cutlass, "tools", "util", "include" })), .{ .prefix = "-I" });
            cc.addFileArg(b.path(src ++ "grouped_operator.cu"));
        } else {
            cc.addArgs(&.{
                "-lineinfo",                    "-Xcompiler=/MD,/O2,/Zc:preprocessor", "-DTF_NATIVE_FP_DECODE=1",
                "-DTF_INKLING_VERIFY_TUNING=1", "-DTF_OPT_PREFILL=5",                  "-DTF_OPT_PREFILL_BF16_DOWN=1",
                "-DTF_OPT_ATTN_DECODE=1",       "-DTF_OPT_ATTN_PREFILL=1",             "-DTF_OPT_KV_MIRROR=1",
                "-DTF_OPT_DSP_RNN=1",           "-DTF_OPT_PICK=1",                     "-DTF_OPT_MIX=2",
                "-DTF_OPT_BANK=1",              "-DTF_INKLING_DFLASH2=1",
            });
            cc.addDirectoryArg2(b.path(src), .{ .prefix = "-I" });
            cc.addFileArg(b.path(src ++ "model.cu"));
        }
        cc.addArgs(&.{ "-MD", "-MF" });
        _ = cc.addDepFileOutputArg2(b.fmt("inkling-{d}.d", .{index}), .{});
        cc.addArg("-o");
        object.* = cc.addOutputFileArg(b.fmt("inkling-{d}.obj", .{index}));
    }
    const link = b.addSystemCommand(&.{ compiler, "-shared", "-Xcompiler=/MD", "-gencode=arch=compute_120a,code=sm_120a" });
    link.addFileArg(objects[2]);
    link.addFileArg(objects[0]);
    link.addFileArg(objects[1]);
    link.addArgs(&.{ "-lcublas", "-lcublasLt", "-o" });
    const dll = link.addOutputFileArg("blackfury-inkling-kernels.dll");
    step.dependOn(&b.addInstallFile(dll, "native/bin/blackfury-inkling-kernels.dll").step);
}
