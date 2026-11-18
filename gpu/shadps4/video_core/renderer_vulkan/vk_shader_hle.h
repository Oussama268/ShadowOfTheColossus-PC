// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/types.h"

namespace AmdGpu {
struct ComputeProgram;
union Regs;
} // namespace AmdGpu

namespace Shader {
struct Info;
}

namespace Vulkan {

class Rasterizer;

/// Attempts to execute a shader using HLE if possible.
bool ExecuteShaderHLE(const Shader::Info& info, const AmdGpu::Regs& regs,
                      const AmdGpu::ComputeProgram& cs_program, Rasterizer& rasterizer);

/// sotc: the guest range a shader with raw pointer reads (uses_dma) can read, for the shaders
/// whose pointer and extent are known from their user data; false for the others (whole DMA
/// sweep). The caller synchronises only that range (BufferCache::SynchronizeDmaRange).
bool KnownDmaRange(const Shader::Info& info, VAddr& address, u64& size);

} // namespace Vulkan
