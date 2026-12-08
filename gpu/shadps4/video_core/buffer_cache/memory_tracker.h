// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <deque>
#include <vector>

#include "common/alignment.h"
#include "common/types.h"
#include "video_core/buffer_cache/region_manager.h"
#include "video_core/sotc_stats.h"

namespace VideoCore {

class MemoryTracker {
public:
    static constexpr u64 MAX_CPU_PAGE_BITS = 40;
    static constexpr u64 NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
    static constexpr u64 MANAGER_POOL_SIZE = 32;

public:
    explicit MemoryTracker(PageManager& tracker_)
        : tracker{&tracker_}, readbacks_mode{EmulatorSettings.GetReadbacksMode()} {}
    ~MemoryTracker() = default;

    /// Returns true if a region has been modified from the GPU
    bool IsRegionGpuModified(VAddr cpu_addr, u64 size) noexcept {
        return IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            return manager->template IsRegionModified<Type::GPU>(offset, size);
        });
    }

    /// Returns true if a region has been modified from the CPU
    bool IsRegionCpuModified(VAddr cpu_addr, u64 size) noexcept {
        return IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            return manager->template IsRegionModified<Type::CPU>(offset, size);
        });
    }

    /// sotc: BB_READBACKS (GpuReadbacksMode)
    u32 ReadbacksMode() const noexcept {
        return readbacks_mode;
    }

    /// sotc: number of GPU-modified pages in a region (statistics only, SOTC_RB_NARROW)
    u64 CountGpuModifiedPages(VAddr cpu_addr, u64 size) noexcept {
        u64 pages = 0;
        IteratePages(cpu_addr, size, [&pages](RegionManager* manager, u64 offset, u64 size) {
            pages += manager->CountGpuModifiedPages(offset, size);
        });
        return pages;
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr cpu_addr, u64 size, bool is_write) noexcept {
        IteratePages(cpu_addr, size, [is_write](RegionManager* manager, u64 offset, u64 size) {
            if (is_write) {
                manager->template ChangeRegionState<StateOp::Set, StateOp::Clear>(offset, size);
            } else {
                manager->template ChangeRegionState<StateOp::None, StateOp::Clear>(offset, size);
            }
        });
    }

    /// sotc: after a write fault, also marks the following pages (up to size bytes from
    /// cpu_addr, page aligned) CPU-modified, which unprotects them, as long as they hold no GPU
    /// data and are still tracked. SotC copies large blocks with memcpy every frame: one fault
    /// per page otherwise. A page marked but not written only costs an upload.
    void MarkAheadAsCpuModified(VAddr cpu_addr, u64 size) noexcept {
        IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            const auto bounds = manager->GetBounds(offset, size);
            manager->Lock(bounds);
            const u64 run = manager->CountCleanRunLocked(offset, size);
            if (run != 0) {
                manager->template ChangeRegionState<StateOp::Set, StateOp::None, false>(offset,
                                                                                        run);
            }
            manager->Unlock(bounds);
            return run < size;
        });
        // sotc: after the marks, not before: a reused bind that read the epoch in between must
        // not keep a stale view (SOTC_FAST_BIND review, 24 Oct).
        SotcStats::mem_epoch.fetch_add(1, std::memory_order_release);
    }

    /// sotc: calls write(address, size) for the runs of [cpu_addr, cpu_addr + size) whose pages
    /// are not CPU-modified, with their region's lock held. Those pages are write-protected, so
    /// a guest write to them faults into InvalidateRegion and waits for this lock: the guest's
    /// bytes land after the written ones, never under them (hot readbacks; checking first and
    /// writing after the lock was released could overwrite a write made in between). Untracked
    /// pages are written. Returns the bytes skipped.
    template <typename Func>
    u64 WriteUnlessCpuModified(VAddr cpu_addr, u64 size, Func&& write) {
        u64 skipped = 0;
        u64 page_index = cpu_addr >> HIGHER_PAGE_BITS;
        u64 offset = cpu_addr & HIGHER_PAGE_MASK;
        for (u64 remaining = size; remaining > 0; ++page_index, offset = 0) {
            const u64 len = std::min(HIGHER_PAGE_SIZE - offset, remaining);
            const VAddr base = page_index << HIGHER_PAGE_BITS;
            remaining -= len;
            RegionManager* manager = top_tier[page_index];
            if (!manager) {
                write(base + offset, len);
                continue;
            }
            const auto bounds = manager->GetBounds(offset, len);
            manager->Lock(bounds);
            const u64 end = offset + len;
            u64 run = offset;
            for (u64 page = offset; page < end;) {
                const u64 next = std::min((page & ~(BYTES_PER_PAGE - 1)) + BYTES_PER_PAGE, end);
                if (manager->template IsRegionModified<Type::CPU>(page, next - page)) {
                    if (page > run) {
                        write(base + run, page - run);
                    }
                    run = next;
                    skipped += next - page;
                }
                page = next;
            }
            if (end > run) {
                write(base + run, end - run);
            }
            manager->Unlock(bounds);
        }
        return skipped;
    }

    /// Mark region as modified from the CPU
    void MarkRegionAsCpuModified(VAddr cpu_addr, u64 size) noexcept {
        SotcStats::mem_epoch.fetch_add(1, std::memory_order_relaxed); // reused binds
        IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            manager->template ChangeRegionState<StateOp::Set, StateOp::None>(offset, size);
        });
        SotcStats::mem_epoch.fetch_add(1, std::memory_order_release); // after the marks
    }

    /// sotc: pre-invalidates clean pages in a bulk C-runtime write without touching GPU-modified
    /// pages or allocating trackers for untouched 16 MiB regions (a range with no region yet is
    /// not write-protected by this tracker). From ludoviciphilip's fork (commit 2e8d8b19).
    bool MarkCleanRangeAsCpuModified(VAddr cpu_addr, u64 size) noexcept {
        if (size == 0) {
            return false;
        }
        bool any = false;
        IteratePages(cpu_addr, size, [&any](RegionManager* manager, u64 offset, u64 seg_size) {
            any |= manager->MarkCleanRangeAsCpuModified(offset, seg_size);
        });
        if (any) {
            SotcStats::mem_epoch.fetch_add(1, std::memory_order_release);
        }
        return any;
    }

    /// Removes all protection from a page and ensures GPU data has been flushed if requested
    /// sotc: guest_fault (a guest thread's write fault) feeds the repeat-fault grace; when
    /// `write_ahead` > 0 and no GPU data needs flushing in a single region, extends the unprotect
    /// into consecutive clean pages (forward, or backward when `backward` is true) so fault +
    /// write-ahead share one lock and one mprotect().
    /// Otherwise (GPU data to flush, a range over two regions, a run cut by the region's end)
    /// MarkAheadAsCpuModified follows as it did, forward only. From ludoviciphilip's fork
    /// (commits 9cfcdf25, 2e8d8b19); SOTC_FUSE_WRITE_AHEAD=0 makes the callers pass write_ahead 0.
    /// sotc: `backward` is only the caller's guess (one fault below the thread's previous one),
    /// and it is believed only when the page just above the fault is not clean: a copy going
    /// down has just written that page, while the head of a new forward copy or a block at a
    /// lower address has a clean one above. A wrong guess must never cost the forward
    /// write-ahead (one more fault) nor mark the clean pages below (an upload each). At the
    /// region's end the page above is not known here: backward if there are clean pages below,
    /// otherwise forward into the next region (nothing to mark there after a real downward copy).
    void InvalidateRegion(VAddr cpu_addr, u64 size, auto&& on_flush, bool guest_fault = false,
                          u64 write_ahead = 0, bool backward = false) noexcept {
        SotcStats::mem_epoch.fetch_add(1, std::memory_order_relaxed); // reused binds
        if (readbacks_mode == GpuReadbacksMode::Disabled && write_ahead == 0) {
            return MarkRegionAsCpuModified(cpu_addr, size);
        }
        bool should_flush = false;
        const bool single_region =
            size > 0 &&
            ((cpu_addr + size - 1) >> HIGHER_PAGE_BITS) == (cpu_addr >> HIGHER_PAGE_BITS);
        VAddr spill_addr = 0;
        u64 spill_bytes = 0;
        // sotc: the page above the fault is known to be written (see above): no forward marks.
        bool above_written = false;
        const auto check_modified = [this](RegionManager* manager, u64 offset, u64 len) {
            return readbacks_mode != GpuReadbacksMode::Disabled &&
                   manager->template IsRegionModified<Type::GPU>(offset, len);
        };
        IteratePages(cpu_addr, size,
                     [&should_flush, guest_fault, write_ahead, backward, single_region, &spill_addr,
                      &spill_bytes, &above_written,
                      &check_modified](RegionManager* manager, u64 offset, u64 seg_size) {
                         const auto bounds = manager->GetBounds(offset, seg_size);
                         manager->Lock(bounds);
                         if (guest_fault) {
                             manager->NoteGuestWriteFaultLocked(offset);
                         }
                         const bool modified = check_modified(manager, offset, seg_size);
                         // sotc: CountCleanRunLocked is also 0 at the region's end, where it
                         // says nothing about the page above: asked only below the end.
                         const u64 fault_end = Common::AlignUp(offset + seg_size, BYTES_PER_PAGE);
                         const bool at_region_end = fault_end >= HIGHER_PAGE_SIZE;
                         if (backward && write_ahead > 0 && single_region && !at_region_end) {
                             above_written =
                                 manager->CountCleanRunLocked(fault_end, BYTES_PER_PAGE) == 0;
                         }
                         if (!modified) {
                             u64 mark_offset = offset;
                             u64 mark_size = seg_size;
                             if (write_ahead > 0 && single_region) {
                                 const u64 page_start = Common::AlignDown(offset, BYTES_PER_PAGE);
                                 const u64 next_off = fault_end;
                                 const u64 back_run =
                                     backward && (above_written || at_region_end)
                                         ? manager->CountCleanRunBackwardLocked(page_start,
                                                                                write_ahead)
                                         : 0;
                                 if (back_run > 0) {
                                     mark_offset = page_start - back_run;
                                     mark_size = next_off - mark_offset;
                                 } else {
                                     // sotc: also the wrong guesses and a backward run of
                                     // nothing: the forward run as without `backward`.
                                     const u64 run =
                                         manager->CountCleanRunLocked(next_off, write_ahead);
                                     if (run > 0) {
                                         mark_offset = page_start;
                                         mark_size = (next_off + run) - page_start;
                                     }
                                     if (next_off + run == HIGHER_PAGE_SIZE && run < write_ahead) {
                                         spill_addr = manager->CpuAddress() + HIGHER_PAGE_SIZE;
                                         spill_bytes = write_ahead - run;
                                     }
                                 }
                             }
                             manager->template ChangeRegionState<StateOp::Set, StateOp::None,
                                                                 false>(mark_offset, mark_size);
                         }
                         should_flush |= modified;
                         manager->Unlock(bounds);
                     });
        if (should_flush) {
            on_flush();
            // sotc: the same decision as the fused path, not `backward` alone.
            if (write_ahead > 0 && !above_written) {
                MarkAheadAsCpuModified(Common::AlignUp(cpu_addr + size, BYTES_PER_PAGE),
                                       write_ahead);
            }
        } else if (spill_bytes > 0) {
            MarkAheadAsCpuModified(spill_addr, spill_bytes);
        } else if (!single_region && write_ahead > 0) {
            // sotc: a range over two regions has no backward path at all: forward, which marks
            // nothing above a real downward copy (those pages are written already).
            MarkAheadAsCpuModified(Common::AlignUp(cpu_addr + size, BYTES_PER_PAGE), write_ahead);
        }
    }

    /// sotc: BbToggle::BufferBindMemo. The CPU-bit generation (RegionManager::CpuGenSum) of the
    /// words a range covers, remembered by a bind that found no CPU-modified page in it.
    static constexpr u64 MemoMaxWords = 16; // larger ranges are not remembered

    /// Reads the key of [cpu_addr, cpu_addr + size): false when the range spans two regions,
    /// covers more than MemoMaxWords words or lies in no region yet. Call it BEFORE looking for
    /// CPU-modified pages, and store it only when that look found none.
    bool SnapshotCpuGen(VAddr cpu_addr, u64 size, CpuGenKey& key) const noexcept {
        const u64 first = cpu_addr >> HIGHER_PAGE_BITS;
        if (size == 0 || ((cpu_addr + size - 1) >> HIGHER_PAGE_BITS) != first) {
            return false;
        }
        RegionManager* region = top_tier[first];
        if (!region) {
            return false;
        }
        const u64 first_word = (cpu_addr & HIGHER_PAGE_MASK) / BYTES_PER_WORD;
        const u64 last_word = ((cpu_addr + size - 1) & HIGHER_PAGE_MASK) / BYTES_PER_WORD;
        const u64 count = last_word - first_word + 1;
        if (count > MemoMaxWords) {
            return false;
        }
        key = {region, static_cast<u32>(first_word), static_cast<u32>(count),
               region->CpuGenSum(first_word, count)};
        return true;
    }

    /// True while no CPU bit of the key's words has risen since SnapshotCpuGen.
    static bool CpuGenUnchanged(const CpuGenKey& key) noexcept {
        return key.region->CpuGenSum(key.first_word, key.words) == key.sum;
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    void ForEachUploadRange(VAddr cpu_addr, u64 size, bool is_written, auto&& func) {
        IteratePages<true>(
            cpu_addr, size, [&func, is_written](RegionManager* manager, u64 offset, u64 size) {
                if (is_written) {
                    manager->template ForEachModifiedRange<Type::CPU, StateOp::Clear, StateOp::Set>(
                        offset, size, func);
                } else {
                    manager
                        ->template ForEachModifiedRange<Type::CPU, StateOp::Clear, StateOp::None>(
                            offset, size, func);
                }
            });
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <bool clear>
    void ForEachDownloadRange(VAddr cpu_addr, u64 size, auto&& func) {
        constexpr auto gpu_op = clear ? StateOp::Clear : StateOp::None;
        IteratePages(cpu_addr, size, [&func](RegionManager* manager, u64 offset, u64 size) {
            manager->template ForEachModifiedRange<Type::GPU, StateOp::None, gpu_op>(offset, size,
                                                                                     func);
        });
    }

private:
    template <bool create_region_on_fail = false, typename Func>
    bool IteratePages(VAddr cpu_address, u64 size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, RegionManager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        u64 remaining_size = size;
        u64 page_index = cpu_address >> HIGHER_PAGE_BITS;
        u64 page_offset = cpu_address & HIGHER_PAGE_MASK;
        while (remaining_size > 0) {
            const u64 copy_amount = std::min(HIGHER_PAGE_SIZE - page_offset, remaining_size);
            if (auto* region = top_tier[page_index]; region) {
                if constexpr (BOOL_BREAK) {
                    if (func(region, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(region, page_offset, copy_amount);
                }
            } else if constexpr (create_region_on_fail) {
                region = CreateRegion(page_index);
                if constexpr (BOOL_BREAK) {
                    if (func(region, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(region, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    RegionManager* CreateRegion(u64 page_index) {
        const VAddr base_cpu_addr = page_index << HIGHER_PAGE_BITS;
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                std::construct_at(&last_pool[i], tracker, 0);
                free_managers.push_back(&last_pool[i]);
            }
        }
        auto* new_manager = free_managers.back();
        new_manager->SetCpuAddress(base_cpu_addr);
        free_managers.pop_back();
        top_tier[page_index] = new_manager;
        live_managers.push_back(new_manager);
        return new_manager;
    }

public:
    /// sotc: calls f(address, size) for each run of 256 KiB words whose CPU bits rose since the
    /// last call (RegionManager::TakeSweepWords). GPU command thread only (as CreateRegion).
    template <typename F>
    void ForEachSweepSpan(F&& f) {
        for (size_t i = 0; i < live_managers.size(); ++i) {
            RegionManager* manager = live_managers[i];
            u64 words = manager->TakeSweepWords();
            while (words) {
                const int first = std::countr_zero(words);
                const int count = std::countr_one(words >> first);
                f(manager->CpuAddress() + u64(first) * BYTES_PER_WORD, u64(count) * BYTES_PER_WORD);
                words = first + count >= 64 ? 0 : words & (~0ULL << (first + count));
            }
        }
    }

private:
    std::vector<RegionManager*> live_managers;

    PageManager* tracker;
    const u32 readbacks_mode;
    std::deque<std::array<RegionManager, MANAGER_POOL_SIZE>> manager_pool;
    std::vector<RegionManager*> free_managers;
    std::array<RegionManager*, NUM_HIGH_PAGES> top_tier{};
};

} // namespace VideoCore
