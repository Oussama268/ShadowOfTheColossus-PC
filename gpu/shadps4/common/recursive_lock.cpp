// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstddef>
#include <cstdlib>
#include <unordered_map>
#include "common/assert.h"
#include "common/recursive_lock.h"

namespace Common::Detail {

struct RecursiveLockState {
    RecursiveLockType type;
    int count;
};

struct RecursiveLockEntry {
    void* mutex;
    RecursiveLockType type;
    int count;
};

// sotc: the locks a thread holds, in a fixed inline table instead of an unordered_map, which
// allocated a node for every lock taken: IsMapped takes one inside the write fault handler (a
// vectored exception handler on Windows), on every guest thread. From ludoviciphilip's fork
// (commit 631a6401). Changed here: the table is constant-initialised and trivially destructible
// (no TLS guard on each call, and no thread-exit destructor to register, which allocates on a
// thread's first lock); the overflow map (more than 16 different locks held at once, not seen)
// is freed when it empties instead, which also gives the thread its fast path back.
// SOTC_RECLOCK_INLINE=0: every lock goes to the map as before (the map is then kept for the
// thread's lifetime and not freed at its exit: a diagnostic switch).
struct RecursiveLockTable {
    static constexpr size_t kInlineCapacity = 16;

    RecursiveLockEntry entries[kInlineCapacity]{};
    size_t size = 0;
    std::unordered_map<void*, RecursiveLockState>* overflow = nullptr;
};

constinit thread_local RecursiveLockTable g_recursive_locks{};

// Read at start-up. A lock taken before that sees false and uses the map, which both functions
// keep looking in afterwards.
const bool g_inline_table = [] {
    const char* v = std::getenv("SOTC_RECLOCK_INLINE");
    return !v || v[0] != '0';
}();

bool IncrementRecursiveLock(void* mutex, RecursiveLockType type) {
    auto& table = g_recursive_locks;
    const bool inline_table = g_inline_table;
    if (table.size == 0 && table.overflow == nullptr && inline_table) [[likely]] {
        table.entries[0] = {mutex, type, 1};
        table.size = 1;
        return true;
    }
    for (size_t i = 0; i < table.size; ++i) {
        if (table.entries[i].mutex == mutex) {
            ASSERT(table.entries[i].type == type);
            return table.entries[i].count++ == 0;
        }
    }
    if (table.overflow != nullptr) {
        if (const auto it = table.overflow->find(mutex); it != table.overflow->end()) {
            ASSERT(it->second.type == type);
            return it->second.count++ == 0;
        }
    }
    if (inline_table && table.size < RecursiveLockTable::kInlineCapacity) [[likely]] {
        table.entries[table.size++] = {mutex, type, 1};
        return true;
    }
    if (table.overflow == nullptr) {
        table.overflow = new std::unordered_map<void*, RecursiveLockState>();
    }
    auto& state = (*table.overflow)[mutex];
    if (state.count == 0) {
        ASSERT(state.type == RecursiveLockType::None);
        state.type = type;
    }
    ASSERT(state.type == type);
    return state.count++ == 0;
}

bool DecrementRecursiveLock(void* mutex, RecursiveLockType type) {
    auto& table = g_recursive_locks;
    if (table.size == 1 && table.entries[0].mutex == mutex) [[likely]] {
        ASSERT(table.entries[0].type == type && table.entries[0].count > 0);
        if (--table.entries[0].count == 0) {
            table.size = 0;
            return true;
        }
        return false;
    }
    for (size_t i = 0; i < table.size; ++i) {
        if (table.entries[i].mutex == mutex) {
            ASSERT(table.entries[i].type == type && table.entries[i].count > 0);
            if (--table.entries[i].count == 0) {
                table.entries[i] = table.entries[--table.size];
                return true;
            }
            return false;
        }
    }
    ASSERT(table.overflow != nullptr);
    auto& state = (*table.overflow)[mutex];
    ASSERT(state.type == type && state.count > 0);
    if (--state.count == 0) {
        table.overflow->erase(mutex);
        if (g_inline_table && table.overflow->empty()) {
            delete table.overflow;
            table.overflow = nullptr;
        }
        return true;
    }
    return false;
}

} // namespace Common::Detail
