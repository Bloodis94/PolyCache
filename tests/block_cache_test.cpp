// The block cache without a GPU: the hash chain, the index, the RAM tier's evictions, the disk tier read back after
// the cache (the process's part of it) starts again, a damaged block, a torn index, a full disk tier, a write that
// fails, and prefetch() (the walk down the most recently used branch, its limits, fetches and puts alongside).
// block_cache_test [DIR]: DIR (default /dev/shm/block_cache_test) is emptied first and at the end.

#include "block_cache.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

using namespace strata::kvc;
namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++failures;                                                           \
        }                                                                         \
    } while (0)

static const uint64_t kRow = 64;   // bytes per token: a block is 8 KiB
static const uint32_t kGrain = 128;
static const uint64_t kBlock = kRow * kGrain;

static Description desc(const std::string& key = "model-A kv=f16") { return {key, kRow, kGrain}; }

static std::vector<int32_t> tokens(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<int32_t> t(n);
    for (auto& x : t) x = (int32_t) (g() % 150000);
    return t;
}

// the rows a block "has": a function of its id, so a block read back can be checked
static Rows rows_of(const BlockId& b) {
    auto v = make_rows(kBlock);
    std::mt19937_64 g(b.lo ^ b.hi);
    for (size_t i = 0; i < kBlock; i += 8) {
        const uint64_t x = g();
        std::memcpy(v->data() + i, &x, 8);
    }
    return v;
}

static std::unique_ptr<KvCacheProvider> open_cache(const std::string& dir, uint64_t ram_blocks, uint64_t disk_blocks,
                                                   const Description& d = desc()) {
    BlockCacheOptions o;
    o.dir = dir;
    o.ram_bytes = ram_blocks * kBlock;
    o.disk_bytes = disk_blocks * kBlock;
    o.segment_bytes = 16 * kBlock;   // several segments
    o.sync_bytes = 4 * kBlock;
    o.log = stderr;
    auto c = make_block_cache(o);
    std::string why;
    if (!c->describe(d, why)) {
        std::fprintf(stderr, "describe: %s\n", why.c_str());
        std::exit(2);
    }
    return c;
}

static void put_all(KvCacheProvider& c, const std::vector<int32_t>& t, uint8_t flags = 0) {
    const auto ch = c.chain(t.data(), t.size());
    for (size_t i = 0; i < ch.size(); ++i) c.put(ch[i], i ? ch[i - 1] : BlockId{}, (uint32_t) i, flags, rows_of(ch[i]));
}

static bool fetch_ok(KvCacheProvider& c, const std::vector<BlockId>& ids) {
    auto f = c.fetch(ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        Rows r = f->wait(i);
        if (!r || *r != *rows_of(ids[i])) return false;
    }
    return true;
}

// How many of the blocks a fetch finds in RAM; UINT64_MAX when one is missing or its rows are wrong.
static uint64_t in_ram(KvCacheProvider& c, const std::vector<BlockId>& ids) {
    const uint64_t before = c.stats().fetch_ram;
    if (!fetch_ok(c, ids)) return UINT64_MAX;
    return c.stats().fetch_ram - before;
}

// Waits until no prefetch() walk is pending; false after 10 s.
static bool prefetch_idle(KvCacheProvider& c) {
    for (int i = 0; i < 10000; ++i) {
        if (c.stats().prefetch_queued == 0) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

static std::vector<BlockId> part(const std::vector<BlockId>& ids, size_t from, size_t to) {
    return std::vector<BlockId>(ids.begin() + from, ids.begin() + to);
}

static std::string key_dir(const std::string& root) {
    for (const auto& e : fs::directory_iterator(root))
        if (e.is_directory()) return e.path().string();
    return {};
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "/dev/shm/block_cache_test";
    fs::remove_all(root);

    // ---- the hash chain
    {
        auto c = open_cache(root + "/chain", 100, 100);
        auto other = open_cache(root + "/chain2", 100, 100, desc("model-B kv=f16"));
        const auto t = tokens(1000, 1);
        const auto a = c->chain(t.data(), t.size());
        CHECK(a.size() == 1000 / kGrain);   // 7 whole blocks, the tail is none
        const auto p = c->chain(t.data(), 3 * kGrain + 5);
        CHECK(p.size() == 3);
        for (size_t i = 0; i < p.size(); ++i) CHECK(p[i] == a[i]);   // a prefix's ids are the prefix of the ids
        auto t2 = t;
        t2[4 * kGrain + 17] ^= 1;   // one token of block 4
        const auto b = c->chain(t2.data(), t2.size());
        for (size_t i = 0; i < 4; ++i) CHECK(b[i] == a[i]);
        for (size_t i = 4; i < b.size(); ++i) CHECK(b[i] != a[i]);   // the change runs down the chain
        const auto o = other->chain(t.data(), t.size());
        CHECK(o[0] != a[0]);   // another key, another chain
        // the same tokens in another block place are another id (the chain carries the place)
        std::vector<int32_t> twice(t.begin(), t.begin() + kGrain);
        twice.insert(twice.end(), t.begin(), t.begin() + kGrain);
        const auto tw = c->chain(twice.data(), twice.size());
        CHECK(tw[0] != tw[1]);
    }

    // ---- index, match, has, fetch from RAM
    const std::string dir = root + "/main";
    const auto t = tokens(20 * kGrain + 50, 7);   // 20 blocks
    std::vector<BlockId> ids;
    {
        auto c = open_cache(dir, 100, 100);
        CHECK(c->match(t.data(), t.size()) == 0);
        put_all(*c, t, kFromReplay);
        ids = c->chain(t.data(), t.size());
        CHECK(c->match(t.data(), t.size()) == 20);
        CHECK(c->match(t.data(), 7 * kGrain + 3) == 7);
        auto t3 = t;
        t3[9 * kGrain] += 1;
        CHECK(c->match(t3.data(), t3.size()) == 9);
        CHECK(c->has(ids[19]));
        CHECK(fetch_ok(*c, ids));
        c->flush();
        const auto s = c->stats();
        CHECK(s.nodes == 20 && s.disk_nodes == 20 && s.ram_nodes == 20 && s.from_replay == 20);
        CHECK(s.fetch_disk == 0);
        // put of a block already there changes nothing (blocks are immutable)
        c->put(ids[0], {}, 0, 0, rows_of(ids[5]));
        CHECK(fetch_ok(*c, {ids[0]}));
        // a put of the wrong size is refused
        c->put(BlockId{1, 2}, {}, 0, 0, make_rows(kBlock - 1));
        CHECK(!c->has(BlockId{1, 2}));
    }

    // ---- RAM tier: a budget of 5 blocks; the least recently used go, the deepest first among equals
    {
        const std::string d2 = root + "/evict";
        auto c = open_cache(d2, 5, 100);
        put_all(*c, t);
        c->flush();
        auto s = c->stats();
        CHECK(s.ram_nodes == 5);
        CHECK(s.disk_nodes == 20);
        CHECK(s.ram_evictions == 15);
        // the last five put are in RAM: fetching them reads no disk
        const uint64_t disk_before = s.fetch_disk;
        CHECK(fetch_ok(*c, std::vector<BlockId>(ids.begin() + 15, ids.end())));
        CHECK(c->stats().fetch_disk == disk_before);
        // the first ten come from disk, byte for byte
        CHECK(fetch_ok(*c, std::vector<BlockId>(ids.begin(), ids.begin() + 10)));
        s = c->stats();
        CHECK(s.fetch_disk == 10);
        CHECK(s.ram_nodes == 5);
        // they were fetched together (one stamp): the deepest of them left first, so the trunk 0..4 stays
        CHECK(fetch_ok(*c, std::vector<BlockId>(ids.begin(), ids.begin() + 5)));
        CHECK(c->stats().fetch_disk == 10);
        // a block leaving RAM stays on disk: everything still matches
        CHECK(c->match(t.data(), t.size()) == 20);
    }

    // ---- restart: the index comes back, the rows stay on disk until fetched
    {
        auto c = open_cache(dir, 100, 100);
        auto s = c->stats();
        CHECK(s.nodes == 20 && s.disk_nodes == 20 && s.ram_nodes == 0 && s.from_replay == 20);
        CHECK(c->match(t.data(), t.size()) == 20);
        CHECK(fetch_ok(*c, ids));
        CHECK(c->stats().fetch_disk == 20);
        // grow the tree: a branch off block 11
        auto t4 = t;
        for (size_t i = 12 * kGrain; i < t4.size(); ++i) t4[i] = (int32_t) (i % 1000);
        put_all(*c, t4);
        c->flush();
        CHECK(c->stats().nodes == 20 + 8);
    }
    {
        auto c = open_cache(dir, 100, 100);
        CHECK(c->stats().nodes == 28);
        auto t4 = t;
        for (size_t i = 12 * kGrain; i < t4.size(); ++i) t4[i] = (int32_t) (i % 1000);
        CHECK(c->match(t4.data(), t4.size()) == 20);
        CHECK(fetch_ok(*c, c->chain(t4.data(), t4.size())));
    }

    // ---- a damaged block: its fetch says no, and so does every block after it in that fetch
    {
        const std::string kd = key_dir(dir);
        // block 3's place: records are in put order, the first segment holds blocks 0..15
        const int fd = ::open((kd + "/seg-000000.dat").c_str(), O_RDWR);
        CHECK(fd >= 0);
        uint8_t x = 0;
        CHECK(::pread(fd, &x, 1, 3 * kBlock + 100) == 1);
        x ^= 0x5a;
        CHECK(::pwrite(fd, &x, 1, 3 * kBlock + 100) == 1);
        ::close(fd);
        auto c = open_cache(dir, 100, 100);
        auto f = c->fetch(ids);
        for (size_t i = 0; i < 3; ++i) CHECK(f->wait(i) && *f->wait(i) == *rows_of(ids[i]));
        CHECK(!f->wait(3));
        CHECK(!f->wait(4));
        CHECK(c->stats().fetch_bad == 1);
        CHECK(c->match(t.data(), t.size()) == 3);   // the damaged block left the tree
    }

    // ---- a torn index: half a record at its end is cut, the rest stays
    {
        const std::string kd = key_dir(dir);
        const auto before = fs::file_size(kd + "/index.bin");
        FILE* f = std::fopen((kd + "/index.bin").c_str(), "ab");
        std::vector<uint8_t> junk(70, 0xab);
        std::fwrite(junk.data(), 1, junk.size(), f);
        std::fclose(f);
        auto c = open_cache(dir, 100, 100);
        // the damaged block's record is whole: it is back in the tree until a fetch reads it again
        CHECK(c->stats().nodes == 28);
        CHECK(fs::file_size(kd + "/index.bin") == before);
    }

    // ---- the disk tier full: blocks past it live in RAM only, and leave the cache when RAM lets them go
    {
        auto c = open_cache(root + "/full", 4, 10);
        put_all(*c, t);
        c->flush();
        auto s = c->stats();
        CHECK(s.disk_nodes == 10);
        CHECK(s.put_dropped == 10);
        CHECK(s.ram_nodes <= 4);
        CHECK(s.disk_bytes <= 10 * kBlock);
    }

    // ---- a write that fails: put() returns as ever, the blocks stay in RAM, nothing throws
    {
        const std::string d5 = root + "/broken";
        {
            auto c = open_cache(d5, 100, 100);   // makes the key's folder
        }
        const std::string kd = key_dir(d5);
        fs::create_directories(kd + "/seg-000000.dat");   // a folder where the segment goes: open() fails
        auto c = open_cache(d5, 100, 100);
        put_all(*c, t);
        c->flush();
        auto s = c->stats();
        CHECK(s.write_errors == 20);
        CHECK(s.disk_nodes == 0);
        CHECK(s.ram_nodes == 20);
        CHECK(c->match(t.data(), t.size()) == 20);
        CHECK(fetch_ok(*c, ids));
    }

    // ---- prefetch: a trunk of 4 blocks with two branches of 8 (A, B) and another tree (C) of 6, all on disk, with
    // room for 6 blocks in RAM
    const auto ta = tokens(12 * kGrain, 31);   // the trunk (blocks 0..3), then branch A (blocks 4..11)
    auto tb = ta;
    for (size_t i = 4 * kGrain; i < tb.size(); ++i) tb[i] = (int32_t) (i % 977);   // branch B, off block 3
    const auto tc = tokens(6 * kGrain, 32);
    const std::string pd = root + "/prefetch";
    {
        auto c = open_cache(pd, 6, 100);
        const auto ia = c->chain(ta.data(), ta.size()), ib = c->chain(tb.data(), tb.size()),
                   ic = c->chain(tc.data(), tc.size());
        put_all(*c, ta);   // segment places 0..11
        put_all(*c, tb);   // 12..19: B's own blocks
        put_all(*c, tc);
        c->flush();
        CHECK(fetch_ok(*c, ia));   // A, used after B was put: the most recently used branch
        CHECK(fetch_ok(*c, ic));   // C fills the RAM tier: nothing of the trunk, A or B stays there
        auto s = c->stats();
        CHECK(s.ram_nodes == 6 && in_ram(*c, ic) == 6);

        // the walk goes down A, the most recently used child at each step, max_blocks blocks; making room for them
        // takes C's blocks (used before the call, on disk), never past the budget
        const uint64_t fetch_disk = c->stats().fetch_disk;
        c->prefetch(ia[3], 5);
        CHECK(prefetch_idle(*c));
        s = c->stats();
        CHECK(s.prefetched == 5);
        CHECK(s.fetch_disk == fetch_disk);   // a prefetch's reads are its own count
        CHECK(s.ram_bytes <= 6 * kBlock);
        CHECK(in_ram(*c, part(ia, 4, 9)) == 5);   // A's first five blocks below the trunk
        CHECK(in_ram(*c, part(ia, 9, 10)) == 0);  // the sixth: past max_blocks
        CHECK(in_ram(*c, part(ib, 4, 9)) == 0);   // the other branch: not prefetched

        // nothing to do: an unknown block, max_blocks 0 (neither is queued), a leaf
        c->prefetch(BlockId{7, 7}, 5);
        c->prefetch(ia[3], 0);
        CHECK(c->stats().prefetch_queued == 0);
        c->prefetch(ia[11], 5);
        CHECK(prefetch_idle(*c));
        CHECK(c->stats().prefetched == 5);

        // B, fetched last, is the most recently used branch now, and its five blocks are in RAM: the walk reads none
        c->prefetch(ia[3], 5);
        CHECK(prefetch_idle(*c));
        CHECK(c->stats().prefetched == 5);
        CHECK(in_ram(*c, part(ib, 4, 9)) == 5);

        // rows a fetch or a caller still holds are not evicted to make room: with all of the RAM tier held, the walk
        // reads nothing; let go, it reads its blocks
        auto f = c->fetch(ic);
        std::vector<Rows> held;
        for (size_t i = 0; i < ic.size(); ++i) held.push_back(f->wait(i));
        CHECK(c->stats().ram_nodes == 6);
        c->prefetch(ia[3], 3);
        CHECK(prefetch_idle(*c));
        CHECK(c->stats().prefetched == 5);
        f.reset();
        held.clear();
        c->prefetch(ia[3], 3);
        CHECK(prefetch_idle(*c));
        CHECK(c->stats().prefetched == 8);
        CHECK(c->stats().ram_bytes <= 6 * kBlock);
    }
    // after a restart, the last uses come back from usage.bin: the walk still takes B; it ends at a damaged block,
    // which leaves the tree
    {
        const int fd = ::open((key_dir(pd) + "/seg-000000.dat").c_str(), O_RDWR);   // B's block 6: place 14
        CHECK(fd >= 0);
        uint8_t x = 0;
        CHECK(::pread(fd, &x, 1, 14 * kBlock + 9) == 1);
        x ^= 0x5a;
        CHECK(::pwrite(fd, &x, 1, 14 * kBlock + 9) == 1);
        ::close(fd);
        auto c = open_cache(pd, 6, 100);
        const auto ib = c->chain(tb.data(), tb.size());
        c->prefetch(ib[3], 5);
        CHECK(prefetch_idle(*c));
        const auto s = c->stats();
        CHECK(s.prefetched == 2);
        CHECK(s.fetch_bad == 1);
        CHECK(!c->has(ib[6]));
        CHECK(in_ram(*c, part(ib, 4, 6)) == 2);
        CHECK(in_ram(*c, part(ib, 7, 8)) == 0);
    }

    // ---- prefetch alongside fetches and puts from other threads (for ThreadSanitizer): every fetch gets its rows,
    // every put lands, and the RAM tier is back within its budget once the writer is done
    {
        auto c = open_cache(root + "/prefetch-busy", 8, 1000);
        const auto ia = c->chain(ta.data(), ta.size()), ib = c->chain(tb.data(), tb.size());
        put_all(*c, ta);
        put_all(*c, tb);
        c->flush();
        std::atomic<int> wrong{0};
        std::thread putter([&] {
            for (uint32_t k = 0; k < 16; ++k) put_all(*c, tokens(6 * kGrain, 100 + k));
        });
        std::thread fetcher([&] {
            for (int k = 0; k < 40; ++k)
                if (!fetch_ok(*c, k % 2 ? ia : ib)) ++wrong;
        });
        for (int k = 0; k < 40; ++k) c->prefetch(k % 3 ? ia[3] : ia[0], 8);
        putter.join();
        fetcher.join();
        CHECK(prefetch_idle(*c));
        c->flush();
        CHECK(wrong == 0);
        for (uint32_t k = 0; k < 16; ++k) {
            const auto t = tokens(6 * kGrain, 100 + k);
            CHECK(c->match(t.data(), t.size()) == 6);
        }
        CHECK(c->stats().ram_bytes <= 8 * kBlock);
    }

    fs::remove_all(root);
    if (failures) {
        std::fprintf(stderr, "block_cache_test: %d failures\n", failures);
        return 1;
    }
    std::printf("block_cache_test: all passed\n");
    return 0;
}
