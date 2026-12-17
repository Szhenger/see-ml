// =============================================================================
// storage/ unit tests: the durable write path (gather writes, atomic
// replacement, whole-file reads) and the SEKP checkpoint container (round
// trip, plan binding, and the corruption/truncation rejections that must
// fire before a byte reaches the arena).
// =============================================================================

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "runtime/storage/checkpoint.h"
#include "runtime/storage/checkpoint_format.h"
#include "runtime/storage/durable_io.h"
#include "source/identity/hash.h"
#include "source/platform/durable.h"
#include "runtime/loader/contract.h"
#include "test/framework/seetest.h"
#include "test/support/child_process.h"
#include "test/support/scoped_temp_dir.h"

namespace {

using namespace seeml::update_rt;
using seeml::testing::ScopedTempDir;

TEST(DurableIo, RoundTripsSingleAndGatherWrites) {
  ScopedTempDir dir;
  const std::vector<uint8_t> payload{1, 2, 3, 4, 5};
  ASSERT_OK(
      WriteFileDurable(dir.File("one.bin"), payload.data(), payload.size()));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> back,
                       ReadFileBytes(dir.File("one.bin")));
  EXPECT_TRUE(back == payload);

  // Gather form: header + payload written as one durable concatenation.
  const std::vector<uint8_t> head{9, 9};
  ASSERT_OK(WriteFileDurable(dir.File("two.bin"),
                             {ByteSpan{head.data(), head.size()},
                              ByteSpan{payload.data(), payload.size()}}));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> both,
                       ReadFileBytes(dir.File("two.bin")));
  const std::vector<uint8_t> want{9, 9, 1, 2, 3, 4, 5};
  EXPECT_TRUE(both == want);
}

TEST(DurableIo, ReplacesExistingFilesAtomically) {
  ScopedTempDir dir;
  const std::vector<uint8_t> old_bytes(128, 0xAA);
  const std::vector<uint8_t> new_bytes{7};
  ASSERT_OK(
      WriteFileDurable(dir.File("f.bin"), old_bytes.data(), old_bytes.size()));
  ASSERT_OK(
      WriteFileDurable(dir.File("f.bin"), new_bytes.data(), new_bytes.size()));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> back,
                       ReadFileBytes(dir.File("f.bin")));
  EXPECT_TRUE(back == new_bytes);  // fully replaced, not appended or torn
}

TEST(DurableIo, ReadReportsMissingFilesAsWellFormedDiagnostics) {
  ScopedTempDir dir;
  const auto r = ReadFileBytes(dir.File("absent.bin"));
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
}

// =============================================================================
// Checkpoints
// =============================================================================

constexpr uint64_t kPlanHash = 0x5EEA11ULL;
constexpr uint64_t kBytes = 256;

std::vector<uint8_t> Segment() {
  std::vector<uint8_t> seg(kBytes);
  std::iota(seg.begin(), seg.end(), 0);
  return seg;
}

TEST(DurableIo, StreamingFileHashMatchesContentHash64) {
  ScopedTempDir dir;
  // Cross the parallel hash's 1 MiB chunk boundary so the streamed fold
  // reproduces the multi-chunk geometry, not just the single-chunk case.
  std::vector<uint8_t> bytes((1u << 20) * 2 + 12345);
  for (size_t i = 0; i < bytes.size(); ++i)
    bytes[i] = static_cast<uint8_t>((i * 131) ^ (i >> 7));
  const std::string path = dir.File("blob.bin");
  ASSERT_OK(WriteFileDurable(path, bytes.data(), bytes.size()));

  ASSERT_OK_AND_ASSIGN(uint64_t streamed, HashFileContent(path));
  EXPECT_EQ(streamed, seeml::update::ContentHash64(bytes.data(), bytes.size()));

  // Empty file: identical to hashing an empty buffer.
  const std::string empty = dir.File("empty.bin");
  ASSERT_OK(WriteFileDurable(empty, nullptr, 0));
  ASSERT_OK_AND_ASSIGN(uint64_t empty_hash, HashFileContent(empty));
  EXPECT_EQ(empty_hash, seeml::update::ContentHash64(nullptr, 0));
}

TEST(DurableIo, ConcurrentWritersToOnePathYieldOneCompleteFile) {
  // Bounded nondeterminism: two writers racing on the same destination may
  // land in either order, but the surviving file must be ONE writer's
  // complete payload — never an interleaving. (Per-writer-unique sidecar
  // names are what rule out the shared-inode mix.)
  ScopedTempDir dir;
  const std::string path = dir.File("contended.bin");
  const std::vector<uint8_t> a(256 * 1024, 0xAA);
  const std::vector<uint8_t> b(256 * 1024, 0xBB);

  for (int round = 0; round < 8; ++round) {
    // Both writers must succeed every round (CR3 #144 F27: with the results
    // discarded, a file left by an earlier round satisfied the content check
    // even when every later write failed).
    std::expected<void, std::string> ra, rb;
    std::thread ta(
        [&] { ra = WriteFileDurable(path, {{a.data(), a.size()}}); });
    std::thread tb(
        [&] { rb = WriteFileDurable(path, {{b.data(), b.size()}}); });
    ta.join();
    tb.join();
    ASSERT_OK(ra);
    ASSERT_OK(rb);
    ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> got, ReadFileBytes(path));
    EXPECT_TRUE(got == a || got == b);
  }
}

TEST(DurableIo, CommitLockIsExclusivePerTarget) {
  ScopedTempDir dir;
  const std::string target = dir.File("model.smf");
  auto first = CommitLock::Acquire(target);
  ASSERT_TRUE(first.has_value());
  // Second committer to the same target is refused with a diagnostic.
  auto second = CommitLock::Acquire(target);
  ASSERT_FALSE(second.has_value());
  EXPECT_STR_CONTAINS(second.error(), "another update is committing");
  EXPECT_TRUE(WellFormedDiagnostic(second.error()));
  // A different target is independent.
  EXPECT_TRUE(CommitLock::Acquire(dir.File("other.smf")).has_value());
  // Releasing the first lock frees the target.
  first = CommitLock::Acquire(dir.File("third.smf"));
  EXPECT_TRUE(CommitLock::Acquire(target).has_value());
}

/// The names in `dir`, sorted.
std::vector<std::string> NamesIn(const std::filesystem::path& dir) {
  std::vector<std::string> names;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    names.push_back(e.path().filename().string());
  std::sort(names.begin(), names.end());
  return names;
}

TEST(DurableIo, DurableFileEditPatchesACopyAndDiscardsOnAbort) {
  ScopedTempDir dir;
  const std::string src = dir.File("src.bin");
  const std::string dst = dir.File("dst.bin");
  std::vector<uint8_t> bytes(256);
  std::iota(bytes.begin(), bytes.end(), 0);
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));

  {
    // Abort path: destruction without Commit leaves no destination and no
    // sidecar behind.
    ASSERT_OK_AND_ASSIGN(auto edit, DurableFileEdit::Begin(src, dst));
    EXPECT_EQ(edit.size(), bytes.size());
    const uint8_t patch[4] = {0xAA, 0xBB, 0xCC, 0xDD};
    ASSERT_OK(edit.WriteAt(16, patch, sizeof(patch)));
  }
  EXPECT_TRUE(NamesIn(dir.path()) == std::vector<std::string>{"src.bin"});

  {
    ASSERT_OK_AND_ASSIGN(auto edit, DurableFileEdit::Begin(src, dst));
    // Bounds are enforced on the sidecar's size.
    uint8_t two[2] = {0, 0};
    EXPECT_ERROR(edit.ReadAt(bytes.size(), two, 1));
    EXPECT_ERROR(edit.WriteAt(bytes.size() - 1, two, 2));
    const uint8_t patch[4] = {0xAA, 0xBB, 0xCC, 0xDD};
    ASSERT_OK(edit.WriteAt(16, patch, sizeof(patch)));
    ASSERT_OK(edit.Commit());
  }
  ASSERT_OK_AND_ASSIGN(auto committed, ReadFileBytes(dst));
  std::vector<uint8_t> expect = bytes;
  expect[16] = 0xAA;
  expect[17] = 0xBB;
  expect[18] = 0xCC;
  expect[19] = 0xDD;
  EXPECT_TRUE(committed == expect);
  // The source is untouched.
  ASSERT_OK_AND_ASSIGN(auto src_bytes, ReadFileBytes(src));
  EXPECT_TRUE(src_bytes == bytes);
  const std::vector<std::string> both{"dst.bin", "src.bin"};
  EXPECT_TRUE(NamesIn(dir.path()) == both);
}

/// One edit of `src` into `dst` that sets byte 0 to 0xEE, then commits or
/// is abandoned.
std::expected<void, std::string> EditFirstByte(const std::string& src,
                                               const std::string& dst,
                                               bool commit) {
  auto edit = DurableFileEdit::Begin(src, dst);
  if (!edit) return std::unexpected(edit.error());
  const uint8_t patch = 0xEE;
  if (auto r = edit->WriteAt(0, &patch, 1); !r) return r;
  return commit ? edit->Commit() : std::expected<void, std::string>{};
}

// The sidecar is a file the edit creates under a name of its own. The
// three tests below put something else at `<dest>.tmp`, the name a staged
// write is commonly given — the source itself, a symlink, a stale file —
// and hold that an abandoned, a refused and a committed edit all leave it
// exactly as it was.

TEST(DurableIo, DurableFileEditKeepsASourceNamedLikeASidecar) {
  ScopedTempDir dir;
  const std::string dst = dir.File("m.smf");
  const std::string src = dst + ".tmp";
  const std::vector<uint8_t> bytes(4096, 7);
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));

  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/false));
  ASSERT_OK_AND_ASSIGN(auto after_abort, ReadFileBytes(src));
  EXPECT_TRUE(after_abort == bytes);
  EXPECT_TRUE(NamesIn(dir.path()) == std::vector<std::string>{"m.smf.tmp"});

  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/true));
  ASSERT_OK_AND_ASSIGN(auto after_commit, ReadFileBytes(src));
  EXPECT_TRUE(after_commit == bytes);
  std::vector<uint8_t> patched = bytes;
  patched[0] = 0xEE;
  ASSERT_OK_AND_ASSIGN(auto committed, ReadFileBytes(dst));
  EXPECT_TRUE(committed == patched);
}

#ifndef _WIN32
TEST(DurableIo, DurableFileEditNeverWritesThroughALinkBesideTheDestination) {
  ScopedTempDir dir;
  const std::string src = dir.File("src.smf");
  const std::string dst = dir.File("o.smf");
  const std::string victim = dir.File("victim.bin");
  const std::string link = dst + ".tmp";
  const std::vector<uint8_t> bytes(4096, 7);
  const std::vector<uint8_t> precious{'p', 'r', 'e', 'c', 'i', 'o', 'u', 's'};
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));
  ASSERT_OK(WriteFileDurable(victim, precious.data(), precious.size()));
  std::filesystem::create_symlink(victim, link);

  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/false));
  ASSERT_OK_AND_ASSIGN(auto after_abort, ReadFileBytes(victim));
  EXPECT_TRUE(after_abort == precious);
  EXPECT_TRUE(std::filesystem::is_symlink(link));

  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/true));
  ASSERT_OK_AND_ASSIGN(auto after_commit, ReadFileBytes(victim));
  EXPECT_TRUE(after_commit == precious);
  EXPECT_TRUE(std::filesystem::is_symlink(link));
  EXPECT_TRUE(
      std::filesystem::is_regular_file(std::filesystem::symlink_status(dst)));
  std::vector<uint8_t> patched = bytes;
  patched[0] = 0xEE;
  ASSERT_OK_AND_ASSIGN(auto committed, ReadFileBytes(dst));
  EXPECT_TRUE(committed == patched);
}

TEST(DurableIo, ASidecarNameAlreadyTakenIsLeftAloneAndTheNextOneUsed) {
  // The create is exclusive, not merely unlikely to collide: a link put
  // at the very name the next sidecar would take is neither followed nor
  // replaced, and the edit goes through under the name after it.
  ScopedTempDir dir;
  const std::string src = dir.File("src.smf");
  const std::string dst = dir.File("o.smf");
  const std::string victim = dir.File("victim.bin");
  const std::vector<uint8_t> bytes(4096, 7);
  const std::vector<uint8_t> precious{'p', 'r', 'e', 'c', 'i', 'o', 'u', 's'};
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));
  ASSERT_OK(WriteFileDurable(victim, precious.data(), precious.size()));
  std::string last;
  {
    ASSERT_OK_AND_ASSIGN(auto edit, DurableFileEdit::Begin(src, dst));
    last = edit.sidecar_path();
  }
  const size_t dot = last.find_last_of('.');
  ASSERT_TRUE(dot != std::string::npos);
  const std::string next =
      last.substr(0, dot + 1) +
      std::to_string(std::stoull(last.substr(dot + 1)) + 1);
  std::filesystem::create_symlink(victim, next);

  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/true));
  ASSERT_OK_AND_ASSIGN(auto after, ReadFileBytes(victim));
  EXPECT_TRUE(after == precious);
  EXPECT_TRUE(std::filesystem::is_symlink(next));
  EXPECT_TRUE(
      std::filesystem::is_regular_file(std::filesystem::symlink_status(dst)));
  std::vector<uint8_t> patched = bytes;
  patched[0] = 0xEE;
  ASSERT_OK_AND_ASSIGN(auto committed, ReadFileBytes(dst));
  EXPECT_TRUE(committed == patched);
}

TEST(DurableIo, AnEditCollectsADeadCommitsSidecarButNeverItsSource) {
  ScopedTempDir dir;
  const pid_t dead = ::fork();
  if (dead == 0) ::_exit(0);
  ASSERT_GT(dead, 0);
  int status = 0;
  ASSERT_EQ(::waitpid(dead, &status, 0), dead);  // reaped: no such process
  const std::string src = dir.File("src.smf");
  const std::string dst = dir.File("o.smf");
  const std::string name = "o.smf.tmp." + std::to_string(dead) + ".0";
  const std::string orphan = dir.File(name);
  const std::vector<uint8_t> bytes(4096, 7);
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));
  ASSERT_OK(WriteFileDurable(orphan, bytes.data(), bytes.size()));

  // The orphan of a dead writer goes with the next commit to its path.
  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/true));
  EXPECT_FALSE(ReadFileBytes(orphan).has_value());

  // The same name as the edit's source is read, committed from, and kept.
  ASSERT_OK(WriteFileDurable(orphan, bytes.data(), bytes.size()));
  ASSERT_OK(EditFirstByte(orphan, dst, /*commit=*/true));
  ASSERT_OK_AND_ASSIGN(auto kept, ReadFileBytes(orphan));
  EXPECT_TRUE(kept == bytes);

  // Under another spelling of its path too: the source is the file, not
  // the string that names it.
  const std::string respelled = dir.path().string() + "/./" + name;
  ASSERT_OK(EditFirstByte(respelled, dst, /*commit=*/true));
  ASSERT_OK_AND_ASSIGN(auto still, ReadFileBytes(orphan));
  EXPECT_TRUE(still == bytes);
}
#endif

TEST(DurableIo, DurableFileEditLeavesAStaleSidecarNameAsItWas) {
  ScopedTempDir dir;
  const std::string src = dir.File("src.smf");
  const std::string dst = dir.File("o.smf");
  const std::string stale = dst + ".tmp";
  const std::vector<uint8_t> bytes(4096, 7);
  const std::vector<uint8_t> left{'s', 't', 'a', 'l', 'e'};
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));
  ASSERT_OK(WriteFileDurable(stale, left.data(), left.size()));
  auto stale_is_whole = [&] {
    auto now = ReadFileBytes(stale);
    return now.has_value() && *now == left;
  };

  // An edit refused before it has a sidecar removes nothing either.
  EXPECT_ERROR(EditFirstByte(dir.File("absent.smf"), dst, /*commit=*/true));
  EXPECT_TRUE(stale_is_whole());
  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/false));
  EXPECT_TRUE(stale_is_whole());

  // It does not block the commit, nor a second one made in place.
  std::vector<uint8_t> patched = bytes;
  patched[0] = 0xEE;
  ASSERT_OK(EditFirstByte(src, dst, /*commit=*/true));
  ASSERT_OK(EditFirstByte(dst, dst, /*commit=*/true));
  ASSERT_OK_AND_ASSIGN(auto committed, ReadFileBytes(dst));
  EXPECT_TRUE(committed == patched);
  EXPECT_TRUE(stale_is_whole());
  const std::vector<std::string> all{"o.smf", "o.smf.tmp", "src.smf"};
  EXPECT_TRUE(NamesIn(dir.path()) == all);
}

TEST(Checkpoint, RoundTripsTheSegmentAndStep) {
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(SaveCheckpointFile(dir.File("c.ckpt"), kPlanHash, /*step=*/7,
                               seg.data(), kBytes));

  std::vector<uint8_t> restored(kBytes, 0xFF);
  ASSERT_OK_AND_ASSIGN(uint64_t step,
                       LoadCheckpointFile(dir.File("c.ckpt"), kPlanHash, kBytes,
                                          restored.data()));
  EXPECT_EQ(step, 7u);
  EXPECT_TRUE(restored == seg);
}

TEST(Checkpoint, TheKeptCopiesNamesAreTheirSteps) {
  ScopedTempDir tmp;
  const std::string path = tmp.File("run");
  using seeml::update_rt::KeptCheckpointPath;
  using seeml::update_rt::KeptCheckpointSteps;
  using seeml::update_rt::KeptCopyOf;
  EXPECT_EQ(KeptCheckpointPath(path, 40), path + ".step-40");
  EXPECT_TRUE(KeptCheckpointSteps(path).empty());
  const uint8_t byte = 1;
  // Steps in the order of their numbers; a name that is not a step, another
  // run's, and a writer's sidecar are none of them.
  for (const char* name :
       {"run", "run.step-100", "run.step-20", "run.step-3", "run.step-",
        "run.step-x", "run.step--5", "run.step-20.tmp.7.0", "other.step-9",
        "run.step-99999999999999999999999"})
    ASSERT_OK(seeml::update_rt::WriteFileDurable(tmp.File(name), &byte, 1));
  EXPECT_TRUE(KeptCheckpointSteps(path) == (std::vector<uint64_t>{3, 20, 100}));
  // A copy is one only beside the checkpoint it was kept from, whether the
  // copy itself is there or not; `run` is no checkpoint yet.
  EXPECT_FALSE(KeptCopyOf(path + ".step-3").has_value());
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(SaveCheckpointFile(path, kPlanHash, 100, seg.data(), kBytes));
  for (const char* copy : {".step-3", ".step-100", ".step-40"})
    EXPECT_EQ(KeptCopyOf(path + copy).value_or("none"), path);
  for (const char* other : {"", ".step-", ".step-1x", ".step-20.tmp.7.0"})
    EXPECT_FALSE(KeptCopyOf(path + other).has_value());
  EXPECT_FALSE(KeptCopyOf(tmp.File("other.step-9")).has_value());
  EXPECT_FALSE(KeptCopyOf(".step-7").has_value());
}

TEST(Checkpoint, RejectsForeignPlansWithoutTouchingTheArena) {
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(
      SaveCheckpointFile(dir.File("c.ckpt"), kPlanHash, 3, seg.data(), kBytes));

  std::vector<uint8_t> dst(kBytes, 0xFF);
  const auto r =
      LoadCheckpointFile(dir.File("c.ckpt"), kPlanHash + 1, kBytes, dst.data());
  ASSERT_FALSE(r.has_value());
  EXPECT_TRUE(WellFormedDiagnostic(r.error()));
  for (uint8_t b : dst) EXPECT_EQ(b, 0xFF);  // dst untouched on failure

  // A layout mismatch (wrong persistent size) is equally foreign.
  EXPECT_ERROR(LoadCheckpointFile(dir.File("c.ckpt"), kPlanHash, kBytes / 2,
                                  dst.data()));
}

TEST(Checkpoint, RejectsBitFlippedAndTruncatedFiles) {
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(
      SaveCheckpointFile(dir.File("c.ckpt"), kPlanHash, 3, seg.data(), kBytes));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> raw,
                       ReadFileBytes(dir.File("c.ckpt")));

  std::vector<uint8_t> dst(kBytes);

  // Flip one payload byte.
  std::vector<uint8_t> flipped = raw;
  flipped.back() ^= 0x01;
  {
    std::ofstream f(dir.File("flipped.ckpt"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(flipped.data()),
            static_cast<std::streamsize>(flipped.size()));
  }
  EXPECT_ERROR(LoadCheckpointFile(dir.File("flipped.ckpt"), kPlanHash, kBytes,
                                  dst.data()));

  // Cut the payload short.
  {
    std::ofstream f(dir.File("short.ckpt"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(raw.data()),
            static_cast<std::streamsize>(raw.size() - 16));
  }
  EXPECT_ERROR(LoadCheckpointFile(dir.File("short.ckpt"), kPlanHash, kBytes,
                                  dst.data()));
}

TEST(Checkpoint, TheV5RecordRoundTripsWithItsBestPayload) {
  // SEKP v5 (E9, #92): the run binding, the source model's score and the
  // best state travel with the segment; the best payload is hashed and
  // verified like the main one, and a peek reads the binding alone.
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  std::vector<uint8_t> best = seg;
  for (auto& b : best) b ^= 0x5A;
  CheckpointRecord record;
  record.step = 12;
  record.horizon_steps = 30;
  record.has_binding = true;
  record.shuffle_origin = 0x1234;
  record.train_samples = 100;
  record.val_samples = 11;
  record.has_val_initial = true;
  record.has_accuracy = true;
  record.val_initial_loss = 0.75f;
  record.val_initial_accuracy = 0.5f;
  record.has_best = true;
  record.best_step = 9;
  record.best_loss = 0.25f;
  record.best_accuracy = 0.875f;
  record.stale_evals = 3;
  record.best_payload = best;
  ASSERT_OK(SaveCheckpointRecord(dir.File("v5.ckpt"), kPlanHash, record,
                                 seg.data(), kBytes));

  std::vector<uint8_t> dst(kBytes, 0xFF);
  ASSERT_OK_AND_ASSIGN(
      CheckpointRecord got,
      LoadCheckpointRecord(dir.File("v5.ckpt"), kPlanHash, kBytes, dst.data()));
  EXPECT_TRUE(dst == seg);
  EXPECT_EQ(got.step, 12u);
  EXPECT_EQ(got.horizon_steps, 30u);
  EXPECT_TRUE(got.has_binding);
  EXPECT_EQ(got.shuffle_origin, 0x1234u);
  EXPECT_EQ(got.train_samples, 100u);
  EXPECT_EQ(got.val_samples, 11u);
  EXPECT_TRUE(got.has_val_initial);
  EXPECT_TRUE(got.has_accuracy);
  EXPECT_EQ(got.val_initial_loss, 0.75f);
  EXPECT_EQ(got.val_initial_accuracy, 0.5f);
  EXPECT_TRUE(got.has_best);
  EXPECT_EQ(got.best_step, 9u);
  EXPECT_EQ(got.best_loss, 0.25f);
  EXPECT_EQ(got.best_accuracy, 0.875f);
  EXPECT_EQ(got.stale_evals, 3u);
  EXPECT_TRUE(got.best_payload == best);
  EXPECT_EQ(got.plan_hash, kPlanHash);

  ASSERT_OK_AND_ASSIGN(CheckpointRecord peek,
                       PeekCheckpointRecord(dir.File("v5.ckpt")));
  // The plan the file is bound to: a driver tells a checkpoint the engine
  // will resume from one it will refuse as another plan's.
  EXPECT_EQ(peek.plan_hash, kPlanHash);
  EXPECT_TRUE(peek.has_binding);
  EXPECT_EQ(peek.shuffle_origin, 0x1234u);
  EXPECT_EQ(peek.train_samples, 100u);
  EXPECT_EQ(peek.val_samples, 11u);
  EXPECT_EQ(peek.step, 12u);

  // A flipped byte in the BEST payload is corruption too — and it is
  // caught before the main payload reaches the arena.
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> raw,
                       ReadFileBytes(dir.File("v5.ckpt")));
  EXPECT_EQ(raw.size(), kCkptHeaderBytes + 2 * kBytes);
  raw.back() ^= 0x01;
  {
    std::ofstream f(dir.File("bad-best.ckpt"), std::ios::binary);
    f.write(reinterpret_cast<const char*>(raw.data()),
            static_cast<std::streamsize>(raw.size()));
  }
  std::fill(dst.begin(), dst.end(), 0xFF);
  EXPECT_ERROR(LoadCheckpointRecord(dir.File("bad-best.ckpt"), kPlanHash,
                                    kBytes, dst.data()));
  EXPECT_TRUE(
      std::all_of(dst.begin(), dst.end(), [](uint8_t b) { return b == 0xFF; }));

  // Without a best payload the file is header + one segment, and the
  // v3/v4-shaped call reads it (step and horizon) as before. The best state
  // is then the main payload, at its step (CR4 #221: a best at another step
  // with no payload of its own is out of bounds, and the writer refuses it).
  record.best_payload.clear();
  EXPECT_ERROR_CONTAINS(SaveCheckpointRecord(dir.File("lean.ckpt"), kPlanHash,
                                             record, seg.data(), kBytes),
                        "best_step");
  record.best_step = record.step;
  ASSERT_OK(SaveCheckpointRecord(dir.File("lean.ckpt"), kPlanHash, record,
                                 seg.data(), kBytes));
  ASSERT_OK_AND_ASSIGN(raw, ReadFileBytes(dir.File("lean.ckpt")));
  EXPECT_EQ(raw.size(), kCkptHeaderBytes + kBytes);
  uint64_t horizon = 0;
  ASSERT_OK_AND_ASSIGN(uint64_t step,
                       LoadCheckpointFile(dir.File("lean.ckpt"), kPlanHash,
                                          kBytes, dst.data(), &horizon));
  EXPECT_EQ(step, 12u);
  EXPECT_EQ(horizon, 30u);
  EXPECT_TRUE(dst == seg);
}

TEST(DurableIo, AWriteReportsWhatItCostOnDisk) {
  // CR4 #145: the storage role's screen line reads these — the bytes a
  // durable write put on disk, and the fsyncs that succeeded: the file's,
  // then its directory's, which a filesystem may refuse.
  ScopedTempDir dir;
  const std::vector<uint8_t> head{1, 2, 3};
  const std::vector<uint8_t> body(1000, 7);
  const ByteSpan parts[] = {{head.data(), head.size()},
                            {body.data(), body.size()}};
  DurableWriteStats stats;
  ASSERT_OK(WriteFileDurable(dir.File("x.bin"),
                             std::span<const ByteSpan>(parts), &stats));
  EXPECT_EQ(stats.bytes, uint64_t{1003});
  EXPECT_EQ(stats.bytes, static_cast<uint64_t>(
                             std::filesystem::file_size(dir.File("x.bin"))));
  const bool dir_syncs =
      seeml::platform::SyncParentDirectory(dir.File("x.bin"));
  EXPECT_EQ(stats.fsyncs, uint64_t{dir_syncs ? 2u : 1u});
  // A checkpoint's cost is the file it wrote, header and payload.
  const std::vector<uint8_t> segment(256, 3);
  CheckpointRecord record;
  record.step = 5;
  DurableWriteStats saved;
  ASSERT_OK(SaveCheckpointRecord(dir.File("c.ckpt"), 77, record, segment.data(),
                                 segment.size(), &saved));
  EXPECT_EQ(saved.bytes, static_cast<uint64_t>(
                             std::filesystem::file_size(dir.File("c.ckpt"))));
  EXPECT_GT(saved.bytes, uint64_t{segment.size()});
  EXPECT_EQ(saved.fsyncs, stats.fsyncs);
}

/// Records the durable steps taken in its scope (one at a time, one thread).
class ScopedDurableTrace {
 public:
  ScopedDurableTrace() { seeml::platform::g_durable_trace.store(&trace_); }
  ~ScopedDurableTrace() { seeml::platform::g_durable_trace.store(nullptr); }
  ScopedDurableTrace(const ScopedDurableTrace&) = delete;
  ScopedDurableTrace& operator=(const ScopedDurableTrace&) = delete;

  /// The steps so far, in order, one word each; "+N" for any past capacity.
  std::string Steps() const {
    using seeml::platform::DurableTrace;
    static constexpr const char* kNames[] = {"written", "file-sync", "replace",
                                             "directory-sync"};
    std::string out;
    const size_t kept = std::min(trace_.count, DurableTrace::kCapacity);
    for (size_t i = 0; i < kept; ++i) {
      if (i != 0) out += ' ';
      out += kNames[static_cast<size_t>(trace_.steps[i])];
    }
    if (trace_.count > kept) out += " +" + std::to_string(trace_.count - kept);
    return out;
  }

 private:
  seeml::platform::DurableTrace trace_;
};

/// What a durable replace into `dir` must record: every byte written, then
/// the file synced, then the rename, then the directory synced — the last
/// only where this host's filesystem syncs a directory at all.
std::string DurableSequenceIn(const ScopedTempDir& dir) {
  const bool dir_syncs =
      seeml::platform::SyncParentDirectory(dir.File("probe"));
  return std::string("written file-sync replace") +
         (dir_syncs ? " directory-sync" : "");
}

TEST(DurableIo, AWriteSyncsTheFileBeforeTheRenameAndTheDirectoryAfter) {
  // A rename that reaches the disk before the file's bytes is, after a
  // power cut, a truncated file under the destination's name: each step
  // happens once, and in this order.
  ScopedTempDir dir;
  const std::string expected = DurableSequenceIn(dir);
  const std::vector<uint8_t> bytes(1000, 7);
  {
    ScopedDurableTrace trace;
    ASSERT_OK(WriteFileDurable(dir.File("x.bin"), bytes.data(), bytes.size()));
    EXPECT_EQ(trace.Steps(), expected);
  }
  {
    // Replacing an existing file is the same sequence.
    ScopedDurableTrace trace;
    ASSERT_OK(WriteFileDurable(dir.File("x.bin"), bytes.data(), bytes.size()));
    EXPECT_EQ(trace.Steps(), expected);
  }
  {
    // A checkpoint save is one durable write of its header and payload.
    ScopedDurableTrace trace;
    CheckpointRecord record;
    record.step = 5;
    ASSERT_OK(SaveCheckpointRecord(dir.File("c.ckpt"), 77, record, bytes.data(),
                                   bytes.size()));
    EXPECT_EQ(trace.Steps(), expected);
  }
}

TEST(DurableIo, AnEditCommitSyncsTheFileBeforeTheRenameAndTheDirectoryAfter) {
  ScopedTempDir dir;
  const std::string expected = DurableSequenceIn(dir);
  const std::string src = dir.File("src.bin");
  const std::vector<uint8_t> bytes(1000, 7);
  ASSERT_OK(WriteFileDurable(src, bytes.data(), bytes.size()));
  ASSERT_OK_AND_ASSIGN(auto edit, DurableFileEdit::Begin(src, dir.File("dst")));
  const uint8_t patch = 0xEE;
  ASSERT_OK(edit.WriteAt(0, &patch, 1));
  ScopedDurableTrace trace;
  ASSERT_OK(edit.Commit());
  EXPECT_EQ(trace.Steps(), expected);
}

TEST(DurableIo, AFailedWriteLeavesNoSidecarAndTheOldFile) {
  // CR4 #145 F08: every failure path removes the partial temp file and the
  // destination keeps its previous bytes. The write fault is injected (a
  // full disk, ENOSPC) — the one failure a test can ask for by name.
  ScopedTempDir dir;
  const std::string path = dir.File("state.bin");
  const std::vector<uint8_t> old = {1, 2, 3, 4};
  ASSERT_OK(WriteFileDurable(path, old.data(), old.size()));
  const std::vector<uint8_t> next(4096, 0xAB);
  FailNextDurableWriteForTesting(ENOSPC);
  {
    // Nothing is synced and nothing renamed once a write has failed.
    ScopedDurableTrace trace;
    EXPECT_ERROR_CONTAINS(WriteFileDurable(path, next.data(), next.size()),
                          "short write");
    EXPECT_EQ(trace.Steps(), std::string());
  }
  ASSERT_OK_AND_ASSIGN(auto bytes, ReadFileBytes(path));
  EXPECT_TRUE(bytes == old);
  size_t entries = 0;
  for (const auto& e : std::filesystem::directory_iterator(dir.path())) {
    ++entries;
    EXPECT_EQ(e.path().filename().string(), std::string("state.bin"));
  }
  EXPECT_EQ(entries, 1u);
  // Disarmed by its one use: the next write succeeds and replaces the file.
  ASSERT_OK(WriteFileDurable(path, next.data(), next.size()));
  ASSERT_OK_AND_ASSIGN(auto replaced, ReadFileBytes(path));
  EXPECT_TRUE(replaced == next);
}

#ifndef _WIN32
// The entries of `dir` whose names begin with `prefix`, and their sizes.
std::vector<uint64_t> SizesOf(const std::filesystem::path& dir,
                              const std::string& prefix) {
  std::vector<uint64_t> out;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    if (e.path().filename().string().rfind(prefix, 0) == 0)
      out.push_back(static_cast<uint64_t>(e.file_size()));
  return out;
}

TEST(DurableIo, AWriteThatFailsMidwayLeavesNoSidecarAndTheOldFile) {
  // CR4 #145: F08's injection fails the first write; here the disk fills
  // partway through the file. The child's files may not grow past 16 KiB
  // of the 64 KiB being written, and the kernel fails the write that
  // crosses (EFBIG). The same holds: the old file, and nothing beside it.
  using seeml::testing::PastTheLimit;
  ScopedTempDir dir;
  const std::string path = dir.File("state.bin");
  const std::vector<uint8_t> old = {1, 2, 3, 4};
  ASSERT_OK(WriteFileDurable(path, old.data(), old.size()));
  const std::vector<uint8_t> next(64 << 10, 0xCD);
  const int status =
      seeml::testing::RunUnderFileSizeLimit(16 << 10, PastTheLimit::kFail, [&] {
    auto r = WriteFileDurable(path, next.data(), next.size());
    if (r) return 1;
    if (r.error().find("short write") == std::string::npos) return 2;
    auto bytes = ReadFileBytes(path);
    if (!bytes || *bytes != old) return 3;
    if (SizesOf(dir.path(), "") != std::vector<uint64_t>{old.size()}) return 4;
    return 0;
  });
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(Checkpoint, AWriterKilledMidSaveLeavesTheLastCheckpointWhole) {
  // CR4 #145, kill mid-save: the process dies partway through a checkpoint
  // (SIGXFSZ's default action at the child's 64 KiB file-size limit). The
  // rename never ran, so the destination is the last checkpoint, whole —
  // it loads, with its step and its bytes — and the next save goes
  // through. The dead writer's sidecar stays behind, short of the full
  // file — the proof the writer died mid-file — until the next save of the
  // same path collects it (CR4 #221: a full checkpoint's size per kill,
  // which nothing else ever removed).
  using seeml::testing::PastTheLimit;
  ScopedTempDir dir;
  const std::string path = dir.File("run.ckpt");
  const uint64_t hash = 0x5EEC;
  const std::vector<uint8_t> last(4096, 1);
  ASSERT_OK(SaveCheckpointFile(path, hash, 3, last.data(), last.size()));
  const std::vector<uint8_t> next(1 << 20, 2);
  const int status =
      seeml::testing::RunUnderFileSizeLimit(64 << 10, PastTheLimit::kKill, [&] {
    (void)SaveCheckpointFile(path, hash, 9, next.data(), next.size());
    return 0;  // reached only if the writer survived
  });
  ASSERT_TRUE(WIFSIGNALED(status));
  EXPECT_EQ(WTERMSIG(status), SIGXFSZ);
  std::vector<uint8_t> back(last.size());
  ASSERT_OK_AND_ASSIGN(
      uint64_t step, LoadCheckpointFile(path, hash, last.size(), back.data()));
  EXPECT_EQ(step, uint64_t{3});
  EXPECT_TRUE(back == last);
  const std::vector<uint64_t> sidecars = SizesOf(dir.path(), "run.ckpt.tmp.");
  ASSERT_EQ(sidecars.size(), size_t{1});
  EXPECT_LE(sidecars[0], uint64_t{64 << 10});
  ASSERT_OK(SaveCheckpointFile(path, hash, 9, next.data(), next.size()));
  std::vector<uint8_t> now(next.size());
  ASSERT_OK_AND_ASSIGN(uint64_t step2,
                       LoadCheckpointFile(path, hash, next.size(), now.data()));
  EXPECT_EQ(step2, uint64_t{9});
  EXPECT_TRUE(now == next);
  EXPECT_TRUE(SizesOf(dir.path(), "run.ckpt.tmp.").empty());
}

TEST(Checkpoint, ASaveCollectsOnlyDeadWritersSidecarsOfItsPath) {
  // CR4 #221 item 6: the sweep takes `<path>.tmp.<pid>.<n>` of a process
  // that no longer exists — and nothing else: not a live process's (this
  // one's, or the parent's), not another path's, not a name of another
  // shape.
  ScopedTempDir dir;
  const pid_t dead = ::fork();
  if (dead == 0) ::_exit(0);
  ASSERT_GT(dead, 0);
  int status = 0;
  ASSERT_EQ(::waitpid(dead, &status, 0), dead);  // reaped: no such process
  const std::string d = std::to_string(dead);
  const std::string live = std::to_string(::getppid());
  const std::string self = std::to_string(::getpid());
  const std::vector<std::string> collected = {"run.ckpt.tmp." + d + ".0",
                                              "run.ckpt.tmp." + d + ".17"};
  const std::vector<std::string> kept = {"run.ckpt.tmp." + live + ".0",
                                         "run.ckpt.tmp." + self + ".3",
                                         "other.ckpt.tmp." + d + ".0",
                                         "run.ckpt.tmp." + d + ".0.bak",
                                         "run.ckpt.tmp." + d,
                                         "run.ckpt.tmp.x" + d + ".0",
                                         "run.ckpt.lock"};
  for (const auto& names : {collected, kept})
    for (const std::string& name : names)
      std::ofstream(dir.File(name)) << "leftover";
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(SaveCheckpointFile(dir.File("run.ckpt"), kPlanHash, 3, seg.data(),
                               kBytes));
  for (const std::string& name : collected)
    EXPECT_FALSE(std::filesystem::exists(dir.File(name)));
  for (const std::string& name : kept)
    EXPECT_TRUE(std::filesystem::exists(dir.File(name)));
}
#endif  // _WIN32

namespace forge {

constexpr size_t kV5At = sizeof(CkptHeader) + sizeof(CkptHeaderV4Tail);
constexpr size_t kV6At = kV5At + sizeof(CkptHeaderV5Tail);
constexpr size_t kHashAt = kV6At + offsetof(CkptHeaderV6Tail, header_hash);

void Put(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()),
          static_cast<std::streamsize>(bytes.size()));
}

/// One header field rewritten and the header hash recomputed: past the
/// integrity check, so the bounds are what a load meets.
template <class T>
std::vector<uint8_t> Field(std::vector<uint8_t> raw, size_t at, T value) {
  std::memcpy(raw.data() + at, &value, sizeof(value));
  std::memset(raw.data() + kHashAt, 0, 8);
  const uint64_t h = seeml::update::ContentHash64(raw.data(), kCkptHeaderBytes);
  std::memcpy(raw.data() + kHashAt, &h, 8);
  return raw;
}

}  // namespace forge

TEST(Checkpoint, TheV6TailRoundTrips) {
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  CheckpointRecord record;
  record.step = 12;
  record.horizon_steps = 30;
  record.has_binding = true;
  record.corpus_hash = 0xC0FFEE;
  record.split_hash = 0x5917;
  record.backend = kCkptBackendMetal;
  record.has_windows = true;
  record.window = 6;
  record.window_count = 12;
  record.first_window_sum = 23.5;
  for (uint32_t i = 0; i < kCkptWindowMax; ++i)
    record.last_losses[i] = 0.25f * static_cast<float>(i);
  ASSERT_OK(SaveCheckpointRecord(dir.File("v6.ckpt"), kPlanHash, record,
                                 seg.data(), kBytes));
  std::vector<uint8_t> dst(kBytes);
  ASSERT_OK_AND_ASSIGN(
      CheckpointRecord got,
      LoadCheckpointRecord(dir.File("v6.ckpt"), kPlanHash, kBytes, dst.data()));
  EXPECT_EQ(got.corpus_hash, 0xC0FFEEu);
  EXPECT_EQ(got.split_hash, 0x5917u);
  EXPECT_EQ(got.backend, kCkptBackendMetal);
  EXPECT_TRUE(got.has_windows);
  EXPECT_EQ(got.window, 6u);
  EXPECT_EQ(got.window_count, 12u);
  EXPECT_EQ(got.first_window_sum, 23.5);
  for (uint32_t i = 0; i < kCkptWindowMax; ++i)
    EXPECT_EQ(got.last_losses[i], 0.25f * static_cast<float>(i));
}

TEST(Checkpoint, TheHeaderHashCoversEveryHeaderByte) {
  // CR4 #221 design 1: only the payloads were hashed, so a flipped header
  // bit — the step, a loss, a flag — loaded as read. Every one of the 240
  // header bytes is now under the integrity hash, checked before any field
  // is read; a refused load leaves the arena untouched.
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  CheckpointRecord record;
  record.step = 6;
  record.horizon_steps = 30;
  record.has_windows = true;
  record.window = 6;
  record.window_count = 6;
  ASSERT_OK(SaveCheckpointRecord(dir.File("c.ckpt"), kPlanHash, record,
                                 seg.data(), kBytes));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> raw,
                       ReadFileBytes(dir.File("c.ckpt")));
  // Past magic and version (whose own checks come first), every byte.
  for (size_t at = 8; at < kCkptHeaderBytes; ++at) {
    std::vector<uint8_t> flipped = raw;
    flipped[at] ^= 0x01;
    forge::Put(dir.File("f.ckpt"), flipped);
    std::vector<uint8_t> dst(kBytes, 0xFF);
    const auto r =
        LoadCheckpointRecord(dir.File("f.ckpt"), kPlanHash, kBytes, dst.data());
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "integrity hash");
    EXPECT_TRUE(std::all_of(dst.begin(), dst.end(),
                            [](uint8_t b) { return b == 0xFF; }));
    EXPECT_FALSE(PeekCheckpointRecord(dir.File("f.ckpt")).has_value());
  }
  // A trailing byte, and a short file, are refused by the stated length.
  std::vector<uint8_t> longer = raw;
  longer.push_back(0);
  forge::Put(dir.File("long.ckpt"), longer);
  EXPECT_ERROR_CONTAINS(PeekCheckpointRecord(dir.File("long.ckpt")),
                        "trailing bytes");
  forge::Put(dir.File("short.ckpt"),
             std::vector<uint8_t>(raw.begin(), raw.end() - 1));
  EXPECT_ERROR_CONTAINS(PeekCheckpointRecord(dir.File("short.ckpt")),
                        "truncated checkpoint");
  forge::Put(dir.File("cut.ckpt"),
             std::vector<uint8_t>(raw.begin(), raw.begin() + 100));
  EXPECT_ERROR_CONTAINS(PeekCheckpointRecord(dir.File("cut.ckpt")),
                        "the header is cut short");
}

TEST(Checkpoint, EveryFieldIsHeldToABoundAndTheRefusalNamesIt) {
  // CR4 #221 design 2: past the hash (the forgeries below are resealed),
  // each field is held to the bounds the file alone sets.
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  CheckpointRecord record;
  record.step = 6;
  record.horizon_steps = 30;
  record.has_val_initial = true;
  record.val_initial_loss = 2.0f;
  record.has_best = true;
  record.best_step = 6;
  record.best_loss = 1.0f;
  record.has_windows = true;
  record.window = 6;
  record.window_count = 6;
  ASSERT_OK(SaveCheckpointRecord(dir.File("c.ckpt"), kPlanHash, record,
                                 seg.data(), kBytes));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> raw,
                       ReadFileBytes(dir.File("c.ckpt")));
  using forge::kV5At;
  using forge::kV6At;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const struct {
    std::vector<uint8_t> bytes;
    const char* says;
  } cases[] = {
      {forge::Field(raw, offsetof(CkptHeader, step), uint64_t{31}),
       "field 'step'"},
      {forge::Field(raw, kV5At + offsetof(CkptHeaderV5Tail, flags),
                    uint32_t{1u << 9}),
       "field 'flags'"},
      {forge::Field(raw,
                    kV5At + offsetof(CkptHeaderV5Tail, val_initial_loss_bits),
                    std::bit_cast<uint32_t>(nan)),
       "field 'val_initial_loss'"},
      {forge::Field(raw, kV5At + offsetof(CkptHeaderV5Tail, best_loss_bits),
                    std::bit_cast<uint32_t>(inf)),
       "field 'best_loss'"},
      {forge::Field(raw, kV5At + offsetof(CkptHeaderV5Tail, best_step),
                    uint64_t{4}),
       "field 'best_step'"},
      {forge::Field(raw, kV5At + offsetof(CkptHeaderV5Tail, stale_evals),
                    uint32_t{7}),
       "field 'stale_evals'"},
      {forge::Field(raw, kV6At + offsetof(CkptHeaderV6Tail, backend),
                    uint32_t{9}),
       "field 'backend'"},
      {forge::Field(raw, kV6At + offsetof(CkptHeaderV6Tail, window),
                    uint32_t{kCkptWindowMax + 1}),
       "field 'window'"},
      {forge::Field(raw, kV6At + offsetof(CkptHeaderV6Tail, window_count),
                    uint64_t{7}),
       "field 'window_count'"},
      {forge::Field(raw, kV6At + offsetof(CkptHeaderV6Tail, last_losses_bits),
                    std::bit_cast<uint32_t>(nan)),
       "field 'last_losses'"},
      {forge::Field(raw, offsetof(CkptHeader, persistent_size), ~uint64_t{0}),
       "field 'persistent_size'"},
  };
  for (const auto& c : cases) {
    forge::Put(dir.File("f.ckpt"), c.bytes);
    std::vector<uint8_t> dst(kBytes, 0xFF);
    const auto r =
        LoadCheckpointRecord(dir.File("f.ckpt"), kPlanHash, kBytes, dst.data());
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), c.says);
    EXPECT_TRUE(std::all_of(dst.begin(), dst.end(),
                            [](uint8_t b) { return b == 0xFF; }));
  }
}

TEST(Checkpoint, AnOlderVersionIsRefusedNamingBoth) {
  // CR4 #221: a v3-v5 file cannot carry the bindings; it is refused with
  // both versions named — never read as an unbound checkpoint.
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(SaveCheckpointFile(dir.File("c.ckpt"), kPlanHash, 3, seg.data(),
                               kBytes, 10));
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> raw,
                       ReadFileBytes(dir.File("c.ckpt")));
  for (const uint32_t version : {3u, 4u, 5u, 7u}) {
    std::vector<uint8_t> old = raw;
    std::memcpy(old.data() + offsetof(CkptHeader, version), &version, 4);
    if (version < kCkptVersion)
      old.erase(old.begin() + static_cast<ptrdiff_t>(forge::kV6At),
                old.begin() + static_cast<ptrdiff_t>(kCkptHeaderBytes));
    forge::Put(dir.File("old.ckpt"), old);
    const std::string says = "format v" + std::to_string(version) +
                             "; this runtime reads v" +
                             std::to_string(kCkptVersion);
    EXPECT_ERROR_CONTAINS(PeekCheckpointRecord(dir.File("old.ckpt")), says);
    std::vector<uint8_t> dst(kBytes);
    EXPECT_ERROR_CONTAINS(LoadCheckpointRecord(dir.File("old.ckpt"), kPlanHash,
                                               kBytes, dst.data()),
                          says);
  }
}

TEST(Checkpoint, TheBindingTravelsOnlyWhenSaidTo) {
  // CR4 #145 F71: has_binding was never written, and every v5 file read as
  // bound — one saved through the v3/v4-shaped call (zero binding fields)
  // made a resume refuse any real seed or split. The bit round-trips both
  // ways, through the load and the peek.
  ScopedTempDir dir;
  const std::vector<uint8_t> seg = Segment();
  ASSERT_OK(SaveCheckpointFile(dir.File("plain.ckpt"), kPlanHash, 3, seg.data(),
                               kBytes, 10));
  std::vector<uint8_t> dst(kBytes, 0);
  ASSERT_OK_AND_ASSIGN(CheckpointRecord plain,
                       LoadCheckpointRecord(dir.File("plain.ckpt"), kPlanHash,
                                            kBytes, dst.data()));
  EXPECT_FALSE(plain.has_binding);
  ASSERT_OK_AND_ASSIGN(CheckpointRecord plain_peek,
                       PeekCheckpointRecord(dir.File("plain.ckpt")));
  EXPECT_FALSE(plain_peek.has_binding);
  CheckpointRecord bound;
  bound.step = 3;
  bound.has_binding = true;
  bound.shuffle_origin = 77;
  bound.train_samples = 90;
  bound.val_samples = 10;
  ASSERT_OK(SaveCheckpointRecord(dir.File("bound.ckpt"), kPlanHash, bound,
                                 seg.data(), kBytes));
  ASSERT_OK_AND_ASSIGN(CheckpointRecord got,
                       LoadCheckpointRecord(dir.File("bound.ckpt"), kPlanHash,
                                            kBytes, dst.data()));
  EXPECT_TRUE(got.has_binding);
  EXPECT_EQ(got.shuffle_origin, 77u);
  ASSERT_OK_AND_ASSIGN(CheckpointRecord peek,
                       PeekCheckpointRecord(dir.File("bound.ckpt")));
  EXPECT_TRUE(peek.has_binding);
  // The fields without the flag are not a binding.
  CheckpointRecord unsaid = bound;
  unsaid.has_binding = false;
  ASSERT_OK(SaveCheckpointRecord(dir.File("unsaid.ckpt"), kPlanHash, unsaid,
                                 seg.data(), kBytes));
  ASSERT_OK_AND_ASSIGN(CheckpointRecord u,
                       PeekCheckpointRecord(dir.File("unsaid.ckpt")));
  EXPECT_FALSE(u.has_binding);
}

}  // namespace
