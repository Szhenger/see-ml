"""RI B1/B2 (class T): tests that fail when a guard rule is removed. Applies to a tree at origin/main
(46fd26c) and gives the two files of PR #286 (claude/ri-b-guard-tests), line for line."""
def edit(path, old, new):
    s = open(path).read()
    if s.count(old) != 1:  # not an assert: `python -O` strips those, and the edit would be skipped
        raise SystemExit(f"{path}: {old[:60]!r} occurs {s.count(old)} times, not once")
    open(path, 'w').write(s.replace(old, new))

# --- B1: every written operand laid over another is refused -------------------------------------
edit('test/runtime/verifier/verifier_test.cc',
"""TEST(PlanValidator, TheOperandTableCoversEveryOpcode) {""",
"""TEST(PlanValidator, EveryWrittenOperandLaidOverAnotherIsRefused) {
  // The kernels hold their pointers SEEML_RESTRICT, so a written range over
  // another operand of the same instruction is undefined behaviour inside
  // the bounds the test above proves. The validator ends each case with its
  // aliasing proof; until 2026-12-22 that proof could be deleted for twenty
  // opcode families and no suite failed (review 2026-12-21, S07-4): the
  // table moved each operand to the end of its space and into the other
  // space, never onto a sibling. One row per opcode form is enough here
  // too: each written operand is laid at the start of each other operand of
  // its address space, in turn.
  size_t pairs = 0;
  for (const OperandRow& row : OperandRows()) {
    const PlacedRow placed = Place(row);
    for (const Operand& written : row.operands) {
      if (!written.write) continue;
      for (const Operand& other : row.operands) {
        // A rodata-only operand is in the other address space: no write
        // reaches it (a written ref in rodata is the bounds test's row).
        if (&other == &written || other.rodata_only) continue;
        up::UpdateInstruction ins = placed.ins;
        const uint64_t over = WordOf(ins, other.slot);
        WordOf(ins, written.slot) = over;
        ++pairs;
        const std::string where =
            std::string(row.name) + ": written operand word " +
            std::to_string(written.slot) + " laid over operand word " +
            std::to_string(other.slot);
        const auto r = Validate(ins, placed);
        if (r.has_value())
          ADD_FAILURE(where + " was accepted");
        else if (r.error().find("alias a written range") == std::string::npos)
          ADD_FAILURE(where + " was refused for another reason: " + r.error());
      }
    }
  }
  // The table has rows with one operand only (kNop, kFill, kClipNorm,
  // kRopeTable): they contribute no pair, and that is all that may.
  EXPECT_GT(pairs, size_t{100});
}

TEST(PlanValidator, TheOperandTableCoversEveryOpcode) {""")

# --- B2: the emit-entry rule ------------------------------------------------------------------------
edit('test/runtime/dispatcher/engine_test.cc',
"""// =============================================================================
// The feeder boundary
// =============================================================================
""",
"""TEST(EngineContract, ExecutorContractHoldsEveryEmitEntryInsideTheArena) {
  // RunMerge and CommitToModel read arena + arena_offset for byte_size / 4
  // floats with no check of their own: this rule is their bounds proof.
  // Until 2026-12-22 no test named it, and deleting it failed nothing
  // (review 2026-12-21, S07-2).
  up::PlanHeader header{};
  header.arena_size = 1024;
  const auto verdict = [&](uint64_t arena_offset, uint64_t byte_size) {
    const up::EmitEntry entry{.smf_data_offset = 0,
                              .byte_size = byte_size,
                              .arena_offset = arena_offset};
    return VerifyExecutorContract({}, {}, {}, {}, std::span(&entry, 1), {},
                                  header);
  };
  EXPECT_OK(verdict(0, 1024));  // the whole arena
  EXPECT_OK(verdict(1016, 8));  // flush against its end
  EXPECT_ERROR_CONTAINS(verdict(1016, 12), "emit entry outside the arena");
  EXPECT_ERROR_CONTAINS(verdict(1024, 4), "emit entry outside the arena");
  // The sum of offset and size wraps: the rule must not form it.
  EXPECT_ERROR_CONTAINS(verdict(UINT64_MAX - 3, 8),
                        "emit entry outside the arena");
  EXPECT_ERROR_CONTAINS(verdict(2, 8), "emit entry misaligned");
  EXPECT_ERROR_CONTAINS(verdict(8, 6), "emit entry misaligned");
}

// =============================================================================
// The feeder boundary
// =============================================================================
""")

# --- B2: the class-label bound over backward widths and every program -------------------------------
edit('test/runtime/dispatcher/engine_test.cc',
"""TEST(CoverageTable, TheMaskedLossFlagAndTheMaskedOpcodesAgree) {""",
"""TEST(CoverageTable, TheLabelBoundCoversBackwardWidthsInEveryProgram) {
  // The forward widths are held equal across programs (the test above), so
  // what the label bound adds is the BACKWARD opcodes' widths, and a
  // softmax that sits in the merge or the step program alone. The kernels
  // index a row with the raw label (dlogits[n * C + label] -= scale), so a
  // bound that misses one of them is an out-of-bounds write. Until
  // 2026-12-22 the bound could ignore the backward opcodes, or scan the
  // train and eval programs only, and no suite failed (review 2026-12-21,
  // S07-3). The fixture's labels are 0 and 1; the planted backward softmax
  // has one class.
  const std::vector<uint8_t> plan = MlpPlan();
  ASSERT_FALSE(plan.empty());
  for (int p = 0; p < kPrograms; ++p) {
    OpenPlan open(plan);
    ASSERT_TRUE(open.Count(p) > 0);
    const uint64_t probs = open.Scratch(kBatch * 4 * sizeof(float), 0);
    const uint64_t seed = open.Scratch(16, 1);
    const uint64_t dlogits = open.Scratch(kBatch * 4 * sizeof(float), 2);
    ASSERT_TRUE(probs != UINT64_MAX && seed != UINT64_MAX &&
                dlogits != UINT64_MAX);
    up::UpdateInstruction bwd{};
    bwd.opcode = static_cast<uint16_t>(up::OpCode::kSoftmaxXEntBwd);
    bwd.in[0] = up::MakeArenaRef(probs);
    bwd.in[1] = open.h.label_ref;
    bwd.in[2] = up::MakeArenaRef(seed);
    bwd.in[3] = up::MakeArenaRef(dlogits);
    bwd.out[0] = open.h.batch;
    bwd.out[1] = 1;  // narrower than the plan's 3 classes
    open.Replace(p, 0, bwd);
    const std::vector<uint8_t> edited = open.Sealed();
    UpdateEngine engine;
    // Backward widths are not an agreement rule: the plan loads.
    ASSERT_OK(engine.LoadFromMemory(edited.data(), edited.size()));
    ASSERT_OK_AND_ASSIGN(Dataset data, MakeClassificationData(32, kInDim, 3));
    const auto r = engine.Train(data, 1, QuietOptions());
    std::printf("  [ %-5s ] label bound: %s\\n", kProgramName[p],
                r.has_value() ? "NOT narrowed" : r.error().c_str());
    ASSERT_FALSE(r.has_value());
    EXPECT_STR_CONTAINS(r.error(), "outside [0, 1)");
  }
}

TEST(CoverageTable, TheMaskedLossFlagAndTheMaskedOpcodesAgree) {""")
print("applied")
