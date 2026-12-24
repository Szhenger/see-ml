"""RI A3 (class B0 for training bits): the call's last step, when it falls on the evaluation cadence, is
scored inside the loop before its checkpoint. Applies to a tree at origin/main (46fd26c) and gives
update_engine.cc as PR #288 has it (claude/ri-a3-continued-run), line for line. The pull request's three
witness tests (update_engine_test.cc) are not in this script."""
def edit(path, old, new):
    s = open(path).read()
    if s.count(old) != 1:  # not an assert: `python -O` strips those, and the edit would be skipped
        raise SystemExit(f"{path}: {old[:70]!r} occurs {s.count(old)} times, not once")
    open(path, 'w').write(s.replace(old, new))
E = 'runtime/dispatcher/update_engine.cc'
edit(E,
"""      // Periodic evaluation (E9): every eval_every steps, except the last
      // one, which the bracketing evaluation below scores. Before the
      // checkpoint, so a checkpoint written this step carries the verdict.
      // The eval program writes transients only, and the train program
      // writes every transient it reads, so this changes no training bit.
      bool out_of_patience = false;
      // Keyed on the GLOBAL step: a resume re-enters mid-run, and keying
      // on this call's count would evaluate at different steps than the
      // uninterrupted run — and so, possibly, keep a different best.
      if (track_best && step_ % eval_every == 0 && s + 1 < start + steps) {
        auto v = EvaluateMetrics(*options.validation);
        if (!v) return std::unexpected(v.error());
        ++report->evaluations;
        out_of_patience = gate_.Observe(arena_, header_.persistent_size, step_,
                                        v->loss, v->accuracy, options.patience);
        if (options.log_every)
""",
"""      // Periodic evaluation (E9): every eval_every steps. Before the
      // checkpoint, so a checkpoint written this step carries the verdict.
      // The eval program writes transients only, and the train program
      // writes every transient it reads, so this changes no training bit.
      //
      // The call's last step is scored here too when it falls on the
      // cadence, as the uninterrupted run scores it. It used to be left to
      // the bracketing evaluation, which runs after this step's checkpoint
      // is on disk: that file carried the gate as of the evaluation before,
      // so a run continued from it never learned the score of the state it
      // starts from, could not hold a later state to it, and committed a
      // worse one over it (review 2026-12-21). The bracket takes this score
      // (CloseValidation). The last step is still not counted in
      // `evaluations`, logs no periodic line and ends no call by patience:
      // a call's report is what it was.
      bool out_of_patience = false;
      const bool last_step = s + 1 == start + steps;
      // Keyed on the GLOBAL step: a resume re-enters mid-run, and keying
      // on this call's count would evaluate at different steps than the
      // uninterrupted run — and so, possibly, keep a different best.
      if (track_best && step_ % eval_every == 0) {
        auto v = EvaluateMetrics(*options.validation);
        if (!v) return std::unexpected(v.error());
        report->val_last_loss = v->loss;
        report->val_last_accuracy = v->accuracy;
        if (!last_step) ++report->evaluations;
        out_of_patience =
            gate_.Observe(arena_, header_.persistent_size, step_, v->loss,
                          v->accuracy, options.patience) &&
            !last_step;
        if (options.log_every && !last_step)
""")
edit(E,
"""std::expected<void, std::string> UpdateEngine::CloseValidation(
    const TrainOptions& options, bool track_best, TrainReport* report) {
  auto v = EvaluateMetrics(*options.validation);
  if (!v) return std::unexpected(v.error());
  report->val_last_loss = v->loss;
  report->val_last_accuracy = v->accuracy;
  if (track_best) {
    if (v->loss < gate_.best_loss)
      gate_.Snapshot(arena_, header_.persistent_size, step_, v->loss,
                     v->accuracy);
""",
"""std::expected<void, std::string> UpdateEngine::CloseValidation(
    const TrainOptions& options, bool track_best, TrainReport* report) {
  // A call that ran its steps to the end, on a last step the cadence
  // names, scored that step inside the loop — before its checkpoint, so
  // the file carries the verdict — and the gate has observed it: its score
  // is the report's already. Every other end (no step run, a stop by
  // patience, a last step off the cadence) is scored here, as before.
  const bool scored_in_loop = track_best && report->steps > 0 &&
                              !report->stopped_by_patience &&
                              step_ % report->eval_every == 0;
  if (!scored_in_loop) {
    auto v = EvaluateMetrics(*options.validation);
    if (!v) return std::unexpected(v.error());
    report->val_last_loss = v->loss;
    report->val_last_accuracy = v->accuracy;
    if (track_best && v->loss < gate_.best_loss)
      gate_.Snapshot(arena_, header_.persistent_size, step_, v->loss,
                     v->accuracy);
  }
  if (track_best) {
""")
edit(E,
"""                     static_cast<unsigned long long>(gate_.best_step),
                     gate_.best_loss, static_cast<unsigned long long>(step_),
                     v->loss);
    }
    report->best_step = gate_.best_step;
    report->val_final_loss = gate_.best_loss;
    report->val_final_accuracy = gate_.best_accuracy;
  } else {
    report->val_final_loss = v->loss;
    report->val_final_accuracy = v->accuracy;
  }
  return {};
}
""",
"""                     static_cast<unsigned long long>(gate_.best_step),
                     gate_.best_loss, static_cast<unsigned long long>(step_),
                     report->val_last_loss);
    }
    report->best_step = gate_.best_step;
    report->val_final_loss = gate_.best_loss;
    report->val_final_accuracy = gate_.best_accuracy;
  } else {
    report->val_final_loss = report->val_last_loss;
    report->val_final_accuracy = report->val_last_accuracy;
  }
  return {};
}
""")
print("applied")
