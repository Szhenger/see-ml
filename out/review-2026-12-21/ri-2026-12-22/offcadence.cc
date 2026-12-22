// S08a-engine reproductions. Links the tree's own objects (build/*.o, read
// only); writes only under the directory given as argv[1].
//
//   R1  a run cut at a call boundary (horizon_steps) gates differently from
//       the uninterrupted run (finding 4)
//   R2  a Train that fails AFTER a successful resume leaves the engine and
//       the feeder at the checkpoint (finding 3)
//   R3  record_loss_curve + a huge step count throws out of Train (finding 2)
//   R4  the evaluation's error path restores the serving position under a
//       live feeder, whose destructor then overwrites it (finding 1; shown at
//       the pipeline level with the engine's own call order)
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "compiler/driver/update_compiler.h"
#include "runtime/dispatcher/update_engine.h"
#include "runtime/pipeline/batch_pipeline.h"
#include "runtime/pipeline/dataset.h"
#include "source/parallel/parallel_for.h"
#include "source/plan/update_types.h"
#include "test/support/builders.h"

using namespace seeml::update;
using seeml::testing::BaseConfig;
using seeml::testing::MakeClassificationData;
using seeml::testing::MakeMlp;
using seeml::update_rt::BatchPipeline;
using seeml::update_rt::Dataset;
using seeml::update_rt::TrainOptions;
using seeml::update_rt::UpdateEngine;

namespace {

constexpr int64_t kInDim = 6;
constexpr int64_t kBatch = 4;

std::vector<uint8_t> CompilePlan(UpdateConfig config, uint64_t seed = 1) {
  SmfModel model = MakeMlp(kInDim, 10, 3, seed);
  auto compiled = UpdateCompiler(config).Compile(model);
  if (!compiled) {
    std::fprintf(stderr, "compile: %s\n", compiled.error().c_str());
    std::abort();
  }
  return compiled->plan;
}

TrainOptions Quiet() {
  TrainOptions o;
  o.log_every = 0;
  return o;
}

std::vector<uint8_t> Persistent(UpdateEngine& e) {
  return std::vector<uint8_t>(e.arena(), e.arena() + e.header().persistent_size);
}

// The suite's own portable corpus (update_engine_test.cc, best_state).
Dataset PortableSet(uint64_t n, uint64_t sample_seed, uint64_t rule) {
  auto unit = [](std::mt19937_64& g) {
    return static_cast<float>(
        static_cast<double>(g() >> 40) / static_cast<double>(1ull << 23) - 1.0);
  };
  std::mt19937_64 wr(rule), xr(sample_seed);
  std::vector<float> w(kInDim), x(n * kInDim);
  for (float& v : w) v = unit(wr);
  std::vector<uint8_t> labels(n * sizeof(int32_t));
  auto* lab = reinterpret_cast<int32_t*>(labels.data());
  for (uint64_t i = 0; i < n; ++i) {
    float dot = 0.0f;
    for (int64_t c = 0; c < kInDim; ++c) {
      x[i * kInDim + c] = unit(xr);
      dot += x[i * kInDim + c] * w[c];
    }
    lab[i] = dot > 0.0f ? 1 : 0;
  }
  auto d = Dataset::FromMemory(std::move(x), std::move(labels), n, kInDim, 1, 0);
  if (!d) std::abort();
  return std::move(*d);
}
Dataset TrainSet() {
  Dataset d = PortableSet(8, 101, 7);
  d.EnableShuffle(3);
  return d;
}
Dataset ValSet() { return PortableSet(96, 202, 7); }
std::vector<uint8_t> OverfitPlan() {
  UpdateConfig config = BaseConfig(kBatch);
  config.optimizer.lr = 0.02f;
  return CompilePlan(config, 4);
}

template <class T>
T Must(std::expected<T, std::string> r, const char* what) {
  if (!r) {
    std::fprintf(stderr, "%s: %s\n", what, r.error().c_str());
    std::abort();
  }
  return std::move(*r);
}
void MustOk(std::expected<void, std::string> r, const char* what) {
  if (!r) {
    std::fprintf(stderr, "%s: %s\n", what, r.error().c_str());
    std::abort();
  }
}


// The off-cadence case: a call whose last step is on the checkpoint cadence but off the evaluation
// cadence. The two halves of A3's invariant part here: "the steps the gate scores are a function of
// the run" says the continued run must ignore the first leg's closing score of that step (the
// uninterrupted run never scores it); "a checkpoint carries every verdict reached at or before its
// step" says it must not. This prints what the engine does.
}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : ".";
  const std::vector<uint8_t> plan = OverfitPlan();
  const uint64_t kSteps = 12;
  struct Case { uint64_t eval_every, ckpt_every, cut; };
  const Case cases[] = {{4, 3, 6}, {4, 3, 9}, {4, 2, 6}, {4, 2, 10}, {5, 2, 6}, {5, 2, 8},
                        {3, 2, 4}, {3, 2, 8}, {3, 2, 10}, {2, 2, 6}};
  int conflict = 0;
  for (const Case& c : cases) {
    UpdateEngine straight;
    MustOk(straight.LoadFromMemory(plan.data(), plan.size()), "load");
    Dataset d1 = TrainSet(), v1 = ValSet();
    TrainOptions o = Quiet();
    o.validation = &v1;
    o.eval_every = c.eval_every;
    const auto whole = Must(straight.Train(d1, kSteps, o), "straight");
    const std::vector<uint8_t> want = Persistent(straight);
    const std::string ckpt = dir + "/off.ckpt";
    std::remove(ckpt.c_str());
    seeml::update_rt::TrainReport head;
    {
      UpdateEngine first;
      MustOk(first.LoadFromMemory(plan.data(), plan.size()), "load");
      Dataset d2 = TrainSet(), v2 = ValSet();
      TrainOptions leg1 = o;
      leg1.validation = &v2;
      leg1.horizon_steps = kSteps;
      leg1.checkpoint_path = ckpt;
      leg1.checkpoint_every = c.ckpt_every;
      head = Must(first.Train(d2, c.cut, leg1), "leg 1");
    }
    UpdateEngine resumed;
    MustOk(resumed.LoadFromMemory(plan.data(), plan.size()), "load");
    Dataset d3 = TrainSet(), v3 = ValSet();
    TrainOptions leg2 = o;
    leg2.validation = &v3;
    leg2.checkpoint_path = ckpt;
    leg2.resume = true;
    const auto rest = Must(resumed.Train(d3, 0, leg2), "leg 2");
    const bool same = Persistent(resumed) == want;
    const bool worse = rest.val_final_loss > head.val_final_loss;
    const bool on_cadence = c.cut % c.eval_every == 0;
    if (!on_cadence && same && worse) ++conflict;
    std::printf("eval %llu ckpt %llu cut %2llu (%s cadence): whole best %2llu %.9g | leg 1 best %2llu %.9g | "
                "leg 2 best %2llu %.9g | two legs %s the whole run; leg 2 %s leg 1\n",
                (unsigned long long)c.eval_every, (unsigned long long)c.ckpt_every, (unsigned long long)c.cut,
                on_cadence ? "on " : "off", (unsigned long long)whole.best_step, (double)whole.val_final_loss,
                (unsigned long long)head.best_step, (double)head.val_final_loss,
                (unsigned long long)rest.best_step, (double)rest.val_final_loss,
                same ? "commit" : "DO NOT commit", worse ? "commits WORSE than" : "commits no worse than");
  }
  std::printf("off-cadence cuts where the two legs match the whole run AND commit worse than leg 1: %d\n", conflict);
  return 0;
}
