// =============================================================================
// The recipe (S4 #150): strict scalar parsing, every field held to its bound
// with a diagnostic naming the field, the cross-field rules — each of the
// review's inputs (N15, N18, N20, N24, N26, N27, F56, F63) refused — the
// recipe file's strict reader, the resolved recipe's identity, and the
// runner's flag rules.
// =============================================================================

#include <cmath>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "source/recipe/recipe.h"
#include "source/recipe/recipe_file.h"
#include "source/recipe/run_flags.h"
#include "test/framework/seetest.h"

namespace {

using namespace seeml::update;
using recipe::Apply;
using recipe::Inputs;
using recipe::Values;

TEST(Recipe, IntegersAreDigitsAlone) {
  uint64_t v = 7;
  // F56 / F63: strtoull skipped the space and negated the rest.
  for (const char* bad : {" -1", "-1", "+1", " 1", "1 ", "", "0x10", "1e3",
                          "18446744073709551616", "1.0"})
    EXPECT_FALSE(recipe::ParseU64Strict(bad, &v));
  EXPECT_EQ(v, 7u);  // untouched on refusal
  EXPECT_TRUE(recipe::ParseU64Strict("0", &v));
  EXPECT_EQ(v, 0u);
  EXPECT_TRUE(recipe::ParseU64Strict("18446744073709551615", &v));
  EXPECT_EQ(v, ~uint64_t{0});
  double d = 0;
  // strtod alone takes a hex float and skips every isspace() prefix.
  for (const char* bad :
       {"nan", "inf", "-inf", "infinity", " 1", "+1", "1x", "", "1e999",
        "0x1p-3", "0x10", "\r1", "\v1", "\f1", "1 "})
    EXPECT_FALSE(recipe::ParseF64Strict(bad, &d));
  // An embedded NUL is not the end of the text.
  EXPECT_FALSE(recipe::ParseF64Strict(std::string_view("1\0"
                                                       "2",
                                                       3),
                                      &d));
  EXPECT_TRUE(recipe::ParseF64Strict("-2.5e-1", &d));
  EXPECT_EQ(d, -0.25);
}

TEST(Recipe, EveryFieldIsHeldToItsBoundByName) {
  struct Case {
    const char* field;
    const char* value;
    const char* says;
  };
  const Case cases[] = {
      {"steps", " -1",
       "--steps (recipe field steps) must be an integer in [1, "},
      {"steps", "0", "--steps (recipe field steps) must be an integer in [1, "},
      {"data_batch", "-4", "--data-batch (recipe field data_batch)"},
      // N18: the rank was unbounded.
      {"lora_rank", "4097",
       "--lora-rank (recipe field lora_rank) must be an integer in [1, 4096], "
       "got '4097'"},
      {"lora_rank", "0", "must be an integer in [1, 4096]"},
      {"lora_alpha", "0", "must be a finite number in (0, 1e+06]"},
      // N26: the temperature is bounded at both ends, in f32.
      {"temperature", "0.0001", "must be a finite number in [0.001, 1000]"},
      {"temperature", "1001", "must be a finite number in [0.001, 1000]"},
      {"temperature", "nan", "--temperature (recipe field temperature)"},
      {"lr", "0", "must be a finite number in (0, 10]"},
      {"lr", "inf", "--lr (recipe field lr)"},
      {"min_lr_factor", "1.5", "must be a finite number in [0, 1]"},
      {"val_frac", "1", "must be a finite number in (0, 1)"},
      {"loss", "hinge",
       "must be one of xent|mse|kl|xent+kl|ctx-kl|xent+ctx-kl, got 'hinge'"},
      {"optimizer", "adam", "must be one of adamw|sgd"},
      {"quantize_base", "yes", "must be true or false"},
      {"grad_accum", "4294967296", "--grad-accum (recipe field grad_accum)"},
      // #223: the bound the device's header contract holds.
      {"grad_accum", "65537",
       "--grad-accum (recipe field grad_accum) must be an integer in "
       "[1, 65536], got '65537'"},
      {"memory_budget_mib", "0", "--memory-budget-mib"},
      // A nonzero text that underflows f32 is not the 0 a closed bound
      // admits (clip off, no decay): strtof's ERANGE refused it.
      {"clip_norm", "1e-60",
       "--clip-norm (recipe field clip_norm) must be a finite number in "
       "[0, 1e+06], got '1e-60': it underflows the f32 the plan stores"},
      {"weight_decay", "1e-60", "it underflows the f32 the plan stores"},
      {"weight_decay", "1e-40", "it underflows the f32 the plan stores"},
  };
  for (const Case& c : cases) {
    UpdateConfig config;
    Values v = {{c.field, c.value}};
    // The fields these need beside them, so the bound is what refuses.
    if (std::string(c.field) == "temperature") v["loss"] = "kl";
    if (std::string(c.field) == "min_lr_factor") v["lr_schedule"] = "cosine";
    EXPECT_ERROR_CONTAINS(Apply(v, {.teacher = true, .data = true}, &config),
                          c.says);
  }
  UpdateConfig config;
  EXPECT_ERROR_CONTAINS(Apply({{"learning_rate", "1"}}, {}, &config),
                        "unknown recipe field 'learning_rate'");
  // #190: a global clip measures one norm against clip_norm, so it needs one.
  EXPECT_ERROR_CONTAINS(
      Apply({{"clip_mode", "global"}}, {}, &config),
      "--clip-mode (recipe field clip_mode) global measures "
      "one norm to clip at clip_norm; it needs clip_norm > 0");
  EXPECT_OK(Apply({{"clip_mode", "global"}, {"clip_norm", "1"}}, {}, &config));
  EXPECT_TRUE(config.optimizer.clip_global);
  EXPECT_OK(Apply({{"clip_mode", "per_tensor"}}, {}, &config));
  EXPECT_FALSE(config.optimizer.clip_global);
  // A written zero is the zero the bound admits.
  EXPECT_OK(Apply({{"clip_norm", "0"}, {"weight_decay", "0.0"}}, {}, &config));
  EXPECT_EQ(config.optimizer.clip_norm, 0.0f);
  // ... and so is a written "-0": one zero, not the -0.0f whose bits were
  // another plan hash and another recipe hash for the same recipe.
  UpdateConfig negative_zero;
  EXPECT_OK(Apply({{"clip_norm", "-0"}, {"weight_decay", "-0.0"}}, {},
                  &negative_zero));
  EXPECT_FALSE(std::signbit(negative_zero.optimizer.clip_norm));
  EXPECT_FALSE(std::signbit(negative_zero.optimizer.weight_decay));
  EXPECT_EQ(recipe::RecipeHash(negative_zero), recipe::RecipeHash(config));
  // An open bound at zero still refuses it.
  EXPECT_ERROR_CONTAINS(Apply({{"lr", "-0"}}, {}, &negative_zero),
                        "must be a finite number in (0, 10]");
  // Every field of the table has a branch in Apply: none is validated and
  // then dropped. (A value inside each bound reaches the branch; a
  // cross-field refusal after it is another rule's.)
  for (const recipe::Field& f : recipe::kFields) {
    std::string value;
    switch (f.kind) {
      case recipe::Kind::kUInt:
        value = std::to_string(f.umin);
        break;
      case recipe::Kind::kFloat:
        value = recipe::Number((f.fmin + f.fmax) / 2);
        break;
      case recipe::Kind::kEnum:
        value =
            std::string(f.choices).substr(0, std::string(f.choices).find('|'));
        break;
      case recipe::Kind::kBool:
        value = "true";
        break;
      case recipe::Kind::kList:
        value = "w";
        break;
    }
    UpdateConfig each;
    auto applied =
        Apply({{f.name, value}}, {.teacher = true, .data = true}, &each);
    if (!applied)
      EXPECT_TRUE(applied.error().find("does not apply it") ==
                  std::string::npos);
  }
  // The f32 bound itself is admitted ("0.001" is 1e-3f).
  EXPECT_OK(Apply({{"temperature", "0.001"}, {"loss", "kl"}}, {.teacher = true},
                  &config));
  // The f32 stored is the text's own nearest one, not the nearest double's
  // narrowed, which rounds twice: this text sits just above the midpoint of
  // 1.0f and the next float, and its nearest double is that midpoint.
  UpdateConfig near_tie;
  EXPECT_OK(Apply({{"lr", "1.0000000596046448"}}, {}, &near_tie));
  EXPECT_EQ(near_tie.optimizer.lr, std::nextafter(1.0f, 2.0f));
}

TEST(Recipe, TheLossIsOneTableBothWays) {
  // Every spelling the field admits maps to one objective and back, and a
  // value with no row — a text, or a LossKind outside the enum — is
  // refused, never read as another objective (a fifth value used to fall
  // through to xent+kl).
  const std::string choices = recipe::FindField("loss")->choices;
  size_t rows = 0;
  for (const recipe::LossSpelling& l : recipe::kLossSpellings) {
    ASSERT_TRUE(recipe::LossKindOf(l.name).has_value());
    EXPECT_TRUE(*recipe::LossKindOf(l.name) == l.kind);
    EXPECT_EQ(std::string(recipe::LossName(l.kind)), std::string(l.name));
    EXPECT_STR_CONTAINS(choices, l.name);
    ++rows;
  }
  EXPECT_EQ(rows, 6u);
  EXPECT_EQ(choices, std::string("xent|mse|kl|xent+kl|ctx-kl|xent+ctx-kl"));
  EXPECT_FALSE(recipe::LossKindOf("hinge").has_value());
  EXPECT_FALSE(recipe::LossKindOf("").has_value());
  EXPECT_TRUE(recipe::LossName(static_cast<LossKind>(6)) == nullptr);
  UpdateConfig unknown;
  unknown.loss = static_cast<LossKind>(6);
  const auto why = recipe::ConfigViolation(unknown);
  ASSERT_TRUE(why.has_value());
  EXPECT_STR_CONTAINS(*why, "loss kind 6 is not a known objective");
  for (const char* name : {"ctx-kl", "xent+ctx-kl"}) {
    UpdateConfig c;
    ASSERT_OK(Apply({{"loss", name}}, {.data = true}, &c));
    EXPECT_EQ(recipe::ResolvedText(c).find(std::string("loss=") + name +
                                           "\n") == std::string::npos,
              false);
  }
}

TEST(Recipe, TheContextLossesTakeTheirTeacherFromTheCorpus) {
  // ctx-kl reads the teacher's top-k and temperature from a
  // soft-labelled --data corpus; an in-plan --teacher is refused; a given
  // --temperature is recorded for the driver to hold to the corpus's; the
  // distillation weight is the composite's.
  UpdateConfig c;
  EXPECT_ERROR_CONTAINS(Apply({{"loss", "ctx-kl"}}, {}, &c),
                        "--loss ctx-kl needs --data naming a soft-labelled "
                        "corpus (SDS v4)");
  EXPECT_ERROR_CONTAINS(
      Apply({{"loss", "xent+ctx-kl"}}, {.teacher = true, .data = true}, &c),
      "the context teacher is offline");
  c = {};
  ASSERT_OK(Apply({{"loss", "ctx-kl"}}, {.data = true}, &c));
  EXPECT_TRUE(c.loss == LossKind::kCtxKl);
  EXPECT_FALSE(c.temperature_given);
  c = {};
  ASSERT_OK(
      Apply({{"loss", "ctx-kl"}, {"temperature", "1"}}, {.data = true}, &c));
  EXPECT_TRUE(c.temperature_given);
  EXPECT_EQ(c.temperature, 1.0f);
  c = {};
  EXPECT_ERROR_CONTAINS(Apply({{"loss", "ctx-kl"}, {"distill_weight", "0.5"}},
                              {.data = true}, &c),
                        "weighs the KL term of loss xent+kl (or xent+ctx-kl)");
  c = {};
  ASSERT_OK(Apply({{"loss", "xent+ctx-kl"}, {"distill_weight", "0.4"}},
                  {.data = true}, &c));
  EXPECT_TRUE(c.loss == LossKind::kXEntPlusCtxKl);
  EXPECT_EQ(c.distill_weight, 0.4f);
  // The in-plan losses keep their rules.
  c = {};
  EXPECT_FALSE(c.temperature_given);
  ASSERT_OK(
      Apply({{"loss", "kl"}, {"temperature", "2"}}, {.teacher = true}, &c));
  EXPECT_FALSE(c.temperature_given);
}

TEST(Recipe, FieldsAreHeldToEachOther) {
  UpdateConfig c;
  // N15: the teacher and its knobs without a distillation loss.
  EXPECT_ERROR_CONTAINS(Apply({}, {.teacher = true}, &c),
                        "--teacher applies to a distillation loss only");
  EXPECT_ERROR_CONTAINS(Apply({{"temperature", "2"}}, {}, &c),
                        "--temperature (recipe field temperature) applies to a "
                        "distillation loss only");
  EXPECT_ERROR_CONTAINS(
      Apply({{"distill_weight", "0.5"}}, {}, &c),
      "--distill-weight (recipe field distill_weight) applies "
      "to a distillation loss only");
  c = {};
  EXPECT_ERROR_CONTAINS(
      Apply({{"loss", "kl"}, {"distill_weight", "0.5"}}, {.teacher = true}, &c),
      "weighs the KL term of loss xent+kl");
  c = {};
  EXPECT_OK(Apply(
      {{"loss", "xent+kl"}, {"distill_weight", "0.4"}, {"temperature", "2"}},
      {.teacher = true}, &c));
  EXPECT_EQ(c.distill_weight, 0.4f);
  // N27: targets that name nothing.
  for (const char* empty : {"", ",", ",,"}) {
    c = {};
    EXPECT_ERROR_CONTAINS(Apply({{"targets", empty}}, {}, &c),
                          "--targets (recipe field targets) must name at least "
                          "one weight");
  }
  c = {};
  EXPECT_OK(Apply({{"targets", "wq,,wv"}}, {}, &c));
  EXPECT_EQ(c.lora.target_filters.size(), 2u);
  // The cosine schedule's knobs, and warmup < steps.
  c = {};
  // (#151: cosine is the default, so the knobs need a written const.)
  EXPECT_ERROR_CONTAINS(
      Apply({{"lr_schedule", "const"}, {"warmup", "3"}}, {}, &c),
      "--warmup (recipe field warmup) applies to lr_schedule "
      "cosine only");
  c = {};
  EXPECT_ERROR_CONTAINS(
      Apply({{"lr_schedule", "const"}, {"allow_zero_lr", "true"}}, {}, &c),
      "applies to lr_schedule cosine only");
  c = {};
  // The defaults (#151): cosine with the warmup left to the budget.
  EXPECT_OK(Apply({}, {}, &c));
  EXPECT_TRUE(c.optimizer.lr_schedule == LrSchedule::kCosineWithWarmup);
  EXPECT_EQ(c.optimizer.lr, 2e-3f);
  EXPECT_EQ(c.optimizer.warmup_steps, kWarmupAuto);
  EXPECT_EQ(ResolvedWarmup(c.optimizer, 300), 15u);
  EXPECT_EQ(ResolvedWarmup(c.optimizer, 1000), 50u);
  c.optimizer.lr_schedule = LrSchedule::kConstant;
  EXPECT_EQ(ResolvedWarmup(c.optimizer, 1000), 0u);
  c = {};
  EXPECT_OK(Apply({{"warmup", "0"}}, {}, &c));
  EXPECT_EQ(ResolvedWarmup(c.optimizer, 1000), 0u);  // a written 0 stays
  c = {};
  EXPECT_OK(Apply({{"allow_zero_lr", "false"}}, {}, &c));
  c = {};
  EXPECT_ERROR_CONTAINS(
      Apply({{"lr_schedule", "cosine"}, {"warmup", "10"}, {"steps", "10"}}, {},
            &c),
      "--warmup (recipe field warmup) (10 steps) must be shorter than steps "
      "(10)");
  c = {};
  EXPECT_ERROR_CONTAINS(
      Apply({{"quantize_base", "true"}, {"bf16_base", "true"}}, {}, &c),
      "mutually exclusive");
  c = {};
  EXPECT_ERROR_CONTAINS(
      Apply({{"attention", "tiled"}, {"attention_cache_budget_mib", "8"}}, {},
            &c),
      "applies to attention auto only");
  c = {};
  EXPECT_ERROR_CONTAINS(Apply({{"val_frac", "0.1"}}, {}, &c),
                        "pass --data too");
  c = {};
  EXPECT_ERROR_CONTAINS(Apply({{"split_seed", "3"}}, {.data = true}, &c),
                        "needs val_frac");
  c = {};
  EXPECT_OK(
      Apply({{"val_frac", "0.25"}, {"split_seed", "3"}}, {.data = true}, &c));
  EXPECT_EQ(c.split_seed, 3u);
  // A refused recipe leaves the config as it was — whichever rule refuses,
  // a value's own or a cross-field one: nothing is half-applied (the
  // filters cleared before "names nothing" would read as "adapt them all").
  UpdateConfig kept;
  kept.lora.target_filters = {"wq"};
  const std::string before = recipe::ResolvedText(kept);
  EXPECT_ERROR_CONTAINS(
      Apply({{"lora_rank", "4"}, {"targets", ","}}, {}, &kept),
      "must name at least one weight");
  EXPECT_EQ(recipe::ResolvedText(kept), before);
  EXPECT_ERROR_CONTAINS(
      Apply({{"lora_rank", "4"}, {"lr_schedule", "const"}, {"warmup", "3"}}, {},
            &kept),
      "applies to lr_schedule cosine only");
  EXPECT_EQ(recipe::ResolvedText(kept), before);
  // The library path's bounds.
  UpdateConfig lib;
  EXPECT_FALSE(recipe::ConfigViolation(lib).has_value());
  lib.lora.rank = 4097;
  EXPECT_STR_CONTAINS(recipe::ConfigViolation(lib).value_or(""),
                      "lora rank 4097 is outside [1, 4096]");
  lib = {};
  lib.lora.target_filters = {"wq", ""};
  EXPECT_STR_CONTAINS(recipe::ConfigViolation(lib).value_or(""),
                      "target filter is empty");
  // #223: the accumulation the device would refuse at load.
  lib = {};
  lib.grad_accum_steps = seeml::update::kMaxGradAccumSteps;
  EXPECT_FALSE(recipe::ConfigViolation(lib).has_value());
  lib.grad_accum_steps = seeml::update::kMaxGradAccumSteps + 1;
  EXPECT_STR_CONTAINS(recipe::ConfigViolation(lib).value_or(""),
                      "grad_accum_steps 65537 is outside [1, 65536]");
  // #192: the pair the recipe path refuses is refused in code too.
  lib = {};
  lib.optimizer.moments = seeml::update::MomentsKind::kInt8;
  EXPECT_FALSE(recipe::ConfigViolation(lib).has_value());
  lib.optimizer.kind = seeml::update::OptimizerKind::kSgd;
  EXPECT_STR_CONTAINS(recipe::ConfigViolation(lib).value_or(""),
                      "optimizer sgd keeps none");
}

TEST(Recipe, TheFileIsAFlatStrictObjectAndResolvesAsTheFlagsDo) {
  auto parsed = recipe::ParseRecipeFile(
      " {\"loss\": \"xent\", \"lora_rank\": 4, \"targets\": [\"wq\", \"wv\"],\n"
      "  \"lr\": 1e-4, \"lr_schedule\": \"cosine\", \"warmup\": 10,\n"
      "  \"steps\": 300, \"quantize_base\": true}\n");
  ASSERT_OK(parsed);
  EXPECT_EQ(parsed->at("targets"), "wq,wv");
  EXPECT_EQ(parsed->at("lr"), "1e-4");
  EXPECT_EQ(parsed->at("quantize_base"), "true");
  UpdateConfig from_file, from_flags;
  ASSERT_OK(Apply(*parsed, {}, &from_file));
  ASSERT_OK(Apply({{"loss", "xent"},
                   {"lora_rank", "4"},
                   {"targets", "wq,wv"},
                   {"lr", "0.0001"},
                   {"lr_schedule", "cosine"},
                   {"warmup", "10"},
                   {"steps", "300"},
                   {"quantize_base", "true"}},
                  {}, &from_flags));
  EXPECT_EQ(recipe::ResolvedText(from_file), recipe::ResolvedText(from_flags));
  EXPECT_EQ(recipe::RecipeHash(from_file), recipe::RecipeHash(from_flags));
  EXPECT_STR_CONTAINS(recipe::ResolvedText(from_file), "lora_rank=4\n");
  EXPECT_STR_CONTAINS(recipe::ResolvedText(from_file), "targets=wq,wv\n");
  // Every field is in the text, so any change moves the hash.
  from_flags.optimizer.lr = 2e-4f;
  EXPECT_NE(recipe::RecipeHash(from_file), recipe::RecipeHash(from_flags));
  EXPECT_OK(recipe::ParseRecipeFile("{}"));

  struct Bad {
    const char* text;
    const char* says;
  };
  const Bad bad[] = {
      {"[]", "not a JSON object"},
      {"{\"rank\": 4}", "unknown field 'rank'"},
      {"{\"lora_rank\": 4, \"lora_rank\": 8}",
       "field 'lora_rank' appears twice"},
      {"{\"lora_rank\": \"4\"}", "field 'lora_rank' takes a number"},
      {"{\"lora_rank\": true}", "field 'lora_rank' takes a number"},
      {"{\"loss\": xent}", "field 'loss' takes a string"},
      {"{\"quantize_base\": 1}", "field 'quantize_base' takes true or false"},
      {"{\"targets\": \"wq\"}", "field 'targets' takes an array of strings"},
      {"{\"targets\": [\"\"]}", "holds an empty name or a comma"},
      {"{\"lr\": {\"v\": 1}}", "field 'lr' takes no nested object"},
      {"{\"lr\": 1} x", "content after the closing '}'"},
      {"{\"lr\": 1", "expected ',' or '}'"},
      {"{\"lr\" 1}", "expected ':' after 'lr'"},
      // A JSON string the reader does not decode is refused as that — a
      // serializer writes \uXXXX for every non-ASCII character by default —
      // not as a value of the wrong type.
      {"{\"targets\": [\"w\\u0031\"]}",
       "field 'targets' uses a string escape this reader does not take"},
      {"{\"loss\": \"x\\rent\"}", "field 'loss' uses a string escape"},
      {"{\"lo\\u0073s\": \"xent\"}", "a field name uses a string escape"},
      // A number is JSON's number: the strict scalar parsers alone would
      // take these ("010" as ten), and no other reader of the file would.
      {"{\"steps\": 010}", "field 'steps' takes a JSON number"},
      {"{\"lr\": .5}", "field 'lr' takes a JSON number"},
      {"{\"lr\": 1.}", "field 'lr' takes a JSON number"},
      {"{\"lr\": 1e}", "field 'lr' takes a JSON number"},
      {"{\"lr\": NaN}", "field 'lr' takes a JSON number"},
      {"{\"lr\": -Infinity}", "field 'lr' takes a JSON number"},
      {"{\"lora_seed\": -}", "field 'lora_seed' takes a JSON number"},
  };
  for (const Bad& b : bad)
    EXPECT_ERROR_CONTAINS(recipe::ParseRecipeFile(b.text), b.says);
  // Every JSON spelling is read; the bound is still Apply's.
  auto spelled = recipe::ParseRecipeFile(
      "{\"lr\": 5E-1, \"clip_norm\": -0, \"weight_decay\": 0.0e+0, "
      "\"steps\": 10, \"lora_rank\": -1}");
  ASSERT_OK(spelled);
  EXPECT_EQ(spelled->at("lr"), "5E-1");
  EXPECT_EQ(spelled->at("lora_rank"), "-1");
  // A value the file admits by type is still held to its bound by Apply.
  auto wide = recipe::ParseRecipeFile("{\"lora_rank\": 5000}");
  ASSERT_OK(wide);
  UpdateConfig c;
  EXPECT_ERROR_CONTAINS(Apply(*wide, {}, &c), "[1, 4096]");
}

std::vector<std::string> Lines(const std::string& text) {
  std::vector<std::string> lines;
  size_t at = 0;
  while (at < text.size()) {
    const size_t end = text.find('\n', at);
    lines.push_back(text.substr(at, end - at));
    at = end == std::string::npos ? text.size() : end + 1;
  }
  return lines;
}

TEST(Recipe, EachFieldMovesItsOwnLineOfTheResolvedTextAndNoOther) {
  // The table, Apply's branches and the resolved text are three lists tied
  // by a field's name alone; a count is all the compiler checks. Here they
  // are held to each other: the text names the table's fields in the
  // table's order, and a field applied moves exactly its own line — a
  // branch writing another field's member, or a line reading one, moves
  // the wrong line or none.
  // The fields added after the hash was published (#192: moments;
  // lora_streams) write their line only off their default, so every
  // earlier recipe keeps its hash: at the default the text names every
  // other field.
  auto late = [](std::string_view name) {
    return name == "moments" || name == "lora_streams";
  };
  const std::vector<std::string> defaults =
      Lines(recipe::ResolvedText(UpdateConfig{}));
  std::vector<std::string> named;
  for (const recipe::Field& f : recipe::kFields)
    if (!late(f.name)) named.push_back(f.name);
  ASSERT_EQ(defaults.size(), named.size());
  for (size_t i = 0; i < defaults.size(); ++i)
    EXPECT_TRUE(defaults[i].starts_with(named[i] + "="));

  // An in-plan distillation loss is what admits a teacher, and needs one;
  // the context losses take theirs from the corpus.
  auto inputs_of = [](const Values& v) {
    const auto loss = v.find("loss");
    return Inputs{.teacher = loss != v.end() && (loss->second == "kl" ||
                                                 loss->second == "xent+kl"),
                  .data = true};
  };
  for (size_t i = 0; i < std::size(recipe::kFields); ++i) {
    const recipe::Field& f = recipe::kFields[i];
    const std::string name = f.name;
    // The fields this one needs beside it, in both recipes compared.
    Values with;
    if (name == "distill_weight") with["loss"] = "xent+kl";
    if (name == "temperature") with["loss"] = "kl";
    if (name == "warmup" || name == "min_lr_factor" || name == "allow_zero_lr")
      with["lr_schedule"] = "cosine";
    if (name == "split_seed") with["val_frac"] = "0.5";
    if (name == "clip_mode") with["clip_norm"] = "1";
    // A value inside the bound that is not the default.
    std::string value;
    switch (f.kind) {
      case recipe::Kind::kUInt:
        value = "7";
        break;
      case recipe::Kind::kFloat:
        value = recipe::Number(f.fmin + (f.fmax - f.fmin) / 4);
        break;
      case recipe::Kind::kEnum: {
        const std::string choices = f.choices;
        value = choices.substr(choices.rfind('|') + 1);
        break;
      }
      case recipe::Kind::kBool:
        value = "true";
        break;
      case recipe::Kind::kList:
        value = "w";
        break;
    }
    Values moved = with;
    moved[name] = value;
    UpdateConfig base, applied;
    ASSERT_OK(Apply(with, inputs_of(with), &base));
    ASSERT_OK(Apply(moved, inputs_of(moved), &applied));
    const std::vector<std::string> a = Lines(recipe::ResolvedText(base));
    std::vector<std::string> b = Lines(recipe::ResolvedText(applied));
    if (late(name)) {
      // A late field off its default gains its own line, at its place in
      // the table, and moves no other.
      ASSERT_EQ(b.size(), a.size() + 1);
      size_t at = 0;
      for (size_t j = 0; j < i; ++j)
        at += late(recipe::kFields[j].name) ? 0 : 1;
      EXPECT_EQ(b[at], name + "=" + value);
      b.erase(b.begin() + static_cast<std::ptrdiff_t>(at));
      EXPECT_TRUE(a == b);
      continue;
    }
    ASSERT_EQ(a.size(), b.size());
    // Line j of the text is field j of the table less the late fields.
    size_t line = 0;
    for (size_t j = 0; j < i; ++j)
      line += late(recipe::kFields[j].name) ? 0 : 1;
    for (size_t j = 0; j < a.size(); ++j) {
      if ((a[j] != b[j]) != (j == line))
        ADD_FAILURE("applying '" + name + "' = '" + value + "': line '" + a[j] +
                    "' became '" + b[j] + "'");
    }
  }

  // The filters are a set (any match adapts a weight): their order and a
  // repeat compile the same plan, and are the same recipe.
  UpdateConfig ordered, shuffled;
  ASSERT_OK(Apply({{"targets", "wq,wv"}}, {}, &ordered));
  ASSERT_OK(Apply({{"targets", "wv,wq,wv"}}, {}, &shuffled));
  // the config is as written
  EXPECT_EQ(shuffled.lora.target_filters.size(), 3u);
  EXPECT_EQ(recipe::ResolvedText(ordered), recipe::ResolvedText(shuffled));
  EXPECT_STR_CONTAINS(recipe::ResolvedText(shuffled), "targets=wq,wv\n");

  // A budget set in code need not be whole MiB; the bytes below one are in
  // the text, so budgets that differ never share a hash.
  UpdateConfig whole, ragged;
  whole.memory_budget_bytes = uint64_t{3} << 20;
  ragged.memory_budget_bytes = (uint64_t{3} << 20) + 1;
  EXPECT_STR_CONTAINS(recipe::ResolvedText(whole), "memory_budget_mib=3\n");
  EXPECT_STR_CONTAINS(recipe::ResolvedText(ragged), "memory_budget_mib=3+1B\n");
  EXPECT_NE(recipe::RecipeHash(whole), recipe::RecipeHash(ragged));
}

TEST(Recipe, IndependentStreamsAreOptInAndMoveNoEarlierHash) {
  // The default stays the sum rule every recorded run was compiled under,
  // and a recipe that does not name the field — or names its default —
  // resolves to the text and the hash it had before the field existed.
  UpdateConfig base;
  EXPECT_TRUE(base.lora.streams == seeml::update::LoraStreams::kSum);
  EXPECT_TRUE(recipe::ResolvedText(base).find("lora_streams") ==
              std::string::npos);
  UpdateConfig sum = base;
  ASSERT_OK(Apply({{"lora_streams", "sum"}}, {}, &sum));
  EXPECT_EQ(recipe::RecipeHash(sum), recipe::RecipeHash(base));
  UpdateConfig independent = base;
  ASSERT_OK(Apply({{"lora_streams", "independent"}}, {}, &independent));
  EXPECT_TRUE(independent.lora.streams ==
              seeml::update::LoraStreams::kIndependent);
  EXPECT_STR_CONTAINS(recipe::ResolvedText(independent),
                      "lora_streams=independent\n");
  EXPECT_NE(recipe::RecipeHash(independent), recipe::RecipeHash(base));
  UpdateConfig other = base;
  EXPECT_ERROR_CONTAINS(Apply({{"lora_streams", "mixed"}}, {}, &other),
                        "must be one of sum|independent, got 'mixed'");
}

TEST(Recipe, EightBitMomentsAreOptInAndAdamWsAlone) {
  // #192: the default stays f32, and a recipe that does not name the field
  // resolves to the text — and the hash — it had before the field existed.
  UpdateConfig base;
  EXPECT_TRUE(base.optimizer.moments == MomentsKind::kF32);
  EXPECT_TRUE(recipe::ResolvedText(base).find("moments") == std::string::npos);
  UpdateConfig f32 = base;
  ASSERT_OK(Apply({{"moments", "f32"}}, {}, &f32));
  EXPECT_EQ(recipe::RecipeHash(f32), recipe::RecipeHash(base));
  UpdateConfig int8 = base;
  ASSERT_OK(Apply({{"moments", "int8"}}, {}, &int8));
  EXPECT_TRUE(int8.optimizer.moments == MomentsKind::kInt8);
  EXPECT_STR_CONTAINS(recipe::ResolvedText(int8), "moments=int8\n");
  EXPECT_NE(recipe::RecipeHash(int8), recipe::RecipeHash(base));
  UpdateConfig sgd = base;
  EXPECT_ERROR_CONTAINS(
      Apply({{"moments", "int8"}, {"optimizer", "sgd"}}, {}, &sgd),
      "--moments (recipe field moments) int8 stores AdamW's moments");
  EXPECT_TRUE(sgd.optimizer.moments == MomentsKind::kF32);  // untouched
  EXPECT_ERROR_CONTAINS(Apply({{"moments", "int4"}}, {}, &sgd),
                        "must be one of f32|int8, got 'int4'");
}

TEST(Recipe, TheRunnersFlagsAreHeldToThePlan) {
  PlanHeader h;
  h.lr_schedule = static_cast<uint32_t>(LrSchedule::kCosineWithWarmup);
  h.warmup_steps = 10;
  recipe::RunFlags ok;
  EXPECT_FALSE(recipe::RunFlagsViolation(h, ok).has_value());
  // N20: a fresh run's --steps inside the compiled warmup.
  recipe::RunFlags f;
  f.steps_given = true;
  f.steps = 10;
  EXPECT_STR_CONTAINS(recipe::RunFlagsViolation(h, f).value_or(""),
                      "--steps 10 must exceed the plan's compiled warmup (10");
  f.steps = 11;
  EXPECT_FALSE(recipe::RunFlagsViolation(h, f).has_value());
  f.steps = 5;
  f.resume = true;  // further steps of the first run's horizon
  EXPECT_FALSE(recipe::RunFlagsViolation(h, f).has_value());
  f.resume = false;
  f.steps = 0;  // the plan's default
  EXPECT_FALSE(recipe::RunFlagsViolation(h, f).has_value());
  PlanHeader constant;
  f.steps = 1;
  EXPECT_FALSE(recipe::RunFlagsViolation(constant, f).has_value());
  // N24: the flags that would be ignored without their partner.
  recipe::RunFlags c;
  c.checkpoint_every_given = true;
  c.checkpoint_every = 5;
  EXPECT_STR_CONTAINS(recipe::RunFlagsViolation(h, c).value_or(""),
                      "--checkpoint-every needs --checkpoint");
  c.has_checkpoint_path = true;
  EXPECT_FALSE(recipe::RunFlagsViolation(h, c).has_value());
  c.keep_checkpoints = true;  // with both its partners
  EXPECT_FALSE(recipe::RunFlagsViolation(h, c).has_value());
  c.checkpoint_every = 0;
  EXPECT_STR_CONTAINS(recipe::RunFlagsViolation(h, c).value_or(""),
                      "--keep-checkpoints needs --checkpoint");
  c.has_checkpoint_path = false;
  c.checkpoint_every_given = false;
  EXPECT_STR_CONTAINS(recipe::RunFlagsViolation(h, c).value_or(""),
                      "--keep-checkpoints needs --checkpoint");
  recipe::RunFlags e;
  e.eval_every_given = true;
  e.eval_every = 2;
  EXPECT_STR_CONTAINS(recipe::RunFlagsViolation(h, e).value_or(""),
                      "--eval-every needs a validation split");
  e.has_validation = true;
  EXPECT_FALSE(recipe::RunFlagsViolation(h, e).has_value());
  e.has_validation = false;
  e.eval_every = 0;  // an explicit "off" needs nothing
  EXPECT_FALSE(recipe::RunFlagsViolation(h, e).has_value());
}

}  // namespace
