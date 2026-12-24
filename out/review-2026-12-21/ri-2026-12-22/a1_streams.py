"""RI A1 (class B1, opt-in): --lora-streams independent. Applies to a tree at origin/main (46fd26c).

A DRAFT of PR #287's first commit (c803ce2), not the pull request: the change is the branch
claude/ri-a1-lora-streams (4a650c9). This script leaves out the ABI manifest's recipe row
(tool/seeml/abi.json, which formats_test.py holds to what the built seeml-abi prints), every test, and the whole second
commit (the compile report names the rule; frontier_run.py reads it from the package, package_streams);
two of its C++ edits are not clang-formatted."""
def edit(path, old, new, count=1):
    s = open(path).read()
    if s.count(old) != count:  # not an assert: `python -O` strips those, and the edit would be skipped
        raise SystemExit(f"{path}: {old[:70]!r} occurs {s.count(old)} times, not {count}")
    open(path, 'w').write(s.replace(old, new))

# --- the spec ---------------------------------------------------------------------------------------
edit('source/plan/config.h',
"""enum class LoraScaling : uint8_t { kAlphaOverRank = 0, kAlphaOverSqrtRank = 1 };
""",
"""enum class LoraScaling : uint8_t { kAlphaOverRank = 0, kAlphaOverSqrtRank = 1 };

// How an adapter's init stream is keyed. kSum is the rule of every plan
// before 2026-12-22, lora_seed + the adapter's index: under it seed S + 1
// hands adapter i the stream seed S handed adapter i + 1, so consecutive
// seeds are one set of start matrices moved one site along, not independent
// starts (review 2026-12-21). kIndependent mixes the pair
// (AdapterStreamSeed, compiler/analysis/algebra/lora_grafter.h). kSum stays
// the default: every recorded run regenerates under it, and which rule new
// runs take is the owner's decision.
enum class LoraStreams : uint8_t { kSum = 0, kIndependent = 1 };
""")
edit('source/plan/config.h',
"""  uint64_t seed = 42;
  // Substring filters matched against the frozen weight's tensor name.""",
"""  uint64_t seed = 42;
  LoraStreams streams = LoraStreams::kSum;
  // Substring filters matched against the frozen weight's tensor name.""")

# --- the key ----------------------------------------------------------------------------------------
edit('compiler/analysis/algebra/lora_grafter.h',
"""#include "compiler/frontend/representation/sir.h"
#include "source/plan/update_types.h"
""",
"""#include "compiler/frontend/representation/sir.h"
#include "source/contract/split.h"  // SplitMix64Next
#include "source/plan/update_types.h"
""")
edit('compiler/analysis/algebra/lora_grafter.h',
"""class LoraGrafter {
 public:""",
"""/// The key of adapter `index`'s init stream: element j of its A is a pure
/// function of this key and j (SeedPersistentImage, plan_assembly.cc).
/// Under kSum the key is seed + index. Under kIndependent the seed goes
/// through splitmix64, the index is added, and the sum goes through it
/// again, so two pairs with one sum no longer meet: over seeds 0..1023 and
/// 256 adapters every key is distinct and no two streams of up to 2^26
/// elements share a draw (update_passes_test.cc proves both).
/// tool/frontier_run.py's seeml_stream_key is this function's twin.
[[nodiscard]] inline uint64_t AdapterStreamSeed(const LoRASpec& spec,
                                                uint64_t index) {
  if (spec.streams == LoraStreams::kSum) return spec.seed + index;
  uint64_t state = spec.seed;
  uint64_t keyed = SplitMix64Next(&state) + index;
  return SplitMix64Next(&keyed);
}

class LoraGrafter {
 public:""")
edit('compiler/analysis/algebra/lora_grafter.cc',
"""    a_op->setAttribute("seed", static_cast<int64_t>(spec.seed + adapter_index));""",
"""    a_op->setAttribute("seed", static_cast<int64_t>(AdapterStreamSeed(
                                   spec, static_cast<uint64_t>(adapter_index))));""")

# --- the recipe -------------------------------------------------------------------------------------
edit('source/recipe/recipe.h',
"""     "", "seed of the adapters' initial image"},
""",
"""     "", "seed of the adapters' initial image"},
    {"lora_streams", "--lora-streams", Kind::kEnum, 0, 0, 0, 0, false, false,
     "sum|independent",
     "how an adapter's init stream is keyed: lora_seed + its index (every "
     "earlier plan's rule, under which consecutive seeds share streams), or "
     "a mix of the two"},
""")
edit('source/recipe/recipe.h',
"""    else if (n == "lora_seed")
      c.lora.seed = u;
""",
"""    else if (n == "lora_seed")
      c.lora.seed = u;
    else if (n == "lora_streams")
      c.lora.streams = v == "independent" ? LoraStreams::kIndependent
                                          : LoraStreams::kSum;
""")
edit('source/recipe/recipe.h',
"""      {"lora_seed", std::to_string(c.lora.seed)},
""",
"""      {"lora_seed", std::to_string(c.lora.seed)},
      {"lora_streams",
       c.lora.streams == LoraStreams::kIndependent ? "independent" : ""},
""")
edit('source/recipe/recipe.h',
"""    if (value.empty() && std::string_view(name) == "moments")
      continue;  // at its default: the text it had before the field""",
"""    if (value.empty() && (std::string_view(name) == "moments" ||
                          std::string_view(name) == "lora_streams"))
      continue;  // at its default: the text it had before the field""")
edit('source/recipe/recipe.h',
"""/// every earlier plan did (`moments`, #192): their line is written only""",
"""/// every earlier plan did (`moments`, #192; `lora_streams`): their line is written only""")
print("applied the product half")

# --- the command line and the documents -------------------------------------------------------------
edit('tool/seeml_update_compile.cc',
"""//       [--lora-rank 8] [--lora-alpha 16] [--lora-seed 42]
""",
"""//       [--lora-rank 8] [--lora-alpha 16] [--lora-seed 42]
//       [--lora-streams sum|independent]
//                                      how each adapter's init stream is
//                                      keyed: seed + adapter index (the
//                                      default, every earlier plan's rule:
//                                      seed S + 1 starts from seed S's
//                                      matrices one site along), or a mix
//                                      of the two — use it when several
//                                      seeds are meant as independent starts
""")
edit('tool/seeml_update_compile.cc',
"""      "  [--lora-rank R] [--lora-alpha A] [--lora-seed S]\\n"
""",
"""      "  [--lora-rank R] [--lora-alpha A] [--lora-seed S]\\n"
      "  [--lora-streams sum|independent]  the adapters' init streams\\n"
""")
edit('docs/usage.md',
"""| `--lora-seed S` | 42 | seed of the adapters' initial values |
""",
"""| `--lora-seed S` | 42 | seed of the adapters' initial values |
| `--lora-streams sum\\|independent` | `sum` | how each adapter's start values are keyed. `sum` is seed + adapter index, every earlier plan's rule: seed S + 1 then starts from seed S's matrices moved one site along, so consecutive seeds are not independent starts. `independent` gives each (seed, adapter) pair its own stream |
""")
edit('docs/compiler.md',
"""`A` is Gaussian with standard deviation `1/√K` (seeded per adapter as `seed + adapter_index`); `B` is **zeros**.""",
"""`A` is Gaussian with standard deviation `1/√K` (seeded per adapter as `seed + adapter_index`, or under `--lora-streams independent` as a mix of the two, so that another seed is another set of matrices and not this one moved a site along); `B` is **zeros**.""")

# --- the Python twin --------------------------------------------------------------------------------
P = 'tool/frontier_run.py'
edit(P,
'''def seeml_lora_a(np, seed, index, k, r):
    """float32 [k, r]: the start values the compiler gives adapter `index`'s
    A under --lora-seed `seed` — SeedPersistentImage's rule
    (compiler/backend/assembly/plan_assembly.cc): element j is Box-Muller
    over two splitmix64 draws from the counter (seed + index) + GOLDEN *
    (2 j + 1), times 1/sqrt(k) in f32. numpy's log and cos may differ from
    the C library's in the last bit of the double; the f32 result then
    differs in its last bit at most, on a small share of elements."""
''',
'''def seeml_stream_key(seed, index, streams="sum"):
    """The key of adapter `index`'s init stream under --lora-seed `seed`:
    the compiler's AdapterStreamSeed
    (compiler/analysis/algebra/lora_grafter.h). `sum` is seed + index;
    `independent` puts the seed through splitmix64, adds the index and puts
    the sum through it again."""
    mask = 0xFFFFFFFFFFFFFFFF
    if streams == "sum":
        return (seed + index) & mask
    if streams != "independent":
        raise ValueError(f"--lora-streams is sum or independent, not {streams!r}")

    def splitmix(z):
        z = (z + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)
    return splitmix((splitmix(seed & mask) + index) & mask)


def seeml_lora_a(np, seed, index, k, r, streams="sum"):
    """float32 [k, r]: the start values the compiler gives adapter `index`'s
    A under --lora-seed `seed` and --lora-streams `streams` —
    SeedPersistentImage's rule (compiler/backend/assembly/plan_assembly.cc):
    element j is Box-Muller over two splitmix64 draws from the counter
    key + GOLDEN * (2 j + 1), key the adapter's stream key
    (seeml_stream_key), times 1/sqrt(k) in f32. numpy's log and cos may
    differ from the C library's in the last bit of the double; the f32
    result then differs in its last bit at most, on a small share of
    elements."""
''')
edit(P,
'''        s = np.uint64((seed + index) & 0xFFFFFFFFFFFFFFFF) \\
            + golden * (np.uint64(2) * j + np.uint64(1))
''',
'''        s = np.uint64(seeml_stream_key(seed, index, streams)) \\
            + golden * (np.uint64(2) * j + np.uint64(1))
''')
edit(P,
'''def read_seeml_adapters(np, package, checkpoint, lora_seed):
''',
'''def read_seeml_adapters(np, package, checkpoint, lora_seed, lora_streams="sum"):
''')
edit(P,
'''    `lora_seed` and every B zero, or the read is refused. A checkpoint of''',
'''    `lora_seed` under `lora_streams` and every B zero, or the read is
    refused. A checkpoint of''')
edit(P,
'''        want = seeml_lora_a(np, lora_seed, index, k, r).reshape(-1)
''',
'''        want = seeml_lora_a(np, lora_seed, index, k, r, lora_streams).reshape(-1)
''')
edit(P,
'''                   f"is not --lora-seed {lora_seed}'s A at the expected offset")
''',
'''                   f"is not --lora-seed {lora_seed}'s A (--lora-streams "
                   f"{lora_streams}) at the expected offset")
''')
edit(P,
'''def merge_seeml_adapters(np, torch, model, package, checkpoint, lora_seed):
''',
'''def merge_seeml_adapters(np, torch, model, package, checkpoint, lora_seed,
                         lora_streams="sum"):
''')
edit(P,
'''    step, state = read_seeml_adapters(np, package, checkpoint, lora_seed)
''',
'''    step, state = read_seeml_adapters(np, package, checkpoint, lora_seed,
                                      lora_streams)
''')
edit(P,
'''    step, merged = merge_seeml_adapters(np, torch, model, args.seeml_package,
                                        args.seeml_checkpoint, args.lora_seed)
''',
'''    step, merged = merge_seeml_adapters(np, torch, model, args.seeml_package,
                                        args.seeml_checkpoint, args.lora_seed,
                                        args.lora_streams)
''')
edit(P,
'''                a = torch.from_numpy(seeml_lora_a(np, args.lora_seed, index, k, r))
''',
'''                a = torch.from_numpy(seeml_lora_a(np, args.lora_seed, index, k, r,
                                                  args.lora_streams))
''')
edit(P,
'''            np, args.seeml_package, args.seeml_checkpoint, args.lora_seed)
''',
'''            np, args.seeml_package, args.seeml_checkpoint, args.lora_seed,
            args.lora_streams)
''')
edit(P,
'''                    targets=list(TARGETS) + ["lm_head"], lora_seed=args.lora_seed,
''',
'''                    targets=list(TARGETS) + ["lm_head"], lora_seed=args.lora_seed,
                    lora_streams=args.lora_streams,
''')
edit(P,
'''    t.add_argument("--lora-seed", type=int, default=42)
''',
'''    t.add_argument("--lora-seed", type=int, default=42)
    t.add_argument("--lora-streams", default="sum", choices=("sum", "independent"),
                   help="the package's seeml-update-compile --lora-streams: how "
                        "--lora-init seeml and --seeml-checkpoint key each "
                        "adapter's start values")
''')
edit(P,
'''    g.add_argument("--lora-seed", type=int, default=42,
                   help="the package's seeml-update-compile --lora-seed")
''',
'''    g.add_argument("--lora-seed", type=int, default=42,
                   help="the package's seeml-update-compile --lora-seed")
    g.add_argument("--lora-streams", default="sum", choices=("sum", "independent"),
                   help="the package's seeml-update-compile --lora-streams")
''')
print("applied the tools and documents half")
