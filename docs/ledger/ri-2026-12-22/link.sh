#!/bin/sh
# Links build/<test>.o against the tree's objects with ONE object replaced
# by a mutated copy compiled into this scratch directory. Reads build/ only.
#   sh link.sh <test-name> <replaced-object-basename> <mutated.o> <out>
set -e
cd "$(dirname "$0")/../../.."  # the tree's root, from out/review-2026-12-21/ri-2026-12-22
name="$1"; replaced="$2"; mutated="$3"; out="$4"
LIBS="build/model_format.o build/model_reader.o build/export_report.o build/model_writer.o build/resource_analyzer.o build/corpus_ingress.o build/value_resolver.o build/sema.o build/parser.o build/pass_manager.o build/dce.o build/precision.o build/schedule.o build/epilogue_fuser.o build/rope_table.o build/segment_mask.o build/chain_fuser.o build/addend_fuser.o build/attention_tiling.o build/rematerializer.o build/lora_grafter.o build/merge_builder.o build/autodiff.o build/optimizer_synth.o build/quantization.o build/arena_binder.o build/instruction_lowering.o build/host_arch.o build/kernel_policy_table.o build/plan_assembly.o build/driver_contract.o build/update_compiler.o build/driver_statistics.o build/native_emitter.o build/sir_type.o build/sir_value.o build/sir_operation.o build/sir_block.o build/op_convolution.o build/op_linear.o build/op_normalization.o build/op_activation.o build/logger.o build/rt_gemm.o build/rt_elementwise.o build/rt_activation.o build/rt_normalization.o build/rt_loss.o build/rt_optimizer.o build/rt_attention.o build/rt_backend.o build/rt_cpu_backend.o build/rt_metal_gemm.o build/rt_metal_backend.o build/dataset.o build/batch_pipeline.o build/durable_io.o build/plan_validator.o build/checkpoint.o build/engine_contract.o build/plan_loader.o build/gate.o build/runtime_screen.o build/update_engine.o build/parallel_for.o build/tokenizer_bpe.o build/tokenizer_ingest.o"
TESTING="build/seetest_registry.o build/seetest_main.o build/scoped_temp_dir.o build/fixtures_models.o build/fixtures_corpora.o build/fixtures_probes.o build/metal_gemm_source.o"
# Whole names only, and the replacement must happen: a name not on the line would link the original
# object, and the mutant would "survive" without ever having run.
new=$(printf ' %s ' "$LIBS" | sed "s# build/$replaced # $mutated #")
[ "$new" != " $LIBS " ] || { echo "link.sh: build/$replaced is not on the link line" >&2; exit 1; }
LIBS=$new
extra=""
[ "$name" = "seeml_fuzz_replay_test" ] && extra="build/fuzz_formats.o"
c++ -pthread "build/$name.o" $extra $TESTING $LIBS -framework Metal -framework Foundation -framework IOKit -framework CoreFoundation -framework Accelerate -o "$out"
