import subprocess, re, collections, os
# The tree's root, wherever this is run from: `git ls-files` lists the current folder's files and the
# slices are written to a relative path, so another folder would give a partial manifest, elsewhere.
os.chdir(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], text=True,
                                 cwd=os.path.dirname(os.path.abspath(__file__))).strip())
files = subprocess.check_output(['git','ls-files'],text=True).split('\n')
files = [f for f in files if f and not f.startswith('out/')]
rules = [  # first match wins
 ('X-excluded', r'^(docs/ledger/|docs/next-project/|test/fuzz/seeds/|LICENSE|md$|\.git(ignore|-blame)|\.clang|compiler/frontend/[a-z]+/\.clang-format|pyproject|STYLE\.md|test/README|tool/README|tool/requirements|.*/README\.md$|README\.md$)'),
 ('REF-docs', r'^(SPECIFICATION\.md|docs/[a-z]+\.md)$'),
 ('S06-tokenizer', r'^(source/tokenizer/|compiler/frontend/tokenization/|tool/seeml_tokenize\.cc|tool/seeml/tokenizer_section\.py|tool/gen_unicode_tables\.py|test/source/tokenizer/|test/fixtures/tokenizer/|test/tool/(tokenizer|runner_text)_test\.py)'),
 ('S01-frontend', r'^(compiler/frontend/|compiler/diagnostics/|test/compiler/frontend/|test/compiler/diagnostics/|test/fixtures/golden/(make_golden\.py|.*\.smf|.*\.sds))'),
 ('S02-analysis', r'^(compiler/analysis/|test/compiler/analysis/)'),
 ('S03-backend', r'^(compiler/backend/|test/compiler/backend/)'),
 ('S04-driver', r'^(compiler/driver/|tool/seeml_update_compile\.cc|test/compiler/driver/|test/fixtures/golden/screens/|test/tool/(driver_shape|cli_exit_codes|function_length)_test\.py)'),
 ('S11-data-storage', r'^(runtime/pipeline/|runtime/storage/|runtime/diagnostics/(feeding|persisting)/|source/platform/|source/language/dataset_format\.h|test/runtime/pipeline/|test/runtime/storage/|test/tool/file_mode_test\.py|test/system/runner_disk_mode\.sh)'),
 ('S05-source', r'^(source/|test/source/|test/tool/recipe_test\.py)'),
 ('S07-verifier-loader', r'^(runtime/verifier/|runtime/loader/|runtime/gating/|runtime/diagnostics/|test/runtime/verifier/|test/fuzz/|test/tool/fuzz_seeds_test\.py)'),
 ('S08a-engine', r'^(runtime/dispatcher/|test/runtime/dispatcher/)'),
 ('S08b-host-profiler', r'^(runtime/host/|runtime/profiler/|test/system/update_system_test\.cc|test/tool/(runner_stop|energy|gpu_state)_test\.py|tool/seeml/(energy|gpu_state)\.py)'),
 ('S10-metal', r'^(runtime/executor/metal_|test/runtime/executor/metal_|test/support/metal_)'),
 ('S09-cpu-kernels', r'^(runtime/executor/|test/runtime/executor/)'),
 ('S12a-tools-export-pack', r'^(tool/(export_model|pack_update)\.py|tool/seeml/(formats|content_hash|__init__)\.py|tool/seeml/abi\.json|tool/seeml_abi\.cc|test/tool/(export_model|pack_update|formats)_test\.py)'),
 ('S12b-tools-certify-distill', r'^(tool/(certify_numerics|distill_corpus)\.py|test/tool/(certify_numerics|distill_corpus|relaxed_gate|ctx_kl_.*|masked_loss|torch_step)_test\.py|test/fixtures/golden/(ctx_kl_vectors\.txt|make_ctx_kl_vectors\.py)|test/support/ctx_kl_vectors\.h)'),
 ('S13a-frontier-exec', r'^(tool/frontier_exec\.py|test/tool/frontier_exec_test\.py)'),
 ('S13b-frontier-run-bench', r'^(tool/(frontier_run|autotune|bench_compare|plan_cost)\.py|tool/seeml/plan_cost\.py|test/tool/(frontier_run|autotune|bench_compare|plan_cost|bench_runtime)_test\.py|test/tool/(plan_cost_ledger|demo_digests)\.json)'),
 ('S14-cli-ci-build', r'^(tool/|\.github/|build/|CMakeLists\.txt|test/framework/|test/support/|test/tool/seetest_skip_test\.py)'),
]
out = collections.defaultdict(list); un=[]
for f in files:
    for name,rx in rules:
        if re.match(rx,f): out[name].append(f); break
    else: un.append(f)
os.makedirs('out/review-2026-12-21/slices',exist_ok=True)
for k in sorted(out):
    if k=='X-excluded':
        print(k, len(out[k])); continue
    n=sum(len(open(f,'rb').read().splitlines()) for f in out[k]); b=sum(os.path.getsize(f) for f in out[k])
    open(f'out/review-2026-12-21/slices/{k}.txt','w').write('\n'.join(out[k])+'\n')
    print(f'{k:22s} files={len(out[k]):3d} lines={n:6d} kB={b//1024}')
print('UNASSIGNED',un)
print([f for f in out['X-excluded'] if not re.match(r'^(docs/ledger|docs/next-project|test/fuzz/seeds)',f)])
