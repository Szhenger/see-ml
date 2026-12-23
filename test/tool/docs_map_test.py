#!/usr/bin/env python3
"""The reference documents in bijection with what they document: every
flag, option, tool, suite, opcode, plan version and CI job has one entry
that defines it, and every entry names something that exists.

  flag tables  docs/usage.md's compile and runner tables: one row for each
               flag of `seeml-update-compile --help` and `model_update
               --help`, no row for a flag neither has, and an enumerated
               row's values those of the flag
  options      every option and subcommand of every Python tool carries its
               help text: `--help` is where it is defined
  no orphan    every --flag the reference documents name is an option of a
               SeeML program, or of another program this file names
  indexes      tool/README.md's index and the files in tool/; the tree in
               test/README.md and the test sources
  opcodes      docs/formats.md's listing is formats.OPCODES, and every
               count of opcodes the documents state is its size
  versions     docs/formats.md's plan-version table: one row a readable
               version
  workflows    docs/workflows.md's job table: one row a CI job

The reference documents are the ones a reader is sent to for what a thing
does; benchmarks.md, roadmap.md, journey.md and the ledger are records,
and name what was true when they were written.

Run: python3 -m unittest discover -s test/tool -p '*_test.py'
"""
import argparse
import contextlib
import glob
import importlib
import io
import itertools
import json
import os
import re
import subprocess
import sys
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool"))

from seeml import formats  # noqa: E402

BUILD = os.environ.get("SEEML_BUILD_DIR", os.path.join(REPO, "build"))
COMPILER = os.path.join(BUILD, "seeml-update-compile")
RUNNER = os.path.join(BUILD, "seeml-model-update")
HAVE_TOOLS = all(os.path.isfile(p) for p in (COMPILER, RUNNER))

REFERENCE = ("README.md", "SPECIFICATION.md", "STYLE.md", "docs/usage.md",
             "docs/compiler.md", "docs/runtime.md", "docs/formats.md",
             "docs/workflows.md", "tool/README.md", "test/README.md")
# A flag: dashes join its words; "--no-*" and "--no-" name a form, no flag.
FLAG = r"--[a-z][a-z0-9]*(?:-[a-z0-9]+)*"
NAMED = r"(?<![\w-])(" + FLAG + r")(?![\w-])"
# The compiler's help writes a boolean's two forms as `--x` and `--no-x`.
NOTATION = {"--x", "--no-x"}
# Flags the documents name that belong to other programs, with the program.
OTHER_PROGRAMS = {"--dry-run": "clang-format, CI's format check",
                  "--target": "cmake --build", "--test-dir": "ctest",
                  "--strict": "mypy, CI's type check"}
# Flags the documents name as absent, with the sentence that says so.
ABSENT = {"--tokenizer": ("docs/formats.md", "no `--tokenizer` flag exists")}


def read(path):
    with open(os.path.join(REPO, path), encoding="utf-8") as f:
        return f.read()


def section(text, start, end):
    """The text from the heading `start` up to the heading `end`."""
    return text[text.index(start):text.index(end)]


def table_rows(text):
    """[(the flags a table row defines, its first cell)] of every table row
    whose first cell names a flag: `| `--a ...`, `--b ...` | ... |`."""
    rows = []
    for line in text.splitlines():
        if not line.startswith("| `--"):
            continue
        first = re.split(r"(?<!\\)\|", line)[1]
        rows.append((re.findall(r"`(" + FLAG + r")", first), first))
    return rows


def help_text(program):
    done = subprocess.run([program, "--help"], capture_output=True, text=True)
    return done.stdout + done.stderr


def help_flags(program):
    """The flags a program's --help names, and --help, which it answers."""
    return set(re.findall(NAMED, help_text(program))) - NOTATION | {"--help"}


def boolean_flags():
    """The compiler's boolean flags, which also take the form --no-x
    (docs/usage.md, the recipe): the recipe's fields of kind bool."""
    with open(os.path.join(REPO, "tool", "seeml", "abi.json")) as f:
        fields = json.load(f)["recipe"]["fields"]
    return {field["flag"] for field in fields if field["kind"] == "bool"}


def enumerated(text):
    """{flag: its values} for every `--flag a|b|c` the text writes."""
    out = {}
    for flag, values in re.findall(
            r"(" + FLAG + r") ([a-z0-9_+.-]+(?:\\?\|[a-z0-9_+.-]+)+)", text):
        out[flag] = set(values.replace("\\|", "|").split("|"))
    return out


def python_tools():
    """(the tools that build their command line in build_parser(), those
    that build it elsewhere): every tool/*.py with an argparse parser."""
    built, elsewhere = [], []
    for path in sorted(glob.glob(os.path.join(REPO, "tool", "*.py"))):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if "argparse.ArgumentParser(" in text:
            name = os.path.basename(path)[:-3]
            (built if "\ndef build_parser(" in text else elsewhere).append(name)
    return built, elsewhere


def parsers():
    """{tool: its argparse parser}, each built as the tool builds it."""
    out = {}
    for name in python_tools()[0]:
        module = importlib.import_module(name)
        with contextlib.redirect_stdout(io.StringIO()):
            out[name] = module.build_parser()
    return out


def options(parser):
    """[(where, action)] of every option of a parser and its subcommands."""
    found = []

    def walk(p, where):
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, sub in action.choices.items():
                    found.append((where + " " + name, action))
                    walk(sub, where + " " + name)
            elif action.option_strings:
                found.append((where, action))
    walk(parser, "")
    return found


def cpp_tool_flags():
    """The flags the C++ tools without a --help take, from the calls that
    take them (args.Take("--x"), args.TakeValue("--x"), the bench's list),
    and the SeeTest runner's."""
    flags = set()
    for path in ("tool/seeml_plan_probe.cc", "tool/seeml_bench.cc",
                 "tool/seeml_tokenize.cc", "tool/seeml_seeu_dump.cc",
                 "test/framework/registry.cc"):
        flags |= set(re.findall(r'"(' + FLAG + r')=?"', read(path)))
    return flags


@unittest.skipUnless(HAVE_TOOLS, f"no built seeml tools under {BUILD}")
class FlagTables(unittest.TestCase):
    """docs/usage.md's tables for the two command lines a user runs."""

    def check(self, program, start, end):
        flags = help_flags(program)
        rows = table_rows(section(read("docs/usage.md"), start, end))
        named = [f for row, _ in rows for f in row]
        self.assertEqual(sorted(flags - set(named)), [],
                         "flags with no row in docs/usage.md")
        self.assertEqual(sorted(set(named) - flags), [],
                         "rows for a flag the program does not take")
        self.assertEqual(sorted({f for f in named if named.count(f) > 1}),
                         [], "flags with more than one row")
        values = enumerated(help_text(program))
        for flags_in_row, first in rows:
            for flag, said in enumerated(first).items():
                with self.subTest(flag=flag):
                    self.assertEqual(said, values.get(flag),
                                     f"the values of {flag}")
        return flags

    def test_the_compilers_table(self):
        self.check(COMPILER, "## Step 2", "## What the Compiler Tells You")

    def test_the_runners_table(self):
        self.check(RUNNER, "## Step 3", "## Threading and Determinism")


class Options(unittest.TestCase):
    def test_every_command_line_is_built_where_it_can_be_read(self):
        """A tool's command line is built in build_parser(), so these checks
        reach a tool added later without a list to keep."""
        self.assertEqual(python_tools()[1], [], "tools with a parser and no "
                         "build_parser()")

    def test_every_option_and_subcommand_says_what_it_does(self):
        bare = []
        for tool, parser in parsers().items():
            for where, action in options(parser):
                if isinstance(action, argparse._SubParsersAction):
                    name = where.split()[-1]
                    if not (action.choices[name].description or any(
                            c.dest == name and c.help
                            for c in action._choices_actions)):
                        bare.append(f"{tool}{where} (subcommand)")
                elif action.option_strings[0] not in ("-h", "--help") and \
                        not (action.help and action.help.strip()):
                    bare.append(f"{tool}{where} {action.option_strings[-1]}")
        self.assertEqual(bare, [], "options with no help text")


@unittest.skipUnless(HAVE_TOOLS, f"no built seeml tools under {BUILD}")
class NoOrphanFlag(unittest.TestCase):
    def test_every_flag_a_document_names_exists(self):
        known = help_flags(COMPILER) | help_flags(RUNNER) | cpp_tool_flags()
        known |= {"--no-" + f[2:] for f in boolean_flags()}
        for parser in parsers().values():
            for _, action in options(parser):
                known |= {s for s in getattr(action, "option_strings", ())
                          if s.startswith("--")}
        for flag, (path, says) in ABSENT.items():
            self.assertIn(says, read(path), f"{path} no longer says {flag} "
                          "is absent")
        orphans = []
        for path in REFERENCE:
            for flag in sorted(set(re.findall(NAMED, read(path)))):
                if flag not in known | set(OTHER_PROGRAMS) | set(ABSENT):
                    orphans.append(f"{path}: {flag}")
        self.assertEqual(orphans, [], "flags no program takes")


class Indexes(unittest.TestCase):
    def test_the_tool_index_is_the_tool_folder(self):
        text = read("tool/README.md")
        index = text.split("```")[1]
        named = {line.split()[0].rstrip("/") for line in index.splitlines()[1:]
                 if line.startswith("  ") and not line.startswith("   ")}
        named |= set(re.findall(r"(requirements-pinned\.txt)", index))
        files = {f for f in os.listdir(os.path.join(REPO, "tool"))
                 if f not in ("README.md", "__pycache__")}
        self.assertEqual(sorted(files - named), [],
                         "files of tool/ the index does not name")
        self.assertEqual(sorted(named - files), [],
                         "index entries with no file")
        modules = {f for f in os.listdir(os.path.join(REPO, "tool", "seeml"))
                   if f.endswith((".py", ".json")) and f != "__init__.py"}
        lines = index[index.index("  seeml/"):].splitlines()
        entry = [lines[0], *itertools.takewhile(
            lambda line: line.startswith("   "), lines[1:])]
        listed = set(re.findall(r"([a-z_]+\.(?:py|json))", " ".join(entry)))
        self.assertEqual(listed, modules, "the seeml/ package's modules")

    def test_the_test_tree_is_the_test_sources(self):
        tree = read("test/README.md").split("```")[1]
        listed = set(re.findall(r"([A-Za-z0-9_]+_test)(?:\.py)?\b", tree))
        sources = set()
        for path in glob.glob(os.path.join(REPO, "test", "**", "*_test.*"),
                              recursive=True):
            if path.endswith((".cc", ".py")):
                sources.add(os.path.basename(path).rsplit(".", 1)[0])
        self.assertEqual(sorted(sources - listed), [],
                         "test sources the tree does not list")
        self.assertEqual(sorted(listed - sources), [],
                         "tree entries with no source")


class Opcodes(unittest.TestCase):
    def test_the_listing_is_the_opcode_table(self):
        text = read("docs/formats.md")
        block = next(b for b in text.split("```") if " ctx_kl.fwd" in b)
        listed = {int(n): name for n, name in
                  re.findall(r"(\d+) ([a-z0-9_.]+)", block)}
        self.assertEqual(listed, dict(formats.OPCODES))

    def test_every_count_of_opcodes_is_the_tables(self):
        wrong = []
        for path in REFERENCE:
            for n in re.findall(r"(\d+)(?:-opcode| opcodes\b)", read(path)):
                if int(n) != len(formats.OPCODES):
                    wrong.append(f"{path}: {n}")
        self.assertEqual(wrong, [], f"counts other than "
                         f"{len(formats.OPCODES)}")


class Versions(unittest.TestCase):
    def test_one_row_for_every_readable_plan_version(self):
        text = read("docs/formats.md")
        block = next(b for b in text.split("```")
                     if re.search(r"^v4\s+the readable floor", b, re.M))
        rows = [int(v) for v in re.findall(r"^v(\d+)\s", block, re.M)]
        self.assertEqual(rows, list(range(formats.SEEU_OLDEST_READABLE,
                                          formats.SEEU_VERSION + 1)))


class Workflows(unittest.TestCase):
    def test_one_row_for_every_ci_job(self):
        jobs = set()
        for name in sorted(os.listdir(os.path.join(REPO, ".github",
                                                   "workflows"))):
            text = read(os.path.join(".github", "workflows", name))
            body = text.split("\njobs:\n", 1)[1]
            jobs |= {(name, job) for job in
                     re.findall(r"^  ([a-z0-9][a-z0-9_-]*):\s*$", body, re.M)}
        rows = re.findall(r"^\| ([a-z]+\.yml) \| `([a-z0-9_-]+)`",
                          read("docs/workflows.md"), re.M)
        self.assertEqual(sorted(jobs - set(rows)), [],
                         "jobs with no row in docs/workflows.md")
        self.assertEqual(sorted(set(rows) - jobs), [],
                         "rows for a job no workflow runs")
        self.assertEqual(len(rows), len(set(rows)), "a job with two rows")


if __name__ == "__main__":
    unittest.main()
