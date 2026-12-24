"""The composite action's files, read as text: inputs reach the script only as environment."""

import json
import re
import subprocess
import sys
import textwrap

from test_results import FIRST, ROOT

ACTION = ROOT / "action.yml"
SCRIPT = ROOT / "action" / "run.sh"
README = ROOT / "README.md"
CI = ROOT / ".github" / "workflows" / "ci.yml"
RUN_LINE = 'run: bash "$GITHUB_ACTION_PATH/action/run.sh"'


def _lines():
    return ACTION.read_text(encoding="utf-8").split("\n")


def _indent(line):
    return len(line) - len(line.lstrip(" "))


def _under(lines, header):
    """The indexes of the lines nested under the line `header`."""
    start = lines.index(header)
    inside = set()
    for n in range(start + 1, len(lines)):
        if lines[n].strip() and _indent(lines[n]) <= _indent(header):
            break
        inside.add(n)
    return inside


def _names(lines, header):
    """The keys one level under a top-level `header`, such as the inputs."""
    return [
        match.group(1)
        for n in sorted(_under(lines, header))
        if (match := re.fullmatch(r"  ([a-z][a-z0-9-]*):", lines[n]))
    ]


def test_one_composite_bash_step_runs_the_script():
    lines = _lines()
    assert "  using: composite" in lines
    steps = [line for line in lines if line.lstrip().startswith("- ")]
    assert steps == ["    - id: seamcheck"]
    assert [line.strip() for line in lines if line.strip().startswith("shell:")] == ["shell: bash"]
    assert [line.strip() for line in lines if line.strip().startswith("run:")] == [RUN_LINE]


def test_expressions_only_feed_the_environment_and_the_outputs():
    lines = _lines()
    env = _under(lines, "      env:")
    outputs = _under(lines, "outputs:")
    entry = re.compile(r'        SEAMCHECK_[A-Z_]+: "\$\{\{ inputs\.[a-z-]+ \}\}"')
    value = re.compile(r'    value: "\$\{\{ steps\.seamcheck\.outputs\.[a-z-]+ \}\}"')
    expressions = [n for n, line in enumerate(lines) if "${{" in line]
    assert expressions
    for n in expressions:
        line = lines[n]
        assert (n in env and entry.fullmatch(line)) or (n in outputs and value.fullmatch(line)), (
            line
        )


def test_every_input_reaches_the_script_as_a_seamcheck_variable():
    lines = _lines()
    inputs = _names(lines, "inputs:")
    assert inputs == ["url", "gguf", "slot-dir", "channels", "allow", "record", "sarif", "fail"]
    env = [lines[n] for n in sorted(_under(lines, "      env:"))]
    expected = [
        f'        SEAMCHECK_{name.upper().replace("-", "_")}: "${{{{ inputs.{name} }}}}"'
        for name in inputs
    ]
    assert env == expected


def test_every_output_comes_from_the_step_output_of_its_name():
    lines = _lines()
    outputs = _names(lines, "outputs:")
    assert outputs == ["result", "exit-code", "record", "sarif"]
    values, name = {}, None
    for n in sorted(_under(lines, "outputs:")):
        if match := re.fullmatch(r"  ([a-z][a-z0-9-]*):", lines[n]):
            name = match.group(1)
        elif lines[n].lstrip().startswith("value:"):
            values[name] = lines[n].strip()
    assert values == {
        name: f'value: "${{{{ steps.seamcheck.outputs.{name} }}}}"' for name in outputs
    }


def test_the_script_reads_every_input_and_writes_every_output():
    lines = _lines()
    script = SCRIPT.read_text(encoding="utf-8")
    env = {lines[n].split(":", 1)[0].strip() for n in _under(lines, "      env:")}
    assert set(re.findall(r"\$\{?(SEAMCHECK_[A-Z_]+)", script)) == env
    written = re.findall(r"^\s*output ([a-z-]+) ", script, re.MULTILINE)
    assert written == _names(lines, "outputs:")


def test_the_script_keeps_errexit_off_and_names_only_files_it_wrote():
    lines = SCRIPT.read_text(encoding="utf-8").split("\n")
    commands = [line for line in lines if line.strip() and not line.startswith("#")]
    # BASH_ENV or an exported SHELLOPTS can turn errexit on before the first line.
    assert commands[:3] == ["set +e", "set -uo pipefail", "trap - ERR"]
    # finish names a record or SARIF file only once the old ones are gone, so a
    # file an earlier run left at the same path never passes for this run's,
    # and a SARIF file only when check did not exit 2: then the file at that
    # path is not its SARIF file, and can even be the record.
    start = lines.index("finish() {")
    body = lines[start : lines.index("}", start)]
    assert [line.strip() for line in body if '[ -f "$' in line] == [
        'if [ -n "$fresh" ] && [ -f "$record" ]; then',
        'if [ -n "$fresh" ] && [ "$code" -ne 2 ] && [ -n "$sarif" ] && [ -f "$sarif" ]; then',
    ]
    # fail: false ends the step with 0, after the outputs are written.
    fail_false = body.index('  if [ "$fail" = "false" ]; then')
    assert body[fail_false + 1] == "    exit 0"
    assert body.index('    } >> "$GITHUB_OUTPUT"') < fail_false
    fresh = lines.index("fresh=1")
    removals = [n for n, line in enumerate(lines) if "rm -f --" in line]
    probe = next(n for n, line in enumerate(lines) if '"${probe[@]}"' in line)
    assert len(removals) == 2
    assert max(removals) < fresh < probe
    assert lines.index('fresh=""') < start


def test_the_script_stops_workflow_commands_while_seamcheck_runs():
    lines = [line.strip() for line in SCRIPT.read_text(encoding="utf-8").split("\n")]
    stop = lines.index('echo "::stop-commands::$resume_token"')
    runs = [n for n, line in enumerate(lines) if "-m seamcheck" in line]
    assert len(runs) == 3 and stop < min(runs)
    # resume prints the token again, the only line that lets the runner act on
    # commands, and only then forgets it.
    start = lines.index("resume() {")
    assert lines[start + 1 : start + 6] == [
        'if [ -n "$resume_token" ]; then',
        'echo "::$resume_token::"',
        'resume_token=""',
        "fi",
        "}",
    ]
    final = lines.index('finish "$status"')
    assert lines[final - 1] == "resume" and max(runs) < final
    # An annotation printed while commands are stopped would be dropped.
    for n, line in enumerate(lines):
        if n > stop and line.startswith('echo "::error::'):
            assert lines[n - 1] == "resume", line


def test_every_seamcheck_run_uses_the_actions_own_source():
    lines = SCRIPT.read_text(encoding="utf-8").split("\n")
    assert 'export PYTHONPATH="$action_path/src"' in lines
    runs = [line for line in lines if "-m seamcheck" in line]
    # -P keeps the job's working directory, the checkout, off sys.path.
    assert len(runs) == 3
    assert all(line.lstrip().startswith('"$py" -P -m seamcheck ') for line in runs), runs


def _readme_action_section():
    readme = README.read_text(encoding="utf-8")
    section = readme.split("\n### The GitHub Action\n", 1)[1]
    return re.split(r"\n#{2,3} ", section, maxsplit=1)[0]


def _table(section, header):
    """The rows of the Markdown table under `header`."""
    return section.split(f"\n{header}\n", 1)[1].split("\n\n", 1)[0]


def test_the_readme_documents_every_input_and_output():
    section = _readme_action_section()
    lines = _lines()
    # Two names are both an input and an output: each table is searched on its own.
    inputs = _table(section, "| Input | Default | Meaning |")
    outputs = _table(section, "| Output | Meaning |")
    for table, names in ((inputs, _names(lines, "inputs:")), (outputs, _names(lines, "outputs:"))):
        rows = [row.split(" | ", 1)[0].removeprefix("| ") for row in table.split("\n")[1:]]
        assert rows == [f"`{name}`" for name in names]
    # The Default column says what action.yml sets.
    shown = {
        row.split(" | ")[0].removeprefix("| `").removesuffix("`"): row.split(" | ")[1]
        for row in inputs.split("\n")[1:]
    }
    # An empty default is said in words, which differ per input.
    empty = {"channels": "every llama-server channel", "allow": "none"}
    for name in _names(lines, "inputs:"):
        default = _default(lines, name)
        if default is None:
            assert shown[name] == "required", name
        elif default == "":
            assert shown[name] == empty[name], name
        else:
            assert shown[name] == f"`{default}`", name


def _default(lines, name):
    """An input's default in action.yml, unquoted; None for a required input."""
    block = [lines[n].strip() for n in sorted(_under(lines, f"  {name}:"))]
    if "required: true" in block:
        return None
    [value] = [line.removeprefix("default: ") for line in block if line.startswith("default: ")]
    return value.strip('"')


def test_the_readme_job_pins_its_actions_and_grants_what_the_upload_needs():
    section = _readme_action_section()
    found = re.findall(r"uses: (\S+)", section)
    # The action itself: a full commit SHA, or the placeholder for one, never a tag or branch.
    own = [use for use in found if use.startswith("Dashtid/seamcheck@")]
    assert len(own) == 1, own
    assert re.fullmatch(r"Dashtid/seamcheck@(<commit|[0-9a-f]{40})", own[0]), own
    uses = [use for use in found if not use.startswith("Dashtid/seamcheck@")]
    # Third-party actions are pinned by full commit SHA.
    assert [use.split("@", 1)[0] for use in uses] == [
        "actions/checkout",
        "github/codeql-action/upload-sarif",
    ]
    for use in uses:
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", use), use
    # actions: read is needed in a private repository.
    job = section.split("```yaml\n", 1)[1].split("\n```", 1)[0]
    block = job.split("    permissions:\n", 1)[1].split("    steps:\n", 1)[0]
    granted = [line.split("#", 1)[0].strip() for line in block.splitlines()]
    assert granted == ["actions: read", "contents: read", "security-events: write"]


def _ci_job(job):
    """The lines of a ci.yml job."""
    lines = CI.read_text(encoding="utf-8").split("\n")
    return [lines[n] for n in sorted(_under(lines, f"  {job}:"))]


def _ci_steps(job):
    """A ci.yml job's steps in order, each as its lines: its "- " line and those under it."""
    steps = []
    for line in _ci_job(job):
        if line.startswith("      - "):
            steps.append([line])
        elif steps and (not line.strip() or _indent(line) > 6):
            steps[-1].append(line)
    return steps


def test_the_ci_runs_the_action_on_the_first_results_channels_in_their_order():
    assert f"      FIRST_RESULT: {FIRST.relative_to(ROOT).as_posix()}" in _ci_job("action")
    steps = _ci_steps("action")
    [named] = [step for step in steps if "        id: first" in step]
    [action] = [step for step in steps if step[0] == "      - name: Run the action"]
    assert steps.index(named) < steps.index(action)
    # The step has no condition, and no environment of its own that could point it at
    # another record.
    keys = [line.split(":", 1)[0].strip() for line in named if _indent(line) in (6, 8)]
    assert keys == ["- name", "id", "run"]
    inputs = [action[n] for n in sorted(_under(action, "        with:"))]
    assert "          channels: ${{ steps.first.outputs.channels }}" in inputs
    # The step's script, run as the step runs it, prints the output that input reads: the
    # first record's channels, in its order.
    start = named.index('          python -I - "$FIRST_RESULT" >> "$GITHUB_OUTPUT" <<\'EOF\'')
    script = textwrap.dedent("\n".join(named[start + 1 : named.index("          EOF", start)]))
    done = subprocess.run(  # noqa: S603 - fixed arguments: this interpreter and the step's script
        [sys.executable, "-I", "-", str(FIRST)],
        input=script,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 0, done.stderr
    ids = [channel["id"] for channel in json.loads(FIRST.read_text(encoding="utf-8"))["channels"]]
    assert done.stdout == "channels=" + ",".join(ids) + "\n"


def test_the_readme_job_pins_each_action_where_the_ci_pins_it():
    # Dependabot moves the pins in the workflows only: a pull request that moves
    # one fails here until the README job's copy moves with it.
    ci = {}
    for use in re.findall(r"uses: (\S+)", CI.read_text(encoding="utf-8")):
        if "@" in use:
            name, ref = use.split("@", 1)
            ci.setdefault(name, set()).add(ref)
    section = _readme_action_section()
    for use in re.findall(r"uses: (\S+)", section):
        if use.startswith("Dashtid/seamcheck@"):
            continue
        name, ref = use.split("@", 1)
        assert ci.get(name) == {ref}, name


def test_the_script_takes_no_expression_and_runs_seamcheck_from_its_source():
    data = SCRIPT.read_bytes()
    assert b"\r" not in data
    text = data.decode("utf-8")
    assert text.split("\n", 1)[0] == "# shellcheck shell=bash"
    assert not text.startswith("#!")
    assert "${{" not in text
    assert "github.action_path" not in text
    assert "-P -m seamcheck" in text
    # Error messages are fixed text: no input value reaches a workflow command.
    for line in text.split("\n"):
        if "::error::" in line:
            assert "$" not in line.split("::error::", 1)[1], line
