# shellcheck shell=bash
# The seamcheck composite action (action.yml) runs this script. It probes a
# llama-server that the job already started, then judges the record with
# seamcheck check. The inputs arrive as SEAMCHECK_* environment variables.
# It runs on bash 3.2 too (macOS), and captures every exit code itself, so
# errexit and an ERR trap stay off, even where BASH_ENV or SHELLOPTS set them.
set +e
set -uo pipefail
trap - ERR

record="${SEAMCHECK_RECORD:-}"
sarif="${SEAMCHECK_SARIF:-}"
fail="${SEAMCHECK_FAIL:-}"
resume_token=""
# Set once the files an earlier run left are gone; only then do the outputs name a file.
fresh=""

# output NAME VALUE: one step output; a value with a line break is written empty.
output() {
  case "$2" in
    *$'\n'* | *$'\r'*) printf '%s=\n' "$1" ;;
    *) printf '%s=%s\n' "$1" "$2" ;;
  esac
}

# resume: let the runner act on workflow commands in the log again.
resume() {
  if [ -n "$resume_token" ]; then
    echo "::$resume_token::"
    resume_token=""
  fi
}

# finish CODE: write the step outputs, then exit with CODE, or with 0 when fail is false.
finish() {
  local code="$1" result record_out="" sarif_out=""
  resume
  case "$code" in
    0) result=clean ;;
    1) result=findings ;;
    *)
      result=incomplete
      code=2
      ;;
  esac
  if [ -n "$fresh" ] && [ -f "$record" ]; then
    record_out="$record"
  fi
  # On exit 2, a file at the sarif path is not this check's SARIF file (it can
  # even be the record); on 0 or 1, a file there is one check just wrote.
  if [ -n "$fresh" ] && [ "$code" -ne 2 ] && [ -n "$sarif" ] && [ -f "$sarif" ]; then
    sarif_out="$sarif"
  fi
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    {
      output result "$result"
      output exit-code "$code"
      output record "$record_out"
      output sarif "$sarif_out"
    } >> "$GITHUB_OUTPUT"
  fi
  if [ "$fail" = "false" ]; then
    exit 0
  fi
  exit "$code"
}

# Python 3.11 or later: python on Windows runners, python3 on the others.
if [ "${RUNNER_OS:-}" = "Windows" ]; then
  py=python
else
  py=python3
fi
if ! "$py" -I -c 'import sys; sys.exit(sys.version_info < (3, 11))' > /dev/null 2>&1; then
  echo "::error::seamcheck needs Python 3.11 or later on PATH; add actions/setup-python before this step"
  finish 2
fi

if [ -z "${SEAMCHECK_GGUF:-}" ] || [ -z "${SEAMCHECK_SLOT_DIR:-}" ]; then
  echo "::error::seamcheck needs the gguf and slot-dir inputs"
  finish 2
fi
if [ -z "$record" ]; then
  echo "::error::the record input may not be empty"
  finish 2
fi
case "$fail" in
  true | false) ;;
  *)
    echo "::error::the fail input must be true or false"
    finish 2
    ;;
esac
case "$record$sarif" in
  *$'\n'* | *$'\r'*)
    echo "::error::the record and sarif inputs may not contain a line break"
    finish 2
    ;;
esac

action_path="${GITHUB_ACTION_PATH:-}"
if [ -z "$action_path" ]; then
  echo "::error::this script runs inside the seamcheck action, which sets GITHUB_ACTION_PATH"
  finish 2
fi
# seamcheck runs from the action's own source. -P keeps the working directory
# off sys.path, so a seamcheck folder there cannot shadow it.
export PYTHONPATH="$action_path/src"

# A record path that starts with - would read as an option.
record_arg="$record"
case "$record_arg" in
  -*) record_arg="./$record_arg" ;;
esac

# A record or SARIF file left by an earlier run must not pass for this one.
if ! rm -f -- "$record"; then
  echo "::error::seamcheck could not clear the record path"
  finish 2
fi
if [ -n "$sarif" ] && ! rm -f -- "$sarif"; then
  echo "::error::seamcheck could not clear the sarif path"
  finish 2
fi
fresh=1

# The log below shows spellings from the model's vocabulary. The runner runs
# no workflow command in it until it sees this random token again.
resume_token="$("$py" -I -c 'import secrets, sys; sys.stdout.write(secrets.token_hex(16))')"
if [ -z "$resume_token" ]; then
  echo "::error::seamcheck could not make a token to stop workflow commands"
  finish 2
fi
echo "::stop-commands::$resume_token"

probe=(probe "--gguf=$SEAMCHECK_GGUF" "--slot-dir=$SEAMCHECK_SLOT_DIR" "--out=$record")
if [ -n "${SEAMCHECK_URL:-}" ]; then
  probe+=("--url=$SEAMCHECK_URL")
fi
if [ -n "${SEAMCHECK_CHANNELS:-}" ]; then
  probe+=("--channels=$SEAMCHECK_CHANNELS")
fi
"$py" -P -m seamcheck "${probe[@]}"
status=$?
if [ "$status" -ne 0 ]; then
  resume
  echo "::error::seamcheck probe did not finish; see the log above"
  finish 2
fi

check=(check)
if [ -n "${SEAMCHECK_ALLOW:-}" ]; then
  check+=("--allow=$SEAMCHECK_ALLOW")
fi
judge=("${check[@]}")
if [ -n "$sarif" ]; then
  judge+=("--sarif=$sarif")
fi
"$py" -P -m seamcheck "${judge[@]}" "$record_arg"
status=$?
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  # The same check as Markdown for the job summary; the exit code above stands.
  # This run writes no SARIF file, so its result can differ: then it says so.
  "$py" -P -m seamcheck "${check[@]}" --markdown "$record_arg" >> "$GITHUB_STEP_SUMMARY"
  if [ "$?" -ne "$status" ]; then
    printf '\nThe check in the step log ended with exit code %s; the log says why.\n' \
      "$status" >> "$GITHUB_STEP_SUMMARY"
  fi
fi
resume
finish "$status"
