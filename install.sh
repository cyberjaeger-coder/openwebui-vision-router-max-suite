#!/usr/bin/env bash
# Installs (or updates, or removes) the Vision Service for the Open WebUI Vision Router.
#
#   curl -fsSL https://raw.githubusercontent.com/cyberjaeger-coder/openwebui-vision-router-max-suite/main/install.sh | sudo bash
#   sudo ./install.sh                  install or update (safe to run again)
#   sudo ./install.sh --uninstall      remove it (its stored analyses stay; --purge removes those too)
#   ./install.sh --dry-run             show every step, change nothing
#
# What it does: builds a private Python environment (no change to the system Python or to Open WebUI), downloads the
# OCR models (13 MB, checksums verified), installs a systemd unit "vrm-vision" that listens on 127.0.0.1:8791 only,
# starts it, tests it with a picture of its own and, when that test fails, puts everything back as it was.
set -Eeuo pipefail

NAME="vrm-vision"
REPO="${VRM_REPO:-cyberjaeger-coder/openwebui-vision-router-max-suite}"
REF="${VRM_REF:-main}"
DEFAULT_PORT=8791
DEFAULT_STATUS_PORT=8792
PORT=""
STATUS_HOST=""
STATUS_PORT=""
DRY=0
UNINSTALL=0
PURGE=0
SYSTEMD=1
PRINT_UNIT=0
PREFIX=""
STATE_DIR=""
ETC_DIR=""
UNIT_DIR=""
FROM=""
PYTHON=""
SVC_USER=""

usage() {
  cat <<'EOF'
Installs the Vision Service (pixel analysis and whole-image analysis for the Open WebUI Vision Router).

  sudo ./install.sh                 install or update (safe to run again)
  sudo ./install.sh --uninstall     remove the service (stored analyses stay; --purge removes them and the account too)

Options:
  --dry-run          show what would be done and change nothing
  --no-systemd       no systemd unit: install under your own account and print the command that starts it
  --prefix DIR       where the program goes                 (default /opt/vrm-vision)
  --state-dir DIR    where stored analyses are kept         (default /var/lib/vrm-vision)
  --port N           port on 127.0.0.1                      (default 8791)
  --status-host ADDR a second, read-only address for monitors on other machines (GET /health and /status, a key per
                     client; off unless given; see the README of tools/vrm_structure)
  --status-port N    its port                               (default 8792)
  --user NAME        account the service runs as            (default vrm-vision, created when missing)
  --from DIR         install from this checkout instead of downloading
  --ref REF          branch, tag or commit to download      (default main; or set VRM_REF)
  --repo OWNER/NAME  GitHub repository to download          (or set VRM_REPO)
  --python PATH      Python 3.10 or newer to build the environment with
  --etc-dir DIR      where the settings file goes            (default /etc/vrm-vision)
  --unit-dir DIR     where the systemd unit goes             (default /etc/systemd/system)
  --print-unit       print the systemd unit and exit
  -h, --help         this text
EOF
}

# ------------------------------------------------------------------------------------------------ state for the rollback
WORK=""
STAGE="starting"
WAS_ACTIVE=0
APP_SWAPPED=0
UNIT_CHANGED=0
UNIT_HAD_BEFORE=0
STARTED=0
SRC=""
USE_UV=""

say() { printf 'install: %s\n' "$*"; }
warn() { printf 'install: WARNING: %s\n' "$*" >&2; }
die() {
  printf 'install: ERROR: %s\n' "$*" >&2
  trap - ERR
  if [ "$WAS_ACTIVE" = 1 ] || [ "$APP_SWAPPED" = 1 ] || [ "$UNIT_CHANGED" = 1 ] || [ "$STARTED" = 1 ]; then
    rollback
  fi
  exit 1
}
plan() { printf '  [dry-run] %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

safe_dir() { # never delete or take over a system folder because of a typo in an option
  case "$1" in
    "" | / | /bin | /boot | /dev | /etc | /home | /lib | /opt | /proc | /root | /run | /sbin | /srv | /sys | /tmp | /usr | /var | /var/lib | "${HOME:-/nonexistent}") return 1 ;;
  esac
  return 0
}

run() {
  if [ "$DRY" = 1 ]; then
    plan "$(printf '%q ' "$@")"
  else
    "$@"
  fi
}

# ------------------------------------------------------------------------------------------------ arguments
parse_args() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --dry-run) DRY=1 ;;
      --uninstall) UNINSTALL=1 ;;
      --purge) PURGE=1 ;;
      --no-systemd) SYSTEMD=0 ;;
      --print-unit) PRINT_UNIT=1 ;;
      --prefix | --state-dir | --etc-dir | --unit-dir | --port | --status-host | --status-port | --user | --from | --ref | --repo | --python)
        [ $# -ge 2 ] || die "$1 needs a value"
        case "$1" in
          --prefix) PREFIX="$2" ;;
          --state-dir) STATE_DIR="$2" ;;
          --etc-dir) ETC_DIR="$2" ;;
          --unit-dir) UNIT_DIR="$2" ;;
          --port) PORT="$2" ;;
          --status-host) STATUS_HOST="$2" ;;
          --status-port) STATUS_PORT="$2" ;;
          --user) SVC_USER="$2" ;;
          --from) FROM="$2" ;;
          --ref) REF="$2" ;;
          --repo) REPO="$2" ;;
          --python) PYTHON="$2" ;;
        esac
        shift
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      *) die "unknown option: $1 (see --help)" ;;
    esac
    shift
  done
  if [ "$PURGE" = 1 ] && [ "$UNINSTALL" = 0 ]; then die "--purge only goes with --uninstall"; fi
  case "$PORT" in
    "") ;;
    *[!0-9]*) die "--port must be a number" ;;
    *) [ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || die "--port must be between 1 and 65535" ;;
  esac
  case "$STATUS_PORT" in
    "") ;;
    *[!0-9]*) die "--status-port must be a number" ;;
    *) [ "$STATUS_PORT" -ge 1 ] && [ "$STATUS_PORT" -le 65535 ] || die "--status-port must be between 1 and 65535" ;;
  esac
  case "$STATUS_HOST" in
    "") ;;
    *[!A-Za-z0-9.:_-]*) die "--status-host must be an address or a name (letters, digits, dot, colon, dash, underscore)" ;;
  esac
}

set_defaults() {
  if [ "$(id -u)" -eq 0 ]; then
    PREFIX="${PREFIX:-/opt/vrm-vision}"
    STATE_DIR="${STATE_DIR:-/var/lib/vrm-vision}"
    ETC_DIR="${ETC_DIR:-/etc/vrm-vision}"
    UNIT_DIR="${UNIT_DIR:-/etc/systemd/system}"
    SVC_USER="${SVC_USER:-vrm-vision}"
  else
    if [ -z "${HOME:-}" ] && { [ -z "$PREFIX" ] || [ -z "$STATE_DIR" ] || [ -z "$ETC_DIR" ]; }; then
      die "HOME is not set, so the default folders cannot be chosen: set HOME, or give --prefix, --state-dir and --etc-dir"
    fi
    PREFIX="${PREFIX:-${XDG_DATA_HOME:-$HOME/.local/share}/vrm-vision}"
    STATE_DIR="${STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/vrm-vision}"
    ETC_DIR="${ETC_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/vrm-vision}"
    UNIT_DIR="${UNIT_DIR:-/etc/systemd/system}"
    SVC_USER="${SVC_USER:-$(id -un)}"
    if [ "$SYSTEMD" = 1 ] && [ "$PRINT_UNIT" = 0 ] && [ "$DRY" = 0 ] && [ "$UNINSTALL" = 0 ]; then
      die "a systemd unit needs root: run it with sudo, or add --no-systemd to install under your own account"
    fi
  fi
  ENV_FILE="$ETC_DIR/$NAME.env"
  UNIT_FILE="$UNIT_DIR/$NAME.service"
  VENV_PY="$PREFIX/venv/bin/python"
}

systemd_usable() {
  [ "$SYSTEMD" = 1 ] || return 1
  have systemctl || return 1
  [ -d /run/systemd/system ] || [ -n "${VRM_ASSUME_SYSTEMD:-}" ]
}

effective_port() { # the port the service will use: --port, else what the env file says, else the default
  local p="$PORT"
  if [ -z "$p" ] && [ -f "$ENV_FILE" ]; then
    p="$(sed -n 's/^VRM_PORT=\([0-9][0-9]*\).*/\1/p' "$ENV_FILE" | tail -n 1)"
  fi
  printf '%s' "${p:-$DEFAULT_PORT}"
}

env_value() { # KEY: what the settings file sets it to (the last line that is not a comment), else nothing
  { [ -f "$ENV_FILE" ] && sed -n "s/^$1=\(.*\)/\1/p" "$ENV_FILE" | tail -n 1; } || true
}

set_env() { # KEY VALUE: write it into the settings file, in place of a line (also a commented one) for that key
  if grep -q "^#\?$1=" "$ENV_FILE"; then
    sed -i "s|^#\?$1=.*|$1=$2|" "$ENV_FILE"
  else
    printf '%s=%s\n' "$1" "$2" >>"$ENV_FILE"
  fi
}

render_unit() {
  cat <<EOF
[Unit]
Description=Vision Service for the Open WebUI Vision Router
Documentation=https://github.com/${REPO}
After=network.target

[Service]
Type=simple
User=${SVC_USER}
WorkingDirectory=${PREFIX}
Environment=PYTHONPATH=${PREFIX}/app
Environment=PYTHONUNBUFFERED=1
Environment=VRM_OCR_MODELS=${PREFIX}/models
Environment=VRM_STATE_DIR=${STATE_DIR}
Environment=VRM_STATUS_CLIENTS=${ETC_DIR}/status-clients
EnvironmentFile=-${ENV_FILE}
ExecStart=${VENV_PY} -m vrm_structure.service
Restart=on-failure
RestartSec=5
Nice=10
UMask=0077
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF
}

cleanup() { [ -n "$WORK" ] && rm -rf "$WORK"; }

show_log() {
  if have journalctl && systemd_usable; then
    say "the last lines of the service log:"
    journalctl -u "$NAME" -n 25 --no-pager 2>/dev/null | sed 's/^/    /' || true
  fi
}

rollback() {
  say "putting everything back as it was before this run"
  if [ "$STARTED" = 1 ] || [ "$UNIT_CHANGED" = 1 ]; then
    systemctl stop "$NAME" >/dev/null 2>&1 || true
  fi
  if [ "$APP_SWAPPED" = 1 ]; then
    rm -rf "$PREFIX/app"
    if [ -d "$PREFIX/app.prev" ]; then mv "$PREFIX/app.prev" "$PREFIX/app"; fi
  fi
  if [ "$UNIT_CHANGED" = 1 ]; then
    if [ "$UNIT_HAD_BEFORE" = 1 ] && [ -f "$WORK/unit.prev" ]; then
      cp "$WORK/unit.prev" "$UNIT_FILE"
      systemctl daemon-reload >/dev/null 2>&1 || true
      if [ "$WAS_ACTIVE" = 1 ]; then systemctl start "$NAME" >/dev/null 2>&1 || true; fi
    else
      systemctl disable "$NAME" >/dev/null 2>&1 || true
      rm -f "$UNIT_FILE"
      systemctl daemon-reload >/dev/null 2>&1 || true
    fi
  elif [ "$WAS_ACTIVE" = 1 ]; then
    systemctl start "$NAME" >/dev/null 2>&1 || true
  fi
}

on_error() {
  local rc=$? line=$1
  trap - ERR
  printf 'install: ERROR: step failed (%s), line %s, exit code %s\n' "$STAGE" "$line" "$rc" >&2
  show_log
  rollback
  if [ "$WAS_ACTIVE" = 1 ]; then
    if systemctl is-active --quiet "$NAME" 2>/dev/null; then
      say "the previous version is running again."
    else
      say "WARNING: the previous version did not start again; see: systemctl status $NAME"
    fi
  else
    say "nothing is left running."
  fi
  say "What this run had already made stays, so that a second try is quick (the files under $PREFIX, and the account and the folders for settings and stored analyses); --uninstall --purge removes all of it."
  exit 1
}

# ------------------------------------------------------------------------------------------------ steps
looks_like_checkout() {
  [ -f "$1/tools/vrm_structure/service.py" ] && [ -f "$1/filters/openwebui-vision-router-max-filter.py" ]
}

fetch_source() {
  STAGE="getting the program files"
  if [ -n "$FROM" ]; then
    SRC="$FROM"
  elif [ -n "${SCRIPT_DIR:-}" ] && looks_like_checkout "$SCRIPT_DIR"; then
    SRC="$SCRIPT_DIR"
  else
    local url="https://codeload.github.com/${REPO}/tar.gz/${REF}"
    say "downloading $REPO ($REF)"
    if [ "$DRY" = 1 ]; then
      plan "download $url and unpack it"
      SRC="(downloaded copy)"
      return 0
    fi
    mkdir -p "$WORK/src"
    if have curl; then
      curl -fsSL --retry 3 -o "$WORK/src.tar.gz" "$url" || die "could not download $url"
    elif have wget; then
      wget -q -O "$WORK/src.tar.gz" "$url" || die "could not download $url"
    else
      die "neither curl nor wget is installed (install one, or download the repository yourself and use --from DIR)"
    fi
    tar -xzf "$WORK/src.tar.gz" -C "$WORK/src" --strip-components=1 || die "the download is not a valid archive"
    SRC="$WORK/src"
  fi
  if [ "$DRY" = 0 ]; then
    looks_like_checkout "$SRC" || die "$SRC does not look like the Vision Router repository (tools/vrm_structure and filters/ are missing)"
  fi
  VERSION_TEXT="$(cat "$SRC/VERSION" 2>/dev/null || echo "?")"
  say "program version: $VERSION_TEXT (from $SRC)"
}

preflight() {
  STAGE="checking the machine"
  [ "$(uname -s)" = "Linux" ] || die "only Linux is supported"
  safe_dir "$PREFIX" || die "--prefix $PREFIX is a system folder; use a folder of its own, such as /opt/vrm-vision"
  safe_dir "$STATE_DIR" || die "--state-dir $STATE_DIR is a system folder; use a folder of its own"
  if [ -d "$PREFIX" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ] && [ ! -f "$PREFIX/.$NAME-install" ]; then
    die "$PREFIX exists and was not made by this installer; choose another --prefix"
  fi
  if [ "$SYSTEMD" = 1 ] && ! systemd_usable; then
    warn "systemd is not available here; installing without a unit (the start command is printed at the end)"
    SYSTEMD=0
  fi
  local parent free_kb
  parent="$PREFIX"
  while [ ! -d "$parent" ] && [ "$parent" != "/" ]; do parent="$(dirname "$parent")"; done
  free_kb="$(df -Pk "$parent" 2>/dev/null | awk 'NR==2 {print $4}')"
  if [ -n "$free_kb" ] && [ "$free_kb" -lt 1200000 ]; then
    die "less than 1.2 GB free in $parent (the program takes about 0.6 GB; more is needed while the packages are downloaded)"
  fi
  if [ -r /proc/meminfo ]; then
    local avail_kb
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    if [ -n "$avail_kb" ] && [ "$avail_kb" -lt 900000 ]; then
      warn "only $((avail_kb / 1024)) MB of memory are available; the analysis of a large picture can need about 1 GB"
    fi
  fi
  USE_UV=""
  local c
  for c in "$(command -v uv 2>/dev/null || true)" "${HOME:-/nonexistent}/.local/bin/uv" /root/.local/bin/uv /usr/local/bin/uv; do
    if [ -n "$c" ] && [ -x "$c" ]; then
      USE_UV="$c"
      break
    fi
  done
  if [ -z "$USE_UV" ]; then
    local py="${PYTHON:-python3}"
    have "$py" || die "Python 3.10 or newer is needed ($py not found); install it, or install 'uv' (https://docs.astral.sh/uv/)"
    "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' ||
      die "$py is older than Python 3.10; use --python PATH, or install 'uv' which can fetch a newer one"
  fi
}

# The service runs under an account of its own that owns nothing here, so the Python of the environment must be runnable by
# such an account. It is not when that Python sits in a private folder: uv, left to itself, links an interpreter that it
# fetched earlier (for Open WebUI, say) from the home of root, and /root is closed to every other account; the unit then
# fails with "Permission denied" and exit status 203/EXEC. True when an account without special rights (the numeric id of
# "nobody") can run "$1", and when that cannot be tested here (no root, no systemd unit, no setpriv: the self-test at the end
# still catches it). setpriv changes the identity directly, without PAM, so it works in a bare container too.
python_runnable_by_others() {
  { [ "$SYSTEMD" = 1 ] && [ "$(id -u)" -eq 0 ] && have setpriv; } || return 0
  setpriv --reuid=65534 --regid=65534 --clear-groups "$1" -c 'import sys' >/dev/null 2>&1
}

build_venv() {
  STAGE="building the Python environment"
  if [ -d "$PREFIX/venv" ] && [ -x "$VENV_PY" ] && [ "$DRY" = 0 ]; then
    if python_runnable_by_others "$VENV_PY"; then
      say "reusing the Python environment in $PREFIX/venv"
      return 0
    fi
    say "the Python environment in $PREFIX/venv cannot be used by the service account (its Python is in a private folder); building it again"
    rm -rf "$PREFIX/venv"
  fi
  run mkdir -p "$PREFIX"
  if [ "$DRY" = 0 ]; then : >"$PREFIX/.$NAME-install"; fi # marks the folder as ours (the uninstall refuses any other)
  if [ -n "$USE_UV" ]; then
    say "creating the Python environment with uv"
    # A Python that uv has to fetch goes into our own folder, and one that uv fetched earlier into somebody's home is not used.
    run env UV_PYTHON_INSTALL_DIR="$PREFIX/python" "$USE_UV" venv --quiet --python "${PYTHON:->=3.10}" "$PREFIX/venv"
  else
    say "creating the Python environment"
    if [ "$DRY" = 1 ]; then
      plan "${PYTHON:-python3} -m venv $PREFIX/venv"
    else
      "${PYTHON:-python3}" -m venv "$PREFIX/venv" ||
        die "python3 -m venv failed; on Debian or Ubuntu: apt install python3-venv (or install 'uv')"
    fi
  fi
  if [ "$DRY" = 1 ]; then
    if [ "$SYSTEMD" = 1 ]; then plan "check that an account without special rights can run $VENV_PY (the service account must)"; fi
  else
    if [ -d "$PREFIX/python" ]; then chmod -R go-w,a+rX "$PREFIX/python"; fi
    python_runnable_by_others "$VENV_PY" ||
      die "the Python of the new environment ($(readlink -f "$VENV_PY" 2>/dev/null || printf '%s' "$VENV_PY")) cannot be run by an account without special rights, so the service account could not start it. A Python in a private folder does that (for example one that uv fetched into /root for another program). Use --python PATH with a system Python 3.10 or newer (such as /usr/bin/python3), then run this again."
  fi
}

install_packages() {
  STAGE="installing the packages (about 550 MB; a few minutes)"
  local req="$SRC/tools/vrm_structure/requirements.txt"
  say "installing the packages (about 550 MB on disk, a few minutes)"
  if [ -n "$USE_UV" ]; then
    run "$USE_UV" pip install --quiet --python "$VENV_PY" -r "$req"
  elif [ "$DRY" = 1 ]; then
    plan "$VENV_PY -m pip install -r $req"
  else
    "$VENV_PY" -m pip install --quiet --disable-pip-version-check -r "$req"
  fi
}

stage_app() {
  STAGE="preparing the program files"
  APP_NEW="$PREFIX/app.new"
  if [ "$DRY" = 1 ]; then
    plan "copy tools/vrm_structure and the filter file into $APP_NEW"
    return 0
  fi
  rm -rf "$APP_NEW"
  mkdir -p "$APP_NEW/engine"
  cp -R "$SRC/tools/vrm_structure" "$APP_NEW/vrm_structure"
  find "$APP_NEW" -name __pycache__ -type d -prune -exec rm -rf {} +
  rm -rf "$APP_NEW/vrm_structure/models"
  cp "$SRC/filters/openwebui-vision-router-max-filter.py" "$APP_NEW/engine/"
  chmod -R go-w,a+rX "$APP_NEW"
}

fetch_models() {
  STAGE="downloading the OCR models (13 MB)"
  say "OCR models: checking, downloading what is missing (13 MB, checksums verified)"
  if [ "$DRY" = 1 ]; then
    plan "VRM_OCR_MODELS=$PREFIX/models $VENV_PY -m vrm_structure.fetch_models"
    return 0
  fi
  mkdir -p "$PREFIX/models"
  PYTHONPATH="$APP_NEW" VRM_OCR_MODELS="$PREFIX/models" "$VENV_PY" -m vrm_structure.fetch_models
  chmod -R go-w,a+rX "$PREFIX/models"
}

prepare_account() {
  STAGE="preparing the account and folders"
  if [ "$SYSTEMD" = 1 ]; then
    if ! getent passwd "$SVC_USER" >/dev/null 2>&1; then
      have useradd || die "the account '$SVC_USER' does not exist and useradd is not available; create it and use --user NAME"
      local shell
      shell="$(command -v nologin 2>/dev/null || echo /bin/false)"
      run useradd --system --no-create-home --home-dir "$STATE_DIR" --shell "$shell" "$SVC_USER"
    fi
  fi
  run mkdir -p "$STATE_DIR" "$ETC_DIR"
  run chmod 0700 "$STATE_DIR"
  if [ "$SYSTEMD" = 1 ]; then
    run chown "$SVC_USER" "$STATE_DIR"
  fi
  if [ "$DRY" = 1 ]; then
    plan "write $ENV_FILE (settings of the service) unless it exists"
    if [ -n "$STATUS_HOST" ]; then plan "set VRM_STATUS_HOST=$STATUS_HOST in $ENV_FILE"; fi
    if [ -n "$STATUS_PORT" ]; then plan "set VRM_STATUS_PORT=$STATUS_PORT in $ENV_FILE"; fi
    return 0
  fi
  if [ ! -f "$ENV_FILE" ]; then
    cat >"$ENV_FILE" <<EOF
# Settings of the Vision Service. Remove the # in front of a line to use it, then: systemctl restart $NAME
# Where it listens. The Host-header check applies on 127.0.0.1 only; anything else is open to your whole network.
#VRM_HOST=127.0.0.1
#VRM_PORT=$DEFAULT_PORT
# How many whole-image analyses run at once (a vision model on a CPU takes one at a time).
#VRM_MAX_CONCURRENT=1
# off = keep finished analyses in memory only (nothing is written to $STATE_DIR); days and number kept otherwise.
#VRM_CACHE=off
#VRM_CACHE_TTL_DAYS=30
#VRM_CACHE_ENTRIES=3000
# Small letters (a photo of a screen or a page): the text is read a second time from an enlarged copy when that reads more.
# off = never; the largest enlarged copy in megapixels (memory is about 250 MB per megapixel); the seconds one picture may take.
#VRM_ADJUST=off
#VRM_ADJUST_MAX_MP=3.2
#VRM_ADJUST_MAX_SECONDS=45
# A second, read-only address for monitors on other machines (the SAMPO cockpit): GET /health and GET /status only, and only
# with a client key. Off while VRM_STATUS_HOST is not set. Make a key per client with
#   PYTHONPATH=$PREFIX/app $VENV_PY -m vrm_structure.clients add NAME
# (clients are kept in VRM_STATUS_CLIENTS; adding or removing one needs no restart).
#VRM_STATUS_HOST=192.168.1.10
#VRM_STATUS_PORT=$DEFAULT_STATUS_PORT
#VRM_STATUS_CLIENTS=$ETC_DIR/status-clients
EOF
    chmod 0644 "$ENV_FILE"
  fi
  if [ -n "$PORT" ]; then # an explicit --port is written down, so that later runs and the unit agree
    set_env VRM_PORT "$PORT"
  fi
  if [ -n "$STATUS_HOST" ]; then set_env VRM_STATUS_HOST "$STATUS_HOST"; fi
  if [ -n "$STATUS_PORT" ]; then set_env VRM_STATUS_PORT "$STATUS_PORT"; fi
}

switch_over() {
  local was_there=0 port
  [ -d "$PREFIX/app" ] && was_there=1
  port="$(effective_port)"
  if [ "$SYSTEMD" = 1 ]; then
    STAGE="stopping the running service"
    if [ "$DRY" = 0 ] && systemctl is-active --quiet "$NAME" 2>/dev/null; then
      WAS_ACTIVE=1
      say "stopping the running service for the update (a few seconds)"
      systemctl stop "$NAME"
    elif [ "$DRY" = 1 ]; then
      plan "systemctl stop $NAME   (when it runs)"
    fi
    if [ "$DRY" = 0 ] && (echo >"/dev/tcp/127.0.0.1/$port") >/dev/null 2>&1; then
      die "something else already listens on 127.0.0.1:$port; choose another port with --port N"
    fi
  fi
  STAGE="putting the new version in place"
  if [ "$DRY" = 1 ]; then
    plan "move $PREFIX/app to app.prev (when it exists), move $APP_NEW to $PREFIX/app, byte-compile it"
  else
    rm -rf "$PREFIX/app.prev"
    if [ "$was_there" = 1 ]; then mv "$PREFIX/app" "$PREFIX/app.prev"; fi
    mv "$APP_NEW" "$PREFIX/app"
    APP_SWAPPED=1
    "$VENV_PY" -m compileall -q "$PREFIX/app" || true
    chmod -R go-w,a+rX "$PREFIX/app"
    chmod a+rx "$PREFIX"
  fi
  if [ "$SYSTEMD" = 1 ]; then
    STAGE="installing the systemd unit"
    if [ "$DRY" = 1 ]; then
      plan "write $UNIT_FILE; systemctl daemon-reload; systemctl enable $NAME; systemctl restart $NAME"
      return 0
    fi
    if [ -f "$UNIT_FILE" ]; then
      UNIT_HAD_BEFORE=1
      cp "$UNIT_FILE" "$WORK/unit.prev"
    fi
    UNIT_CHANGED=1
    render_unit >"$UNIT_FILE"
    chmod 0644 "$UNIT_FILE"
    systemctl daemon-reload
    systemctl enable "$NAME" >/dev/null 2>&1
    STAGE="starting the service"
    systemctl restart "$NAME"
    STARTED=1
  fi
}

self_test() {
  STAGE="testing the service with a picture of its own"
  local port
  port="$(effective_port)"
  say "testing (the service reads a built-in test picture)"
  if [ "$DRY" = 1 ]; then
    plan "$VENV_PY -m vrm_structure.selftest --url http://127.0.0.1:$port --wait 90"
    return 0
  fi
  if [ "$SYSTEMD" = 1 ]; then
    PYTHONPATH="$PREFIX/app" VRM_OCR_MODELS="$PREFIX/models" "$VENV_PY" -m vrm_structure.selftest --url "http://127.0.0.1:$port" --wait 90
  else
    PYTHONPATH="$PREFIX/app" VRM_OCR_MODELS="$PREFIX/models" "$VENV_PY" -m vrm_structure.selftest --spawn --wait 90
  fi
}

finish() {
  STAGE="finishing"
  local port
  port="$(effective_port)"
  if [ "$DRY" = 1 ]; then
    say "dry run finished; nothing was changed"
    return 0
  fi
  rm -rf "$PREFIX/app.prev"
  say "done: Vision Service $VERSION_TEXT is installed in $PREFIX"
  local shost sport
  shost="${STATUS_HOST:-$(env_value VRM_STATUS_HOST)}"
  sport="${STATUS_PORT:-$(env_value VRM_STATUS_PORT)}"
  sport="${sport:-$DEFAULT_STATUS_PORT}"
  if [ "$SYSTEMD" = 1 ]; then
    cat <<EOF

  running as the systemd unit '$NAME' on http://127.0.0.1:$port
    status page   http://127.0.0.1:$port/
    log           journalctl -u $NAME -f
    Open WebUI    nothing to configure: Vision Router 0.6.0 and newer finds the service by itself
                  (valve vision_service_url = auto). A different address can be typed into that valve.
    update        run this installer again
    remove        sudo $0 --uninstall      (add --purge to delete the stored analyses and the account too)
EOF
    if [ -n "$shost" ]; then
      cat <<EOF
    status address  http://$shost:$sport/status   read only, needs a client key. Make one per client:
                    PYTHONPATH=$PREFIX/app $VENV_PY -m vrm_structure.clients add NAME
EOF
    fi
  else
    cat <<EOF

  not started (no systemd). Start it with:
    PYTHONPATH=$PREFIX/app VRM_OCR_MODELS=$PREFIX/models VRM_STATE_DIR=$STATE_DIR VRM_PORT=$port \\
      $VENV_PY -m vrm_structure.service
  remove: $0 --uninstall
EOF
    if [ -n "$shost" ]; then
      cat <<EOF
  for the read-only status address add: VRM_STATUS_HOST=$shost VRM_STATUS_PORT=$sport VRM_STATUS_CLIENTS=$ETC_DIR/status-clients
  and make a key per client: PYTHONPATH=$PREFIX/app $VENV_PY -m vrm_structure.clients --file $ETC_DIR/status-clients add NAME
EOF
    fi
  fi
}

uninstall() {
  STAGE="removing the service"
  safe_dir "$PREFIX" || die "--prefix $PREFIX is a system folder; not removing it"
  if [ -d "$PREFIX" ] && [ ! -f "$PREFIX/.$NAME-install" ]; then
    die "$PREFIX was not made by this installer (the marker file is missing); not removing it"
  fi
  if [ "$SYSTEMD" = 1 ] && have systemctl; then
    run systemctl stop "$NAME" 2>/dev/null || true
    run systemctl disable "$NAME" 2>/dev/null || true
    if [ -f "$UNIT_FILE" ]; then run rm -f "$UNIT_FILE"; fi
    run systemctl daemon-reload 2>/dev/null || true
  fi
  if [ -d "$PREFIX" ]; then run rm -rf "$PREFIX"; fi
  if [ "$PURGE" = 1 ]; then
    safe_dir "$STATE_DIR" || die "--state-dir $STATE_DIR is a system folder; not removing it"
    safe_dir "$ETC_DIR" || die "--etc-dir $ETC_DIR is a system folder; not removing it"
    run rm -rf "$STATE_DIR" "$ETC_DIR"
    if [ "$SYSTEMD" = 1 ] && getent passwd "$SVC_USER" >/dev/null 2>&1 && have userdel; then
      run userdel "$SVC_USER" 2>/dev/null || true
    fi
    say "removed: the program, the stored analyses, the settings and the account"
  else
    say "removed the program and the unit. Kept: $STATE_DIR (stored analyses) and $ETC_DIR (settings); --purge removes them."
  fi
}

main() {
  parse_args "$@"
  set_defaults
  if [ "$PRINT_UNIT" = 1 ]; then
    render_unit
    exit 0
  fi
  WORK="$(mktemp -d)"
  trap cleanup EXIT
  if [ "$UNINSTALL" = 1 ]; then
    uninstall
    exit 0
  fi
  [ "$DRY" = 1 ] && say "DRY RUN: nothing will be changed"
  trap 'on_error $LINENO' ERR
  preflight
  fetch_source
  build_venv
  install_packages
  stage_app
  fetch_models
  prepare_account
  switch_over
  self_test
  trap - ERR
  finish
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
main "$@"
