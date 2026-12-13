#!/usr/bin/env bash
# Install or update the proxy in your Dev Spaces namespace. Every workspace you own
# mounts the three objects below (automount labels), so no project needs any file.
#   ConfigMap claude-proxy         -> /opt/claude-proxy/proxy.py
#   Secret    claude-proxy-config  -> /etc/claude-proxy/config.json   (your keys)
#   ConfigMap claude-code-managed  -> /etc/claude-code/managed-settings.json
# Usage: ./install.sh [config.json]. Last line: INSTALL: PASS | INSTALL: FAIL.
set -euo pipefail
cd "$(dirname "$0")"

conf="${1:-config.json}"
[ -f "$conf" ] || { echo "INSTALL: FAIL (no $conf: copy config.example.json, fill in api_key)"; exit 1; }
python3 -s proxy.py check "$conf" || { echo "INSTALL: FAIL (bad $conf)"; exit 1; }
oc whoami >/dev/null 2>&1 || { echo "INSTALL: FAIL (not logged in: run 'oc login')"; exit 4; }

# apply <configmap|secret> <name> <mount path> <oc create args...>
# Builds the object locally, adds the automount label, then applies it: values never print.
# No watch-configmap/watch-secret labels: they make the controller restart the workspace
# on every change, which kills this script halfway through.
apply() {
  local kind="$1" name="$2" path="$3"
  shift 3
  local create=(oc create "$kind")
  [ "$kind" = secret ] && create+=(generic)
  "${create[@]}" "$name" "$@" --dry-run=client -o yaml \
    | oc label --local -f - -o yaml \
      controller.devfile.io/mount-to-devworkspace=true \
    | oc annotate --local -f - -o yaml \
      controller.devfile.io/mount-as=file "controller.devfile.io/mount-path=$path" \
    | oc apply -f - >/dev/null
  echo "applied $kind/$name -> $path"
}

apply configmap claude-proxy /opt/claude-proxy --from-file=proxy.py
apply secret claude-proxy-config /etc/claude-proxy --from-file=config.json="$conf"
apply configmap claude-code-managed /etc/claude-code --from-file=managed-settings.json
echo "INSTALL: PASS (first install: restart your workspaces so they mount it)"
