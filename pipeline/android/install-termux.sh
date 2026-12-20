#!/data/data/com.termux/files/usr/bin/bash
# Run inside Termux; files and models stay in its private directory.
set -euo pipefail
if [ "$(uname -m)" != aarch64 ] || ! command -v pkg >/dev/null; then
  echo "需要 64 位 ARM 安卓上的 Termux。" >&2
  exit 1
fi
pkg install -y proot-distro curl tar coreutils
name=spatial-sharp
base="$HOME/spatial-sharp"
mkdir -p "$base" "$HOME/bin"
if ! proot-distro login "$name" -- /bin/true 2>/dev/null; then
  proot-distro install --name "$name" debian:trixie
fi
proot-distro login "$name" -- /bin/mkdir -p /opt/spatial
proot-distro login --bind "$base:/opt/spatial" "$name" -- /bin/bash /opt/spatial/install-debian.sh
cat > "$HOME/bin/spatial-start" <<'LAUNCH'
#!/data/data/com.termux/files/usr/bin/bash
set -eu
termux-wake-lock || true
trap 'termux-wake-unlock || true' EXIT
proot-distro login --bind "$HOME/spatial-sharp:/opt/spatial" spatial-sharp -- /bin/bash /opt/spatial/start-phone.sh
LAUNCH
chmod 755 "$HOME/bin/spatial-start"
printf '以后启动服务：bash ~/bin/spatial-start\n'
exec bash "$HOME/bin/spatial-start"
