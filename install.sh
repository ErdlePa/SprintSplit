#!/bin/sh
# Installs SprintSplit on macOS and Linux, or updates it: the latest release with exactly the versions it was
# tested with, and an entry to start it like any other app.
set -eu

main() {
    repository=https://github.com/ErdlePa/SprintSplit
    archive=${SPRINTSPLIT_ARCHIVE:-} # another source archive, for tests
    version=0.0.0
    if [ -z "$archive" ]; then
        tag=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$repository/releases/latest")
        tag=${tag##*/}
        case $tag in
            v*) ;;
            *) echo "No release found at $repository" >&2 && exit 1 ;;
        esac
        archive=$repository/archive/refs/tags/$tag.tar.gz
        version=${tag#v}
    fi

    if ! command -v uv >/dev/null; then
        echo "Installing uv, which brings Python along…"
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH=${XDG_BIN_HOME:-$HOME/.local/bin}:$PATH
    fi

    work=$(mktemp -d)
    trap 'rm -rf "$work"' EXIT
    echo "Installing SprintSplit ${version}…"
    curl -fsSL "$archive" -o "$work/source.tar.gz"
    mkdir "$work/source"
    tar -xzf "$work/source.tar.gz" -C "$work/source" --strip-components 1
    export SETUPTOOLS_SCM_PRETEND_VERSION="$version" # the archive has no Git history to tell it
    uv export --quiet --directory "$work/source" --locked --no-dev --no-emit-project --no-hashes \
        --output-file "$work/versions.txt"
    uv tool install --force --compile-bytecode --python 3.13 --constraints "$work/versions.txt" "$work/source"
    uv tool update-shell --quiet || true

    program=$(uv tool dir --bin)/sprintsplit
    if [ "$(uname)" = Darwin ]; then
        echo "Preparing the first start…" # macOS checks new libraries when they are first loaded, for a minute
        "$(uv tool dir)/sprintsplit/bin/python" -c "import sprintsplit.app.main, sprintsplit.pose.rtmpose, onnxruntime"
        mac_app "$program-gui" "$work/source/src/sprintsplit/app/support/logo.icns"
        echo "Done. SprintSplit is in the folder “Applications” of your home folder; Spotlight finds it too."
    else
        "$program" install-desktop-entry
        echo "Done. SprintSplit is in the applications menu."
    fi
}

mac_app() { # program, icon
    app=$HOME/Applications/SprintSplit.app
    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    cp "$2" "$app/Contents/Resources/SprintSplit.icns"
    printf '#!/bin/sh\nexec "%s" "$@"\n' "$1" >"$app/Contents/MacOS/SprintSplit"
    chmod +x "$app/Contents/MacOS/SprintSplit"
    cat >"$app/Contents/Info.plist" <<END
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>SprintSplit</string>
    <key>CFBundleIconFile</key><string>SprintSplit</string>
    <key>CFBundleIdentifier</key><string>com.sprintsplit.SprintSplit</string>
    <key>CFBundleName</key><string>SprintSplit</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>LSArchitecturePriority</key><array><string>arm64</string><string>x86_64</string></array>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
END
}

main # only here, so that a download that breaks off runs nothing
