#!/bin/bash
set -e

export WINEPREFIX="/config/.wine"
export WINEDEBUG="-all"
export WINEDLLOVERRIDES="mscoree=d"

MT5_DIR="/config/.wine/drive_c/Program Files/MetaTrader 5"
MT5_EXE="$MT5_DIR/terminal64.exe"
METAEDITOR_EXE="$MT5_DIR/MetaEditor64.exe"
MT5_URL="https://download.mql5.com/cdn/web/metaquotes.software.corp/mt5/mt5setup.exe"

# Ensure Wine prefix directory exists cleanly without Mono prompt
if [ ! -d "$WINEPREFIX/drive_c" ]; then
    echo "[1/4] Initializing Wine prefix (Win10)..."
    wineboot --init || true
    wine reg add "HKEY_CURRENT_USER\\Software\\Wine" /v Version /t REG_SZ /d "win10" /f || true
else
    wineboot -u || true
fi

if [ ! -e "$MT5_EXE" ]; then
    echo "[2/4] Downloading and installing MetaTrader 5..."
    curl -fsSL --retry 8 --retry-delay 3 --retry-all-errors -o /tmp/mt5setup.exe "$MT5_URL"
    wine /tmp/mt5setup.exe /auto || true
    rm -f /tmp/mt5setup.exe
    if [ ! -e "$MT5_EXE" ]; then
        echo "ERROR: MetaTrader 5 installation failed ($MT5_EXE not found)."
        exit 1
    fi
fi

# Start Linux Python EA HTTP Bridge in background (no Wine Python needed)
echo "[3/4] Starting open-source EA HTTP Bridge on port 8000..."
python3 /Metatrader/ea_bridge_server.py &

# Install & compile SMCBridgeEA.mq5 inside MT5
EXPERTS_DIR="$MT5_DIR/MQL5/Experts"
FILES_DIR="$MT5_DIR/MQL5/Files"
mkdir -p "$EXPERTS_DIR" "$FILES_DIR"
cp /Metatrader/SMCBridgeEA.mq5 "$EXPERTS_DIR/SMCBridgeEA.mq5"
echo -n "${SYMBOL:-XAUUSD}" > "$FILES_DIR/smc_bridge_symbol.txt"

echo "[3/4] Compiling SMCBridgeEA.mq5 with MetaEditor64..."
rm -f "$EXPERTS_DIR/SMCBridgeEA.ex5" "$MT5_DIR/logs/compile_ea.log"
(cd "$MT5_DIR" && wine ./MetaEditor64.exe "/compile:MQL5\\Experts\\SMCBridgeEA.mq5" "/log:logs\\compile_ea.log" || true)
if [ ! -f "$EXPERTS_DIR/SMCBridgeEA.ex5" ]; then
    echo "WARNING: SMCBridgeEA.ex5 did not compile cleanly:"
    iconv -f UTF-16LE -t UTF-8 "$MT5_DIR/logs/compile_ea.log" 2>/dev/null || true
else
    echo "[3/4] Compiled SMCBridgeEA.ex5 successfully."
fi

# Configure MT5 auto-login + Algo Trading + WebRequest + Startup EA
echo "[4/4] Starting MetaTrader 5 terminal with SMCBridgeEA..."
{
    if [ -n "${MT5_LOGIN:-}" ] && [ -n "${MT5_PASSWORD:-}" ] && [ -n "${MT5_SERVER:-}" ]; then
        echo "[Common]"
        echo "Login=${MT5_LOGIN}"
        echo "Password=${MT5_PASSWORD}"
        echo "Server=${MT5_SERVER}"
        echo "KeepPrivate=1"
        echo "NewsEnable=0"
    fi
    echo "[Experts]"
    echo "AllowLiveTrading=1"
    echo "AllowDllImport=0"
    echo "Enabled=1"
    echo "[StartUp]"
    echo "Expert=SMCBridgeEA"
    echo "Symbol=EURUSD"
    echo "Period=M5"
} > "$WINEPREFIX/drive_c/mt5_auto.ini"

exec wine "$MT5_EXE" "/config:C:\\mt5_auto.ini"
